import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#define COG 4
#define WP 28

__global__ void __launch_bounds__(256) ct3_fused_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    const float* __restrict__ mult, float* __restrict__ out,
    int N, int Cin, int Cout, int D, int H, int W)
{
    extern __shared__ __align__(16) float sw[];
    int cog = blockIdx.y;
    int nw = Cin * COG * 27;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) {
        int t = i % 27;
        int r = i / 27;
        int j = r % COG;
        int ci = r / COG;
        sw[(ci * COG + j) * WP + t] = w[((long long)ci * Cout + cog * COG + j) * 27 + t];
    }
    __syncthreads();
    long long total = (long long)N * D * (H / 2) * W;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int H2 = H / 2;
    int pw = idx % W;
    long long r1 = idx / W;
    int ph = (int)(r1 % H2) * 2;
    long long r2 = r1 / H2;
    int pd = r2 % D;
    int n = r2 / D;
    bool vd = pd + 1 < D, vh = ph + 2 < H, vw = pw + 1 < W;
    float acc[2][COG][8];
    #pragma unroll
    for (int p = 0; p < 2; ++p)
    #pragma unroll
    for (int j = 0; j < COG; ++j)
        #pragma unroll
        for (int q = 0; q < 8; ++q) acc[p][j][q] = 0.f;
    long long HW = (long long)H * W, DHW = (long long)D * HW;
    const float* xb = x + (long long)n * Cin * DHW + (long long)pd * HW + (long long)ph * W + pw;
    #pragma unroll 1
    for (int ci = 0; ci < Cin; ++ci) {
        const float* xc = xb + (long long)ci * DHW;
        float xv[2][3][2];
        #pragma unroll
        for (int dd = 0; dd < 2; ++dd)
        #pragma unroll
        for (int r = 0; r < 3; ++r)
        #pragma unroll
        for (int dw = 0; dw < 2; ++dw) {
            bool ok = (dd == 0 || vd) && (r < 2 || vh) && (dw == 0 || vw);
            xv[dd][r][dw] = ok ? __ldg(xc + dd * HW + r * W + dw) : 0.f;
        }
        const float* wc = sw + ci * COG * WP;
        #pragma unroll
        for (int j = 0; j < COG; ++j) {
            const float* wj = wc + j * WP;
            const float4* wj4 = reinterpret_cast<const float4*>(wj);
            float wl[28];
            #pragma unroll
            for (int u = 0; u < 7; ++u) {
                float4 t4 = wj4[u];
                wl[4 * u] = t4.x; wl[4 * u + 1] = t4.y; wl[4 * u + 2] = t4.z; wl[4 * u + 3] = t4.w;
            }
            #pragma unroll
            for (int kd = 0; kd < 3; ++kd) {
                const int a = (kd == 1) ? 0 : 1, dd = (kd == 0) ? 1 : 0;
                #pragma unroll
                for (int kh = 0; kh < 3; ++kh) {
                    const int b = (kh == 1) ? 0 : 1, dh = (kh == 0) ? 1 : 0;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int c = (kw == 1) ? 0 : 1, dw = (kw == 0) ? 1 : 0;
                        float wv = wl[kd * 9 + kh * 3 + kw];
                        acc[0][j][a * 4 + b * 2 + c] = fmaf(xv[dd][dh][dw], wv, acc[0][j][a * 4 + b * 2 + c]);
                        acc[1][j][a * 4 + b * 2 + c] = fmaf(xv[dd][1 + dh][dw], wv, acc[1][j][a * 4 + b * 2 + c]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p)
    #pragma unroll
    for (int j = 0; j < COG; ++j) {
        int co = cog * COG + j;
        float bv = bias[co], m = mult[co];
        float best = -INFINITY;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            float t = acc[p][j][q] + bv;
            t = t > 0.f ? t : t * 0.2f;
            t = t * m;
            t = t > 0.f ? t : t * 0.2f;
            best = fmaxf(best, t);
        }
        out[(((long long)n * Cout + co) * D + pd) * HW + (long long)(ph + p) * W + pw] = best;
    }
}

torch::Tensor ct3_fused(torch::Tensor x, torch::Tensor w, torch::Tensor bias, torch::Tensor mult) {
    x = x.contiguous(); w = w.contiguous(); bias = bias.contiguous(); mult = mult.contiguous();
    int N = x.size(0), Cin = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
    int Cout = w.size(1);
    auto out = torch::empty({N, Cout, D, H, W}, x.options());
    long long total = (long long)N * D * (H / 2) * W;
    dim3 grid((unsigned)((total + 255) / 256), Cout / COG);
    size_t smem = (size_t)Cin * COG * WP * sizeof(float);
    ct3_fused_kernel<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(), mult.data_ptr<float>(),
        out.data_ptr<float>(), N, Cin, Cout, D, H, W);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cpp = "torch::Tensor ct3_fused(torch::Tensor x, torch::Tensor w, torch::Tensor bias, torch::Tensor mult);"

_ext = load_inline(name="kb_l2_74", cpp_sources=_cpp, cuda_sources=_src,
                   functions=["ct3_fused"], verbose=False,
                   extra_cflags=["-O3"], extra_cuda_cflags=["-O3"])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.max_pool = nn.MaxPool3d(kernel_size=2)
        self._fast = (kernel_size == 3 and stride == 2 and padding == 1 and output_padding == 1
                      and out_channels % 4 == 0 and in_channels * 4 * 28 * 4 <= 48 * 1024)

    def forward(self, x):
        ct = self.conv_transpose
        if self._fast and x.is_cuda and x.size(3) % 2 == 0 and x.dtype == torch.float32 and ct.bias is not None:
            return _ext.ct3_fused(x, ct.weight, ct.bias, self.multiplier.reshape(-1))
        x = ct(x)
        x = self.leaky_relu(x)
        x = x * self.multiplier
        x = self.leaky_relu(x)
        return self.max_pool(x)

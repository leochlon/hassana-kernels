import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__constant__ float c_w[3 * 16 * 27];
__constant__ float c_b[16];
__constant__ float c_s[16];

__device__ __forceinline__ float finish16(float* m) {
    float mx = m[0];
#pragma unroll
    for (int co = 1; co < 16; ++co) mx = fmaxf(mx, m[co]);
    float sum = 0.f;
#pragma unroll
    for (int co = 0; co < 16; ++co) { m[co] = expf(m[co] - mx); sum += m[co]; }
    float inv = 1.f / sum;
    float best = -INFINITY;
#pragma unroll
    for (int co = 0; co < 16; ++co) {
        float y = m[co] * inv - c_s[co];
        float sw = y / (1.f + expf(-y));
        best = fmaxf(best, sw);
    }
    return best;
}

__global__ void __launch_bounds__(512) k89a(const float* __restrict__ x, float* __restrict__ out,
                                            int N, int D, int H, int W) {
    int W2 = W >> 1;
    int total = N * D * H * W2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int pj = idx % W2; int t = idx / W2;
    int ph = t % H; t /= H;
    int pd = t % D; int n = t / D;
    int pw0 = pj * 2;
    float xv[3][2][2][3];
#pragma unroll
    for (int ci = 0; ci < 3; ++ci)
#pragma unroll
    for (int dz = 0; dz < 2; ++dz)
#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
    for (int dx = 0; dx < 3; ++dx) {
        int iz = pd + dz, iy = ph + dy, ix = pw0 + dx;
        xv[ci][dz][dy][dx] = (iz < D && iy < H && ix < W)
            ? __ldg(x + ((((long)n * 3 + ci) * D + iz) * H + iy) * W + ix) : 0.f;
    }
    float m0[16], m1[16];
#pragma unroll
    for (int co = 0; co < 16; ++co) {
        float mm0 = -INFINITY, mm1 = -INFINITY;
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float acc0 = c_b[co], acc1 = c_b[co];
#pragma unroll
            for (int ci = 0; ci < 3; ++ci)
#pragma unroll
            for (int ta = 0; ta < 2; ++ta)
#pragma unroll
            for (int tb = 0; tb < 2; ++tb)
#pragma unroll
            for (int tc = 0; tc < 2; ++tc) {
                if (a == 0 && ta == 1) continue;
                if (b == 0 && tb == 1) continue;
                if (c == 0 && tc == 1) continue;
                const int kz = (a == 0) ? 1 : (ta == 0 ? 0 : 2);
                const int dz = (a == 0) ? 0 : (ta == 0 ? 1 : 0);
                const int ky = (b == 0) ? 1 : (tb == 0 ? 0 : 2);
                const int dy = (b == 0) ? 0 : (tb == 0 ? 1 : 0);
                const int kx = (c == 0) ? 1 : (tc == 0 ? 0 : 2);
                const int dx = (c == 0) ? 0 : (tc == 0 ? 1 : 0);
                const float wv = c_w[(ci * 16 + co) * 27 + (kz * 3 + ky) * 3 + kx];
                acc0 = fmaf(xv[ci][dz][dy][dx], wv, acc0);
                acc1 = fmaf(xv[ci][dz][dy][dx + 1], wv, acc1);
            }
            mm0 = fmaxf(mm0, acc0); mm1 = fmaxf(mm1, acc1);
        }
        m0[co] = mm0; m1[co] = mm1;
    }
    float r0 = finish16(m0);
    float r1 = finish16(m1);
    reinterpret_cast<float2*>(out)[idx] = make_float2(r0, r1);
}

torch::Tensor fused89(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor s) {
    x = x.contiguous(); w = w.contiguous(); b = b.contiguous(); s = s.contiguous();
    int N = x.size(0), D = x.size(2), H = x.size(3), W = x.size(4);
    auto out = torch::empty({N, D, H, W}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaMemcpyToSymbolAsync(c_w, w.data_ptr<float>(), 3 * 16 * 27 * sizeof(float), 0, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyToSymbolAsync(c_b, b.data_ptr<float>(), 16 * sizeof(float), 0, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyToSymbolAsync(c_s, s.data_ptr<float>(), 16 * sizeof(float), 0, cudaMemcpyDeviceToDevice, stream);
    int total = N * D * H * (W / 2);
    int threads = 512;
    int blocks = (total + threads - 1) / threads;
    k89a<<<blocks, threads, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, D, H, W);
    return out;
}
'''

cpp_src = "torch::Tensor fused89(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor s);"

_mod = load_inline(name='kb_l2_89', cpp_sources=cpp_src, cuda_sources=cuda_src,
                   functions=['fused89'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding,
                 pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,
                                                 padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        return _mod.fused89(x, self.conv_transpose.weight, self.conv_transpose.bias, self.subtract)

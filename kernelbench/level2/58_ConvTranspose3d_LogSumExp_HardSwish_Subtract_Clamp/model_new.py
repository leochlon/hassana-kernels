import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

fused_deconv_lse_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float lse_epi(const float* acc, float pb) {
    float m = acc[0];
    #pragma unroll
    for (int oc = 1; oc < 16; ++oc) m = fmaxf(m, acc[oc]);
    float s = 0.0f;
    #pragma unroll
    for (int oc = 0; oc < 16; ++oc) s += __expf(acc[oc] - m);
    float lse = m + __logf(s);
    float y = lse * (1.0f / (1.0f + __expf(-(lse + 3.0f)))) * (1.0f / 6.0f);
    y -= pb;
    if (y < -1.0f) y = -1.0f;
    if (y > 1.0f) y = 1.0f;
    return y;
}

__global__ void __launch_bounds__(256) fused_deconv3d_lse_act_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ conv_b,
    const float* __restrict__ post_b,
    float* __restrict__ out,
    int N, int D, int H, int Wd,
    int OD, int OH, int OW
) {
    __shared__ __align__(16) float ws[1296];
    for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < 1296; i += blockDim.x * blockDim.y) {
        int ic = i / 432, r = i % 432, oc = r / 27, tap = r % 27;
        ws[(ic * 27 + tap) * 16 + oc] = w[i];
    }
    __syncthreads();

    const int PW = (OW + 1) >> 1;
    const int G = 2 * ((OD + 3) >> 2);
    const int j = blockIdx.x * 32 + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;
    const int n = z / G;
    const int g = z - n * G;
    if (j >= PW || oh >= OH) return;
    const int od = 4 * (g >> 1) + (g & 1);
    if (od >= OD) return;
    const bool v1 = (od + 2) < OD;
    const bool has_odd = (2 * j + 1) < OW;
    const int HW = H * Wd;

    int ids_d[2], kds[2], nd;
    int ids_h[2], khs[2], nh;
    if (od & 1) { nd = 2; ids_d[0] = (od + 1) >> 1; kds[0] = 0; ids_d[1] = (od - 1) >> 1; kds[1] = 2; }
    else { nd = 1; ids_d[0] = od >> 1; kds[0] = 1; }
    if (oh & 1) { nh = 2; ids_h[0] = (oh + 1) >> 1; khs[0] = 0; ids_h[1] = (oh - 1) >> 1; khs[1] = 2; }
    else { nh = 1; ids_h[0] = oh >> 1; khs[0] = 1; }

    float a0[16], a1[16], c0[16], c1[16];
    #pragma unroll
    for (int oc = 0; oc < 16; ++oc) { float b = __ldg(&conv_b[oc]); a0[oc] = b; a1[oc] = b; c0[oc] = b; c1[oc] = b; }

    for (int ic = 0; ic < 3; ++ic) {
        const float* xb = x + (n * 3 + ic) * D * HW;
        for (int a = 0; a < nd; ++a) {
            for (int b = 0; b < nh; ++b) {
                const float* xr = xb + ids_d[a] * HW + ids_h[b] * Wd;
                const float* yr = v1 ? xr + HW : xr;
                float xj = __ldg(&xr[j]);
                float xj1 = has_odd ? __ldg(&xr[j + 1]) : 0.0f;
                float yj = __ldg(&yr[j]);
                float yj1 = has_odd ? __ldg(&yr[j + 1]) : 0.0f;
                const float4* wq = reinterpret_cast<const float4*>(ws + (ic * 27 + kds[a] * 9 + khs[b] * 3) * 16);
                #pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    float4 w0 = wq[q4], w1 = wq[4 + q4], w2 = wq[8 + q4];
                    a0[4*q4+0] += xj * w1.x; a1[4*q4+0] += xj1 * w0.x; a1[4*q4+0] += xj * w2.x;
                    a0[4*q4+1] += xj * w1.y; a1[4*q4+1] += xj1 * w0.y; a1[4*q4+1] += xj * w2.y;
                    a0[4*q4+2] += xj * w1.z; a1[4*q4+2] += xj1 * w0.z; a1[4*q4+2] += xj * w2.z;
                    a0[4*q4+3] += xj * w1.w; a1[4*q4+3] += xj1 * w0.w; a1[4*q4+3] += xj * w2.w;
                    c0[4*q4+0] += yj * w1.x; c1[4*q4+0] += yj1 * w0.x; c1[4*q4+0] += yj * w2.x;
                    c0[4*q4+1] += yj * w1.y; c1[4*q4+1] += yj1 * w0.y; c1[4*q4+1] += yj * w2.y;
                    c0[4*q4+2] += yj * w1.z; c1[4*q4+2] += yj1 * w0.z; c1[4*q4+2] += yj * w2.z;
                    c0[4*q4+3] += yj * w1.w; c1[4*q4+3] += yj1 * w0.w; c1[4*q4+3] += yj * w2.w;
                }
            }
        }
    }

    float pb = post_b[0];
    const int base = ((n * OD + od) * OH + oh) * OW;
    out[base + 2 * j] = lse_epi(a0, pb);
    if (has_odd) out[base + 2 * j + 1] = lse_epi(a1, pb);
    if (v1) {
        const int base1 = base + 2 * OH * OW;
        out[base1 + 2 * j] = lse_epi(c0, pb);
        if (has_odd) out[base1 + 2 * j + 1] = lse_epi(c1, pb);
    }
}

torch::Tensor fused_deconv_lse_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor conv_bias,
    torch::Tensor post_bias
) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "weight must be CUDA");
    TORCH_CHECK(conv_bias.is_cuda(), "conv_bias must be CUDA");
    TORCH_CHECK(post_bias.is_cuda(), "post_bias must be CUDA");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32");
    TORCH_CHECK(conv_bias.scalar_type() == at::kFloat, "conv_bias must be float32");
    TORCH_CHECK(post_bias.scalar_type() == at::kFloat, "post_bias must be float32");
    TORCH_CHECK(input.dim() == 5, "input must be NCDHW");
    TORCH_CHECK(weight.dim() == 5, "weight must be 5D");
    TORCH_CHECK(weight.size(0) == 3 && weight.size(1) == 16 &&
                weight.size(2) == 3 && weight.size(3) == 3 && weight.size(4) == 3,
                "fast kernel expects weight shape [3,16,3,3,3]");
    TORCH_CHECK(conv_bias.numel() == 16, "conv_bias must have 16 elements");
    TORCH_CHECK(post_bias.numel() == 1, "post_bias must have 1 element");

    auto x = input.contiguous();
    auto w = weight.contiguous();
    auto cb = conv_bias.contiguous();
    auto pb = post_bias.contiguous();

    int N = (int)x.size(0);
    int D = (int)x.size(2);
    int H = (int)x.size(3);
    int Wd = (int)x.size(4);

    int OD = 2 * D - 1;
    int OH = 2 * H - 1;
    int OW = 2 * Wd - 1;

    auto out = torch::empty({N, 1, OD, OH, OW}, x.options());

    const int G = 2 * ((OD + 3) / 4);
    dim3 block(32, 8);
    dim3 grid(((OW + 1) / 2 + 31) / 32, (OH + 7) / 8, N * G);
    fused_deconv3d_lse_act_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(),
        w.data_ptr<float>(),
        cb.data_ptr<float>(),
        pb.data_ptr<float>(),
        out.data_ptr<float>(),
        N, D, H, Wd, OD, OH, OW
    );

    return out;
}
"""

fused_deconv_lse_cpp = """
torch::Tensor fused_deconv_lse_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor conv_bias,
    torch::Tensor post_bias
);
"""

fused_deconv_lse = load_inline(
    name="kb_l2_58",
    cpp_sources=fused_deconv_lse_cpp,
    cuda_sources=fused_deconv_lse_source,
    functions=["fused_deconv_lse_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
        )
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def _can_use_fast_kernel(self, x):
        return (
            x.is_cuda
            and x.dtype == torch.float32
            and self.conv_transpose.weight.is_cuda
            and self.conv_transpose.weight.dtype == torch.float32
            and self.conv_transpose.bias is not None
            and self.conv_transpose.bias.is_cuda
            and self.conv_transpose.bias.dtype == torch.float32
            and self.bias.is_cuda
            and self.bias.dtype == torch.float32
            and x.dim() == 5
            and x.shape[1] == 3
            and tuple(self.conv_transpose.weight.shape) == (3, 16, 3, 3, 3)
            and tuple(self.conv_transpose.stride) == (2, 2, 2)
            and tuple(self.conv_transpose.padding) == (1, 1, 1)
            and tuple(self.conv_transpose.output_padding) == (0, 0, 0)
            and tuple(self.conv_transpose.dilation) == (1, 1, 1)
            and self.conv_transpose.groups == 1
        )

    def forward(self, x):
        if self._can_use_fast_kernel(x):
            return fused_deconv_lse.fused_deconv_lse_cuda(
                x,
                self.conv_transpose.weight,
                self.conv_transpose.bias,
                self.bias,
            )

        x = self.conv_transpose(x)
        x = torch.logsumexp(x, dim=1, keepdim=True)
        x = x * torch.sigmoid(x + 3) / 6
        x = x - self.bias
        x = torch.clamp(x, min=-1, max=1)
        return x
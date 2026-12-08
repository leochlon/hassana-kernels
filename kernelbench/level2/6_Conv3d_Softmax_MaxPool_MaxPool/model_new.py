import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ __forceinline__ void smax16(float* x, float* pm) {
    float m = x[0];
    #pragma unroll
    for (int c = 1; c < 16; ++c) m = fmaxf(m, x[c]);
    float s = 0.f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) { x[c] = __expf(x[c] - m); s += x[c]; }
    float inv = 1.0f / s;
    #pragma unroll
    for (int c = 0; c < 16; ++c) pm[c] = fmaxf(pm[c], x[c] * inv);
}

__global__ void __launch_bounds__(256, 4) k6(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out)
{
    int blk = blockIdx.x;
    int h_out = blk % 7; blk /= 7;
    int d_out = blk % 3;
    int n = blk / 3;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wp = tid >> 5;
    __shared__ __align__(16) float s_w[1296];
    __shared__ float s_b[16];
    __shared__ float s_in[3456];
    __shared__ float s_red[896];
    for (int i = tid; i < 1296; i += 256) {
        int c = i / 81, wb = i - c * 81;
        s_w[wb * 16 + c] = weight[i];
    }
    if (tid < 16) s_b[tid] = bias[tid];
    const float* base = input + (size_t)n * 49152 + (d_out * 4) * 1024 + (h_out * 4) * 32;
    for (int i = tid; i < 3456; i += 256) {
        int w = i & 31;
        int r = i >> 5;
        int hh = r % 6; r /= 6;
        int dd = r % 6;
        int ic = r / 6;
        s_in[i] = base[ic * 16384 + dd * 1024 + hh * 32 + w];
    }
    __syncthreads();
    int kd = wp >> 1, kh = (wp & 1) * 2;
    float pm[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) pm[c] = -1.0f;
    if (lane < 28) {
        float x0[16], x1[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) { x0[c] = s_b[c]; x1[c] = x0[c]; }
        #pragma unroll
        for (int ic = 0; ic < 3; ++ic)
        #pragma unroll
        for (int fd = 0; fd < 3; ++fd)
        #pragma unroll
        for (int fh = 0; fh < 3; ++fh)
        #pragma unroll
        for (int fw = 0; fw < 3; ++fw) {
            int si = ((ic * 6 + kd + fd) * 6 + kh + fh) * 32 + lane + fw;
            float v0 = s_in[si];
            float v1 = s_in[si + 32];
            const float4* w4 = reinterpret_cast<const float4*>(s_w + (ic * 27 + fd * 9 + fh * 3 + fw) * 16);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 ww = w4[q];
                x0[4*q+0] = fmaf(v0, ww.x, x0[4*q+0]);
                x0[4*q+1] = fmaf(v0, ww.y, x0[4*q+1]);
                x0[4*q+2] = fmaf(v0, ww.z, x0[4*q+2]);
                x0[4*q+3] = fmaf(v0, ww.w, x0[4*q+3]);
                x1[4*q+0] = fmaf(v1, ww.x, x1[4*q+0]);
                x1[4*q+1] = fmaf(v1, ww.y, x1[4*q+1]);
                x1[4*q+2] = fmaf(v1, ww.z, x1[4*q+2]);
                x1[4*q+3] = fmaf(v1, ww.w, x1[4*q+3]);
            }
        }
        smax16(x0, pm);
        smax16(x1, pm);
    }
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        float val = pm[c];
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, 1));
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFF, val, 2));
        pm[c] = val;
    }
    if (lane < 28 && (lane & 3) == 0) {
        int wo = lane >> 2;
        #pragma unroll
        for (int c = 0; c < 16; ++c) s_red[(wp * 7 + wo) * 16 + c] = pm[c];
    }
    __syncthreads();
    if (tid < 112) {
        int c = tid & 15, wo = tid >> 4;
        float m = s_red[wo * 16 + c];
        #pragma unroll
        for (int k = 1; k < 8; ++k) m = fmaxf(m, s_red[(k * 7 + wo) * 16 + c]);
        out[(size_t)n * 2352 + c * 147 + d_out * 49 + h_out * 7 + wo] = m;
    }
}

torch::Tensor forward_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int N = input.size(0);
    auto out = torch::empty({N, 16, 3, 7, 7}, input.options());
    k6<<<N * 21, 256>>>(input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>());
    return out;
}
"""

cpp_source = "torch::Tensor forward_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);"

fused_module = load_inline(
    name="kb_l2_06",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["forward_cuda"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        return fused_module.forward_cuda(x.contiguous(), self.conv.weight.contiguous(), self.conv.bias.contiguous())

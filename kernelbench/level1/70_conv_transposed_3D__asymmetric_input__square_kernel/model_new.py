import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

// Each thread computes ow = 4j .. 4j+3 (j < 25) of one (od, oh) row for all 24 output channels.
#define CIN 48
#define COUT 24
#define DI 96
#define DOUT 98
#define ICH 8
#define NPOS 2450

__global__ void __launch_bounds__(128, 3) ct70_k(const float* __restrict__ x, const float* __restrict__ w,
                                                 float* __restrict__ y) {
    __shared__ float4 sw4[ICH * 27 * 6];
    float* sw = reinterpret_cast<float*>(sw4);
    const int n = blockIdx.z, od = blockIdx.y;
    const int idx = blockIdx.x * 128 + threadIdx.x;
    const bool act = idx < NPOS;
    const int oh = act ? idx / 25 : 0;
    const int j = act ? idx % 25 : 0;
    const int ow0 = 4 * j;
    float acc[24][4];
#pragma unroll
    for (int c = 0; c < 24; ++c)
#pragma unroll
        for (int p = 0; p < 4; ++p) acc[c][p] = 0.f;
    for (int c0 = 0; c0 < CIN; c0 += ICH) {
        __syncthreads();
        for (int i = threadIdx.x; i < ICH * 27 * 24; i += 128) {
            const int oc = i % 24, t = i / 24, tap = t % 27, icl = t / 27;
            sw[i] = w[((c0 + icl) * COUT + oc) * 27 + tap];
        }
        __syncthreads();
        if (act) {
#pragma unroll 2
            for (int icl = 0; icl < ICH; ++icl) {
                const float* xc = x + (size_t)(n * CIN + c0 + icl) * (DI * DI * DI);
                for (int kd = 0; kd < 3; ++kd) {
                    const int id = od - kd;
                    if (id < 0 || id >= DI) continue;
#pragma unroll
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = oh - kh;
                        const bool rv = (ih >= 0) && (ih < DI);
                        const float* row = xc + ((size_t)id * DI + ih) * DI;
                        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                        float2 u = make_float2(0.f, 0.f);
                        if (rv && j < 24) v = __ldg(reinterpret_cast<const float4*>(row + ow0));
                        if (rv && j >= 1) u = __ldg(reinterpret_cast<const float2*>(row + ow0 - 2));
                        const float xv[6] = {u.x, u.y, v.x, v.y, v.z, v.w};
                        const float4* wp = sw4 + (icl * 27 + (kd * 3 + kh) * 3) * 6;
#pragma unroll
                        for (int kw = 0; kw < 3; ++kw) {
#pragma unroll
                            for (int q = 0; q < 6; ++q) {
                                const float4 ww = wp[kw * 6 + q];
#pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    const float xx = xv[p - kw + 2];
                                    acc[q * 4 + 0][p] = fmaf(xx, ww.x, acc[q * 4 + 0][p]);
                                    acc[q * 4 + 1][p] = fmaf(xx, ww.y, acc[q * 4 + 1][p]);
                                    acc[q * 4 + 2][p] = fmaf(xx, ww.z, acc[q * 4 + 2][p]);
                                    acc[q * 4 + 3][p] = fmaf(xx, ww.w, acc[q * 4 + 3][p]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (!act) return;
    const size_t ocs = (size_t)DOUT * DOUT * DOUT;
    float* yp = y + (size_t)n * COUT * ocs + ((size_t)od * DOUT + oh) * DOUT + ow0;
#pragma unroll
    for (int c = 0; c < 24; ++c) {
        float2* q2 = reinterpret_cast<float2*>(yp + c * ocs);
        __stcs(q2, make_float2(acc[c][0], acc[c][1]));
        if (j < 24) __stcs(q2 + 1, make_float2(acc[c][2], acc[c][3]));
    }
}

torch::Tensor ct70(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty({8, COUT, DOUT, DOUT, DOUT}, x.options());
    dim3 grid((NPOS + 127) / 128, DOUT, 8);
    ct70_k<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>());
    return y;
}
"""

cpp_source = "torch::Tensor ct70(torch::Tensor x, torch::Tensor w);"

ext = load_inline(name="kb_l1_70", cpp_sources=cpp_source, cuda_sources=cuda_source,
                  functions=["ct70"], extra_cuda_cflags=["-O3"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0,
                 output_padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size),
                                                   stride=stride, padding=padding, output_padding=output_padding,
                                                   dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv_transpose3d
        if (tuple(x.shape) == (8, 48, 96, 96, 96) and x.dtype == torch.float32 and x.is_contiguous()
                and c.groups == 1 and c.stride == (1, 1, 1) and c.padding == (0, 0, 0)
                and c.output_padding == (0, 0, 0) and c.dilation == (1, 1, 1) and c.bias is None
                and c.out_channels == 24 and c.kernel_size == (3, 3, 3)):
            return ext.ct70(x, c.weight.contiguous())
        return c(x)

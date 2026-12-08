import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// Shape is hard-coded (N=8, C=48, 64^3 -> 66^3, k=3, stride 1, padding 0); each thread computes 6 consecutive ow x 8 channels of one (n, od, oh).
#define C 48
#define COG 8
#define IN 64
#define ON 66
#define TW 6
#define NQ 11
#define ODC 1

__global__ void __launch_bounds__(256, 2) ct3d61_kernel(const float* __restrict__ x,
                                                       const float* __restrict__ w,
                                                       float* __restrict__ y) {
    __shared__ float4 ws[(C / 4) * 27 * 2];
    const int n = blockIdx.y / 6;
    const int cog = blockIdx.y - n * 6;
    const int od = blockIdx.z;
    float* wsf = reinterpret_cast<float*>(ws);
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = p % NQ;
    const int oh = p / NQ;
    const bool active = oh < ON;
    const int ow0 = q * TW;
    const size_t cstride = (size_t)IN * IN * IN;
    const float* xn = x + (size_t)n * C * cstride;
    float acc[TW][COG];
#pragma unroll
    for (int a = 0; a < TW; a++)
#pragma unroll
        for (int b = 0; b < COG; b++) acc[a][b] = 0.f;
#pragma unroll 1
    for (int hlf = 0; hlf < 4; hlf++) {
        if (hlf) __syncthreads();
        for (int idx = threadIdx.x; idx < (C / 4) * 27 * COG; idx += blockDim.x) {
            int co = idx & 7;
            int r = idx >> 3;
            int tap = r % 27;
            int cil = r / 27;
            wsf[idx] = w[((hlf * (C / 4) + cil) * C + cog * COG + co) * 27 + tap];
        }
        __syncthreads();
        if (active) {
#pragma unroll 1
            for (int cil = 0; cil < C / 4; cil++) {
                const float* xc = xn + (size_t)(hlf * (C / 4) + cil) * cstride;
                const float4* wci = ws + cil * 54;
#pragma unroll
                for (int kd = 0; kd < 3; kd++) {
                    const int id = od - kd;
                    if (id < 0 || id >= IN) continue;
#pragma unroll
                    for (int kh = 0; kh < 3; kh++) {
                        const int ih = oh - kh;
                        const bool okh = (ih >= 0) && (ih < IN);
                        const float* xr_p = xc + ((size_t)id * IN + ih) * IN;
                        float xr[TW + 2];
#pragma unroll
                        for (int s = 0; s < TW + 2; s += 2) {
                            int iw = ow0 - 2 + s;
                            float2 v2 = make_float2(0.f, 0.f);
                            if (okh && iw >= 0 && iw < IN) v2 = __ldg(reinterpret_cast<const float2*>(xr_p + iw));
                            xr[s] = v2.x;
                            xr[s + 1] = v2.y;
                        }
                        const float4* wp = wci + (kd * 9 + kh * 3) * 2;
#pragma unroll
                        for (int kw = 0; kw < 3; kw++) {
                            const float4 w0 = wp[kw * 2];
                            const float4 w1 = wp[kw * 2 + 1];
#pragma unroll
                            for (int qq = 0; qq < TW; qq++) {
                                const float v = xr[qq - kw + 2];
                                float* a = acc[qq];
                                a[0] = fmaf(v, w0.x, a[0]);
                                a[1] = fmaf(v, w0.y, a[1]);
                                a[2] = fmaf(v, w0.z, a[2]);
                                a[3] = fmaf(v, w0.w, a[3]);
                                a[4] = fmaf(v, w1.x, a[4]);
                                a[5] = fmaf(v, w1.y, a[5]);
                                a[6] = fmaf(v, w1.z, a[6]);
                                a[7] = fmaf(v, w1.w, a[7]);
                            }
                        }
                    }
                }
            }
        }
    }
    if (!active) return;
#pragma unroll
    for (int co = 0; co < COG; co++) {
        float* yp = y + ((((size_t)n * C + cog * COG + co) * ON + od) * ON + oh) * ON + ow0;
#pragma unroll
        for (int qq = 0; qq < TW; qq++) yp[qq] = acc[qq][co];
    }
}

torch::Tensor ct3d61_forward(torch::Tensor x, torch::Tensor w) {
    auto xc = x.contiguous();
    auto wc = w.contiguous();
    auto y = torch::empty({8, C, ON, ON, ON}, xc.options());
    dim3 block(256);
    dim3 grid((ON * NQ + 255) / 256, 8 * 6, ON / ODC);
    ct3d61_kernel<<<grid, block>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), y.data_ptr<float>());
    return y;
}
"""

_cpp_src = "torch::Tensor ct3d61_forward(torch::Tensor x, torch::Tensor w);"

_ext = load_inline(name="kb_l1_61", cpp_sources=_cpp_src, cuda_sources=_cuda_src,
                   functions=["ct3d61_forward"], extra_cuda_cflags=["-O3"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
                 padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size),
            stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ext.ct3d61_forward(x, self.conv_transpose3d.weight)

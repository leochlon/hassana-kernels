import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

// The reference's init inputs put groups in the output_padding slot, which it ignores, so the conv is ungrouped.
#define CIN 32
#define COUT 32
#define DI 32
#define HI 64
#define WI 128
#define DO 63
#define HO 127
#define WO 255
#define RPW 2

__global__ void __launch_bounds__(256) ct73_k(const float* __restrict__ x, const float* __restrict__ w,
                                              float* __restrict__ y) {
    __shared__ float4 sw4[27 * CIN * 2];
    __shared__ float4 sbuf4[8][66];
    float* sw = reinterpret_cast<float*>(sw4);
    const int ocg = blockIdx.y, n = blockIdx.z;
    for (int i = threadIdx.x; i < 27 * CIN * 8; i += 256) {
        const int oc = i & 7, ic = (i >> 3) & 31, tap = i >> 8;
        sw[i] = w[(ic * COUT + ocg * 8 + oc) * 27 + tap];
    }
    __syncthreads();
    const int t = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* buf = reinterpret_cast<float*>(sbuf4[warp]);
    for (int rr = 0; rr < RPW; ++rr) {
    const int row = (blockIdx.x * 8 + warp) * RPW + rr;
    if (row >= DO * HO) break;
    const int od = row / HO, oh = row - od * HO;
    int nd, kd0, kd1, id0, id1, nh, kh0, kh1, ih0, ih1;
    // od + 1 = 2*id + kd: odd od takes kd 0 and 2, even od only kd 1 (same for oh).
    if (od & 1) { nd = 2; kd0 = 0; id0 = (od + 1) >> 1; kd1 = 2; id1 = (od - 1) >> 1; }
    else { nd = 1; kd0 = 1; id0 = od >> 1; kd1 = 1; id1 = id0; }
    if (oh & 1) { nh = 2; kh0 = 0; ih0 = (oh + 1) >> 1; kh1 = 2; ih1 = (oh - 1) >> 1; }
    else { nh = 1; kh0 = 1; ih0 = oh >> 1; kh1 = 1; ih1 = ih0; }
    float acc[8][8];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[c][r] = 0.f;
    const size_t ics = (size_t)DI * HI * WI;
    for (int a = 0; a < nd; ++a) {
        const int kd = a ? kd1 : kd0, id = a ? id1 : id0;
        for (int b = 0; b < nh; ++b) {
            const int kh = b ? kh1 : kh0, ih = b ? ih1 : ih0;
            const float* xp = x + (size_t)n * CIN * ics + ((size_t)id * HI + ih) * WI + 4 * t;
            const float4* wp = sw4 + ((kd * 3 + kh) * 3) * 64;
#pragma unroll 4
            for (int ic = 0; ic < CIN; ++ic) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(xp + ic * ics));
                float x4 = __shfl_down_sync(0xffffffffu, v.x, 1);
                if (t == 31) x4 = 0.f;
                const float xv[5] = {v.x, v.y, v.z, v.w, x4};
                const float4 w0a = wp[ic * 2], w0b = wp[ic * 2 + 1];
                const float4 w1a = wp[64 + ic * 2], w1b = wp[64 + ic * 2 + 1];
                const float4 w2a = wp[128 + ic * 2], w2b = wp[128 + ic * 2 + 1];
                const float w0[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
                const float w1[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
                const float w2[8] = {w2a.x, w2a.y, w2a.z, w2a.w, w2b.x, w2b.y, w2b.z, w2b.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        acc[c][2 * p] = fmaf(xv[p], w1[c], acc[c][2 * p]);
                        acc[c][2 * p + 1] = fmaf(xv[p + 1], w0[c], acc[c][2 * p + 1]);
                        acc[c][2 * p + 1] = fmaf(xv[p], w2[c], acc[c][2 * p + 1]);
                    }
                }
            }
        }
    }
    const size_t ocs = (size_t)DO * HO * WO;
    float* yp = y + ((size_t)(n * COUT + ocg * 8) * DO + od) * HO * WO + (size_t)oh * WO;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        reinterpret_cast<float4*>(buf)[2 * t] = make_float4(acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
        reinterpret_cast<float4*>(buf)[2 * t + 1] = make_float4(acc[c][4], acc[c][5], acc[c][6], acc[c][7]);
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int o = t + 32 * k;
            if (o < WO) __stcs(yp + c * ocs + o, buf[o]);
        }
        __syncwarp();
    }
    }
}

torch::Tensor ct73(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty({4, COUT, DO, HO, WO}, x.options());
    dim3 grid((DO * HO + 8 * RPW - 1) / (8 * RPW), 4, 4);
    ct73_k<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>());
    return y;
}
"""

cpp_source = "torch::Tensor ct73(torch::Tensor x, torch::Tensor w);"

ext = load_inline(name="kb_l1_73", cpp_sources=cpp_source, cuda_sources=cuda_source,
                  functions=["ct73"], extra_cuda_cflags=["-O3"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0,
                 output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels,
                                                   kernel_size=(kernel_size, kernel_size, kernel_size),
                                                   stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv_transpose3d
        if (tuple(x.shape) == (4, 32, 32, 64, 128) and x.dtype == torch.float32 and x.is_contiguous()
                and c.groups == 1 and c.stride == (2, 2, 2) and c.padding == (1, 1, 1) and c.bias is None
                and c.output_padding == (0, 0, 0) and c.dilation == (1, 1, 1)
                and c.out_channels == 32 and c.kernel_size == (3, 3, 3)):
            return ext.ct73(x, c.weight.contiguous())
        return c(x)

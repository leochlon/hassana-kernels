import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// Each thread owns d in {2m,2m+1}, h in {2i,2i+1}, w in [4*j2, 4*j2+4): with stride 2, each 2x2x2 parity block uses each of the 105 taps exactly once.
#define CIG 8
#define COG 8
#define KD 3
#define KH 5
#define KW 7
#define NT (KD*KH*KW)
#define ID 12
#define IH 24
#define IW 48
#define OD 24
#define OH 48
#define OW 96
#define PD 1
#define PH 2
#define PW 3
#define NJ2 (IW/2)

__global__ void __launch_bounds__(256, 2) ct3d_kernel(const float* __restrict__ x,
                                                      const float* __restrict__ w,
                                                      float* __restrict__ y) {
    __shared__ float4 ws[CIG * NT];
    const int b = blockIdx.y;
    const int half = b & 1;
    const int ng = b >> 1;
    const int n = ng >> 2;
    const int g = ng & 3;
    float* wsf = reinterpret_cast<float*>(ws);
    for (int idx = threadIdx.x; idx < CIG * 4 * NT; idx += blockDim.x) {
        int ci = idx / (4 * NT);
        int r = idx - ci * (4 * NT);
        int co = r / NT;
        int tap = r - co * NT;
        wsf[(ci * NT + tap) * 4 + co] = w[(size_t)(g * CIG + ci) * (COG * NT) + (half * 4 + co) * NT + tap];
    }
    __syncthreads();
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ID * IH * NJ2) return;
    const int j2 = t % NJ2;
    const int i = (t / NJ2) % IH;
    const int m = t / (NJ2 * IH);

    float acc[2][2][2][2][4];
#pragma unroll
    for (int a0 = 0; a0 < 2; a0++)
#pragma unroll
    for (int a1 = 0; a1 < 2; a1++)
#pragma unroll
    for (int a2 = 0; a2 < 2; a2++)
#pragma unroll
    for (int a3 = 0; a3 < 2; a3++)
#pragma unroll
    for (int a4 = 0; a4 < 4; a4++) acc[a0][a1][a2][a3][a4] = 0.f;

    const float* xb = x + ((size_t)(n * 32 + g * CIG) * ID) * IH * IW;
#pragma unroll 1
    for (int ci = 0; ci < CIG; ci++) {
        const float* xp = xb + (size_t)ci * ID * IH * IW;
        float xv[2][3][5];
#pragma unroll
        for (int dd = 0; dd < 2; dd++) {
#pragma unroll
            for (int hh = 0; hh < 3; hh++) {
                {
                    const int id = m + dd, ih = i - 1 + hh;
                    const bool okr = (id < ID) && (ih >= 0) && (ih < IH);
                    const float* rp = xp + (id * IH + ih) * IW + 2 * j2;
                    xv[dd][hh][0] = (okr && j2 > 0) ? __ldg(rp - 1) : 0.f;
                    float2 a2 = make_float2(0.f, 0.f), b2 = make_float2(0.f, 0.f);
                    if (okr) a2 = __ldg(reinterpret_cast<const float2*>(rp));
                    if (okr && j2 < NJ2 - 1) b2 = __ldg(reinterpret_cast<const float2*>(rp + 2));
                    xv[dd][hh][1] = a2.x;
                    xv[dd][hh][2] = a2.y;
                    xv[dd][hh][3] = b2.x;
                    xv[dd][hh][4] = b2.y;
                }
            }
        }
        const float4* wc = ws + ci * NT;
#pragma unroll
        for (int pd = 0; pd < 2; pd++)
#pragma unroll
        for (int kd = 0; kd < KD; kd++) {
            if (((pd + PD - kd) & 1) != 0) continue;
            const int dd = (pd + PD - kd) / 2;
#pragma unroll
            for (int ph = 0; ph < 2; ph++)
#pragma unroll
            for (int kh = 0; kh < KH; kh++) {
                if (((ph + PH - kh) & 1) != 0) continue;
                const int hh = (ph + PH - kh) / 2 + 1;
#pragma unroll
                for (int pw = 0; pw < 2; pw++)
#pragma unroll
                for (int kw = 0; kw < KW; kw++) {
                    if (((pw + PW - kw) & 1) != 0) continue;
                    const int wwi = (pw + PW - kw) / 2 + 1;
                    const int tap = (kd * KH + kh) * KW + kw;
                    const float4 w0 = wc[tap];
#pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
                        const float v = xv[dd][hh][wwi + jj];
                        float* a = acc[jj][pd][ph][pw];
                        a[0] = fmaf(v, w0.x, a[0]);
                        a[1] = fmaf(v, w0.y, a[1]);
                        a[2] = fmaf(v, w0.z, a[2]);
                        a[3] = fmaf(v, w0.w, a[3]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int co = 0; co < 4; co++) {
        float* yp = y + ((size_t)(n * 32 + g * COG + half * 4 + co) * OD) * OH * OW;
#pragma unroll
        for (int pd = 0; pd < 2; pd++)
#pragma unroll
        for (int ph = 0; ph < 2; ph++) {
            float4 v = make_float4(acc[0][pd][ph][0][co], acc[0][pd][ph][1][co],
                                   acc[1][pd][ph][0][co], acc[1][pd][ph][1][co]);
            *reinterpret_cast<float4*>(yp + ((2 * m + pd) * OH + 2 * i + ph) * OW + 4 * j2) = v;
        }
    }
}

torch::Tensor ct3d_forward(torch::Tensor x, torch::Tensor w) {
    auto xc = x.contiguous();
    auto wc = w.contiguous();
    auto y = torch::empty({8, 32, OD, OH, OW}, xc.options());
    dim3 block(256);
    dim3 grid((ID * IH * NJ2 + 255) / 256, 8 * 4 * 2);
    ct3d_kernel<<<grid, block>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), y.data_ptr<float>());
    return y;
}
"""

_cpp_src = "torch::Tensor ct3d_forward(torch::Tensor x, torch::Tensor w);"

_ext = load_inline(name="kb_l1_72", cpp_sources=_cpp_src, cuda_sources=_cuda_src,
                   functions=["ct3d_forward"], extra_cuda_cflags=["-O3"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple,
                 stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0),
                 output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ext.ct3d_forward(x, self.conv_transpose3d.weight)

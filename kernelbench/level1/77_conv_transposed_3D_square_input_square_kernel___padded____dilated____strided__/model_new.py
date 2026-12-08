import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define CO 64
#define CIN 32
#define D_ 16
#define H_ 32
#define W_ 32
#define HT 4
#define CK 2
#define XS 37

// wt[ci][a][b][e][co] = w[ci][co][2-a][2-b][2-e], the flipped kernel of the odd sub-lattice conv.
__global__ void wprep77(const float* __restrict__ w, float* __restrict__ wt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= CIN * 27 * CO) return;
    int co = i % CO; int t = i / CO; int tap = t % 27; int ci = t / 27;
    int a = tap / 9, b = (tap / 3) % 3, e = tap % 3;
    wt[i] = w[(ci * CO + co) * 27 + (2 - a) * 9 + (2 - b) * 3 + (2 - e)];
}

// Output o = 2i - 1 + 2k is odd in every dim, so only y[2d+1,2h+1,2w+1] = sum x[d+a-1,h+b-1,w+e-1] * wt[a,b,e] is nonzero.
__global__ void __launch_bounds__(256) ct77(const float* __restrict__ x, const float* __restrict__ wt, float* __restrict__ y) {
    __shared__ __align__(16) float smem[(CK * 27 * CO + CK * 3 * (HT + 2) * XS) > (CO / 2 * HT * 32) ? (CK * 27 * CO + CK * 3 * (HT + 2) * XS) : (CO / 2 * HT * 32)];
    float* sw = smem;
    float* sx = smem + CK * 27 * CO;
    const int tid = threadIdx.x;
    const int h0 = blockIdx.x * HT;
    const int d = blockIdx.y;
    const int n = blockIdx.z;
    const int warp = tid >> 5, lane = tid & 31;
    const int co0 = warp * 8;
    const int hl = lane >> 3;
    const int w0 = (lane & 7) * 4;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    for (int cb = 0; cb < CIN; cb += CK) {
        __syncthreads();
        const float4* src = reinterpret_cast<const float4*>(wt + cb * 27 * CO);
        float4* dst = reinterpret_cast<float4*>(sw);
        for (int i = tid; i < CK * 27 * CO / 4; i += 256) dst[i] = src[i];
        for (int i = tid; i < CK * 3 * (HT + 2) * XS; i += 256) {
            int col = i % XS; int t = i / XS; int r = t % (HT + 2); t /= (HT + 2); int dd = t % 3; int ck = t / 3;
            int id = d + dd - 1, ih = h0 + r - 1, iw = col - 1;
            float v = 0.f;
            if (id >= 0 && id < D_ && ih >= 0 && ih < H_ && iw >= 0 && iw < W_)
                v = __ldg(x + ((((size_t)n * CIN + cb + ck) * D_ + id) * H_ + ih) * W_ + iw);
            sx[i] = v;
        }
        __syncthreads();
#pragma unroll 1
        for (int ck = 0; ck < CK; ++ck) {
#pragma unroll
            for (int a = 0; a < 3; ++a) {
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const float* xr = sx + ((ck * 3 + a) * (HT + 2) + hl + b) * XS + w0;
                    float xv[6];
#pragma unroll
                    for (int j = 0; j < 6; ++j) xv[j] = xr[j];
#pragma unroll
                    for (int e = 0; e < 3; ++e) {
                        const float4* wp = reinterpret_cast<const float4*>(sw + (ck * 27 + a * 9 + b * 3 + e) * CO + co0);
                        float4 wa = wp[0], wb = wp[1];
                        float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(wv[i], xv[j + e], acc[i][j]);
                    }
                }
            }
        }
    }
    const int OD = 2 * D_ + 1, OH = 2 * H_ + 1, OW = 2 * W_ + 1;
    const int nplanes = (d == D_ - 1) ? 3 : 2;
    const int nrows = (h0 + HT == H_) ? 2 * HT + 1 : 2 * HT;
    const int totrows = (CO / 2) * nplanes * nrows;
    float* res = smem;  // [co - half*CO/2][hl][w]
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        if ((co0 >> 5) == half) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) res[((co0 - half * (CO / 2) + i) * HT + hl) * 32 + w0 + j] = acc[i][j];
        }
        __syncthreads();
        for (int row = warp; row < totrows; row += 8) {
            int rr = row % nrows; int t = row / nrows; int pp = t % nplanes; int cl = t / nplanes;
            int co = half * (CO / 2) + cl;
            int od = (pp == 2) ? 2 * D_ : 2 * d + pp;
            int oh = (rr == 2 * HT) ? 2 * H_ : 2 * h0 + rr;
            bool live = (pp == 1) && (rr & 1) && (rr < 2 * HT);
            const float* rs = res + (cl * HT + (rr >> 1)) * 32;
            float* yr = y + ((((size_t)n * CO + co) * OD + od) * OH + oh) * OW;
            for (int ow = lane; ow < OW; ow += 32) {
                float v = 0.f;
                if (live && (ow & 1)) v = rs[ow >> 1];
                yr[ow] = v;
            }
        }
    }
}

torch::Tensor ct77_forward(torch::Tensor x, torch::Tensor w) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int N = (int)x.size(0);
    auto wt = torch::empty({CIN * 27 * CO}, w.options());
    wprep77<<<(CIN * 27 * CO + 255) / 256, 256, 0, stream>>>(w.data_ptr<float>(), wt.data_ptr<float>());
    auto y = torch::empty({N, CO, 2 * D_ + 1, 2 * H_ + 1, 2 * W_ + 1}, x.options());
    dim3 grid(H_ / HT, D_, N);
    ct77<<<grid, 256, 0, stream>>>(x.data_ptr<float>(), wt.data_ptr<float>(), y.data_ptr<float>());
    return y;
}
"""

_cpp_src = "torch::Tensor ct77_forward(torch::Tensor x, torch::Tensor w);"

_ext = load_inline(
    name="kb_l1_77",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["ct77_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ct = self.conv_transpose3d
        w = ct.weight
        if (x.is_cuda and x.dtype == torch.float32 and x.dim() == 5 and ct.bias is None
                and tuple(x.shape[1:]) == (32, 16, 32, 32) and tuple(w.shape) == (32, 64, 3, 3, 3)
                and tuple(ct.stride) == (2, 2, 2) and tuple(ct.padding) == (1, 1, 1) and tuple(ct.dilation) == (2, 2, 2)
                and tuple(ct.output_padding) == (0, 0, 0) and ct.groups == 1 and w.dtype == torch.float32):
            return _ext.ct77_forward(x.contiguous(), w.contiguous())
        return ct(x)

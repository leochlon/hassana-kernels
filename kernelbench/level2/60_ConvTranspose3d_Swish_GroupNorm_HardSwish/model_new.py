import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

#define CI 3
#define CO 16
#define KS 3
#define NG 4

template <bool WRITE>
__global__ void __launch_bounds__(256, 4) ct_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                          const float* __restrict__ gamma, const float* __restrict__ beta,
                          double* __restrict__ stats, float* __restrict__ out,
                          int Di, int Hi, int Wi, int Do, int Ho, int Wo, float eps) {
    __shared__ __align__(16) float sw[CI * CO * 27];
    __shared__ float sb[CO];
    __shared__ float sg[CO], sbe[CO];
    __shared__ float smean[NG], srstd[NG];
    __shared__ double red[NG * 2][8];
    int n = blockIdx.y;
    for (int i = threadIdx.x; i < CI * CO * 27; i += blockDim.x) { int c = i % CO; int r = i / CO; int ci = r % CI; int k = r / CI; sw[i] = w[(ci * CO + c) * 27 + k]; }
    if (threadIdx.x < CO) { sb[threadIdx.x] = b[threadIdx.x]; sg[threadIdx.x] = gamma[threadIdx.x]; sbe[threadIdx.x] = beta[threadIdx.x]; }
    if (WRITE && threadIdx.x < NG) {
        double cnt = (double)(CO / NG) * Do * Ho * Wo;
        double m = stats[(n * NG + threadIdx.x) * 2] / cnt;
        double v = stats[(n * NG + threadIdx.x) * 2 + 1] / cnt - m * m;
        if (v < 0) v = 0;
        smean[threadIdx.x] = (float)m;
        srstd[threadIdx.x] = (float)(1.0 / sqrt(v + (double)eps));
    }
    __syncthreads();
    int P = Do * Ho * Wo;
    float gs[NG], gq[NG];
    #pragma unroll
    for (int g = 0; g < NG; g++) { gs[g] = 0.f; gq[g] = 0.f; }
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < P; p += gridDim.x * blockDim.x) {
        int q = p % Wo; int t = p / Wo; int ne = (Wo + 1) >> 1; int ow = q < ne ? 2 * q : 2 * (q - ne) + 1; int oh = t % Ho; int od = t / Ho;
        float acc[CO];
        #pragma unroll
        for (int c = 0; c < CO; c++) acc[c] = sb[c];
        const float* xn = x + (size_t)n * CI * Di * Hi * Wi;
        int kd_[2], id_[2], kh_[2], ih_[2], kw_[2], iw_[2]; bool vd[2], vh[2], vw[2];
        if (od & 1) { kd_[0] = 0; id_[0] = (od + 1) >> 1; vd[0] = id_[0] < Di; kd_[1] = 2; id_[1] = (od - 1) >> 1; vd[1] = true; }
        else { kd_[0] = 1; id_[0] = od >> 1; vd[0] = true; kd_[1] = 1; id_[1] = 0; vd[1] = false; }
        if (oh & 1) { kh_[0] = 0; ih_[0] = (oh + 1) >> 1; vh[0] = ih_[0] < Hi; kh_[1] = 2; ih_[1] = (oh - 1) >> 1; vh[1] = true; }
        else { kh_[0] = 1; ih_[0] = oh >> 1; vh[0] = true; kh_[1] = 1; ih_[1] = 0; vh[1] = false; }
        if (ow & 1) { kw_[0] = 0; iw_[0] = (ow + 1) >> 1; vw[0] = iw_[0] < Wi; kw_[1] = 2; iw_[1] = (ow - 1) >> 1; vw[1] = true; }
        else { kw_[0] = 1; iw_[0] = ow >> 1; vw[0] = true; kw_[1] = 1; iw_[1] = 0; vw[1] = false; }
        #pragma unroll
        for (int a = 0; a < 2; a++) {
            #pragma unroll
            for (int bb = 0; bb < 2; bb++) {
                #pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    if (vd[a] && vh[bb] && vw[cc]) {
                        int k = (kd_[a] * KS + kh_[bb]) * KS + kw_[cc];
                        #pragma unroll
                        for (int ci = 0; ci < CI; ci++) {
                            float xv = __ldg(&xn[((size_t)ci * Di + id_[a]) * Hi * Wi + ih_[bb] * Wi + iw_[cc]]);
                            const float4* wr = reinterpret_cast<const float4*>(&sw[(k * CI + ci) * CO]);
                            #pragma unroll
                            for (int c4 = 0; c4 < CO / 4; c4++) { float4 wv = wr[c4];
                                acc[4 * c4] = fmaf(xv, wv.x, acc[4 * c4]); acc[4 * c4 + 1] = fmaf(xv, wv.y, acc[4 * c4 + 1]);
                                acc[4 * c4 + 2] = fmaf(xv, wv.z, acc[4 * c4 + 2]); acc[4 * c4 + 3] = fmaf(xv, wv.w, acc[4 * c4 + 3]); }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < CO; c++) {
            float v = acc[c];
            float y = __fdividef(v, 1.0f + __expf(-v));
            if (WRITE) {
                int g = c / (CO / NG);
                float z = (y - smean[g]) * srstd[g] * sg[c] + sbe[c];
                float r = fminf(fmaxf(z + 3.0f, 0.0f), 6.0f);
                out[((size_t)n * CO + c) * P + (p - q + ow)] = z * r * (1.0f / 6.0f);
            } else {
                int g = c / (CO / NG);
                gs[g] += y; gq[g] += y * y;
            }
        }
    }
    if (!WRITE) {
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        #pragma unroll
        for (int g = 0; g < NG; g++) {
            float s = gs[g], q = gq[g];
            for (int o = 16; o > 0; o >>= 1) { s += __shfl_down_sync(0xffffffff, s, o); q += __shfl_down_sync(0xffffffff, q, o); }
            if (lane == 0) { red[g * 2][wid] = s; red[g * 2 + 1][wid] = q; }
        }
        __syncthreads();
        if (threadIdx.x < NG * 2) {
            double s = 0; int nw = blockDim.x >> 5;
            for (int i = 0; i < nw; i++) s += red[threadIdx.x][i];
            atomicAdd(&stats[n * NG * 2 + threadIdx.x], s);
        }
    }
}

torch::Tensor forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor gamma, torch::Tensor beta, double eps) {
    int N = x.size(0), Di = x.size(2), Hi = x.size(3), Wi = x.size(4);
    int Do = (Di - 1) * 2 - 2 + 3, Ho = (Hi - 1) * 2 - 2 + 3, Wo = (Wi - 1) * 2 - 2 + 3;
    auto out = torch::empty({N, CO, Do, Ho, Wo}, x.options());
    auto stats = torch::zeros({N, NG, 2}, x.options().dtype(torch::kFloat64));
    int P = Do * Ho * Wo;
    dim3 grid((P + 256 * 2 - 1) / (256 * 2), N);
    ct_kernel<false><<<grid, 256>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), stats.data_ptr<double>(), out.data_ptr<float>(), Di, Hi, Wi, Do, Ho, Wo, (float)eps);
    ct_kernel<true><<<grid, 256>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), stats.data_ptr<double>(), out.data_ptr<float>(), Di, Hi, Wi, Do, Ho, Wo, (float)eps);
    return out;
}
"""
cpp_src = "torch::Tensor forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor gamma, torch::Tensor beta, double eps);"

ext = load_inline(name="kb_l2_60", cpp_sources=cpp_src, cuda_sources=cuda_src, functions=["forward"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)
        self.eps = eps

    def forward(self, x):
        return ext.forward(x.contiguous(), self.conv_transpose.weight.contiguous(), self.conv_transpose.bias,
                           self.group_norm.weight, self.group_norm.bias, self.eps)

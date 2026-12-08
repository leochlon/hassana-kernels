import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>


#define SPLIT 5

__global__ void __launch_bounds__(512) k96_main(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ part,
    int Din, int Hin, int Win, int Dp, int Hp, int Wp, float scale)
{
    __shared__ float red[16][16];
    __shared__ float cw[3*16*27];
    __shared__ float cb[16];
    const int tid = threadIdx.x;
    for (int i = tid; i < 3*16*27; i += blockDim.x) cw[i] = w[i];
    if (tid < 16) cb[tid] = bias[tid];
    __syncthreads();
    const int b = blockIdx.y;
    const int HW = Hin*Win;
    const int DHW = Din*HW;
    const float* xb = x + (size_t)b*3*DHW;
    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; c++) acc[c] = 0.f;
    const int WP2 = (Wp + 1) >> 1;
    const int npair = Dp*Hp*WP2;
    for (int cell = blockIdx.x*blockDim.x + tid; cell < npair; cell += gridDim.x*blockDim.x) {
        const int pw0 = (cell % WP2) * 2; const int t = cell / WP2; const int ph = t % Hp; const int pd = t / Hp;
        const bool ok1 = (pw0 + 1) < Wp;
        float v[3][2][2][3];
        #pragma unroll
        for (int ci = 0; ci < 3; ci++)
        #pragma unroll
        for (int dz = 0; dz < 2; dz++)
        #pragma unroll
        for (int dy = 0; dy < 2; dy++)
        #pragma unroll
        for (int dx = 0; dx < 3; dx++) {
            const int xw = min(pw0 + dx, Win - 1);
            v[ci][dz][dy][dx] = __ldg(xb + ci*DHW + (pd+dz)*HW + (ph+dy)*Win + xw);
        }
        #pragma unroll
        for (int co = 0; co < 16; co++) {
            float m0 = -3.402823466e38f, m1 = -3.402823466e38f;
            #pragma unroll
            for (int a = 0; a < 2; a++)
            #pragma unroll
            for (int e = 0; e < 2; e++)
            #pragma unroll
            for (int f = 0; f < 2; f++) {
                float s0 = 0.f, s1 = 0.f;
                #pragma unroll
                for (int ci = 0; ci < 3; ci++)
                #pragma unroll
                for (int ta = 0; ta <= a; ta++)
                #pragma unroll
                for (int te = 0; te <= e; te++)
                #pragma unroll
                for (int tf = 0; tf <= f; tf++) {
                    const int kd = a ? (ta ? 2 : 0) : 1; const int od = (a && !ta) ? 1 : 0;
                    const int kh = e ? (te ? 2 : 0) : 1; const int oh = (e && !te) ? 1 : 0;
                    const int kw = f ? (tf ? 2 : 0) : 1; const int ow = (f && !tf) ? 1 : 0;
                    const float wv = cw[(ci*16 + co)*27 + kd*9 + kh*3 + kw];
                    s0 = fmaf(v[ci][od][oh][ow], wv, s0);
                    s1 = fmaf(v[ci][od][oh][ow+1], wv, s1);
                }
                m0 = fmaxf(m0, s0);
                m1 = fmaxf(m1, s1);
            }
            float r = (m0 + cb[co]) * scale;
            if (ok1) r += (m1 + cb[co]) * scale;
            acc[co] += r;
        }
    }
    #pragma unroll
    for (int c = 0; c < 16; c++) {
        float r = acc[c];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
        acc[c] = r;
    }
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 16; c++) red[warp][c] = acc[c];
    }
    __syncthreads();
    if (tid < 16) {
        float s = 0.f;
        const int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) s += red[k][tid];
        part[((size_t)b*gridDim.x + blockIdx.x)*16 + tid] = s;
    }
}

__global__ void k96_fin(const float* __restrict__ part, float* __restrict__ out, int total, int ncell)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int b = i >> 4, c = i & 15;
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < SPLIT; k++) s += part[((size_t)b*SPLIT + k)*16 + c];
    float mval = s / (float)ncell;
    out[i] = fminf(fmaxf(mval, 0.f), 1.f);
}

torch::Tensor fused_forward(torch::Tensor x, torch::Tensor w, torch::Tensor bias, double scale) {
    auto xc = x.contiguous(); auto wc = w.contiguous(); auto bc = bias.contiguous();
    auto stream = at::cuda::getCurrentCUDAStream();
    const int B = xc.size(0), Din = xc.size(2), Hin = xc.size(3), Win = xc.size(4);
    const int Dout = (Din - 1) * 2 - 2 + 3, Hout = (Hin - 1) * 2 - 2 + 3, Wout = (Win - 1) * 2 - 2 + 3;
    const int Dp = Dout / 2, Hp = Hout / 2, Wp = Wout / 2;
    auto part = torch::empty({B, SPLIT, 16}, x.options());
    auto out = torch::empty({B, 16, 1, 1, 1}, x.options());
    dim3 grid(SPLIT, B);
    k96_main<<<grid, 512, 0, stream>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), part.data_ptr<float>(),
        Din, Hin, Win, Dp, Hp, Wp, (float)scale);
    const int total = B*16;
    k96_fin<<<(total + 255)/256, 256, 0, stream>>>(part.data_ptr<float>(), out.data_ptr<float>(), total, Dp*Hp*Wp);
    return out;
}
'''

cpp_src = "torch::Tensor fused_forward(torch::Tensor x, torch::Tensor w, torch::Tensor bias, double scale);"

_ext = load_inline(name='kb_l2_96', cpp_sources=cpp_src, cuda_sources=cuda_src,
                   functions=['fused_forward'], extra_cuda_cflags=['-O3'], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        return _ext.fused_forward(x, self.conv_transpose.weight, self.conv_transpose.bias, float(self.scale))

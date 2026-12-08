import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_cpp = r"""
#include <torch/extension.h>
torch::Tensor ct75(torch::Tensor x, torch::Tensor w);
torch::Tensor ct75s(torch::Tensor x, torch::Tensor w, int64_t ocb);
torch::Tensor ct75c(torch::Tensor x, torch::Tensor w, int64_t variant);
torch::Tensor ct75d(torch::Tensor x, torch::Tensor w, int64_t variant);
torch::Tensor ct75e(torch::Tensor x, torch::Tensor w, int64_t rb);
"""

_cu = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

// Even output rows get no taps (oh+1-2kh must be even), so they are zero; odd row 2r+1 reads input rows r+1-kh.
__global__ __launch_bounds__(256) void ct75_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const int r = blockIdx.x, g = blockIdx.y, n = blockIdx.z;
    __shared__ float xs[8][3][260];
    __shared__ float4 ws[8][3][16][2];
    const int tid = threadIdx.x;
    for (int i = tid; i < 8 * 3 * 256; i += 256) {
        int iw = i & 255; int t = i >> 8; int kh = t % 3; int ci = t / 3;
        int ih = r + 1 - kh;
        float v = 0.f;
        if (ih >= 0 && ih < 128) v = __ldg(x + ((((size_t)n * 32 + g * 8 + ci) * 128 + ih) * 256 + iw));
        xs[ci][kh][iw] = v;
    }
    if (tid < 24) xs[tid / 3][tid % 3][256] = 0.f;
    for (int i = tid; i < 8 * 3 * 16; i += 256) {
        int oc = i & 15; int t = i >> 4; int kh = t % 3; int ci = t / 3;
        const float* wp = w + (((g * 8 + ci) * 16 + oc) * 3 + kh) * 5;
        ws[ci][kh][oc][0] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        ws[ci][kh][oc][1] = make_float4(wp[4], 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const size_t plane = (size_t)257 * 766;
    float* ybase = y + ((size_t)n * 64 + g * 16) * plane + (size_t)(2 * r) * 766;
    const int m = tid;
    // ow=3m: kw=2 at iw=m; ow=3m+1: kw=0 at m+1, kw=3 at m; ow=3m+2: kw=1 at m+1, kw=4 at m.
    float a0[16], a1[16], a2[16];
    #pragma unroll
    for (int o = 0; o < 16; ++o) { a0[o] = 0.f; a1[o] = 0.f; a2[o] = 0.f; }
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const float x0 = xs[ci][kh][m];
            const float x1 = xs[ci][kh][m + 1];
            #pragma unroll
            for (int o = 0; o < 16; ++o) {
                const float4 wa = ws[ci][kh][o][0];
                const float wb = ws[ci][kh][o][1].x;
                a0[o] = fmaf(x0, wa.z, a0[o]);
                a1[o] = fmaf(x1, wa.x, a1[o]);
                a1[o] = fmaf(x0, wa.w, a1[o]);
                a2[o] = fmaf(x1, wa.y, a2[o]);
                a2[o] = fmaf(x0, wb, a2[o]);
            }
        }
    }
    const int ow = 3 * m;
    #pragma unroll
    for (int o = 0; o < 16; ++o) {
        float* yp = ybase + o * plane + 766 + ow;
        yp[0] = a0[o];
        if (m < 255) { yp[1] = a1[o]; yp[2] = a2[o]; }
    }
    const float2 z = make_float2(0.f, 0.f);
    for (int i = tid; i < 16 * 383; i += 256) {
        int o = i / 383; int j = i - o * 383;
        reinterpret_cast<float2*>(ybase + o * plane)[j] = z;
        if (r == 127) reinterpret_cast<float2*>(ybase + o * plane + 2 * 766)[j] = z;
    }
}

template <int OCB>
__global__ __launch_bounds__(256) void ct75s_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const int r = blockIdx.x, g = blockIdx.y, n = blockIdx.z;
    __shared__ float xs[8][3][260];
    __shared__ float4 ws[8][3][16][2];
    const int tid = threadIdx.x;
    for (int i = tid; i < 8 * 3 * 256; i += 256) {
        int iw = i & 255; int t = i >> 8; int kh = t % 3; int ci = t / 3;
        int ih = r + 1 - kh;
        float v = 0.f;
        if (ih >= 0 && ih < 128) v = __ldg(x + ((((size_t)n * 32 + g * 8 + ci) * 128 + ih) * 256 + iw));
        xs[ci][kh][iw] = v;
    }
    if (tid < 24) xs[tid / 3][tid % 3][256] = 0.f;
    for (int i = tid; i < 8 * 3 * 16; i += 256) {
        int oc = i & 15; int t = i >> 4; int kh = t % 3; int ci = t / 3;
        const float* wp = w + (((g * 8 + ci) * 16 + oc) * 3 + kh) * 5;
        ws[ci][kh][oc][0] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        ws[ci][kh][oc][1] = make_float4(wp[4], 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const size_t plane = (size_t)257 * 766;
    float* ybase = y + ((size_t)n * 64 + g * 16) * plane + (size_t)(2 * r) * 766;
    const int m = tid;
    float a0[16], a1[16], a2[16];
    #pragma unroll
    for (int o = 0; o < 16; ++o) { a0[o] = 0.f; a1[o] = 0.f; a2[o] = 0.f; }
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const float x0 = xs[ci][kh][m];
            const float x1 = xs[ci][kh][m + 1];
            #pragma unroll
            for (int o = 0; o < 16; ++o) {
                const float4 wa = ws[ci][kh][o][0];
                const float wb = ws[ci][kh][o][1].x;
                a0[o] = fmaf(x0, wa.z, a0[o]);
                a1[o] = fmaf(x1, wa.x, a1[o]);
                a1[o] = fmaf(x0, wa.w, a1[o]);
                a2[o] = fmaf(x1, wa.y, a2[o]);
                a2[o] = fmaf(x0, wb, a2[o]);
            }
        }
    }
    const float2 z = make_float2(0.f, 0.f);
    float (*ys)[768] = reinterpret_cast<float (*)[768]>(&xs[0][0][0]);
    __syncthreads();
    #pragma unroll
    for (int ob = 0; ob < 16; ob += OCB) {
        #pragma unroll
        for (int o = 0; o < OCB; ++o) {
            ys[o][3 * m] = a0[ob + o];
            ys[o][3 * m + 1] = a1[ob + o];
            ys[o][3 * m + 2] = a2[ob + o];
        }
        __syncthreads();
        for (int i = tid; i < OCB * 766; i += 256) {
            int o = i / 766; int j = i - o * 766;
            float2* dst = reinterpret_cast<float2*>(ybase + (ob + o) * plane);
            float2 v = z;
            if (j >= 383) v = *reinterpret_cast<const float2*>(&ys[o][2 * (j - 383)]);
            dst[j] = v;
        }
        __syncthreads();
    }
    if (r == 127) {
        for (int i = tid; i < 16 * 383; i += 256) {
            int o = i / 383; int j = i - o * 383;
            reinterpret_cast<float2*>(ybase + o * plane + 2 * 766)[j] = z;
        }
    }
}

torch::Tensor ct75s(torch::Tensor x, torch::Tensor w, int64_t ocb) {
    auto y = torch::empty({16, 64, 257, 766}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (ocb == 4) ct75s_kernel<4><<<dim3(128, 4, 16), 256, 0, stream>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>());
    else ct75s_kernel<8><<<dim3(128, 4, 16), 256, 0, stream>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <int OCC, int MINB>
__global__ __launch_bounds__(256, MINB) void ct75c_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const int r = blockIdx.x, g = blockIdx.y, n = blockIdx.z;
    __shared__ float xs[8][3][260];
    __shared__ float4 ws[8][3][16][2];
    const int tid = threadIdx.x;
    const size_t plane = (size_t)257 * 766;
    float* ybase = y + ((size_t)n * 64 + g * 16) * plane + (size_t)(2 * r) * 766;
    const float2 z = make_float2(0.f, 0.f);
    for (int i = tid; i < 16 * 383; i += 256) {
        int o = i / 383; int j = i - o * 383;
        reinterpret_cast<float2*>(ybase + o * plane)[j] = z;
        if (r == 127) reinterpret_cast<float2*>(ybase + o * plane + 2 * 766)[j] = z;
    }
    for (int i = tid; i < 8 * 3 * 256; i += 256) {
        int iw = i & 255; int t = i >> 8; int kh = t % 3; int ci = t / 3;
        int ih = r + 1 - kh;
        float v = 0.f;
        if (ih >= 0 && ih < 128) v = __ldg(x + ((((size_t)n * 32 + g * 8 + ci) * 128 + ih) * 256 + iw));
        xs[ci][kh][iw] = v;
    }
    if (tid < 24) xs[tid / 3][tid % 3][256] = 0.f;
    for (int i = tid; i < 8 * 3 * 16; i += 256) {
        int oc = i & 15; int t = i >> 4; int kh = t % 3; int ci = t / 3;
        const float* wp = w + (((g * 8 + ci) * 16 + oc) * 3 + kh) * 5;
        ws[ci][kh][oc][0] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        ws[ci][kh][oc][1] = make_float4(wp[4], 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const int m = tid;
    #pragma unroll
    for (int ob = 0; ob < 16; ob += OCC) {
        float a0[OCC], a1[OCC], a2[OCC];
        #pragma unroll
        for (int o = 0; o < OCC; ++o) { a0[o] = 0.f; a1[o] = 0.f; a2[o] = 0.f; }
        #pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const float x0 = xs[ci][kh][m];
                const float x1 = xs[ci][kh][m + 1];
                #pragma unroll
                for (int o = 0; o < OCC; ++o) {
                    const float4 wa = ws[ci][kh][ob + o][0];
                    const float wb = ws[ci][kh][ob + o][1].x;
                    a0[o] = fmaf(x0, wa.z, a0[o]);
                    a1[o] = fmaf(x1, wa.x, a1[o]);
                    a1[o] = fmaf(x0, wa.w, a1[o]);
                    a2[o] = fmaf(x1, wa.y, a2[o]);
                    a2[o] = fmaf(x0, wb, a2[o]);
                }
            }
        }
        #pragma unroll
        for (int o = 0; o < OCC; ++o) {
            float* yp = ybase + (ob + o) * plane + 766 + 3 * m;
            yp[0] = a0[o];
            if (m < 255) { yp[1] = a1[o]; yp[2] = a2[o]; }
        }
    }
}

torch::Tensor ct75c(torch::Tensor x, torch::Tensor w, int64_t variant) {
    auto y = torch::empty({16, 64, 257, 766}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(128, 4, 16);
    const float* xp = x.data_ptr<float>(); const float* wp = w.data_ptr<float>(); float* yp = y.data_ptr<float>();
    switch (variant) {
        case 0: ct75c_kernel<4, 4><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 1: ct75c_kernel<8, 4><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 2: ct75c_kernel<8, 3><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 3: ct75c_kernel<16, 3><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 4: ct75c_kernel<4, 5><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        default: ct75c_kernel<16, 1><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <int MINB, bool CS>
__global__ __launch_bounds__(256, MINB) void ct75d_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const int r = blockIdx.x, g = blockIdx.y, n = blockIdx.z;
    __shared__ __align__(16) float xs[8][3][260];
    __shared__ float4 ws[8][3][16][2];
    const int tid = threadIdx.x;
    {
        float4 v[6];
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = tid + k * 256;
            int c4 = i & 63; int t = i >> 6; int kh = t % 3; int ci = t / 3;
            int ih = r + 1 - kh;
            v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (ih >= 0 && ih < 128) v[k] = __ldg(reinterpret_cast<const float4*>(x + (((size_t)n * 32 + g * 8 + ci) * 128 + ih) * 256) + c4);
        }
        float wv[5]; int wci = 0, wkh = 0, woc = 0;
        if (tid < 384 - 256 || true) {}
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = tid + k * 256;
            int c4 = i & 63; int t = i >> 6; int kh = t % 3; int ci = t / 3;
            *reinterpret_cast<float4*>(&xs[ci][kh][4 * c4]) = v[k];
        }
        (void)wv; (void)wci; (void)wkh; (void)woc;
    }
    if (tid < 24) xs[tid / 3][tid % 3][256] = 0.f;
    for (int i = tid; i < 8 * 3 * 16; i += 256) {
        int oc = i & 15; int t = i >> 4; int kh = t % 3; int ci = t / 3;
        const float* wp = w + (((g * 8 + ci) * 16 + oc) * 3 + kh) * 5;
        ws[ci][kh][oc][0] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        ws[ci][kh][oc][1] = make_float4(wp[4], 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const size_t plane = (size_t)257 * 766;
    float* ybase = y + ((size_t)n * 64 + g * 16) * plane + (size_t)(2 * r) * 766;
    const int m = tid;
    float a0[16], a1[16], a2[16];
    #pragma unroll
    for (int o = 0; o < 16; ++o) { a0[o] = 0.f; a1[o] = 0.f; a2[o] = 0.f; }
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const float x0 = xs[ci][kh][m];
            const float x1 = xs[ci][kh][m + 1];
            #pragma unroll
            for (int o = 0; o < 16; ++o) {
                const float4 wa = ws[ci][kh][o][0];
                const float wb = ws[ci][kh][o][1].x;
                a0[o] = fmaf(x0, wa.z, a0[o]);
                a1[o] = fmaf(x1, wa.x, a1[o]);
                a1[o] = fmaf(x0, wa.w, a1[o]);
                a2[o] = fmaf(x1, wa.y, a2[o]);
                a2[o] = fmaf(x0, wb, a2[o]);
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < 16; ++o) {
        float* yp = ybase + o * plane + 766 + 3 * m;
        if (CS) {
            __stcs(yp, a0[o]);
            if (m < 255) { __stcs(yp + 1, a1[o]); __stcs(yp + 2, a2[o]); }
        } else {
            yp[0] = a0[o];
            if (m < 255) { yp[1] = a1[o]; yp[2] = a2[o]; }
        }
    }
    const float2 z = make_float2(0.f, 0.f);
    for (int i = tid; i < 16 * 383; i += 256) {
        int o = i / 383; int j = i - o * 383;
        float2* d = reinterpret_cast<float2*>(ybase + o * plane) + j;
        if (CS) __stcs(d, z); else *d = z;
        if (r == 127) {
            float2* d2 = reinterpret_cast<float2*>(ybase + o * plane + 2 * 766) + j;
            if (CS) __stcs(d2, z); else *d2 = z;
        }
    }
}

torch::Tensor ct75d(torch::Tensor x, torch::Tensor w, int64_t variant) {
    auto y = torch::empty({16, 64, 257, 766}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(128, 4, 16);
    const float* xp = x.data_ptr<float>(); const float* wp = w.data_ptr<float>(); float* yp = y.data_ptr<float>();
    switch (variant) {
        case 0: ct75d_kernel<1, false><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 1: ct75d_kernel<1, true><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        case 2: ct75d_kernel<2, false><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
        default: ct75d_kernel<3, false><<<grid, 256, 0, stream>>>(xp, wp, yp); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

template <int RB>
__global__ __launch_bounds__(256 * RB) void ct75e_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y) {
    const int r0 = blockIdx.x * RB, g = blockIdx.y, n = blockIdx.z;
    // input rows r0-1 .. r0+RB, stored at index ih - (r0 - 1)
    __shared__ __align__(16) float xs[8][RB + 2][260];
    __shared__ float4 ws[8][3][16][2];
    const int tid = threadIdx.x;
    for (int i = tid; i < 8 * (RB + 2) * 64; i += 256 * RB) {
        int c4 = i & 63; int t = i >> 6; int rr = t % (RB + 2); int ci = t / (RB + 2);
        int ih = r0 - 1 + rr;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (ih >= 0 && ih < 128) v = __ldg(reinterpret_cast<const float4*>(x + (((size_t)n * 32 + g * 8 + ci) * 128 + ih) * 256) + c4);
        *reinterpret_cast<float4*>(&xs[ci][rr][4 * c4]) = v;
    }
    if (tid < 8 * (RB + 2)) xs[tid / (RB + 2)][tid % (RB + 2)][256] = 0.f;
    for (int i = tid; i < 8 * 3 * 16; i += 256 * RB) {
        int oc = i & 15; int t = i >> 4; int kh = t % 3; int ci = t / 3;
        const float* wp = w + (((g * 8 + ci) * 16 + oc) * 3 + kh) * 5;
        ws[ci][kh][oc][0] = make_float4(wp[0], wp[1], wp[2], wp[3]);
        ws[ci][kh][oc][1] = make_float4(wp[4], 0.f, 0.f, 0.f);
    }
    __syncthreads();
    const size_t plane = (size_t)257 * 766;
    const int m = tid & 255;
    const int rl = tid >> 8;
    const int r = r0 + rl;
    float* ybase = y + ((size_t)n * 64 + g * 16) * plane + (size_t)(2 * r) * 766;
    float a0[16], a1[16], a2[16];
    #pragma unroll
    for (int o = 0; o < 16; ++o) { a0[o] = 0.f; a1[o] = 0.f; a2[o] = 0.f; }
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const float* xr = &xs[ci][rl + 2 - kh][0];
            const float x0 = xr[m];
            const float x1 = xr[m + 1];
            #pragma unroll
            for (int o = 0; o < 16; ++o) {
                const float4 wa = ws[ci][kh][o][0];
                const float wb = ws[ci][kh][o][1].x;
                a0[o] = fmaf(x0, wa.z, a0[o]);
                a1[o] = fmaf(x1, wa.x, a1[o]);
                a1[o] = fmaf(x0, wa.w, a1[o]);
                a2[o] = fmaf(x1, wa.y, a2[o]);
                a2[o] = fmaf(x0, wb, a2[o]);
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < 16; ++o) {
        float* yp = ybase + o * plane + 766 + 3 * m;
        yp[0] = a0[o];
        if (m < 255) { yp[1] = a1[o]; yp[2] = a2[o]; }
    }
    const float2 z = make_float2(0.f, 0.f);
    for (int i = m; i < 16 * 383; i += 256) {
        int o = i / 383; int j = i - o * 383;
        reinterpret_cast<float2*>(ybase + o * plane)[j] = z;
        if (r == 127) reinterpret_cast<float2*>(ybase + o * plane + 2 * 766)[j] = z;
    }
}

torch::Tensor ct75e(torch::Tensor x, torch::Tensor w, int64_t rb) {
    auto y = torch::empty({16, 64, 257, 766}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* xp = x.data_ptr<float>(); const float* wp = w.data_ptr<float>(); float* yp = y.data_ptr<float>();
    if (rb == 2) ct75e_kernel<2><<<dim3(64, 4, 16), 512, 0, stream>>>(xp, wp, yp);
    else ct75e_kernel<1><<<dim3(128, 4, 16), 256, 0, stream>>>(xp, wp, yp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor ct75(torch::Tensor x, torch::Tensor w) {
    auto y = torch::empty({16, 64, 257, 766}, x.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    ct75_kernel<<<dim3(128, 4, 16), 256, 0, stream>>>(x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_ext = load_inline(name="kb_l1_75", cpp_sources=_cpp, cuda_sources=_cu, functions=["ct75", "ct75s", "ct75c", "ct75d", "ct75e"],
                   verbose=False, extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "--use_fast_math"])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=(1, 1), padding=(0, 0), dilation=(1, 1), groups=1, bias=False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                                   dilation=dilation, groups=groups, bias=bias)
        self.fast = (in_channels == 32 and out_channels == 64 and tuple(kernel_size) == (3, 5) and tuple(stride) == (2, 3)
                     and tuple(padding) == (1, 2) and tuple(dilation) == (2, 1) and groups == 4 and not bias)

    def forward(self, x):
        if self.fast and x.is_cuda and x.dtype == torch.float32 and tuple(x.shape) == (16, 32, 128, 256) and x.is_contiguous() and x.data_ptr() % 16 == 0:
            return _ext.ct75e(x.contiguous(), self.conv_transpose2d.weight.contiguous(), 1)
        return self.conv_transpose2d(x)

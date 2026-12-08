import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# x and w are each split into two signed 7-bit digits hi + lo/254 against a max-abs scale; hi*hi + hi*lo + lo*hi sum exactly in int32.

cuda_source = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>

#define CI 3
#define CO 64
#define K1 3
#define K2 5
#define K3 7
#define DIN 64
#define O1 62
#define O2 60
#define O3 58
#define NCOMBO 48
#define KP 384
#define WROW 100
#define XROWS 72
#define XRW 17
#define XCOPY (XROWS*XRW)
#define XSLICE (4*XCOPY)
#define R 4
#define NCHUNK 15

__global__ void amax_kernel(const float4* __restrict__ x, int n4, unsigned int* __restrict__ out) {
    float m = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 v = __ldg(x + i);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    __shared__ float sm[32];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) atomicMax(out, __float_as_uint(m));
    }
}

// Every block recomputes max|w|, then writes row co = blockIdx.x of wq[hi/lo][CO][WROW*4 bytes], k = combo*8 + k3 (k3 padded to 8).
__global__ void wquant_kernel(const float* __restrict__ w, int8_t* __restrict__ wq, float* __restrict__ sw_out) {
    const int NW = CO * CI * K1 * K2 * K3;
    float m = 0.f;
    for (int i = threadIdx.x; i < NW; i += blockDim.x) m = fmaxf(m, fabsf(w[i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    __shared__ float sm[32];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = sm[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) sm[0] = m;
    }
    __syncthreads();
    float sw = sm[0];
    float inv = sw > 0.f ? 127.f / sw : 0.f;
    if (threadIdx.x == 0 && blockIdx.x == 0) sw_out[0] = sw;
    const int ROWB = WROW * 4;
    for (int i = blockIdx.x * ROWB + threadIdx.x; i < (blockIdx.x + 1) * ROWB; i += blockDim.x) {
        int co = i / ROWB, k = i % ROWB;
        int combo = k >> 3, k3 = k & 7;
        int8_t hi = 0, lo = 0;
        if (k < KP && combo < CI * K1 * K2 && k3 < K3) {
            int ci = combo / (K1 * K2), k1 = (combo / K2) % K1, k2 = combo % K2;
            float v = w[(((co * CI + ci) * K1 + k1) * K2 + k2) * K3 + k3] * inv;
            float h = rintf(v);
            float l = rintf((v - h) * 254.f);
            hi = (int8_t)(int)h;
            lo = (int8_t)(int)fminf(fmaxf(l, -127.f), 127.f);
        }
        wq[i] = hi;
        wq[CO * ROWB + i] = lo;
    }
}

__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8k16(int* c, const unsigned* a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b));
}

__global__ void __launch_bounds__(256, 1)
conv_kernel(const float* __restrict__ x, const int8_t* __restrict__ wq, const unsigned int* __restrict__ sxbits,
            const float* __restrict__ swp, float* __restrict__ out, int nbatch) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned* ws = (unsigned*)smem;
    unsigned* xs = ws + 2 * CO * WROW;                     // [hi/lo][4 byte-shifted copies][XROWS][XRW] words
    int* coff = (int*)(xs + 2 * XSLICE);
    float* red = (float*)(coff + NCOMBO);
    unsigned char* xsb = (unsigned char*)xs;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3, h = t & 1;

    {
        const unsigned* src = (const unsigned*)wq;
        for (int i = tid; i < 2 * CO * WROW; i += 256) ws[i] = src[i];
        if (tid < NCOMBO) {
            int c = tid < CI * K1 * K2 ? tid : 0;
            int ci = c / (K1 * K2), k1 = (c / K2) % K1, k2 = c % K2;
            coff[tid] = ((ci * K1 + k1) * 8 + k2) * XRW;
        }
    }
    const float sw = swp[0];

    // m = o2l*58 + o3 over 4 rows (232 positions), so warp 7's second m-tile is empty.
    const bool has1 = warp < 7;
    int rb[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            int m = warp * 32 + mt * 16 + g + hh * 8;
            if (m > R * O3 - 1) m = R * O3 - 1;
            const int o2l = m / O3, o3 = m % O3;
            rb[mt][hh] = (o3 & 3) * XCOPY + o2l * XRW + (o3 >> 2) + h;
        }

    const int ntiles = nbatch * O1 * NCHUNK;
    // Each thread prefetches 5 (row, word) pairs, x[4w .. 4w+7] each, covering 72*17 = 1224 pairs.
    float pf[40];
    auto issue = [&](int tl) {
        const int c_ = tl % NCHUNK;
        const int o1_ = (tl / NCHUNK) % O1;
        const int n_ = tl / (NCHUNK * O1);
        const size_t base = ((size_t)(n_ * CI) * DIN + o1_) * (DIN * DIN) + c_ * R * DIN;
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int i = tid + 256 * it;
            float4 va = make_float4(0.f, 0.f, 0.f, 0.f), vb = va;
            if (i < XROWS * XRW && tl < ntiles) {
                const int row = i / XRW, w = i % XRW;
                const int r = row & 7, ck = row >> 3;
                const int ci = ck / K1, k1 = ck % K1;
                const float* ptr = x + base + (size_t)(ci * DIN + k1) * (DIN * DIN) + r * DIN + 4 * w;
                if (4 * w < DIN) va = __ldg((const float4*)ptr);
                if (4 * w + 4 < DIN) vb = __ldg((const float4*)(ptr + 4));
            }
            pf[it * 8 + 0] = va.x; pf[it * 8 + 1] = va.y; pf[it * 8 + 2] = va.z; pf[it * 8 + 3] = va.w;
            pf[it * 8 + 4] = vb.x; pf[it * 8 + 5] = vb.y; pf[it * 8 + 6] = vb.z; pf[it * 8 + 7] = vb.w;
        }
    };
    issue(blockIdx.x);
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int c = tile % NCHUNK;
        const int o1 = (tile / NCHUNK) % O1;
        const int n = tile / (NCHUNK * O1);
        // Per-tile x scale is safe: every output of this tile reads x only from this tile.
        float tm = 0.f;
#pragma unroll
        for (int k = 0; k < 40; ++k) tm = fmaxf(tm, fabsf(pf[k]));
        for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffff, tm, o));
        __syncthreads();
        if (lane == 0) red[warp] = tm;
        __syncthreads();
        float sx = red[0];
#pragma unroll
        for (int q = 1; q < 8; ++q) sx = fmaxf(sx, red[q]);
        const float invx = sx > 0.f ? 127.f / sx : 0.f;
        const float oscale = sx * sw * (1.f / 16129.f);
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int i = tid + 256 * it;
            if (i < XROWS * XRW) {
                const int row = i / XRW, w = i % XRW;
                unsigned H0 = 0, H1 = 0, L0 = 0, L1 = 0;
#pragma unroll
                for (int e = 0; e < 7; ++e) {
                    float v = pf[it * 8 + e] * invx;
                    float hf = rintf(v);
                    float lf = fminf(fmaxf(rintf((v - hf) * 254.f), -127.f), 127.f);
                    unsigned hb = (unsigned)((int)hf & 0xff), lb = (unsigned)((int)lf & 0xff);
                    if (e < 4) { H0 |= hb << (8 * e); L0 |= lb << (8 * e); }
                    else { H1 |= hb << (8 * (e - 4)); L1 |= lb << (8 * (e - 4)); }
                }
                const int o = row * XRW + w;
                xs[o] = H0;
                xs[XCOPY + o] = __byte_perm(H0, H1, 0x4321);
                xs[2 * XCOPY + o] = __byte_perm(H0, H1, 0x5432);
                xs[3 * XCOPY + o] = __byte_perm(H0, H1, 0x6543);
                xs[XSLICE + o] = L0;
                xs[XSLICE + XCOPY + o] = __byte_perm(L0, L1, 0x4321);
                xs[XSLICE + 2 * XCOPY + o] = __byte_perm(L0, L1, 0x5432);
                xs[XSLICE + 3 * XCOPY + o] = __byte_perm(L0, L1, 0x6543);
            }
        }
        __syncthreads();
        issue(tile + gridDim.x);

        int acc[2][8][4], acx[2][8][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int q = 0; q < 4; ++q) { acc[mt][j][q] = 0; acx[mt][j][q] = 0; }

#pragma unroll
        for (int ks = 0; ks < 11; ++ks) {
            const int ca = coff[ks * 4 + (t >> 1)];
            const int cb = coff[ks * 4 + 2 + (t >> 1)];
            unsigned ah[2][4], al[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ah[mt][0] = xs[rb[mt][0] + ca];
                ah[mt][1] = xs[rb[mt][1] + ca];
                ah[mt][2] = xs[rb[mt][0] + cb];
                ah[mt][3] = xs[rb[mt][1] + cb];
                al[mt][0] = xs[XSLICE + rb[mt][0] + ca];
                al[mt][1] = xs[XSLICE + rb[mt][1] + ca];
                al[mt][2] = xs[XSLICE + rb[mt][0] + cb];
                al[mt][3] = xs[XSLICE + rb[mt][1] + cb];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int wrow = (j * 8 + g) * WROW + ks * 8 + t;
                unsigned bh[2], bl[2];
                bh[0] = ws[wrow];
                bh[1] = ws[wrow + 4];
                bl[0] = ws[CO * WROW + wrow];
                bl[1] = ws[CO * WROW + wrow + 4];
                mma_s8(acc[0][j], ah[0], bh);
                mma_s8(acx[0][j], ah[0], bl);
                mma_s8(acx[0][j], al[0], bh);
                if (has1) {
                    mma_s8(acc[1][j], ah[1], bh);
                    mma_s8(acx[1][j], ah[1], bl);
                    mma_s8(acx[1][j], al[1], bh);
                }
            }
        }

        {   // Combos 44 and 45 (45 is zero padding) need one k16 step, not a k32 step.
            const int ca = coff[44 + (t >> 1)];
            unsigned ah[2][2], al[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ah[mt][0] = xs[rb[mt][0] + ca];
                ah[mt][1] = xs[rb[mt][1] + ca];
                al[mt][0] = xs[XSLICE + rb[mt][0] + ca];
                al[mt][1] = xs[XSLICE + rb[mt][1] + ca];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int wrow = (j * 8 + g) * WROW + 88 + t;
                const unsigned bh = ws[wrow], bl = ws[CO * WROW + wrow];
                mma_s8k16(acc[0][j], ah[0], bh);
                mma_s8k16(acx[0][j], ah[0], bl);
                mma_s8k16(acx[0][j], al[0], bh);
                if (has1) {
                    mma_s8k16(acc[1][j], ah[1], bh);
                    mma_s8k16(acx[1][j], ah[1], bl);
                    mma_s8k16(acx[1][j], al[1], bh);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int m = warp * 32 + mt * 16 + g + hh * 8;
                const int o2 = c * R + m / O3, o3 = m % O3;
                if (m < R * O3) {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int co = j * 8 + 2 * t + e;
                            const int q = hh * 2 + e;
                            float v = ((float)acc[mt][j][q] + (float)acx[mt][j][q] * (1.f / 254.f)) * oscale;
                            out[((((size_t)n * CO + co) * O1 + o1) * O2 + o2) * O3 + o3] = v;
                        }
                }
            }
    }
}

torch::Tensor conv_i8(torch::Tensor x, torch::Tensor w) {
    const int nb = x.size(0);
    auto out = torch::empty({nb, CO, O1, O2, O3}, x.options());
    auto aux = torch::empty({2}, x.options());
    auto wq = torch::empty({2 * CO * WROW * 4}, x.options().dtype(torch::kInt8));
    cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
    wquant_kernel<<<CO, 1024, 0, st>>>(w.data_ptr<float>(), wq.data_ptr<int8_t>(), aux.data_ptr<float>() + 1);
    const int smem = (2 * CO * WROW + 2 * XSLICE) * 4 + NCOMBO * 4 + 8 * 4;
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(conv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
    int dev; cudaGetDevice(&dev);
    int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    int ntiles = nb * O1 * NCHUNK;
    int grid = nsm < ntiles ? nsm : ntiles;
    conv_kernel<<<grid, 256, smem, st>>>(x.data_ptr<float>(), wq.data_ptr<int8_t>(),
        (const unsigned int*)aux.data_ptr<float>(), aux.data_ptr<float>() + 1, out.data_ptr<float>(), nb);
    return out;
}
"""

cpp_source = "torch::Tensor conv_i8(torch::Tensor x, torch::Tensor w);"

_mod = load_inline(
    name="kb_l1_60",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["conv_i8"],
    verbose=False,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv3d
        if (c.bias is None and tuple(c.weight.shape) == (64, 3, 3, 5, 7) and tuple(c.stride) == (1, 1, 1)
                and tuple(c.padding) == (0, 0, 0) and tuple(c.dilation) == (1, 1, 1) and c.groups == 1
                and x.dim() == 5 and tuple(x.shape[1:]) == (3, 64, 64, 64) and x.dtype == torch.float32):
            return _mod.conv_i8(x.contiguous(), c.weight.contiguous())
        return c(x)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// FP32-accurate split, every term at scale 2^24: FP16 (x*2^12)_h * (w*2^12)_h plus E4M3 (x_lo*2^16)*(w*2^8) + x*((w*2^12 - W_h)*2^12).
#define CIN 32
#define KH 5
#define KW 9
#define COUT 64
#define TAPS (KH * KW)
#define TILE 128
#define SCOLS (TILE + KW - 1)

__device__ __forceinline__ uint32_t f8(float v) { return (uint32_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }

// wf layout [tap][kc][part][lane][nt][2] u32; part 0: FP16 W_h pairs, part 1: E4M3 quads (b0: w*2^8, b1: w_lo*2^24).
__global__ void prep_w(const float* __restrict__ w, uint32_t* __restrict__ wf) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = TAPS * 2 * 2 * 32 * 8 * 2;
    if (idx >= total) return;
    int r = idx & 1, nt = (idx >> 1) & 7, lane = (idx >> 4) & 31, s = (idx >> 9) & 1, kc = (idx >> 10) & 1, tap = idx >> 11;
    int g = lane >> 2, t = lane & 3;
    int oc = nt * 8 + g;
    int kh = tap / KW, kw = tap % KW;
    if (s == 0) {
        int k0 = 2 * t + (r ? 8 : 0);
        __half v[2];
        for (int q = 0; q < 2; q++) {
            int c = kc * 16 + k0 + q;
            v[q] = __float2half_rn(w[((oc * CIN + c) * KH + kh) * KW + kw] * 4096.f);
        }
        __half2 p = __halves2half2(v[0], v[1]);
        wf[idx] = *reinterpret_cast<uint32_t*>(&p);
    } else {
        uint32_t pk = 0;
        for (int q = 0; q < 4; q++) {
            int c = kc * 16 + 4 * t + q;
            float wv = w[((oc * CIN + c) * KH + kh) * KW + kw];
            float W = wv * 4096.f;
            float Wh = __half2float(__float2half_rn(W));
            uint32_t b = r == 0 ? f8(wv * 256.f) : f8((W - Wh) * 4096.f);
            pk |= b << (8 * q);
        }
        wf[idx] = pk;
    }
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16832f8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// smem [s][KH][SCOLS][32 B]: s=0 holds 16 channels of FP16 x_h, s=1 holds 16 E4M3 x_lo then 16 E4M3 x; 16 B chunks swizzled by (col>>2)&1.
__device__ __forceinline__ int sidx(int s, int r, int col, int c) {
    return ((s * KH + r) * SCOLS + col) * 16 + (((c >> 3) ^ ((col >> 2) & 1)) << 3) + (c & 7);
}

__global__ void __launch_bounds__(128, 2) conv62_k(const float* __restrict__ x, const uint4* __restrict__ wf, float* __restrict__ out, int H, int W, int OH, int OW) {
    __shared__ __align__(16) __half sx[2 * KH * SCOLS * 16];
    const int cb = blockIdx.x, oh = blockIdx.y, n = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int col0 = cb * TILE;
    float acc[2][8][4], acc2[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) { acc[i][j][q] = 0.f; acc2[i][j][q] = 0.f; }
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sx);
    unsigned char* sb = reinterpret_cast<unsigned char*>(sx);
    for (int kc = 0; kc < 2; kc++) {
        __syncthreads();
#pragma unroll 2
        for (int it = tid; it < 8 * KH * (SCOLS / 4); it += 128) {
            int j4 = it % (SCOLS / 4); int rr = it / (SCOLS / 4); int r = rr % KH; int cp = rr / KH;
            int c = kc * 16 + cp * 2;
            int iw = col0 + j4 * 4, ih = oh + r;
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
            if (iw < W) {
                const float* p = x + (((size_t)n * CIN + c) * H + ih) * W + iw;
                v0 = __ldg(reinterpret_cast<const float4*>(p)); v1 = __ldg(reinterpret_cast<const float4*>(p + (size_t)H * W));
            }
            const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
            int cl = cp * 2;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                int j = j4 * 4 + e;
                float u0 = a0[e], u1 = a1[e];
                __half h0 = __float2half_rn(u0 * 4096.f), h1 = __float2half_rn(u1 * 4096.f);
                float l0 = u0 - __half2float(h0) * (1.f / 4096.f), l1 = u1 - __half2float(h1) * (1.f / 4096.f);
                *reinterpret_cast<__half2*>(&sx[sidx(0, r, j, cl)]) = __halves2half2(h0, h1);
                uint16_t lo8 = (uint16_t)(f8(l0 * 65536.f) | (f8(l1 * 65536.f) << 8));
                uint16_t x8 = (uint16_t)(f8(u0) | (f8(u1) << 8));
                *reinterpret_cast<uint16_t*>(sb + 2 * sidx(1, r, j, 0) + cl) = lo8;
                *reinterpret_cast<uint16_t*>(sb + 2 * sidx(1, r, j, 8) + cl) = x8;
            }
        }
        __syncthreads();
        const uint4* wp = wf + (size_t)kc * 2 * 32 * 4 + lane * 4;
        uint4 nbh[4], nb8[4];
#pragma unroll
        for (int q = 0; q < 4; q++) { nbh[q] = __ldg(wp + q); nb8[q] = __ldg(wp + 32 * 4 + q); }
#pragma unroll 3
        for (int tap = 0; tap < TAPS; tap++) {
            const int kh = tap / KW, kw = tap % KW;
            uint4 bh[4], b8[4];
#pragma unroll
            for (int q = 0; q < 4; q++) { bh[q] = nbh[q]; b8[q] = nb8[q]; }
            if (tap + 1 < TAPS) {
                const uint4* wt = wp + (size_t)(tap + 1) * (2 * 2 * 32 * 4);
#pragma unroll
                for (int q = 0; q < 4; q++) { nbh[q] = __ldg(wt + q); nb8[q] = __ldg(wt + 32 * 4 + q); }
            }
            uint32_t ah[2][4], a8[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                int col = warp * 32 + mt * 16 + (lane & 15) + kw;
                int ch = (lane >> 4) << 3;
                ldsm4(sbase + 2 * sidx(0, kh, col, ch), ah[mt]);
                ldsm4(sbase + 2 * sidx(1, kh, col, ch), a8[mt]);
            }
            const uint32_t* bhs = reinterpret_cast<const uint32_t*>(bh);
            const uint32_t* b8s = reinterpret_cast<const uint32_t*>(b8);
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    mma16816(acc[mt][nt], ah[mt], bhs[nt * 2], bhs[nt * 2 + 1]);
                    mma16832f8(acc2[mt][nt], a8[mt], b8s[nt * 2], b8s[nt * 2 + 1]);
                }
            }
        }
    }
    const int g = lane >> 2, t = lane & 3;
    const float inv = 1.0f / 16777216.f;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        int ow0 = col0 + warp * 32 + mt * 16 + g;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            int oc = nt * 8 + 2 * t;
            float* o0 = out + (((size_t)n * COUT + oc) * OH + oh) * OW;
            float* o1 = o0 + (size_t)OH * OW;
            float* a = acc[mt][nt]; float* b = acc2[mt][nt];
            if (ow0 < OW) { __stcs(o0 + ow0, (a[0] + b[0]) * inv); __stcs(o1 + ow0, (a[1] + b[1]) * inv); }
            if (ow0 + 8 < OW) { __stcs(o0 + ow0 + 8, (a[2] + b[2]) * inv); __stcs(o1 + ow0 + 8, (a[3] + b[3]) * inv); }
        }
    }
}

extern "C" void conv62_launcher(const float* x, const float* w, uint32_t* wf, float* out, int N, int H, int W, cudaStream_t stream) {
    int total = TAPS * 2 * 2 * 32 * 8 * 2;
    prep_w<<<(total + 255) / 256, 256, 0, stream>>>(w, wf);
    int OH = H - KH + 1, OW = W - KW + 1;
    dim3 grid((OW + TILE - 1) / TILE, OH, N);
    conv62_k<<<grid, 128, 0, stream>>>(x, reinterpret_cast<const uint4*>(wf), out, H, W, OH, OW);
}

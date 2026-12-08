#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
#define TK 32
#define LDA (TK + 8)
#define LDB (128 + 8)

// Tile (I, J) = (J + ord.d[y], J) sums only k in [128J, 128(I+1)), exact since A, B are lower triangular; slots with I >= T zero an upper tile.
struct Ord { int d[64]; };
__global__ void __launch_bounds__(256) trimm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N, int corrd, Ord ord){
  const int T = N / 128;
  const int d = ord.d[blockIdx.y], J = blockIdx.x, I = J + d;
  const int tid = threadIdx.x;
  if (I >= T){
    int r0 = (J - T + d) * 128, c0 = J * 128;
    for (int e = tid; e < 128 * 32; e += 256){
      int r = e >> 5, c4 = e & 31;
      reinterpret_cast<float4*>(C + (long)(r0 + r) * N + c0)[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    return;
  }
  // Tiles with d < corrd add hi*lo + lo*hi, lo = (x - fp16(x)) * 4096, for FP32-level accuracy.
  const bool corr = d < corrd;
  __shared__ __align__(128) half As[128 * LDA];
  __shared__ __align__(128) half Bs[TK * LDB];
  __shared__ __align__(128) half Asl[128 * LDA];
  __shared__ __align__(128) half Bsl[TK * LDB];
  const int warp = tid >> 5, wr = warp >> 1, wc = warp & 1;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4], acl[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++){ wmma::fill_fragment(acc[i][j], 0.f); wmma::fill_fragment(acl[i][j], 0.f); }
  const int k0 = J * 128, k1 = (I + 1) * 128;
  const float* Ab = A + (long)I * 128 * N;
  const float* Bb = B + J * 128;
  float4 pa[4], pb[4];
  #pragma unroll
  for (int t = 0; t < 4; t++){
    int e = tid + 256 * t;
    pa[t] = *reinterpret_cast<const float4*>(Ab + (long)(e >> 3) * N + k0 + (e & 7) * 4);
    pb[t] = *reinterpret_cast<const float4*>(Bb + (long)(k0 + (e >> 5)) * N + (e & 31) * 4);
  }
  for (int k = k0; k < k1; k += TK){
    #pragma unroll
    for (int t = 0; t < 4; t++){
      int e = tid + 256 * t;
      int ra = e >> 3, ca = (e & 7) * 4;
      int rb = e >> 5, cb = (e & 31) * 4;
      half2 a0 = __floats2half2_rn(pa[t].x, pa[t].y), a1 = __floats2half2_rn(pa[t].z, pa[t].w);
      half2 b0 = __floats2half2_rn(pb[t].x, pb[t].y), b1 = __floats2half2_rn(pb[t].z, pb[t].w);
      *reinterpret_cast<half2*>(&As[ra * LDA + ca]) = a0; *reinterpret_cast<half2*>(&As[ra * LDA + ca + 2]) = a1;
      *reinterpret_cast<half2*>(&Bs[rb * LDB + cb]) = b0; *reinterpret_cast<half2*>(&Bs[rb * LDB + cb + 2]) = b1;
      if (corr){
        float2 fa0 = __half22float2(a0), fa1 = __half22float2(a1), fb0 = __half22float2(b0), fb1 = __half22float2(b1);
        *reinterpret_cast<half2*>(&Asl[ra * LDA + ca]) = __floats2half2_rn((pa[t].x - fa0.x) * 4096.f, (pa[t].y - fa0.y) * 4096.f);
        *reinterpret_cast<half2*>(&Asl[ra * LDA + ca + 2]) = __floats2half2_rn((pa[t].z - fa1.x) * 4096.f, (pa[t].w - fa1.y) * 4096.f);
        *reinterpret_cast<half2*>(&Bsl[rb * LDB + cb]) = __floats2half2_rn((pb[t].x - fb0.x) * 4096.f, (pb[t].y - fb0.y) * 4096.f);
        *reinterpret_cast<half2*>(&Bsl[rb * LDB + cb + 2]) = __floats2half2_rn((pb[t].z - fb1.x) * 4096.f, (pb[t].w - fb1.y) * 4096.f);
      }
    }
    __syncthreads();
    if (k + TK < k1){
      #pragma unroll
      for (int t = 0; t < 4; t++){
        int e = tid + 256 * t;
        pa[t] = *reinterpret_cast<const float4*>(Ab + (long)(e >> 3) * N + k + TK + (e & 7) * 4);
        pb[t] = *reinterpret_cast<const float4*>(Bb + (long)(k + TK + (e >> 5)) * N + (e & 31) * 4);
      }
    }
    #pragma unroll
    for (int kk = 0; kk < TK; kk += 16){
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb[4];
      #pragma unroll
      for (int i = 0; i < 2; i++) wmma::load_matrix_sync(fa[i], &As[(wr * 32 + i * 16) * LDA + kk], LDA);
      #pragma unroll
      for (int j = 0; j < 4; j++) wmma::load_matrix_sync(fb[j], &Bs[kk * LDB + wc * 64 + j * 16], LDB);
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
      if (corr){
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> la[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> lb[4];
        #pragma unroll
        for (int i = 0; i < 2; i++) wmma::load_matrix_sync(la[i], &Asl[(wr * 32 + i * 16) * LDA + kk], LDA);
        #pragma unroll
        for (int j = 0; j < 4; j++) wmma::load_matrix_sync(lb[j], &Bsl[kk * LDB + wc * 64 + j * 16], LDB);
        #pragma unroll
        for (int i = 0; i < 2; i++)
          #pragma unroll
          for (int j = 0; j < 4; j++){ wmma::mma_sync(acl[i][j], fa[i], lb[j], acl[i][j]); wmma::mma_sync(acl[i][j], la[i], fb[j], acl[i][j]); }
      }
    }
    __syncthreads();
  }
  float* Cb = C + (long)I * 128 * N + J * 128;
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++){
      if (corr){
        #pragma unroll
        for (int t = 0; t < acc[i][j].num_elements; t++) acc[i][j].x[t] += acl[i][j].x[t] * (1.f / 4096.f);
      }
      wmma::store_matrix_sync(Cb + (long)(wr * 32 + i * 16) * N + wc * 64 + j * 16, acc[i][j], N, wmma::mem_row_major);
    }
}

extern "C" void tri_launch(const float* A, const float* B, float* C, int N, int corrd, cudaStream_t st){
  int T = N / 128;
  Ord o; int n = 0;
  // longest first: cost ~ (d+1) for plain tiles, ~3(d+1) for corrected ones
  bool used[64] = {false};
  for (int it = 0; it < T; it++){
    int best = -1; float bc = -1.f;
    for (int d = 0; d < T; d++){ if (used[d]) continue; float c = (d + 1) * (d < corrd && corrd < 64 ? 3.f : 1.f); if (c > bc){ bc = c; best = d; } }
    used[best] = true; o.d[n++] = best;
  }
  trimm<<<dim3(T, T), 256, 0, st>>>(A, B, C, N, corrd % 64, o);
}

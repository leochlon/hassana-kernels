#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

// Row r: fp16 hi for the cols the 512-block GEMMs read, lo = (x - hi) * 4096 for the band cols, zeros for C's strictly-upper 512-blocks.
__global__ void prep(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                     __half* __restrict__ ah, __half* __restrict__ bh, __half* __restrict__ al, __half* __restrict__ bl, int N, int band, int cb, int cd){
  int r = blockIdx.y;
  int lim = ((r >> 9) + 1) * 128;
  int I = r / cb;
  int ls = (I - (cd - 1) > 0 ? I - (cd - 1) : 0) * (cb / 4), le = (I + 1) * (cb / 4);
  long off = (long)r * N;
  const float4* ar = reinterpret_cast<const float4*>(a + off);
  const float4* br = reinterpret_cast<const float4*>(b + off);
  float4* cr = reinterpret_cast<float4*>(c + off);
  __half2* ahr = reinterpret_cast<__half2*>(ah + off); __half2* bhr = reinterpret_cast<__half2*>(bh + off);
  __half2* alr = reinterpret_cast<__half2*>(al + off); __half2* blr = reinterpret_cast<__half2*>(bl + off);
  for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < N / 4; q += gridDim.x * blockDim.x){
    if (q < lim){
      float4 x = ar[q]; float4 y = br[q];
      __half2 x0 = __floats2half2_rn(x.x, x.y), x1 = __floats2half2_rn(x.z, x.w);
      __half2 y0 = __floats2half2_rn(y.x, y.y), y1 = __floats2half2_rn(y.z, y.w);
      ahr[2*q] = x0; ahr[2*q+1] = x1; bhr[2*q] = y0; bhr[2*q+1] = y1;
      if (band && q >= ls && q < le){
        float2 fx0 = __half22float2(x0), fx1 = __half22float2(x1), fy0 = __half22float2(y0), fy1 = __half22float2(y1);
        alr[2*q] = __floats2half2_rn((x.x - fx0.x) * 4096.f, (x.y - fx0.y) * 4096.f);
        alr[2*q+1] = __floats2half2_rn((x.z - fx1.x) * 4096.f, (x.w - fx1.y) * 4096.f);
        blr[2*q] = __floats2half2_rn((y.x - fy0.x) * 4096.f, (y.y - fy0.y) * 4096.f);
        blr[2*q+1] = __floats2half2_rn((y.z - fy1.x) * 4096.f, (y.w - fy1.y) * 4096.f);
      }
    } else {
      cr[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
}

static void diag_gemms(cublasHandle_t h, const __half* X, const __half* Y, float* C, int N, int b, int dmax, float al, float be){
  int nb = N / b; long st = (long)b * N + b;
  for (int d = 0; d < dmax; d++)
    cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, b, b, (d + 1) * b, &al,
      Y, CUDA_R_16F, N, st,
      X + (long)d * b * N, CUDA_R_16F, N, st, &be,
      C + (long)d * b * N, CUDA_R_32F, N, st, nb - d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

extern "C" void tm_launch(const float* A, const float* B, float* C, void* Ah_, void* Bh_, void* Al_, void* Bl_, int N, int band, int cb, int cd, void* hv, cudaStream_t st){
  cublasHandle_t h = (cublasHandle_t)hv;
  cublasSetStream(h, st);
  __half* Ah = (__half*)Ah_; __half* Bh = (__half*)Bh_; __half* Al = (__half*)Al_; __half* Bl = (__half*)Bl_;
  prep<<<dim3(4, N), 256, 0, st>>>(A, B, C, Ah, Bh, Al, Bl, N, band, cb, cd);
  diag_gemms(h, Ah, Bh, C, N, 512, N / 512, 1.f, 0.f);
  if (band){
    diag_gemms(h, Ah, Bl, C, N, cb, cd, 1.f / 4096.f, 1.f);
    diag_gemms(h, Al, Bh, C, N, cb, cd, 1.f / 4096.f, 1.f);
  }
}

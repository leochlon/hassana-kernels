#include <cuda_runtime.h>
#include <stdint.h>

__global__ void __launch_bounds__(256, 2) conv48_kernel(const float* __restrict__ x, const float* __restrict__ wg,
    float* __restrict__ out, const float* __restrict__ cb, const float* __restrict__ sc, const float* __restrict__ mb) {
  __shared__ __align__(16) float sW[81 * 16];
  const int tid = threadIdx.y * 16 + threadIdx.x;
  for (int i = tid; i < 1296; i += 256) {
    const int co = i / 81, k = i - co * 81;
    sW[k * 16 + co] = __ldg(wg + i);
  }
  __syncthreads();
  const int g = threadIdx.x;
  const int oh = blockIdx.x * 16 + threadIdx.y;
  const int od = blockIdx.y;
  const int n = blockIdx.z;
  if (oh >= 62) return;
  const int ow0 = g * 4;
  float acc[16][4];
#pragma unroll
  for (int co = 0; co < 16; co++) {
#pragma unroll
    for (int j = 0; j < 4; j++) acc[co][j] = 0.f;
  }
#pragma unroll
  for (int ci = 0; ci < 3; ci++) {
#pragma unroll
    for (int kd = 0; kd < 3; kd++) {
#pragma unroll
      for (int kh = 0; kh < 3; kh++) {
        const float* row = x + ((((size_t)n * 3 + ci) * 16 + (od + kd)) * 64 + (oh + kh)) * 64;
        float v[6];
        const float4 a4 = __ldg(reinterpret_cast<const float4*>(row + ow0));
        v[0] = a4.x; v[1] = a4.y; v[2] = a4.z; v[3] = a4.w;
        float2 b2 = make_float2(0.f, 0.f);
        if (g < 15) b2 = __ldg(reinterpret_cast<const float2*>(row + ow0 + 4));
        v[4] = b2.x; v[5] = b2.y;
#pragma unroll
        for (int kw = 0; kw < 3; kw++) {
          const float4* wp = reinterpret_cast<const float4*>(sW + (ci * 27 + kd * 9 + kh * 3 + kw) * 16);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const float4 w4 = wp[q];
            const float ws[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
#pragma unroll
              for (int j = 0; j < 4; j++) acc[q * 4 + e][j] = fmaf(v[j + kw], ws[e], acc[q * 4 + e][j]);
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int co = 0; co < 16; co++) {
    float* orow = out + ((((size_t)n * 16 + co) * 14 + od) * 62 + oh) * 62;
    const float b = __ldg(cb + co), s = __ldg(sc + co), m = __ldg(mb + co);
    float r[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float t = (acc[co][j] + b) * s;
      const float th = 1.f - __fdividef(2.f, 1.f + __expf(2.f * t));
      r[j] = __fdividef(1.f, 1.f + __expf(-th * m));
    }
    if (ow0 + 3 < 62) {
      __stcs(reinterpret_cast<float2*>(orow + ow0), make_float2(r[0], r[1]));
      __stcs(reinterpret_cast<float2*>(orow + ow0) + 1, make_float2(r[2], r[3]));
    } else if (ow0 < 62) {
      __stcs(reinterpret_cast<float2*>(orow + ow0), make_float2(r[0], r[1]));
    }
  }
}

extern "C" void conv48_launcher(const float* x, const float* w, const float* cb, const float* sc, const float* mb,
                                float* out, int N, cudaStream_t stream) {
  dim3 block(16, 16);
  dim3 grid(4, 14, N);
  conv48_kernel<<<grid, block, 0, stream>>>(x, w, out, cb, sc, mb);
}

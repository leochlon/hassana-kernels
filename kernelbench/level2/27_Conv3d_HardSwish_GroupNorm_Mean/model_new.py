import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>


__global__ void __launch_bounds__(384) k27(const float* __restrict__ x, const float* __restrict__ wg, const float* __restrict__ bg, const float* __restrict__ gamma,
                                           const float* __restrict__ beta, float* __restrict__ out) {
  __shared__ double r1[16][16];
  __shared__ double r2[16][4];
  __shared__ double t1[16];
  __shared__ double t2[4];
  __shared__ __align__(16) float sw[3072];
  __shared__ float sb[16];
  for (int i = threadIdx.x; i < 3072; i += blockDim.x) sw[(i % 192) * 16 + i / 192] = wg[i];
  if (threadIdx.x < 16) sb[threadIdx.x] = bg[threadIdx.x];
  __syncthreads();
  const int b = blockIdx.x;
  const float* xb = x + (size_t)b * 3 * 16 * 32 * 32;
  float s1[16], s2[4];
#pragma unroll
  for (int c = 0; c < 16; c++) s1[c] = 0.f;
#pragma unroll
  for (int g = 0; g < 4; g++) s2[g] = 0.f;
  for (int p = threadIdx.x; p < 13 * 29 * 6; p += blockDim.x) {
    const int owt = p % 6, oh = (p / 6) % 29, od = p / 174;
    const int ow = 5 * owt;
    const bool last = (owt == 5);
    const int o7 = last ? 6 : 7;
    const float* xp = xb + od * 1024 + oh * 32 + ow;
    float a[5][16];
#pragma unroll
    for (int c = 0; c < 16; c++) {
#pragma unroll
      for (int k = 0; k < 5; k++) a[k][c] = sb[c];
    }
#pragma unroll 1
    for (int ci = 0; ci < 3; ci++)
#pragma unroll 1
    for (int kd = 0; kd < 4; kd++)
#pragma unroll
    for (int kh = 0; kh < 4; kh++) {
      const float* xr = xp + ci * 16384 + kd * 1024 + kh * 32;
      float xv[8];
#pragma unroll
      for (int j = 0; j < 7; j++) xv[j] = __ldg(xr + j);
      xv[7] = __ldg(xr + o7);
#pragma unroll
      for (int kw = 0; kw < 4; kw++) {
        const float4* wq = reinterpret_cast<const float4*>(sw + ((ci * 64 + kd * 16 + kh * 4 + kw) << 4));
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float4 wv = wq[q];
#pragma unroll
          for (int k = 0; k < 5; k++) {
            a[k][4 * q + 0] = fmaf(xv[kw + k], wv.x, a[k][4 * q + 0]);
            a[k][4 * q + 1] = fmaf(xv[kw + k], wv.y, a[k][4 * q + 1]);
            a[k][4 * q + 2] = fmaf(xv[kw + k], wv.z, a[k][4 * q + 2]);
            a[k][4 * q + 3] = fmaf(xv[kw + k], wv.w, a[k][4 * q + 3]);
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 5; k++) {
      if (k < 4 || !last) {
#pragma unroll
        for (int c = 0; c < 16; c++) {
          const float y = a[k][c];
          const float h = y * fminf(fmaxf(y + 3.f, 0.f), 6.f);
          s1[c] += h;
          s2[c >> 2] += h * h;
        }
      }
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int c = 0; c < 16; c++) {
    float s = s1[c];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) r1[warp][c] = (double)s;
  }
#pragma unroll
  for (int g = 0; g < 4; g++) {
    float s = s2[g];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) r2[warp][g] = (double)s;
  }
  __syncthreads();
  const int nw = blockDim.x >> 5;
  if (threadIdx.x < 16) {
    double a = 0.0;
    for (int i = 0; i < nw; i++) a += r1[i][threadIdx.x];
    t1[threadIdx.x] = a / 6.0;
  } else if (threadIdx.x >= 32 && threadIdx.x < 36) {
    double a = 0.0;
    for (int i = 0; i < nw; i++) a += r2[i][threadIdx.x - 32];
    t2[threadIdx.x - 32] = a / 36.0;
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    const int c = threadIdx.x, g = c >> 2;
    const double n = 4.0 * 10933.0;
    const double mu = (t1[4 * g] + t1[4 * g + 1] + t1[4 * g + 2] + t1[4 * g + 3]) / n;
    double var = t2[g] / n - mu * mu;
    if (var < 0.0) var = 0.0;
    const double rstd = 1.0 / sqrt(var + 1e-5);
    out[b * 16 + c] = (float)((t1[c] / 10933.0 - mu) * rstd * (double)gamma[c] + (double)beta[c]);
  }
}

torch::Tensor fwd(torch::Tensor x, torch::Tensor w, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta) {
  auto xc = x.contiguous();
  const int B = xc.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto wc = w.contiguous();
  auto bc = bias.contiguous();
  auto out = torch::empty({B, 16}, xc.options());
  k27<<<B, 384, 0, stream>>>(xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), gamma.contiguous().data_ptr<float>(),
                             beta.contiguous().data_ptr<float>(), out.data_ptr<float>());
  return out;
}
'''

_cpp = 'torch::Tensor fwd(torch::Tensor x, torch::Tensor w, torch::Tensor bias, torch::Tensor gamma, torch::Tensor beta);'
_mod = load_inline(name='kb_l2_27', cpp_sources=_cpp, cuda_sources=_cuda, functions=['fwd'],
                   extra_cuda_cflags=['-O3'], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return _mod.fwd(x, self.conv.weight, self.conv.bias, self.group_norm.weight, self.group_norm.bias)

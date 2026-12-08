import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void ksum(const float* __restrict__ x, float* __restrict__ S) {
  int nc = blockIdx.x; const float* xp = x + (size_t)nc * 16384;
  float loc[27];
#pragma unroll
  for (int k = 0; k < 27; k++) loc[k] = 0.f;
  for (int idx = threadIdx.x; idx < 16384; idx += blockDim.x) {
    int iw = idx & 31, ih = (idx >> 5) & 31, id = idx >> 10;
    float v = xp[idx];
    float md[3] = {id >= 1 ? 1.f : 0.f, 1.f, id <= 14 ? 1.f : 0.f};
    float mh[3] = {ih >= 1 ? 1.f : 0.f, 1.f, ih <= 30 ? 1.f : 0.f};
    float mw[3] = {iw >= 1 ? 1.f : 0.f, 1.f, iw <= 30 ? 1.f : 0.f};
#pragma unroll
    for (int a = 0; a < 3; a++)
#pragma unroll
      for (int b = 0; b < 3; b++)
#pragma unroll
        for (int c = 0; c < 3; c++) loc[a * 9 + b * 3 + c] += v * md[a] * mh[b] * mw[c];
  }
#pragma unroll
  for (int k = 0; k < 27; k++) {
    float s = loc[k];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) atomicAdd(&S[nc * 27 + k], s);
  }
}

__global__ void kmean(const float* __restrict__ w, const float* __restrict__ S, float* __restrict__ mean, int total) {
  int t = blockIdx.x;
  int n = t >> 5, c = t & 31;
  float s = 0.f;
  for (int q = threadIdx.x; q < 432; q += 32) {
    int ci = q / 27, k = q - ci * 27;
    s += w[(ci * 32 + c) * 27 + k] * S[(n * 16 + ci) * 27 + k];
  }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
  if (threadIdx.x == 0) mean[t] = s / (31.f * 63.f * 63.f);
}

template <int S>
__global__ void kmain(const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ mean,
                      const float* __restrict__ scale, float* __restrict__ out, int part) {
  constexpr int C = 32 / S;
  int j = threadIdx.x & 31;
  int cg = blockIdx.y;
  int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  int oh = row % 63; int r = row / 63; int od = r % 31; int n = r / 31;
  int kd[2], id[2], nd = 0, kh[2], ih[2], nh = 0;
  if ((od & 1) == 0) { kd[0] = 1; id[0] = od >> 1; nd = 1; }
  else { if ((od + 1) / 2 < 16) { kd[nd] = 0; id[nd] = (od + 1) / 2; nd++; } kd[nd] = 2; id[nd] = (od - 1) / 2; nd++; }
  if ((oh & 1) == 0) { kh[0] = 1; ih[0] = oh >> 1; nh = 1; }
  else { if ((oh + 1) / 2 < 32) { kh[nh] = 0; ih[nh] = (oh + 1) / 2; nh++; } kh[nh] = 2; ih[nh] = (oh - 1) / 2; nh++; }
  float e[S][C], o[S][C];
#pragma unroll
  for (int t = 0; t < S; t++)
#pragma unroll
    for (int c = 0; c < C; c++) { e[t][c] = 0.f; o[t][c] = 0.f; }
  for (int ci = 0; ci < 16; ci++) {
    for (int a = 0; a < nd; a++) {
      for (int bb = 0; bb < nh; bb++) {
        int off = ((ci * 16 + id[a]) * 32 + ih[bb]) * 32;
        int kb = (kd[a] * 3 + kh[bb]) * 3;
        float v1[S], v0[S];
#pragma unroll
        for (int t = 0; t < S; t++) {
          const float* xr = x + (size_t)(n + t * part) * 16 * 16384 + off;
          v1[t] = xr[j];
          v0[t] = (j + 1 < 32) ? xr[j + 1] : 0.f;
        }
        const float4* w0 = (const float4*)(wt + (ci * 27 + kb + 0) * 32 + cg * C);
        const float4* w1 = (const float4*)(wt + (ci * 27 + kb + 1) * 32 + cg * C);
        const float4* w2 = (const float4*)(wt + (ci * 27 + kb + 2) * 32 + cg * C);
#pragma unroll
        for (int q = 0; q < C / 4; q++) {
          float4 a0 = __ldg(w0 + q), a1 = __ldg(w1 + q), a2 = __ldg(w2 + q);
          float A0[4] = {a0.x, a0.y, a0.z, a0.w}, A1[4] = {a1.x, a1.y, a1.z, a1.w}, A2[4] = {a2.x, a2.y, a2.z, a2.w};
#pragma unroll
          for (int u = 0; u < 4; u++)
#pragma unroll
            for (int t = 0; t < S; t++) {
              e[t][4*q+u] = fmaf(A1[u], v1[t], e[t][4*q+u]);
              o[t][4*q+u] = fmaf(A2[u], v1[t], fmaf(A0[u], v0[t], o[t][4*q+u]));
            }
        }
      }
    }
  }
#pragma unroll
  for (int c = 0; c < C; c++) {
    int cc = cg * C + c;
    float sc = scale[cc];
#pragma unroll
    for (int t = 0; t < S; t++) {
      int nn = n + t * part;
      float m = mean[nn * 32 + cc];
      float* p = out + ((((size_t)nn * 32 + cc) * 31 + od) * 63 + oh) * 63 + 2 * j;
      p[0] = (e[t][c] - m) * sc;
      if (j < 31) p[1] = (o[t][c] - m) * sc;
    }
  }
}

torch::Tensor fwd(torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor scale) {
  int N = x.size(0);
  auto S = torch::zeros({N * 16 * 27}, x.options());
  auto mean = torch::empty({N * 32}, x.options());
  auto out = torch::empty({N, 32, 31, 63, 63}, x.options());
  ksum<<<N * 16, 256>>>(x.data_ptr<float>(), S.data_ptr<float>());
  kmean<<<N * 32, 32>>>(w.data_ptr<float>(), S.data_ptr<float>(), mean.data_ptr<float>(), N * 32);
  kmain<4><<<dim3((N / 4) * 31 * 63 / 4, 4), 128>>>(x.data_ptr<float>(), wt.data_ptr<float>(), mean.data_ptr<float>(), scale.data_ptr<float>(), out.data_ptr<float>(), N / 4);
  return out;
}
'''
cpp_src = 'torch::Tensor fwd(torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor scale);'
ext = load_inline(name='kb_l2_15', cpp_sources=cpp_src, cuda_sources=cuda_src, functions=['fwd'],
                  extra_cuda_cflags=['-O3'], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        w = self.conv_transpose.weight.contiguous()
        wt = w.permute(0, 2, 3, 4, 1).contiguous()
        bn = self.batch_norm
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).contiguous()
        return ext.fwd(x.contiguous(), w, wt, scale)

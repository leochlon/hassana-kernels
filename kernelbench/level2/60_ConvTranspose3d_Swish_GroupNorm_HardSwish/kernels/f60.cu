#include <cuda_runtime.h>

#define CIN 3
#define COUT 16
#define GG 4
#define CPG 4

struct P60 {
  const float* x; const float* w; const float* b;
  int N, ID, IH, IW, OD, OH, OW;
};

__device__ __forceinline__ void convt_all(const P60& p, const float* ws, const float* bs, int n, int od, int oh, int ow, float* acc) {
  #pragma unroll
  for (int co = 0; co < COUT; ++co) acc[co] = bs[co];
  #pragma unroll
  for (int kd = 0; kd < 3; ++kd) {
    int td = od + 1 - kd;
    if (td < 0 || (td & 1)) continue;
    int id = td >> 1; if (id >= p.ID) continue;
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      int th = oh + 1 - kh;
      if (th < 0 || (th & 1)) continue;
      int ih = th >> 1; if (ih >= p.IH) continue;
      #pragma unroll
      for (int kw = 0; kw < 3; ++kw) {
        int tw = ow + 1 - kw;
        if (tw < 0 || (tw & 1)) continue;
        int iw = tw >> 1; if (iw >= p.IW) continue;
        int tap = kd * 9 + kh * 3 + kw;
        #pragma unroll
        for (int ci = 0; ci < CIN; ++ci) {
          float xv = __ldg(p.x + (((n * CIN + ci) * p.ID + id) * p.IH + ih) * p.IW + iw);
          #pragma unroll
          for (int co = 0; co < COUT; ++co) acc[co] += xv * ws[(ci * COUT + co) * 27 + tap];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) stats60(P60 p, double* stats) {
  __shared__ float ws[CIN * COUT * 27];
  __shared__ float bs[COUT];
  __shared__ float red[8][2 * GG];
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  for (int i = t; i < CIN * COUT * 27; i += 256) ws[i] = p.w[i];
  if (t < COUT) bs[t] = p.b[t];
  __syncthreads();
  int od = blockIdx.x, n = blockIdx.y; int ow = (threadIdx.x < 32) ? (threadIdx.x << 1) : (((threadIdx.x - 32) << 1) + 1);
  float s1[GG], s2[GG];
  #pragma unroll
  for (int g = 0; g < GG; ++g) { s1[g] = 0.f; s2[g] = 0.f; }
  if (ow < p.OW) {
    for (int oh = threadIdx.y; oh < p.OH; oh += blockDim.y) {
      float acc[COUT];
      convt_all(p, ws, bs, n, od, oh, ow, acc);
      #pragma unroll
      for (int co = 0; co < COUT; ++co) {
        float v = acc[co];
        float sw = v / (1.0f + expf(-v));
        s1[co / CPG] += sw; s2[co / CPG] += sw * sw;
      }
    }
  }
  int lane = t & 31, warp = t >> 5;
  #pragma unroll
  for (int g = 0; g < GG; ++g) {
    float a = s1[g], c = s2[g];
    for (int o = 16; o > 0; o >>= 1) { a += __shfl_down_sync(0xffffffff, a, o); c += __shfl_down_sync(0xffffffff, c, o); }
    if (lane == 0) { red[warp][2 * g] = a; red[warp][2 * g + 1] = c; }
  }
  __syncthreads();
  if (t < 2 * GG) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w) s += (double)red[w][t];
    atomicAdd(stats + (n * GG + t / 2) * 2 + (t & 1), s);
  }
}

__global__ void fin60(const double* stats, float* ms, int NG, double L, double eps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < NG) {
    double m = stats[2 * i] / L;
    double var = stats[2 * i + 1] / L - m * m;
    if (var < 0) var = 0;
    ms[2 * i] = (float)m;
    ms[2 * i + 1] = (float)(1.0 / sqrt(var + eps));
  }
}

__global__ void __launch_bounds__(256) apply60(P60 p, const float* ms, const float* gamma, const float* beta, float* out) {
  __shared__ float ws[CIN * COUT * 27];
  __shared__ float bs[COUT];
  __shared__ float ga[COUT], be[COUT];
  int t = threadIdx.y * blockDim.x + threadIdx.x;
  int od = blockIdx.x, n = blockIdx.y;
  for (int i = t; i < CIN * COUT * 27; i += 256) ws[i] = p.w[i];
  if (t < COUT) {
    bs[t] = p.b[t];
    int ng = n * GG + t / CPG;
    float mean = ms[2 * ng], rstd = ms[2 * ng + 1];
    float g = gamma[t] * rstd;
    ga[t] = g; be[t] = beta[t] - mean * g;
  }
  __syncthreads();
  int tx = threadIdx.x, ty = threadIdx.y;
  int owp = (tx < 32) ? (tx << 1) : (((tx - 32) << 1) + 1);
  size_t plane = (size_t)p.OD * p.OH * p.OW;
  float* o = out + (size_t)n * COUT * plane + (size_t)od * p.OH * p.OW;
  __shared__ float tile[COUT][4][64];
  for (int ohb = 0; ohb < p.OH; ohb += 4) {
    int oh = ohb + ty;
    if (oh < p.OH && owp < p.OW) {
      float acc[COUT];
      convt_all(p, ws, bs, n, od, oh, owp, acc);
      #pragma unroll
      for (int co = 0; co < COUT; ++co) {
        float v = acc[co];
        float sw = v / (1.0f + expf(-v));
        float y = sw * ga[co] + be[co];
        float r = fminf(fmaxf(y + 3.0f, 0.0f), 6.0f);
        tile[co][ty][owp] = y * r / 6.0f;
      }
    }
    __syncthreads();
    if (oh < p.OH && tx < p.OW) {
      #pragma unroll
      for (int co = 0; co < COUT; ++co) o[co * plane + oh * p.OW + tx] = tile[co][ty][tx];
    }
    __syncthreads();
  }
}

extern "C" void f60_launcher(const float* x, const float* w, const float* b, const float* gamma, const float* beta,
                             double* stats, float* ms, float* out, int N, int Cin, int Cout, int ID, int IH, int IW,
                             int OD, int OH, int OW, int G, double eps, cudaStream_t stream) {
  P60 p{x, w, b, N, ID, IH, IW, OD, OH, OW};
  dim3 blk(64, 4); dim3 grd(OD, N);
  stats60<<<grd, blk, 0, stream>>>(p, stats);
  int NG = N * G;
  fin60<<<(NG + 255) / 256, 256, 0, stream>>>(stats, ms, NG, (double)(Cout / G) * OD * OH * OW, eps);
  apply60<<<grd, blk, 0, stream>>>(p, ms, gamma, beta, out);
}

#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include "../binding_registry.h"
#define STREAM c10::cuda::getCurrentCUDAStream().stream()
#define COB 16
#define CBG 16

__global__ void ct_k(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y,
  int Ci, int L, int Co, int K, int Lo, int s, int p, int d, int hb){
  int o = blockIdx.x*blockDim.x+threadIdx.x; int co0 = blockIdx.y*COB; long n = blockIdx.z; if(o>=Lo) return;
  float acc[COB];
  #pragma unroll
  for(int c=0;c<COB;c++) acc[c]=0.f;
  for(int k=0;k<K;k++){ int t = o+p-k*d; if(t<0 || t%s) continue; int i = t/s; if(i>=L) continue;
    for(int ci=0;ci<Ci;ci++){ float xv = __ldg(x+(n*Ci+ci)*(long)L+i);
      #pragma unroll
      for(int c=0;c<COB;c++){ int co=co0+c; if(co<Co) acc[c] += __ldg(w+((long)ci*Co+co)*K+k)*xv; } } }
  #pragma unroll
  for(int c=0;c<COB;c++){ int co=co0+c; if(co<Co) y[(n*Co+co)*(long)Lo+o] = acc[c] + (hb? b[co]:0.f); }
}

__global__ void __launch_bounds__(256) ct_s(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int L, int Lo, int hb){
  __shared__ float4 ws[32*3*16];
  __shared__ float bs[64];
  if(threadIdx.x<64) bs[threadIdx.x]=hb?b[threadIdx.x]:0.f;
  float* wf=(float*)ws;
  for(int t=threadIdx.x;t<32*64*3;t+=blockDim.x){ int ci=t/192, r=t%192, co=r/3, k=r%3; wf[(ci*3+k)*64+co]=w[t]; }
  __syncthreads();
  int m = blockIdx.x*blockDim.x+threadIdx.x; int n=blockIdx.y; if(2*m>=Lo) return;
  const float* xn = x+(long)n*32*L; float* yn = y+(long)n*64*Lo;
  if(2*m+1>=Lo){ for(int co=0;co<64;co++) yn[(long)co*Lo+2*m]=hb?b[co]:0.f; return; }
  float acc[64];
  #pragma unroll
  for(int c=0;c<64;c++) acc[c]=0.f;
  for(int ci=0;ci<32;ci++){
    const float* xr = xn+(long)ci*L;
    float xv[3]; xv[0]= (m+1<L)? __ldg(xr+m+1):0.f; xv[1]=(m<L)?__ldg(xr+m):0.f; xv[2]=(m>=1&&m-1<L)?__ldg(xr+m-1):0.f;
    #pragma unroll
    for(int k=0;k<3;k++){ const float4* wr = ws+(ci*3+k)*16;
      #pragma unroll
      for(int q=0;q<16;q++){ float4 v=wr[q]; acc[4*q]+=v.x*xv[k]; acc[4*q+1]+=v.y*xv[k]; acc[4*q+2]+=v.z*xv[k]; acc[4*q+3]+=v.w*xv[k]; } } }
  #pragma unroll
  for(int co=0;co<64;co++){ float bb=bs[co]; float* yr=yn+(long)co*Lo+2*m; __stcs(yr,bb); __stcs(yr+1,acc[co]+bb); }
}

template<int CB>
__global__ void __launch_bounds__(256) ct_g(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int L, int Lo, int hb){
  __shared__ float4 ws[32*3*(CB/4)];
  __shared__ float bs[CB];
  const int co0 = blockIdx.y*CB;
  float* wf=(float*)ws;
  for(int t=threadIdx.x;t<32*3*CB;t+=blockDim.x){ int ci=t/(3*CB), r=t-ci*(3*CB), k=r/CB, c=r-k*CB; wf[t]=w[(ci*64+co0+c)*3+k]; }
  if(threadIdx.x<CB) bs[threadIdx.x]=hb?b[co0+threadIdx.x]:0.f;
  __syncthreads();
  int m = blockIdx.x*blockDim.x+threadIdx.x; int n=blockIdx.z; if(2*m>=Lo) return;
  const float* xn = x+(long)n*32*L; float* yn = y+((long)n*64+co0)*Lo;
  if(2*m+1>=Lo){ for(int c=0;c<CB;c++) yn[(long)c*Lo+2*m]=bs[c]; return; }
  float acc[CB];
  #pragma unroll
  for(int c=0;c<CB;c++) acc[c]=0.f;
  #pragma unroll 4
  for(int ci=0;ci<32;ci++){
    const float* xr = xn+(long)ci*L;
    float xv[3]; xv[0]=(m+1<L)?__ldg(xr+m+1):0.f; xv[1]=__ldg(xr+m); xv[2]=(m>=1)?__ldg(xr+m-1):0.f;
    #pragma unroll
    for(int k=0;k<3;k++){ const float4* wr = ws+(ci*3+k)*(CB/4);
      #pragma unroll
      for(int q=0;q<CB/4;q++){ float4 v=wr[q]; acc[4*q]+=v.x*xv[k]; acc[4*q+1]+=v.y*xv[k]; acc[4*q+2]+=v.z*xv[k]; acc[4*q+3]+=v.w*xv[k]; } } }
  #pragma unroll
  for(int c=0;c<CB;c++){ float bb=bs[c]; float* yr=yn+(long)c*Lo+2*m; __stcs(yr,bb); __stcs(yr+1,acc[c]+bb); }
}
static torch::Tensor ct_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor b, int64_t hb, int64_t s, int64_t p, int64_t d, int64_t op){
  int N=x.size(0), Ci=x.size(1), L=x.size(2), Co=w.size(1), K=w.size(2);
  int Lo = (L-1)*s-2*p+d*(K-1)+op+1;
  auto y = torch::empty({N,Co,Lo}, x.options());
  if(s==2&&p==1&&d==2&&K==3&&op==0&&Ci==32&&Co==64){ dim3 g2((Lo/2+1+255)/256, 64/CBG, N); ct_g<CBG><<<g2,256,0,STREAM>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), L, Lo, hb); return y; }
  dim3 g((Lo+255)/256, (Co+COB-1)/COB, N);
  ct_k<<<g,256,0,STREAM>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), Ci, L, Co, K, Lo, s, p, d, hb);
  return y;
}
static void reg(pybind11::module& m){ m.def("ct_fwd", &ct_fwd); }
REGISTER_BINDING(ct, reg);

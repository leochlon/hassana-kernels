#include <cuda_runtime.h>
#include <cuda_fp16.h>
__global__ void f2h_kernel(const float4* __restrict__ x, __half2* __restrict__ y, size_t n4){
  size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(i>=n4) return;
  float4 v=x[i]; y[2*i]=__floats2half2_rn(v.x,v.y); y[2*i+1]=__floats2half2_rn(v.z,v.w);
}
__global__ void f2h1_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n){
  size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(i<n) y[i]=__float2half_rn(x[i]);
}
extern "C" void f2h_launcher(const float* x, void* y, size_t n, cudaStream_t s){
  if(n%4==0){ size_t n4=n/4; f2h_kernel<<<(n4+255)/256,256,0,s>>>((const float4*)x,(__half2*)y,n4); }
  else f2h1_kernel<<<(n+255)/256,256,0,s>>>(x,(__half*)y,n);
}
__global__ void triu_kernel(float* C,int N){
  int r=blockIdx.y; int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c<r && c<N) C[(size_t)r*N+c]=0.f;
}
extern "C" void triu_launcher(float* C,int N,cudaStream_t s){
  dim3 g((N+255)/256,N); triu_kernel<<<g,256,0,s>>>(C,N);
}
__global__ void f2h_tri2_kernel(const float4* __restrict__ a, const float4* __restrict__ b, __half2* __restrict__ ah, __half2* __restrict__ bh, int N4, size_t n4){
  size_t j=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(j>=2*n4) return;
  const float4* x=a; __half2* y=ah; size_t i=j;
  if(j>=n4){ x=b; y=bh; i=j-n4; }
  int r=(int)(i/N4); int c=(int)(i%N4)*4;
  float4 v=make_float4(0.f,0.f,0.f,0.f);
  if(c+3>=r) v=x[i];
  y[2*i]=__floats2half2_rn(v.x,v.y); y[2*i+1]=__floats2half2_rn(v.z,v.w);
}
extern "C" void f2h_tri2_launcher(const float* a, const float* b, void* ah, void* bh, int N, cudaStream_t s){
  size_t n4=(size_t)N*N/4; int N4=N/4;
  f2h_tri2_kernel<<<(2*n4+255)/256,256,0,s>>>((const float4*)a,(const float4*)b,(__half2*)ah,(__half2*)bh,N4,n4);
}
__global__ void f2h_split_tri_kernel(const float4* __restrict__ a, const float4* __restrict__ b, __half2* __restrict__ ah, __half2* __restrict__ al, __half2* __restrict__ bh, __half2* __restrict__ bl, int N4, size_t n4){
  size_t j=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(j>=2*n4) return;
  const float4* x=a; __half2* yh=ah; __half2* yl=al; size_t i=j;
  if(j>=n4){ x=b; yh=bh; yl=bl; i=j-n4; }
  int r=(int)(i/N4); int c=(int)(i%N4)*4;
  float4 v=make_float4(0.f,0.f,0.f,0.f);
  if(c+3>=r) v=x[i];
  __half2 h0=__floats2half2_rn(v.x,v.y), h1=__floats2half2_rn(v.z,v.w);
  float2 f0=__half22float2(h0), f1=__half22float2(h1);
  yh[2*i]=h0; yh[2*i+1]=h1;
  yl[2*i]=__floats2half2_rn(v.x-f0.x,v.y-f0.y); yl[2*i+1]=__floats2half2_rn(v.z-f1.x,v.w-f1.y);
}
extern "C" void f2h_split_tri_launcher(const float* a, const float* b, void* ah, void* al, void* bh, void* bl, int N, cudaStream_t s){
  size_t n4=(size_t)N*N/4; int N4=N/4;
  f2h_split_tri_kernel<<<(2*n4+255)/256,256,0,s>>>((const float4*)a,(const float4*)b,(__half2*)ah,(__half2*)al,(__half2*)bh,(__half2*)bl,N4,n4);
}
#include <stdint.h>
__global__ void conv_tri_kernel(const float* __restrict__ A, const float* __restrict__ B, __half* Ah, __half* Al, __half* Bh, __half* Bl, int N){
  int r=blockIdx.y; int c=(blockIdx.x*blockDim.x+threadIdx.x)*4; if(c>=N) return;
  int rb=r>>7, cb=c>>7; if(cb<rb) return;
  const float* X=blockIdx.z?B:A; __half* H=blockIdx.z?Bh:Ah; __half* L=blockIdx.z?Bl:Al;
  size_t idx=(size_t)r*N+c;
  float4 v=*(const float4*)(X+idx);
  __half2 h0=__floats2half2_rn(v.x,v.y), h1=__floats2half2_rn(v.z,v.w);
  __half2 hh[2]={h0,h1}; *(uint2*)(H+idx)=*(uint2*)hh;
  if(cb-rb<=5){ float2 f0=__half22float2(h0), f1=__half22float2(h1);
    __half2 ll[2]={__floats2half2_rn(v.x-f0.x,v.y-f0.y),__floats2half2_rn(v.z-f1.x,v.w-f1.y)}; *(uint2*)(L+idx)=*(uint2*)ll; }
}
extern "C" void conv_tri_launcher(const float* A, const float* B, void* Ah, void* Al, void* Bh, void* Bl, int N, cudaStream_t s){
  dim3 g((N/4+255)/256,N,2); conv_tri_kernel<<<g,256,0,s>>>(A,B,(__half*)Ah,(__half*)Al,(__half*)Bh,(__half*)Bl,N);
}
#define TBM 128
#define TBN 128
#define TBK 32
#define TST 3
__device__ __forceinline__ uint32_t su32(const void* p){ return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s){ asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s)); }
__device__ __forceinline__ void cpcommit(){ asm volatile("cp.async.commit_group;\n" ::); }
template<int n> __device__ __forceinline__ void cpwait(){ asm volatile("cp.async.wait_group %0;\n" :: "n"(n)); }
__global__ void __launch_bounds__(256) trimm_kernel(const __half* __restrict__ Ah, const __half* __restrict__ Al, const __half* __restrict__ Bh, const __half* __restrict__ Bl, float* __restrict__ C, int N, const int2* __restrict__ tiles){
  __shared__ __align__(128) __half sA[TST][TBM*TBK];
  __shared__ __align__(128) __half sB[TST][TBK*TBN];
  int2 t=tiles[blockIdx.x]; int I=t.x, J=t.y;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  if(I>J){
    float* Cb=C+(size_t)I*TBM*N+(size_t)J*TBN;
    for(int e=tid;e<TBM*TBN/4;e+=256){ int r=e>>5, c4=e&31; *(float4*)(Cb+(size_t)r*N+c4*4)=make_float4(0.f,0.f,0.f,0.f);} return; }
  int wm=warp>>2, wn=warp&3;
  float acc[4][4][4];
  #pragma unroll
  for(int i=0;i<4;i++)
  #pragma unroll
  for(int j=0;j<4;j++)
  #pragma unroll
  for(int k=0;k<4;k++) acc[i][j][k]=0.f;
  int kt0=I*(TBM/TBK); int nkt=(J-I+1)*(TBM/TBK);
  int passes=(J-I<=5)?3:1;
  for(int p=0;p<passes;p++){
    const __half* Ap=(p==2)?Al:Ah; const __half* Bp=(p==1)?Bl:Bh;
    auto load=[&](int stage,int kt){
      int k0=(kt0+kt)*TBK;
      #pragma unroll
      for(int i=0;i<2;i++){ int ch=tid+i*256; int r=ch>>2, cc=ch&3; int sc=cc^((r>>1)&3);
        cpa16(su32(&sA[stage][r*TBK+sc*8]), Ap+(size_t)(I*TBM+r)*N+k0+cc*8); }
      #pragma unroll
      for(int i=0;i<2;i++){ int ch=tid+i*256; int r=ch>>4, cc=ch&15; int sc=cc^(r&7);
        cpa16(su32(&sB[stage][r*TBN+sc*8]), Bp+(size_t)(k0+r)*N+J*TBN+cc*8); }
    };
    #pragma unroll
    for(int s=0;s<TST-1;s++){ if(s<nkt) load(s,s); cpcommit(); }
    for(int kt=0;kt<nkt;kt++){
      cpwait<TST-2>(); __syncthreads();
      int nk=kt+TST-1; if(nk<nkt) load(nk%TST,nk); cpcommit();
      const __half* as=sA[kt%TST]; const __half* bs=sB[kt%TST];
      #pragma unroll
      for(int kk=0;kk<TBK;kk+=16){
        uint32_t af[4][4], bf[4][2];
        #pragma unroll
        for(int mi=0;mi<4;mi++){
          int m=lane>>3; int r=wm*64+mi*16+(lane&7)+(m&1)*8; int kc=(kk>>3)+(m>>1); int sc=kc^((r>>1)&3);
          uint32_t ad=su32(as+r*TBK+sc*8);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(af[mi][0]),"=r"(af[mi][1]),"=r"(af[mi][2]),"=r"(af[mi][3]) : "r"(ad));
        }
        #pragma unroll
        for(int nj=0;nj<2;nj++){
          int kr=kk+(lane&7)+((lane>>3)&1)*8; int n=wn*32+nj*16+(lane>>4)*8; int cc=n>>3; int sc=cc^(kr&7);
          uint32_t ad=su32(bs+kr*TBN+sc*8);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(bf[nj*2][0]),"=r"(bf[nj*2][1]),"=r"(bf[nj*2+1][0]),"=r"(bf[nj*2+1][1]) : "r"(ad));
        }
        #pragma unroll
        for(int mi=0;mi<4;mi++)
        #pragma unroll
        for(int ni=0;ni<4;ni++)
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(acc[mi][ni][0]),"+f"(acc[mi][ni][1]),"+f"(acc[mi][ni][2]),"+f"(acc[mi][ni][3])
            : "r"(af[mi][0]),"r"(af[mi][1]),"r"(af[mi][2]),"r"(af[mi][3]),"r"(bf[ni][0]),"r"(bf[ni][1]));
      }
    }
    cpwait<0>(); __syncthreads();
  }
  #pragma unroll
  for(int mi=0;mi<4;mi++)
  #pragma unroll
  for(int ni=0;ni<4;ni++){
    int row=I*TBM+wm*64+mi*16+(lane>>2); int col=J*TBN+wn*32+ni*8+(lane&3)*2;
    *(float2*)(C+(size_t)row*N+col)=make_float2(acc[mi][ni][0],acc[mi][ni][1]);
    *(float2*)(C+(size_t)(row+8)*N+col)=make_float2(acc[mi][ni][2],acc[mi][ni][3]);
  }
}
extern "C" void trimm_launcher(const void* Ah, const void* Al, const void* Bh, const void* Bl, float* C, int N, const int* tiles, int ntiles, cudaStream_t s){
  trimm_kernel<<<ntiles,256,0,s>>>((const __half*)Ah,(const __half*)Al,(const __half*)Bh,(const __half*)Bl,C,N,(const int2*)tiles);
}

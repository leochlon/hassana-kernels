#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <functional>
#include <vector>
#include <map>
#include <algorithm>
#include "../binding_registry.h"
extern "C" void f2h_launcher(const float* x, void* y, size_t n, cudaStream_t s);
extern "C" void triu_launcher(float* C,int N,cudaStream_t s);
extern "C" void f2h_tri2_launcher(const float* a, const float* b, void* ah, void* bh, int N, cudaStream_t s);
extern "C" void conv_tri_launcher(const float* A, const float* B, void* Ah, void* Al, void* Bh, void* Bl, int N, cudaStream_t s);
extern "C" void trimm_launcher(const void* Ah, const void* Al, const void* Bh, const void* Bl, float* C, int N, const int* tiles, int ntiles, cudaStream_t s);
extern "C" void f2h_split_tri_launcher(const float* a, const float* b, void* ah, void* al, void* bh, void* bl, int N, cudaStream_t s);
static torch::Tensor tile_table(int nb, const torch::Device& dev){
  static std::map<int, torch::Tensor> cache;
  auto it=cache.find(nb); if(it!=cache.end()) return it->second;
  std::vector<std::pair<int,std::pair<int,int>>> up; std::vector<int> v;
  for(int I=0;I<nb;I++) for(int J=I;J<nb;J++){ int o=J-I; up.push_back({(o+1)*(o<=5?3:1),{I,J}}); }
  std::stable_sort(up.begin(),up.end(),[](const auto& a,const auto& b){return a.first>b.first;});
  for(auto& e:up){ v.push_back(e.second.first); v.push_back(e.second.second); }
  for(int I=0;I<nb;I++) for(int J=0;J<I;J++){ v.push_back(I); v.push_back(J); }
  auto t=torch::from_blob(v.data(),{(long)v.size()},torch::kInt32).clone().to(dev);
  cache[nb]=t; return t;
}
static torch::Tensor mm_forward(torch::Tensor A, torch::Tensor B){
  A=A.contiguous(); B=B.contiguous();
  int M=A.size(0),K=A.size(1),N=B.size(1);
  cudaStream_t s=c10::cuda::getCurrentCUDAStream().stream();
  if(M==N && K==N && (N%128)==0 && N>=768){
    auto o16=A.options().dtype(torch::kHalf);
    auto Ah=torch::empty({N,N},o16), Al=torch::empty({N,N},o16), Bh=torch::empty({N,N},o16), Bl=torch::empty({N,N},o16);
    conv_tri_launcher(A.data_ptr<float>(),B.data_ptr<float>(),Ah.data_ptr(),Al.data_ptr(),Bh.data_ptr(),Bl.data_ptr(),N,s);
    auto C=torch::empty({N,N},A.options());
    int nb=N/128; auto tt=tile_table(nb,A.device());
    trimm_launcher(Ah.data_ptr(),Al.data_ptr(),Bh.data_ptr(),Bl.data_ptr(),C.data_ptr<float>(),N,tt.data_ptr<int>(),nb*nb,s);
    return C;
  }
  auto Ah=torch::empty({M,K},A.options().dtype(torch::kHalf));
  auto Bh=torch::empty({K,N},A.options().dtype(torch::kHalf));
  bool tri_path=!(M!=N || K!=N || (N%128)!=0 || N<768);
  torch::Tensor Al,Bl;
  if(tri_path){ Al=torch::empty({M,K},A.options().dtype(torch::kHalf)); Bl=torch::empty({K,N},A.options().dtype(torch::kHalf));
    f2h_split_tri_launcher(A.data_ptr<float>(),B.data_ptr<float>(),Ah.data_ptr(),Al.data_ptr(),Bh.data_ptr(),Bl.data_ptr(),N,s); }
  else { f2h_launcher(A.data_ptr<float>(),Ah.data_ptr(),(size_t)M*K,s);
  f2h_launcher(B.data_ptr<float>(),Bh.data_ptr(),(size_t)K*N,s); }
  auto C=torch::empty({M,N},A.options());
  cublasHandle_t h=at::cuda::getCurrentCUDABlasHandle(); cublasSetStream(h,s);
  float al=1.f,be=0.f;
  if(!tri_path){
    cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&al,Bh.data_ptr(),CUDA_R_16F,N,Ah.data_ptr(),CUDA_R_16F,K,&be,C.data_ptr<float>(),CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    triu_launcher(C.data_ptr<float>(),N,s);
    return C;
  }
  const char* a=(const char*)Ah.data_ptr(); const char* b=(const char*)Bh.data_ptr(); float* c=C.data_ptr<float>();
  auto gm=[&](size_t m,size_t n,size_t k,size_t bo,size_t ao,size_t co){
    cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&al,b+2*bo,CUDA_R_16F,N,a+2*ao,CUDA_R_16F,N,&be,c+co,CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);};
  std::function<void(size_t,size_t,int)> tri=[&](size_t off,size_t n,int d){
    if(d==0){ gm(n,n,n,off,off,off); return; }
    size_t q=n/2; tri(off,q,d-1); gm(q,q,n,off+q,off,off+q); tri(off+q*N+q,q,d-1);
    cudaMemset2DAsync(c+off+q*N,(size_t)N*sizeof(float),0,q*sizeof(float),q,s);};
  tri(0,N,2);
  const char* al_=(const char*)Al.data_ptr(); const char* bl_=(const char*)Bl.data_ptr();
  const int T=128, W=6; int nb=N/T; long long st=(long long)T*(N+1); int bc=nb-W+1;
  auto sb=[&](const char* bp,const char* ap,float beta){
    cublasGemmStridedBatchedEx(h,CUBLAS_OP_N,CUBLAS_OP_N,W*T,T,W*T,&al,bp,CUDA_R_16F,N,st,ap,CUDA_R_16F,N,st,&beta,c,CUDA_R_32F,N,st,bc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);};
  sb(b,a,0.f); sb(bl_,a,1.f); sb(b,al_,1.f);
  size_t r0=(size_t)bc*T, m=N-r0, o=r0*(N+1);
  auto g3=[&](const char* bp,const char* ap,float beta){
    cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,m,m,m,&al,bp+2*o,CUDA_R_16F,N,ap+2*o,CUDA_R_16F,N,&beta,c+o,CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);};
  g3(b,a,0.f); g3(bl_,a,1.f); g3(b,al_,1.f);
  return C;
}
static void reg(pybind11::module& m){ m.def("mm_forward",&mm_forward); }
REGISTER_BINDING(mm, reg);

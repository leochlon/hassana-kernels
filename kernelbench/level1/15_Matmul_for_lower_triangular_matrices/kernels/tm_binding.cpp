#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include "../binding_registry.h"
extern "C" void tm_launch(const float*, const float*, float*, void*, void*, void*, void*, int, int, int, int, void*, cudaStream_t);
static torch::Tensor tm_fwd(torch::Tensor A, torch::Tensor B, int64_t band, int64_t cb, int64_t cd){
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.dim() == 2 && A.scalar_type() == torch::kFloat && B.scalar_type() == torch::kFloat);
  A = A.contiguous(); B = B.contiguous();
  int N = A.size(0);
  TORCH_CHECK(A.size(1) == N && B.size(0) == N && B.size(1) == N && N % 512 == 0);
  auto C = torch::empty({N, N}, A.options());
  auto o = A.options().dtype(torch::kHalf);
  auto Ah = torch::empty({N, N}, o), Bh = torch::empty({N, N}, o);
  auto Al = band ? torch::empty({N, N}, o) : Ah, Bl = band ? torch::empty({N, N}, o) : Bh;
  tm_launch(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), Ah.data_ptr(), Bh.data_ptr(), Al.data_ptr(), Bl.data_ptr(), N, (int)band, (int)cb, (int)cd,
            (void*)at::cuda::getCurrentCUDABlasHandle(), c10::cuda::getCurrentCUDAStream().stream());
  return C;
}
static void reg(pybind11::module& m){ m.def("tm_fwd", &tm_fwd); }
REGISTER_BINDING(tm, reg);

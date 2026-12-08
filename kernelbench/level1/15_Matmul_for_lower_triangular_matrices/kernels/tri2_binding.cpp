#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"
extern "C" void tri2_launch(const float*, const float*, float*, int, int, int, cudaStream_t);
static torch::Tensor tri2_fwd(torch::Tensor A, torch::Tensor B, int64_t corrd, int64_t minb){
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && A.dim() == 2 && A.scalar_type() == torch::kFloat && B.scalar_type() == torch::kFloat);
  A = A.contiguous(); B = B.contiguous();
  int N = A.size(0);
  TORCH_CHECK(A.size(1) == N && B.size(0) == N && B.size(1) == N && N % 128 == 0);
  auto C = torch::empty({N, N}, A.options());
  tri2_launch(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N, (int)corrd, (int)minb, c10::cuda::getCurrentCUDAStream().stream());
  return C;
}
static void reg(pybind11::module& m){ m.def("tri2_fwd", &tri2_fwd); }
REGISTER_BINDING(tri2, reg);

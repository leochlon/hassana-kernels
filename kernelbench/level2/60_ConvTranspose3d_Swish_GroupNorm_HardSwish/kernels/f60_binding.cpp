#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void f60_launcher(const float* x, const float* w, const float* b, const float* gamma, const float* beta,
                             double* stats, float* ms, float* out, int N, int Cin, int Cout, int ID, int IH, int IW,
                             int OD, int OH, int OW, int G, double eps, cudaStream_t stream);

static torch::Tensor f60_forward(torch::Tensor x, torch::Tensor w, torch::Tensor b, torch::Tensor gamma,
                                 torch::Tensor beta, int64_t G, double eps) {
  x = x.contiguous(); w = w.contiguous(); b = b.contiguous(); gamma = gamma.contiguous(); beta = beta.contiguous();
  int N = x.size(0), Cin = x.size(1), ID = x.size(2), IH = x.size(3), IW = x.size(4);
  int Cout = w.size(1);
  int OD = (ID - 1) * 2 - 2 + 3, OH = (IH - 1) * 2 - 2 + 3, OW = (IW - 1) * 2 - 2 + 3;
  TORCH_CHECK(OW <= 64 && w.size(2) == 3 && Cout == 16 && Cin == 3 && G == 4, "unsupported shape");
  auto out = torch::empty({N, Cout, OD, OH, OW}, x.options());
  auto stats = torch::zeros({N * G * 2}, x.options().dtype(torch::kFloat64));
  auto ms = torch::empty({N * G * 2}, x.options());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  f60_launcher(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(), gamma.data_ptr<float>(),
               beta.data_ptr<float>(), stats.data_ptr<double>(), ms.data_ptr<float>(), out.data_ptr<float>(),
               N, Cin, Cout, ID, IH, IW, OD, OH, OW, (int)G, eps, stream);
  return out;
}

static void register_f60(pybind11::module& m) {
  m.def("f60_forward", &f60_forward);
}

REGISTER_BINDING(f60, register_f60);

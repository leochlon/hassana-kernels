#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv48_launcher(const float* x, const float* w, const float* cb, const float* sc, const float* mb,
                                float* out, int N, cudaStream_t stream);

static torch::Tensor conv48_forward(torch::Tensor x, torch::Tensor w, torch::Tensor cb, torch::Tensor sc, torch::Tensor mb) {
  x = x.contiguous(); w = w.contiguous(); cb = cb.contiguous(); sc = sc.contiguous(); mb = mb.contiguous();
  const int N = (int)x.size(0);
  auto out = torch::empty({N, 16, 14, 62, 62}, x.options());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  conv48_launcher(x.data_ptr<float>(), w.data_ptr<float>(), cb.data_ptr<float>(), sc.data_ptr<float>(), mb.data_ptr<float>(),
                  out.data_ptr<float>(), N, stream);
  return out;
}

static void register_conv48(pybind11::module& m) {
  m.def("conv48_forward", &conv48_forward);
}

REGISTER_BINDING(conv48, register_conv48);

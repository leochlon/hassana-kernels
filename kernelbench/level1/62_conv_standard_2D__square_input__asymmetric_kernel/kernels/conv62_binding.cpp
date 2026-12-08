#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv62_launcher(const float* x, const float* w, uint32_t* wf, float* out, int N, int H, int W, cudaStream_t stream);

static torch::Tensor conv62_forward(torch::Tensor x, torch::Tensor w) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kFloat32);
    TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dtype() == torch::kFloat32);
    TORCH_CHECK(x.size(1) == 32 && w.size(0) == 64 && w.size(1) == 32 && w.size(2) == 5 && w.size(3) == 9);
    int N = x.size(0), H = x.size(2), W = x.size(3);
    auto out = torch::empty({N, 64, H - 4, W - 8}, x.options());
    auto wf = torch::empty({45 * 2 * 2 * 32 * 8 * 2}, x.options().dtype(torch::kInt32));
    conv62_launcher(x.data_ptr<float>(), w.data_ptr<float>(), reinterpret_cast<uint32_t*>(wf.data_ptr<int>()), out.data_ptr<float>(), N, H, W,
                    c10::cuda::getCurrentCUDAStream().stream());
    return out;
}

static void register_conv62(pybind11::module& m) { m.def("conv62_forward", &conv62_forward); }
REGISTER_BINDING(conv62, register_conv62);

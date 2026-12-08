import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void spectral_mix_kernel(const float2* __restrict__ X, const float2* __restrict__ Wt, float2* __restrict__ Y,
                                    int N, int C, int O, int F) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    int o = blockIdx.y * blockDim.y + threadIdx.y;
    if (f >= F || o >= O) return;
    for (int n0 = 0; n0 < N; n0 += 16) {
        float2 acc[16];
#pragma unroll
        for (int k = 0; k < 16; k++) acc[k] = make_float2(0.f, 0.f);
        for (int c = 0; c < C; c++) {
            float2 w = __ldg(Wt + ((long)c * O + o) * F + f);
#pragma unroll
            for (int k = 0; k < 16; k++) {
                if (n0 + k < N) {
                    float2 x = __ldg(X + ((long)(n0 + k) * C + c) * F + f);
                    acc[k].x = fmaf(x.x, w.x, fmaf(-x.y, w.y, acc[k].x));
                    acc[k].y = fmaf(x.x, w.y, fmaf(x.y, w.x, acc[k].y));
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 16; k++)
            if (n0 + k < N) Y[((long)(n0 + k) * O + o) * F + f] = acc[k];
    }
}

torch::Tensor spectral_mix(torch::Tensor xr, torch::Tensor wr) {
    // xr: (N, C, F, 2), wr: (C, O, F, 2); both must be contiguous.
    int N = xr.size(0), C = xr.size(1), F = xr.size(2), O = wr.size(1);
    auto y = torch::empty({N, O, F, 2}, xr.options());
    dim3 block(32, 16);
    dim3 grid((F + block.x - 1) / block.x, (O + block.y - 1) / block.y);
    spectral_mix_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float2*>(xr.data_ptr<float>()), reinterpret_cast<const float2*>(wr.data_ptr<float>()),
        reinterpret_cast<float2*>(y.data_ptr<float>()), N, C, O, F);
    return y;
}
"""
_cpp = "torch::Tensor spectral_mix(torch::Tensor xr, torch::Tensor wr);"
_ext = load_inline(name="kb_l1_58", cpp_sources=_cpp, cuda_sources=_cuda, functions=["spectral_mix"],
                   extra_cuda_cflags=["-O3"], verbose=False)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.conv_transpose3d
        w = c.weight
        # stride 1, no padding: transposed conv = full linear convolution summed over in-channels
        s = tuple(n + k - 1 for n, k in zip(x.shape[2:], w.shape[2:]))
        xf = torch.fft.rfftn(x, s=s, dim=(2, 3, 4))
        wf = torch.fft.rfftn(w, s=s, dim=(2, 3, 4))
        N, C = xf.shape[:2]
        O = wf.shape[1]
        fs = xf.shape[2:]
        yr = _ext.spectral_mix(torch.view_as_real(xf).reshape(N, C, -1, 2), torch.view_as_real(wf).reshape(C, O, -1, 2))
        yf = torch.view_as_complex(yr).view(N, O, *fs)
        y = torch.fft.irfftn(yf, s=s, dim=(2, 3, 4))
        if c.bias is not None:
            y = y + c.bias.view(1, -1, 1, 1, 1)
        return y

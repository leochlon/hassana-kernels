# hassana-kernels

Full-FP32-accuracy CUDA kernels for 3D and transposed convolutions and triangular matrix multiplication, from Hassana Labs.

- **FP32 accuracy at faster than TF32 speed.** Every convolution and triangular kernel matches PyTorch FP32 (TF32 off) to 1e-4 and still beats PyTorch with TF32 on: single convolutions 3.1–22.8× faster on an RTX PRO 6000, fused 3D convolution chains 2.4–28× faster on an H200.
- **Where these convolutions run.** Transposed 3D convolution is the upsampling layer of 3D U-Nets in medical image segmentation (MONAI) and physics surrogates (NVIDIA PhysicsNeMo); in 2D and 1D it upsamples seismic-inversion decoders (OpenFWI) and vocoders (HiFi-GAN).
- **Where full FP32 is required.** Scientific and physics codes that switch TF32 off, outputs that must match a CPU or FP64 reference, numerical regression tests, and RL pipelines whose sampler and trainer must agree.
- **Triangular matmul.** Computes only the triangle, a sixth of the full product's arithmetic; PyTorch has no triangular product, so `triu(A @ B)` pays for the whole matmul. Used in Cholesky and QR updates, triangular inverses, Kalman filters, Gaussian processes and second-order optimisers.
- **kernelbench.com leaderboard.** We optimised the leaderboard #1 kernels for four LLM-inference problems (GLM-5.2 fused MoE, DeepSeek NSA, MegaQwen decode, Kimi-Linear decode), including packed 10/12-bit expert weights and a compressed KV cache: 1.09–2.01× better than #1 on the same RTX PRO 6000.

![Results](assets/results.png)

## kernelbench.com problems (RTX PRO 6000)

| Problem | Metric | Leaderboard #1 | Ours | Ours vs #1 | Number formats |
|---|---|---|---|---|---|
| GLM-5.2 fused MoE | peak fraction | 0.1075 | 0.1513 | 1.41× | Expert weights in 10 bits up to 6,000 tokens, 12 bits above |
| DeepSeek NSA | geomean ms | 0.0914 | 0.0838 | 1.09× faster | BF16; INT8 partial outputs before the merge |
| MegaQwen decode | peak fraction | 0.0733 | 0.1475 | 2.01× | KV cache FP8 below position 528, then INT4 K and 2-bit V |
| Kimi-Linear decode | speed-up over reference | 64.0× | 75.7× | 1.18× | The problem's INT4 weights, BF16 activations |

Medians of three runs of kernelbench.com's `benchmark.py`, interleaved with #1 on the same GPU (all runs in `leaderboard/results.csv`). All four pass `check.py`. To run one, copy `leaderboard/<problem>/solution.py` into the problem's folder from kernelbench.com.

## KernelBench

Each kernel matches PyTorch FP32 (TF32 off) to 1e-4 on the standard inputs and on them scaled by 3, 0.01 and −1. Speed-up is over the faster of PyTorch eager and torch.compile. Lead is over the best published result we found for the same operation and shapes (CUDA-L1, METR, KernelOPT, Sakana AI CUDA Engineer, KernelBench-Verified).

Level 1, RTX PRO 6000 (baseline: the faster of PyTorch FP32 and TF32):

| Task | Operation | Speed-up | Lead | Method |
|---|---|---|---|---|
| 14 | Upper-triangular matmul, 4096² | 4.1× | 1.3× | Triangle only; FP32 as FP16 high + low on tensor cores |
| 15 | Lower-triangular matmul, 4096² | 4.9× | 1.7× | Triangle only; FP32 as FP16 high + low on tensor cores |
| 72 | ConvTranspose3d, grouped, stride 2 | 22.8× | 22.8× | Output-parity decomposition |
| 75 | ConvTranspose2d, grouped, dilated, strided | 12.5× | 2.9× | Skips output rows that receive no taps |
| 73 | ConvTranspose3d, stride 2 | 9.1× | 9.2× | Output-parity decomposition |
| 58 | ConvTranspose3d, 3×5×7 kernel | 8.1× | 6.6× | FFT convolution |
| 68 | ConvTranspose3d, 3×5×5 kernel | 6.1× | 2.4× | Forward cuDNN convolution with flipped weights |
| 79 | ConvTranspose1d, dilated, strided | 5.8× | 4.6× | Skips output positions that receive no taps |
| 70 | ConvTranspose3d, 48→24 channels | 5.5× | 5.5× | Register-tiled direct kernel |
| 61 | ConvTranspose3d, 48→48 channels | 5.0× | 3.9× | Register-tiled direct kernel |
| 77 | ConvTranspose3d, dilated, strided | 4.6× | 2.1× | Dense convolution on the one sub-lattice that receives taps |
| 62 | Conv2d, 5×9 kernel | 3.5× | 3.6× | Implicit GEMM: FP16 main term + FP8 corrections |
| 60 | Conv3d, 3→64 channels | 3.3× | 1.7× | Implicit GEMM on INT8 tensor cores, two 7-bit digits per value |
| 50 | Conv2d, AlexNet conv1 | 3.1× | 2.8× | Implicit GEMM: FP16 main term + FP8 corrections |

Level 2, H200, CUDA cores only:

| Task | Chain | vs PyTorch FP32 | vs PyTorch defaults (TF32) | Lead | Method |
|---|---|---|---|---|---|
| 96 | ConvTranspose3d → scale → MaxPool → global avg → clamp | 75.7× | 28.1× | 2.0× | Pooling windows from output-parity taps in registers |
| 89 | ConvTranspose3d → MaxPool → softmax → subtract → Swish → max | 44.7× | 18.7× | 8.2× | Pooling windows from output-parity taps in registers |
| 58 | ConvTranspose3d → LogSumExp → HardSwish → subtract → clamp | 25.8× | 10.0× | 4.7× | One fused pass |
| 60 | ConvTranspose3d → Swish → GroupNorm → HardSwish | 9.5× | 4.4× | 4.2× | One fused pass |
| 74 | ConvTranspose3d → LeakyReLU → scale → LeakyReLU → MaxPool | 8.9× | 2.4× | 2.4× | One fused pass |
| 15 | ConvTranspose3d → BatchNorm → subtract mean | 8.3× | 3.0× | 2.1× | One fused pass |
| 78 | ConvTranspose3d → MaxPool → MaxPool → sum | 5.8× | 6.2× | 5.9× | 8 parity convolutions, only the outputs pooling reads |
| 6 | Conv3d → softmax → MaxPool → MaxPool | 5.5× | 6.4× | 2.7× | One fused pass |
| 27 | Conv3d → HardSwish → GroupNorm → mean | 6.3× | 8.2× | 6.4× | One fused pass |
| 48 | Conv3d → scale → tanh → scale → sigmoid | 3.6× | 4.6× | 4.6× | One fused pass |
| 8 | Conv3d → divide → MaxPool → global avg → bias → sum | 3.8× | 2.4× | 2.0× | One fused pass |

```
python kernelbench/tools/check.py kernelbench/level1/14_Matmul_for_upper_triangular_matrices
```

Times, shapes and sources for every task: `kernelbench/results.csv`.

## triton-blackwell-shim

Triton fixes for Blackwell GB10 / SM121, previously this repository: [`triton-blackwell-shim/`](triton-blackwell-shim).

## Credit

The leaderboard kernels started from the kernelbench.com #1 solutions and the KernelBench kernels from KernelBench-Verified; KernelBench tasks are from the Stanford Scaling Intelligence Lab. Notices in `NOTICE`.

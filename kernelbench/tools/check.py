"""Check and time one task folder: python tools/check.py level1/14_Matmul_for_upper_triangular_matrices [--seeds N]

Correctness: matches the FP32 PyTorch reference (TF32 off) at atol = rtol = 1e-4 on N seeds of the standard inputs,
also scaled by 3, 0.01 and -1. Timing: median GPU time per call (CUDA profiler) for the design, PyTorch eager and
torch.compile, in FP32 and in PyTorch's default precision (TF32 convolutions)."""
import argparse, glob, importlib.util, os, statistics, sys
from pathlib import Path
import torch

XF = (1.0, 3.0, 0.01, -1.0)
TOL = 1e-4


def precision(tf32):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def build_extension(d):
    from torch.utils import cpp_extension
    src = sorted(glob.glob(str(d / 'kernels' / '*.cu')) + glob.glob(str(d / 'kernels' / '*.cpp')) + [str(d / 'binding.cpp')])
    inc, ld = [], ['-lcublas']
    try:
        import nvidia.cudnn
        root = Path(nvidia.cudnn.__path__[0])
        inc, ld = [str(root / 'include')], ld + [f'-L{root / "lib"}', '-lcudnn', f'-Wl,-rpath,{root / "lib"}']
    except ImportError:
        ld.append('-lcudnn')
    b = d / 'build'
    b.mkdir(exist_ok=True)
    mod = cpp_extension.load(name='cuda_extension', sources=src, build_directory=str(b), with_cuda=True,
                             extra_cflags=['-O3', '-std=c++17'], extra_cuda_cflags=['-O3', '--use_fast_math'],
                             extra_include_paths=inc, extra_ldflags=ld)
    sys.modules['cuda_extension'] = mod


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def aslist(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def inputs(get_inputs, seed, k=1.0):
    torch.manual_seed(seed)
    with torch.device('cuda'):
        x = [t.cuda() if isinstance(t, torch.Tensor) else t for t in aslist(get_inputs())]
    return [t * k if isinstance(t, torch.Tensor) and t.is_floating_point() else t for t in x]


def build(cls, init, ref=None):
    torch.manual_seed(42)
    with torch.device('cuda'):
        m = cls(*aslist(init())).eval().cuda()
    if ref is not None:
        try:
            m.load_state_dict(ref.state_dict())
        except Exception:  # different parameter layout: same seeded initialisation as the reference
            pass
    return m


def gpu_us(model, x, warm=5, iters=10):
    with torch.no_grad():
        for _ in range(warm):
            model(*x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
            torch.cuda.synchronize()
            for _ in range(iters):
                model(*x)
            torch.cuda.synchronize()
    return sum(e.device_time for e in p.events() if e.device_type.name == 'CUDA') / iters


def med5(model, x):
    return statistics.median(gpu_us(model, x) for _ in range(5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task')
    ap.add_argument('--seeds', type=int, default=5)
    a = ap.parse_args()
    d = Path(a.task).resolve()
    sys.path.insert(0, str(d))
    if (d / 'kernels').is_dir():
        build_extension(d)
    ref_mod, new_mod = load(d / 'model.py', 'model'), load(d / 'model_new.py', 'model_new')
    precision(False)
    ref = build(ref_mod.Model, ref_mod.get_init_inputs)
    new = build(new_mod.ModelNew, ref_mod.get_init_inputs, ref)
    worst = 0.0
    with torch.no_grad():
        for s in range(a.seeds):
            for k in XF:
                x = inputs(ref_mod.get_inputs, 1000 + s, k)
                precision(False)
                e = ref(*x)
                y = new(*x)
                torch.testing.assert_close(y, e, atol=TOL, rtol=TOL)
                worst = max(worst, ((y - e).abs() / (TOL + TOL * e.abs())).max().item())
    print(f'correct: {a.seeds} seeds x {len(XF)} input sets at 1e-4 (worst error = {worst:.3f} of tolerance)')
    x = inputs(ref_mod.get_inputs, 0)
    t = {'design': med5(new, x)}
    for tf32 in (False, True):
        precision(tf32)
        tag = 'default (TF32)' if tf32 else 'FP32'
        t[f'eager {tag}'] = med5(ref, x)
        torch._dynamo.reset()
        t[f'compile {tag}'] = med5(torch.compile(ref), x)
    for k, v in t.items():
        print(f'{k:>24}: {v:10.1f} us' + ('' if k == 'design' else f'   design is {v / t["design"]:.2f}x faster'))


if __name__ == '__main__':
    main()

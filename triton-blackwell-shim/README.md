# triton-blackwell-shim

Utilities for Blackwell/GB10 Triton environments.

This package addresses three common issues on GB10 / SM121-class machines:

- older bundled PTXAS that does not understand `sm_121*`
- the need to force a specific target such as `sm_121f`
- missing Python development headers needed by Triton's runtime C build

## What it does

- auto-loads through a `.pth` startup hook
- optionally sets `TRITON_PTXAS_PATH` to a Blackwell-capable system `ptxas`
- patches Triton's `sm_arch_from_capability()` so `TRITON_FORCE_SM=sm_121|sm_121f|sm_121a` works without hand-editing `site-packages`
- ships a `doctor` CLI for diagnosis
- ships a `bootstrap-headers` CLI to extract Python dev headers into user space on Debian/Ubuntu-like systems

## Install

```bash
pip install .
```

The `.pth` autoload runs on normal Python startup. It does **not** run under `python -S` because Python skips `site` in that mode.

## Use

Example on GB10:

```bash
TRITON_BLACKWELL_SHIM=1 TRITON_FORCE_SM=sm_121f python your_script.py
```

To diagnose an environment:

```bash
TRITON_BLACKWELL_SHIM=1 TRITON_FORCE_SM=sm_121f triton-blackwell-doctor
TRITON_BLACKWELL_SHIM=1 TRITON_FORCE_SM=sm_121f triton-blackwell-doctor --warmup
```

To bootstrap Python headers into user-space:

```bash
triton-blackwell-bootstrap-headers
```

That command will print an `export CPATH=...` line when it succeeds.

## Behavior

- If `TRITON_PTXAS_PATH` is already set, the package leaves it alone.
- If bundled `torch`/`triton` PTXAS already supports the requested Blackwell target, the package does not override it.
- `TRITON_FORCE_SM` is still opt-in. This package does **not** globally force `sm_121f` or `sm_121a`.

## Scope

This package is a compatibility layer and diagnostics tool. It is intended to be temporary until Triton/PyTorch handle Blackwell PTXAS selection and SM target handling by default.

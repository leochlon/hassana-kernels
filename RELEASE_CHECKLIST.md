# Release checklist for 0.2.x

## Packaging

- [ ] `python -m build` succeeds
- [ ] wheel contains `triton-blackwell-shim-autoload.pth` at wheel root
- [ ] `pip install dist/*.whl` succeeds in a fresh venv

## Autoload

- [ ] `TRITON_BLACKWELL_SHIM=1 python -c "import os; print(os.environ.get('TRITON_BLACKWELL_AUTOLOADED'))"` prints `1`
- [ ] `python -S -c "import os; print(os.environ.get('TRITON_BLACKWELL_AUTOLOADED'))"` prints `None` (documented limitation)

## Diagnostics

- [ ] `triton-blackwell-doctor` runs without torch/triton installed
- [ ] `triton-blackwell-doctor --json` emits valid JSON
- [ ] `triton-blackwell-doctor --warmup` succeeds on a known-good GB10 environment

## Header bootstrap

- [ ] `triton-blackwell-bootstrap-headers` finds a .deb that actually contains `Python.h` (tries `pythonX.Y-dev`, `libpythonX.Y-dev`, etc on Ubuntu/Debian)
- [ ] printed `export CPATH=...` fixes both `Python.h` and multiarch `pyconfig.h` include failures

## GB10 validation

- [ ] stock cu128 + Triton 3.5.1 fails without shim on GB10 because bundled PTXAS does not know `sm_121a`
- [ ] same env succeeds after enabling the shim
- [ ] `sm_121`, `sm_121f`, and `sm_121a` all compile after patching
- [ ] best target is documented using measured data, not assumptions

## Publication

- [ ] tag the release
- [ ] attach source zip and wheel
- [ ] post findings and repro links to the relevant Triton/PyTorch issues

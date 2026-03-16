from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

_VALID_FORCE_RE = re.compile(r"^sm_\d+(?:[a-z])?$")
_BLACKWELL_TARGETS = ("sm_121", "sm_121f", "sm_121a")


@dataclass
class PtxasProbe:
    path: str
    source: str
    version: str | None
    supports: dict[str, bool]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def debug(msg: str) -> None:
    if os.environ.get("TRITON_BLACKWELL_DEBUG"):
        print(f"[triton-blackwell-shim] {msg}", file=sys.stderr)


def enabled() -> bool:
    flag = os.environ.get("TRITON_BLACKWELL_SHIM", "")
    return flag.lower() in {"1", "true", "yes", "on"} or bool(os.environ.get("TRITON_FORCE_SM"))


def validate_force_sm(value: str | None) -> str | None:
    if not value:
        return None
    if not _VALID_FORCE_RE.fullmatch(value):
        raise ValueError(
            "TRITON_FORCE_SM must look like sm_121, sm_121f, or sm_121a; "
            f"got {value!r}"
        )
    return value


def iter_candidate_ptxas() -> Iterable[tuple[str, str]]:
    seen: set[str] = set()

    def add(path: str | None, source: str):
        if not path:
            return
        real = os.path.realpath(path)
        if real in seen:
            return
        if os.path.exists(real) and os.access(real, os.X_OK):
            seen.add(real)
            yield (real, source)

    env_path = os.environ.get("TRITON_PTXAS_PATH")
    if env_path:
        yield from add(env_path, "env")

    for p in ["/usr/local/cuda/bin/ptxas", shutil.which("ptxas")]:
        yield from add(p, "system")

    try:
        import torch  # type: ignore
        torch_root = Path(torch.__file__).resolve().parent
        for rel in ["bin/ptxas", "../bin/ptxas"]:
            yield from add(str((torch_root / rel).resolve()), "torch")
    except Exception:
        pass

    for modname in ["triton", "triton.backends.nvidia", "triton.third_party.nvidia"]:
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        root = Path(getattr(mod, "__file__", "")).resolve().parent
        candidates = [
            root / "bin/ptxas",
            root / "backends/nvidia/bin/ptxas",
            root / "third_party/cuda/bin/ptxas",
            root / "backends/nvidia/bin/ptxas-blackwell",
        ]
        for c in candidates:
            yield from add(str(c), "triton")


def ptxas_version(path: str) -> str | None:
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=5)
    except Exception:
        return None
    text = (proc.stdout or "") + (proc.stderr or "")
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return None


def _probe_ptx() -> str:
    # Keep this PTX conservative and specify the SM via `--gpu-name`.
    # Using `.target sm_121*` directly can fail for reasons unrelated to PTXAS
    # support (e.g. PTX ISA version mismatches).
    return """.version 8.0
.target sm_50
.address_size 64

.visible .entry blackwell_probe() {
    ret;
}
"""


def ptxas_supports_target(path: str, target: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="triton-blackwell-ptxas-") as td:
        ptx = Path(td) / "probe.ptx"
        out = Path(td) / "probe.o"
        ptx.write_text(_probe_ptx(), encoding="utf-8")
        try:
            proc = subprocess.run(
                [path, f"--gpu-name={target}", str(ptx), "-o", str(out)],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception:
            return False
        return proc.returncode == 0


def probe_ptxas(path: str, source: str, targets: Iterable[str] = _BLACKWELL_TARGETS) -> PtxasProbe:
    supports = {target: ptxas_supports_target(path, target) for target in targets}
    return PtxasProbe(path=path, source=source, version=ptxas_version(path), supports=supports)


def choose_system_ptxas_if_needed(preferred_target: str | None = None) -> str | None:
    """Return a system PTXAS path only when it seems necessary.

    Heuristic:
    - if the user already set TRITON_PTXAS_PATH, respect it
    - if a torch/triton-packaged PTXAS supports the preferred Blackwell target, do nothing
    - otherwise, if a system PTXAS supports the preferred target, recommend it
    """
    if os.environ.get("TRITON_PTXAS_PATH"):
        return None

    preferred_target = validate_force_sm(preferred_target) or "sm_121f"
    probes = [probe_ptxas(path, source, targets=(preferred_target,)) for path, source in iter_candidate_ptxas()]
    packaged_ok = any(p.source in {"torch", "triton"} and p.supports.get(preferred_target, False) for p in probes)
    if packaged_ok:
        return None
    for probe in probes:
        if probe.source == "system" and probe.supports.get(preferred_target, False):
            return probe.path
    return None


def import_compiler_module() -> Any | None:
    for name in [
        "triton.backends.nvidia.compiler",
        "triton.third_party.nvidia.backend.compiler",
    ]:
        try:
            module = importlib.import_module(name)
            debug(f"using compiler module {name}")
            return module
        except Exception as exc:
            debug(f"could not import {name}: {exc}")
    return None


def patch_sm_arch_from_capability(module: Any) -> bool:
    original = getattr(module, "sm_arch_from_capability", None)
    if original is None or getattr(original, "__blackwell_patched__", False):
        return False

    def patched(capability: int):
        forced = validate_force_sm(os.environ.get("TRITON_FORCE_SM"))
        if forced:
            return forced
        return original(capability)

    patched.__blackwell_patched__ = True  # type: ignore[attr-defined]
    patched.__wrapped__ = original  # type: ignore[attr-defined]
    module.sm_arch_from_capability = patched
    return True

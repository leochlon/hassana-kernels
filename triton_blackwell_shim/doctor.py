from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any

from .patch import (
    choose_system_ptxas_if_needed,
    import_compiler_module,
    iter_candidate_ptxas,
    probe_ptxas,
    validate_force_sm,
)


def _check_python_headers() -> dict[str, Any]:
    include_py = sysconfig.get_config_var("INCLUDEPY")
    header = Path(include_py) / "Python.h" if include_py else None
    cpath_hits: list[str] = []
    for segment in os.environ.get("CPATH", "").split(os.pathsep):
        if not segment:
            continue
        p = Path(segment) / "Python.h"
        if p.exists():
            cpath_hits.append(str(p))
    return {
        "include_dir": include_py,
        "header_exists": bool(header and header.exists()),
        "header_path": str(header) if header else None,
        "cpath_hits": cpath_hits,
    }


def _maybe_import(pkg: str) -> dict[str, Any]:
    try:
        mod = __import__(pkg)
        return {"ok": True, "version": getattr(mod, "__version__", None), "path": getattr(mod, "__file__", None)}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _run_triton_warmup() -> dict[str, Any]:
    try:
        import torch  # type: ignore
        import triton  # type: ignore
        import triton.language as tl  # type: ignore
    except Exception as exc:
        return {"ok": False, "stage": "import", "error": f"{type(exc).__name__}: {exc}"}

    if not torch.cuda.is_available():
        return {"ok": False, "stage": "cuda", "error": "torch.cuda.is_available() is False"}

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        y = tl.load(y_ptr + offs, mask=mask, other=0)
        tl.store(out_ptr + offs, x + y, mask=mask)

    n = 1024
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, 256),)
    try:
        if hasattr(add_kernel, "warmup"):
            add_kernel.warmup(x, y, out, n, BLOCK=256, grid=grid)
            return {"ok": True, "stage": "warmup", "detail": "compile-only warmup succeeded"}
        return {"ok": False, "stage": "warmup", "error": "Kernel object has no warmup() method"}
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        issue = None
        if "Python.h" in msg:
            issue = "missing_python_dev_headers"
        elif "sm_121" in msg or "sm_121a" in msg or "sm_121f" in msg:
            issue = "ptxas_or_target_support"
        return {"ok": False, "stage": "warmup", "error": msg, "issue": issue}


def gather_report(run_warmup: bool = False) -> dict[str, Any]:
    force_sm = validate_force_sm(os.environ.get("TRITON_FORCE_SM"))
    report: dict[str, Any] = {
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
            "platform": platform.platform(),
            "site_enabled": "site" in sys.modules,
        },
        "env": {
            "TRITON_BLACKWELL_SHIM": os.environ.get("TRITON_BLACKWELL_SHIM"),
            "TRITON_BLACKWELL_AUTOLOADED": os.environ.get("TRITON_BLACKWELL_AUTOLOADED"),
            "TRITON_PTXAS_PATH": os.environ.get("TRITON_PTXAS_PATH"),
            "TRITON_FORCE_SM": force_sm,
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "CPATH": os.environ.get("CPATH"),
        },
        "imports": {
            "torch": _maybe_import("torch"),
            "triton": _maybe_import("triton"),
        },
        "python_headers": _check_python_headers(),
        "ptxas": {
            "candidates": [],
            "recommended_system_override": choose_system_ptxas_if_needed(force_sm),
        },
        "compiler_module": None,
        "warmup": None,
    }

    for path, source in iter_candidate_ptxas():
        try:
            report["ptxas"]["candidates"].append(probe_ptxas(path, source).to_dict())
        except Exception as exc:
            report["ptxas"]["candidates"].append({
                "path": path,
                "source": source,
                "error": f"{type(exc).__name__}: {exc}",
            })

    mod = import_compiler_module()
    report["compiler_module"] = getattr(mod, "__name__", None)

    if run_warmup:
        report["warmup"] = _run_triton_warmup()

    return report


def print_human(report: dict[str, Any]) -> None:
    py = report["python"]
    env = report["env"]
    headers = report["python_headers"]
    print(f"Python: {py['version']} ({py['platform']})")
    print(f"Executable: {py['executable']}")
    print(f"Autoloaded: {env.get('TRITON_BLACKWELL_AUTOLOADED') or 'no'}")
    print(f"TRITON_FORCE_SM: {env.get('TRITON_FORCE_SM') or '(unset)'}")
    print(f"TRITON_PTXAS_PATH: {env.get('TRITON_PTXAS_PATH') or '(unset)'}")
    print()
    print(f"torch: {report['imports']['torch']}")
    print(f"triton: {report['imports']['triton']}")
    print(f"compiler module: {report['compiler_module']}")
    print()
    print("Python headers:")
    print(f"  include dir: {headers['include_dir']}")
    print(f"  Python.h exists: {headers['header_exists']}")
    if headers['cpath_hits']:
        print(f"  CPATH hits: {', '.join(headers['cpath_hits'])}")
    print()
    print("PTXAS candidates:")
    for probe in report["ptxas"]["candidates"]:
        if "error" in probe:
            print(f"  - {probe['source']}: {probe['path']} -> ERROR {probe['error']}")
            continue
        supports = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in probe['supports'].items())
        print(f"  - {probe['source']}: {probe['path']}")
        print(f"    version: {probe['version']}")
        print(f"    supports: {supports}")
    if report["ptxas"].get("recommended_system_override"):
        print()
        print(f"Recommended override: TRITON_PTXAS_PATH={report['ptxas']['recommended_system_override']}")
    else:
        print()
        print("Recommended override: none")
    if report.get("warmup") is not None:
        print()
        print(f"Warmup check: {report['warmup']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose Blackwell Triton/PTXAS issues")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of a human summary")
    parser.add_argument("--warmup", action="store_true", help="Run a Triton compile-only warmup check")
    args = parser.parse_args(argv)

    report = gather_report(run_warmup=args.warmup)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_human(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

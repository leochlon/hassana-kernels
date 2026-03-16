from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any


def _python_header_exists() -> bool:
    include_py = sysconfig.get_config_var("INCLUDEPY")
    if include_py and (Path(include_py) / "Python.h").exists():
        return True
    for segment in os.environ.get("CPATH", "").split(os.pathsep):
        if segment and (Path(segment) / "Python.h").exists():
            return True
    return False


def _candidate_packages() -> list[str]:
    major, minor = sys.version_info[:2]
    return [
        f"python{major}.{minor}-dev",
        f"libpython{major}.{minor}-dev",
        f"python{major}-dev",
        "python3-dev",
    ]


def _run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)


def bootstrap(dest: str | os.PathLike[str] | None = None, package: str | None = None) -> dict[str, Any]:
    if _python_header_exists():
        return {"ok": True, "changed": False, "message": "Python.h already available"}

    dest_path = Path(dest or Path.cwd() / "deps" / f"python{sys.version_info.major}{sys.version_info.minor}-dev").resolve()
    dest_path.mkdir(parents=True, exist_ok=True)

    if not shutil.which("dpkg-deb"):
        return {"ok": False, "changed": False, "message": "dpkg-deb not found"}

    download_tools: list[list[str]] = []
    if shutil.which("apt-get"):
        download_tools.append(["apt-get", "download"])
    if shutil.which("apt"):
        download_tools.append(["apt", "download"])
    if not download_tools:
        return {"ok": False, "changed": False, "message": "apt/apt-get not found (expected Debian/Ubuntu-like system)"}

    candidates = [package] if package else _candidate_packages()
    last_error: Any = None
    attempted: list[dict[str, Any]] = []

    for pkg in candidates:
        deb_path: Path | None = None
        for tool in download_tools:
            cmd = tool + [pkg]
            proc = _run(cmd, cwd=dest_path)
            attempted.append({"package": pkg, "cmd": cmd, "returncode": proc.returncode})
            if proc.returncode != 0:
                last_error = {"package": pkg, "cmd": cmd, "stderr": proc.stderr, "stdout": proc.stdout}
                continue
            found = sorted(dest_path.glob(f"{pkg}_*.deb"))
            if found:
                deb_path = found[-1]
                break
            last_error = {"package": pkg, "cmd": cmd, "message": "download succeeded but no .deb found"}

        if deb_path is None:
            continue

        extract_dir = dest_path / f"extract-{pkg}"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        proc = _run(["dpkg-deb", "-x", str(deb_path), str(extract_dir)])
        if proc.returncode != 0:
            last_error = {"package": pkg, "cmd": ["dpkg-deb", "-x", str(deb_path), str(extract_dir)], "stderr": proc.stderr}
            continue

        python_h = list(extract_dir.rglob("Python.h"))
        if not python_h:
            last_error = {"package": pkg, "message": "Python.h not found in extracted package"}
            if package:
                break
            continue

        include_dirs = {p.parent for p in python_h}
        for cfg in extract_dir.rglob("pyconfig.h"):
            include_dirs.add(cfg.parent)
            # Multiarch builds often include:
            #   #include <x86_64-linux-gnu/pythonX.Y/pyconfig.h>
            # so add the directory that contains the multiarch folder.
            multiarch = cfg.parent.parent
            if multiarch.name.endswith("linux-gnu") and multiarch.parent.name == "include":
                include_dirs.add(multiarch.parent)
        cpath_segments = sorted({str(p) for p in include_dirs})
        cpath = os.pathsep.join(cpath_segments)
        export = f"export CPATH={cpath}${{CPATH:+:$CPATH}}" if cpath else None

        return {
            "ok": True,
            "changed": True,
            "package": pkg,
            "deb": str(deb_path),
            "extract_dir": str(extract_dir),
            "cpath": cpath,
            "export": export,
            "attempted": attempted,
        }

    return {
        "ok": False,
        "changed": False,
        "message": "Failed to download/extract Python dev headers",
        "candidates": candidates,
        "attempted": attempted,
        "last_error": last_error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download/extract Python dev headers into user-space")
    parser.add_argument("--dest", default=None, help="Extraction root (default: ./deps/pythonXY-dev)")
    parser.add_argument("--package", default=None, help="Override the .deb package name")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args(argv)

    result = bootstrap(dest=args.dest, package=args.package)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        for k, v in result.items():
            print(f"{k}: {v}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

from __future__ import annotations

import os
from typing import Any

from .patch import choose_system_ptxas_if_needed, debug, enabled, import_compiler_module, patch_sm_arch_from_capability

_INSTALLED = False


def install() -> dict[str, Any]:
    global _INSTALLED
    result: dict[str, Any] = {
        "enabled": False,
        "changed": False,
        "selected_ptxas": None,
        "patched_compiler": False,
    }
    if _INSTALLED:
        result["enabled"] = enabled()
        return result
    if not enabled():
        _INSTALLED = True
        return result

    result["enabled"] = True

    chosen = choose_system_ptxas_if_needed(os.environ.get("TRITON_FORCE_SM"))
    if chosen and not os.environ.get("TRITON_PTXAS_PATH"):
        os.environ["TRITON_PTXAS_PATH"] = chosen
        os.environ["TRITON_BLACKWELL_SELECTED_PTXAS"] = chosen
        result["selected_ptxas"] = chosen
        result["changed"] = True
        debug(f"set TRITON_PTXAS_PATH={chosen}")

    module = import_compiler_module()
    if module is not None and patch_sm_arch_from_capability(module):
        result["patched_compiler"] = True
        result["changed"] = True
        debug("patched sm_arch_from_capability")

    os.environ["TRITON_BLACKWELL_AUTOLOADED"] = "1"
    _INSTALLED = True
    return result


def install_quiet() -> bool:
    try:
        info = install()
        return bool(info.get("changed"))
    except Exception:
        return False

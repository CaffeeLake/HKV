"""Zero-code HorizonKV bolt-on hook activated when `HKV_BOLT_ON=1` is set in the environment.

When `PYTHONPATH` is prepended with this directory (e.g. via `hkv wrap` or `hkv serve`) and
`HKV_BOLT_ON=1` is set, Python loads this `sitecustomize` automatically at interpreter startup.
It transparently:
  1. Registers `qwen4_moe` / `qwen4_moe_text` -> `qwen4_exp` in `mlx_lm.models.MODEL_REMAPPING`.
  2. Monkey-patches `mlx_lm.load` and `mlx_lm.utils.load` (and `sharded_load` if present) so
     ANY unmodified `mlx_lm` CLI, `mlx_lm.server`, or user Python script automatically bolts on
     `horizonkv.attach(model)` with zero code changes.

Environment variables:
  HKV_BOLT_ON          Set to `1` / `true` / `yes` to enable (inactive otherwise).
  HKV_NVME_DIR         Directory for Darwin `F_NOCACHE` NVMe Direct-I/O L4 cold archives.
  HKV_HOT_WINDOW       L1_hot GPU window size (default: 512).
  HKV_L2_SLOTS         Per-group int8 L2 episodic slots for GQA models (default: 256).
  HKV_L4_FRAC          Fraction of GQA KV groups enabled for L4 cold paging (default: 0.50).
  HKV_REFRESH_INTERVAL Decode working-set refresh cadence (default: 16).
  HKV_HEAD_PROFILES    Optional path to tomography head_profiles.json for GQA compilation.
  HKV_QUIET            Set to `1` to suppress stderr bolt-on banner.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


def _chain_original_sitecustomize() -> None:
    """Execute any downstream sitecustomize.py (e.g. Homebrew's on macOS) before our hook."""
    this_dir = os.path.realpath(os.path.dirname(__file__))
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            if os.path.realpath(entry) == this_dir:
                continue
        except Exception:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            try:
                spec = importlib.util.spec_from_file_location("_horizonkv_chained_sitecustomize", candidate)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
            except Exception:
                pass
            break


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_attach_kwargs() -> dict[str, Any]:
    nvme_raw = os.environ.get("HKV_NVME_DIR", "").strip()
    hp_raw = os.environ.get("HKV_HEAD_PROFILES", "").strip()
    return {
        "nvme_dir": Path(nvme_raw) if nvme_raw else None,
        "hot_window": int(os.environ.get("HKV_HOT_WINDOW", "512")),
        "l2_slots": int(os.environ.get("HKV_L2_SLOTS", "256")),
        "l4_frac": float(os.environ.get("HKV_L4_FRAC", "0.50")),
        "refresh_interval": int(os.environ.get("HKV_REFRESH_INTERVAL", "16")),
        "head_profiles": Path(hp_raw) if hp_raw else None,
    }


def _install_horizonkv_hook() -> bool:
    if not _env_flag("HKV_BOLT_ON"):
        return False

    try:
        import mlx_lm
        import mlx_lm.models as mlx_models
        import mlx_lm.utils as mlx_utils
        from horizonkv.attach import attach
    except Exception:
        return False

    # Guard against double installation
    if getattr(mlx_utils.load, "_horizonkv_wrapped", False):
        return True

    # 1. Register Qwen4 architecture remappings if available
    try:
        mlx_models.MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
        mlx_models.MODEL_REMAPPING.setdefault("qwen4_moe_text", "qwen4_exp")
    except Exception:
        pass

    quiet = _env_flag("HKV_QUIET")

    def _wrap_load(orig_fn):
        @functools.wraps(orig_fn)
        def _hkv_load(*args: Any, **kwargs: Any) -> Any:
            result = orig_fn(*args, **kwargs)
            attach_kwargs = _parse_attach_kwargs()
            try:
                if isinstance(result, tuple) and len(result) >= 1:
                    model = result[0]
                    if not hasattr(model, "_horizonkv_info"):
                        attach(model, **attach_kwargs)
                        if not quiet:
                            info = getattr(model, "_horizonkv_info", {})
                            fam = info.get("family", "?")
                            n_l = info.get("patched_layers", "?")
                            nvme = info.get("nvme_dir") or "RAM"
                            print(
                                f"[HorizonKV] Bolted on ({fam}, {n_l} layers, L4={nvme})",
                                file=sys.stderr,
                            )
                else:
                    if not hasattr(result, "_horizonkv_info"):
                        attach(result, **attach_kwargs)
            except Exception as exc:
                if not quiet:
                    print(f"[HorizonKV] Warning: skipped auto-attach ({exc})", file=sys.stderr)
            return result

        _hkv_load._horizonkv_wrapped = True
        return _hkv_load

    patched_load = _wrap_load(mlx_utils.load)
    mlx_utils.load = patched_load
    mlx_lm.load = patched_load

    if hasattr(mlx_utils, "sharded_load") and not getattr(mlx_utils.sharded_load, "_horizonkv_wrapped", False):
        mlx_utils.sharded_load = _wrap_load(mlx_utils.sharded_load)

    return True


_chain_original_sitecustomize()
_install_horizonkv_hook()

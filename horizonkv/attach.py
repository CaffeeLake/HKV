"""Universal 1-line HorizonKV bolt-on (`horizonkv.attach`) across all MLX model families.

Auto-detects model architecture and bolts on zero-weight-copy O(1)-GPU + O(1)-Host-RAM
NVMe Direct-I/O attention + `model.make_cache()`:
  1. Qwen4-MoE (`qwen4_exp` / `qwen4_moe`): wraps QSAIndexer `full_attention` layers with
     `HorizonQwen4Attention` + `HorizonQwen4LayerCache`.
  2. Multi-Head Latent Attention (`deepseek_v2` / `deepseek_v3` / `kimi_k2`): wraps MLA
     layers with `HorizonMLAAttention` + `HorizonMLACache`.
  3. Standard GQA (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `gemma`, `phi3`, etc.):
     wraps full-attention GQA layers with `HorizonGQAAttention` + `HorizonGQACache`.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from horizonkv.gqa_cache import (
    HorizonGQAAttention,
    HorizonGQACache,
    extract_layer_inv_freq,
    infer_gqa_dims,
    is_standard_gqa_attention,
)
from horizonkv.mla import (
    HorizonMLAAttention,
    HorizonMLACache,
    is_mla_attention,
    load_mla_session,
    make_mla_horizonkv_cache,
    patch_mla_with_horizonkv,
    save_mla_session,
)
from palimpsest.mlx_x0.l4_archive import L4Config, select_l4_groups


def _get_model_layers(model: Any) -> list[nn.Module]:
    for obj in (
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ):
        if obj is not None:
            layers = getattr(obj, "layers", None)
            if layers is not None:
                return list(layers)
    return []


def _is_sliding_layer(layer: Any) -> bool:
    if getattr(layer, "use_sliding", False) or getattr(layer, "is_sliding", False):
        return True
    lt = getattr(layer, "layer_type", None)
    return lt in ("sliding_attention", "local_attention")


def _is_non_attention_layer(layer: Any) -> bool:
    lt = getattr(layer, "layer_type", None)
    if lt in ("linear_attention", "mamba", "ssm", "recurrent"):
        return True
    return getattr(layer, "self_attn", None) is None


def detect_architecture(model: Any) -> str:
    """Detect model attention family: `'qwen4'`, `'mla'`, `'gqa'`, or `'unknown'`."""
    layers = _get_model_layers(model)
    if not layers:
        return "unknown"

    # 1. Qwen4 hybrid linear + QSAIndexer full_attention
    for layer in layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            attn = getattr(layer, "self_attn", None)
            orig = getattr(attn, "_orig", attn)
            if orig is not None and hasattr(orig, "indexer"):
                return "qwen4"

    # 2. Multi-Head Latent Attention (DeepSeek-V2 / V3 / Kimi-K2)
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_mla_attention(attn):
            return "mla"

    # 3. Standard GQA / MHA Transformer
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_standard_gqa_attention(attn):
            return "gqa"

    return "unknown"


def _ensure_qwen4_cache_compat() -> None:
    """Add mlx_lm cache protocol properties onto HorizonQwen4LayerCache if absent."""
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    if not hasattr(HorizonQwen4LayerCache, "state"):
        def _get_state(self: Any) -> list[mx.array]:
            return [
                x
                for x in (self.hot_k, self.hot_v, self.kv_tail_k, self.kv_tail_v, self.idx_tail)
                if x is not None
            ]

        HorizonQwen4LayerCache.state = property(_get_state)
    if not hasattr(HorizonQwen4LayerCache, "nbytes"):
        HorizonQwen4LayerCache.nbytes = property(lambda self: self.gpu_kv_bytes())
    if not hasattr(HorizonQwen4LayerCache, "size"):
        HorizonQwen4LayerCache.size = lambda self: int(self.offset)
    if not hasattr(HorizonQwen4LayerCache, "empty"):
        HorizonQwen4LayerCache.empty = lambda self: self.offset == 0
    if not hasattr(HorizonQwen4LayerCache, "is_trimmable"):
        HorizonQwen4LayerCache.is_trimmable = lambda self: False


def _session_nvme_dir(base_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    if base_dir is None:
        return None
    return Path(base_dir) / f"hkv_{uuid.uuid4().hex[:8]}"


def _default_l4_mask(n_full: int, n_kv: int, l4_frac: float) -> list[list[bool]]:
    """Select `l4_frac` of `(layer, kv_group)` pairs centered on middle-to-upper retrieval depth."""
    if l4_frac <= 0.0 or n_full == 0:
        return [[False] * n_kv for _ in range(n_full)]
    if l4_frac >= 1.0:
        return [[True] * n_kv for _ in range(n_full)]
    total = n_full * n_kv
    n_keep = max(1, min(total, int(round(total * l4_frac))))
    # Rank layers by proximity to empirical retrieval depth (~55% depth)
    center = 0.55 * max(1, n_full - 1)
    pairs = sorted(
        ((abs(li - center), li, g) for li in range(n_full) for g in range(n_kv)),
        key=lambda t: (t[0], t[1], t[2]),
    )
    mask = [[False] * n_kv for _ in range(n_full)]
    for _, li, g in pairs[:n_keep]:
        mask[li][g] = True
    return mask


def attach(
    model: nn.Module,
    *,
    nvme_dir: Optional[Union[str, Path]] = None,
    hot_window: int = 512,
    l2_slots: int = 256,
    l4_frac: float = 0.50,
    refresh_interval: int = 16,
    head_profiles: Optional[Union[str, Path]] = None,
) -> nn.Module:
    """1-line universal HorizonKV bolt-on for any loaded MLX model.

    Auto-detects Qwen4-MoE, DeepSeek/Kimi MLA, or standard GQA (Llama/Qwen2/Qwen3/
    Qwen3-MoE/Mistral/Gemma/Phi3), wraps attention layers with zero weight copies, and
    overrides `model.make_cache` so standard `mlx_lm.generate`, `stream_generate`, and
    `mlx_lm.server` run in strictly O(1) GPU VRAM + O(1) Host RAM automatically.
    """
    family = detect_architecture(model)
    base_nvme = Path(nvme_dir) if nvme_dir is not None else None
    orig_make_cache = getattr(model, "_horizonkv_orig_make_cache", getattr(model, "make_cache", None))
    if not hasattr(model, "_horizonkv_orig_make_cache"):
        model._horizonkv_orig_make_cache = orig_make_cache

    if family == "qwen4":
        from palimpsest.mlx_x0.qwen4_hkv import (
            make_qwen4_horizonkv_cache,
            patch_qwen4_with_horizonkv,
        )

        _ensure_qwen4_cache_compat()
        patched = patch_qwen4_with_horizonkv(model)

        def _make_qwen4_cache() -> list[Any]:
            return make_qwen4_horizonkv_cache(
                model,
                disk_dir=_session_nvme_dir(base_nvme),
                hot_window=hot_window,
                refresh_interval=refresh_interval,
            )

        model.make_cache = _make_qwen4_cache
        model._horizonkv_info = {
            "family": "qwen4",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "refresh_interval": int(refresh_interval),
        }
        return model

    if family == "mla":
        patched = patch_mla_with_horizonkv(model)

        def _make_mla_cache() -> list[HorizonMLACache]:
            return make_mla_horizonkv_cache(
                model,
                disk_dir=_session_nvme_dir(base_nvme),
                hot_window=hot_window,
                refresh_interval=refresh_interval,
            )

        model.make_cache = _make_mla_cache
        model._horizonkv_info = {
            "family": "mla",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "refresh_interval": int(refresh_interval),
        }
        return model

    if family == "gqa":
        layers = _get_model_layers(model)
        full_layer_indices: list[int] = []
        layer_specs: list[Optional[tuple[int, int, int, Optional[mx.array]]]] = []

        patched = 0
        for li, layer in enumerate(layers):
            if _is_non_attention_layer(layer) or _is_sliding_layer(layer):
                layer_specs.append(None)
                continue
            attn = getattr(layer, "self_attn", None)
            if attn is not None and is_standard_gqa_attention(attn):
                if not isinstance(attn, HorizonGQAAttention):
                    layer.self_attn = HorizonGQAAttention(attn)
                n_q, n_kv, d_h = infer_gqa_dims(layer.self_attn)
                inv_freq = extract_layer_inv_freq(layer.self_attn, d_h)
                full_layer_indices.append(li)
                layer_specs.append((n_q, n_kv, d_h, inv_freq))
                patched += 1
            else:
                layer_specs.append(None)

        n_full = len(full_layer_indices)
        n_kv0 = layer_specs[full_layer_indices[0]][1] if n_full > 0 else 1

        # Build per-(full_layer, kv_group) L2 capacities and L4 enablement mask
        k_ep_grid: list[list[int]]
        l4_grid: list[list[bool]]
        if head_profiles is not None and n_full > 0:
            from palimpsest.compiler.allocate import compile_kv_group_allocation

            alloc = compile_kv_group_allocation(
                head_profiles_path=Path(head_profiles),
                n_kv=n_kv0,
                total_group_slots=max(n_full * n_kv0 * 16, n_full * n_kv0 * int(l2_slots)),
            )
            raw_grid = alloc["k_per_group"]
            if len(raw_grid) == n_full:
                k_ep_grid = raw_grid
            else:
                k_ep_grid = [[int(l2_slots)] * n_kv0 for _ in range(n_full)]
            l4_cfg = L4Config(enabled=(l4_frac > 0.0), top_group_frac=float(l4_frac))
            l4_grid = select_l4_groups(k_ep_grid, l4_cfg)
        else:
            k_ep_grid = [[int(l2_slots)] * (layer_specs[li][1] if layer_specs[li] else n_kv0) for li in full_layer_indices]
            l4_grid = _default_l4_mask(n_full, n_kv0, float(l4_frac))

        full_pos_map = {li: idx for idx, li in enumerate(full_layer_indices)}

        def _make_gqa_cache() -> list[Any]:
            sess_dir = _session_nvme_dir(base_nvme)
            fallback_caches = orig_make_cache() if callable(orig_make_cache) else None
            caches: list[Any] = []
            for li, spec in enumerate(layer_specs):
                if spec is None:
                    if fallback_caches is not None and li < len(fallback_caches):
                        caches.append(fallback_caches[li])
                    else:
                        from mlx_lm.models.cache import KVCache

                        caches.append(KVCache())
                    continue
                n_q, n_kv, d_h, inv_freq = spec
                fidx = full_pos_map[li]
                row_ep = k_ep_grid[fidx] if len(k_ep_grid[fidx]) == n_kv else [int(l2_slots)] * n_kv
                row_l4 = l4_grid[fidx] if len(l4_grid[fidx]) == n_kv else [l4_frac > 0.0] * n_kv
                caches.append(
                    HorizonGQACache(
                        n_q=n_q,
                        n_kv=n_kv,
                        head_dim=d_h,
                        layer_idx=li,
                        hot_window=hot_window,
                        k_ep=row_ep,
                        l4_mask=row_l4,
                        disk_dir=sess_dir,
                        refresh_interval=refresh_interval,
                        inv_freq=inv_freq,
                    )
                )
            return caches

        model.make_cache = _make_gqa_cache
        model._horizonkv_info = {
            "family": "gqa",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "l2_slots": int(l2_slots),
            "l4_frac": float(l4_frac),
            "refresh_interval": int(refresh_interval),
        }
        return model

    raise ValueError(
        f"Unsupported model architecture for horizonkv.attach(): could not detect Qwen4, MLA, or GQA layers on {type(model).__name__}"
    )


def cache_stats(caches: list[Any]) -> dict[str, Any]:
    """Honest byte breakdown across ALL HorizonKV cache families (Qwen4, MLA, GQA, hybrid)."""
    gpu_kv = 0
    other_gpu = 0
    l4_host = 0
    l4_disk = 0
    max_offset = 0
    n_horizon = 0

    for c in caches:
        if c is None:
            continue
        off = getattr(c, "offset", None)
        if isinstance(off, int) and off > max_offset:
            max_offset = off

        if hasattr(c, "gpu_kv_bytes") and hasattr(c, "host_bytes") and hasattr(c, "disk_bytes"):
            n_horizon += 1
            gpu_kv += int(c.gpu_kv_bytes())
            l4_host += int(c.host_bytes())
            l4_disk += int(c.disk_bytes())
        elif hasattr(c, "nbytes"):
            try:
                other_gpu += int(c.nbytes)
            except Exception:
                pass
        elif hasattr(c, "cache") and isinstance(c.cache, (list, tuple)):
            for x in c.cache:
                if hasattr(x, "nbytes"):
                    other_gpu += int(x.nbytes)

    mib = float(1024**2)
    return {
        "gpu_kv_mib": round(gpu_kv / mib, 4),
        "other_gpu_mib": round(other_gpu / mib, 4),
        "total_gpu_mib": round((gpu_kv + other_gpu) / mib, 4),
        "l4_host_mib": round(l4_host / mib, 4),
        "l4_nvme_mib": round(l4_disk / mib, 4),
        "gpu_kv_bytes": gpu_kv,
        "l4_host_bytes": l4_host,
        "l4_nvme_bytes": l4_disk,
        "offset": max_offset,
        "n_layers": len(caches),
        "n_horizon_layers": n_horizon,
    }


def close_cache(caches: list[Any]) -> None:
    """Close and clean up NVMe Direct-I/O file descriptors across any HorizonKV cache list."""
    if not caches:
        return
    for c in caches:
        if c is None:
            continue
        if hasattr(c, "close") and callable(c.close):
            c.close()
        elif hasattr(c, "close_l4") and callable(c.close_l4):
            c.close_l4()


def save_session(caches: list[Any], session_dir: Union[str, Path]) -> Path:
    """Persist a disk-backed HorizonKV session (Qwen4 or DeepSeek MLA) for zero-prefill cold resume."""
    sdir = Path(session_dir)
    if any(isinstance(c, HorizonMLACache) for c in caches):
        return save_mla_session(caches, sdir)
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, save_qwen4_session

    if any(isinstance(c, HorizonQwen4LayerCache) for c in caches):
        return save_qwen4_session(caches, sdir)
    raise ValueError("save_session currently supports disk-backed Qwen4 and DeepSeek MLA caches (plus horizonkv.torch_mla.HorizonTorchMLACache.save_session).")


def load_session(session_dir: Union[str, Path], refresh_interval: Optional[int] = None) -> list[Any]:
    """Re-open a persisted HorizonKV NVMe L4 session (auto-detects Qwen4 vs DeepSeek MLA)."""
    import json

    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text())
    if meta.get("family") == "mla" or any(lm.get("type") == "hkv_mla" for lm in meta.get("layers", [])):
        return load_mla_session(sdir, refresh_interval=refresh_interval)
    from palimpsest.mlx_x0.qwen4_hkv import load_qwen4_session

    return load_qwen4_session(sdir, refresh_interval=32 if refresh_interval is None else int(refresh_interval))

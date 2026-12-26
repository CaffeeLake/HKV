"""HorizonKV: Constant-VRAM & Constant-Host-RAM attention for frozen Transformers, MoEs, and MLAs."""

__version__ = "0.2.0"

try:
    from horizonkv.attach import (
        attach,
        cache_stats,
        close_cache,
        detect_architecture,
        load_session,
        save_session,
    )
    from horizonkv.gqa_cache import HorizonGQAAttention, HorizonGQACache
    from horizonkv.mla import (
        HorizonMLAAttention,
        HorizonMLACache,
        load_mla_session,
        mla_absorbed_attention,
        patch_mla_with_horizonkv,
        prefill_mla_layerwise_l4,
        save_mla_session,
    )
    _HAS_MLX = True
except ImportError:
    _HAS_MLX = False

__all__ = [
    "__version__",
    "attach",
    "cache_stats",
    "close_cache",
    "detect_architecture",
    "save_session",
    "load_session",
    "save_mla_session",
    "load_mla_session",
    "prefill_mla_layerwise_l4",
    "HorizonMLACache",
    "HorizonMLAAttention",
    "HorizonGQACache",
    "HorizonGQAAttention",
    "mla_absorbed_attention",
    "patch_mla_with_horizonkv",
]

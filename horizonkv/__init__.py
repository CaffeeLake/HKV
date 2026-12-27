"""HorizonKV: O(1)-VRAM & O(1)-Host-RAM attention with O(T) NVMe Direct-I/O L4 for frozen Transformers, MoEs, and MLAs."""

__version__ = "0.4.1"

from horizonkv.crypto import (
    L4_ENCRYPTION_SCHEME,
    L4CryptoUnavailableError,
    L4IntegrityError,
    L4LayerCipher,
    L4SessionCipher,
    L4ShreddedError,
    generate_l4_key,
    key_from_env,
    normalize_l4_key,
)
from horizonkv.native import native_available, native_info
from horizonkv.qbox import ClusteredBallBoxIndex, build_clustered_ball_box_index

__all__: list[str] = [
    "__version__",
    "L4_ENCRYPTION_SCHEME",
    "L4SessionCipher",
    "L4LayerCipher",
    "L4IntegrityError",
    "L4ShreddedError",
    "L4CryptoUnavailableError",
    "generate_l4_key",
    "normalize_l4_key",
    "key_from_env",
    "native_available",
    "native_info",
    "ClusteredBallBoxIndex",
    "build_clustered_ball_box_index",
]

try:
    from horizonkv.attach import (
        attach,
        cache_stats,
        close_cache,
        detect_architecture,
        load_session,
        save_session,
    )
    from horizonkv.gqa_cache import (
        HorizonGQAAttention,
        HorizonGQACache,
        load_gqa_session,
        save_gqa_session,
    )
    from horizonkv.mla import (
        HorizonMLAAttention,
        HorizonMLACache,
        load_mla_session,
        mla_absorbed_attention,
        patch_mla_with_horizonkv,
        prefill_mla_layerwise_l4,
        save_mla_session,
    )
    from palimpsest.mlx_x0.qwen4_hkv import register_qwen4_mlx as register_qwen4
    # Auto-register Qwen4 model aliases (qwen4_moe / qwen4_moe_text -> qwen4_exp) when mlx_lm is present
    # so the documented Python quickstart (`import horizonkv; from mlx_lm import load; load(...)`) works directly.
    try:
        register_qwen4()
    except Exception:
        pass
    _HAS_MLX = True
    __all__.extend([
        "attach",
        "cache_stats",
        "close_cache",
        "detect_architecture",
        "register_qwen4",
        "save_session",
        "load_session",
        "save_gqa_session",
        "load_gqa_session",
        "save_mla_session",
        "load_mla_session",
        "prefill_mla_layerwise_l4",
        "HorizonMLACache",
        "HorizonMLAAttention",
        "HorizonGQACache",
        "HorizonGQAAttention",
        "mla_absorbed_attention",
        "patch_mla_with_horizonkv",
    ])
except ImportError:
    _HAS_MLX = False

try:
    from horizonkv.torch_mla import (
        TorchHorizonMLAAttention,
        TorchHorizonMLACache,
        TorchHorizonMLASession,
        is_hf_deepseek_mla,
        torch_mla_absorbed_attention,
        wrap_hf_deepseek_mla,
    )
    _HAS_TORCH_MLA = True
    __all__.extend([
        "TorchHorizonMLACache",
        "TorchHorizonMLASession",
        "TorchHorizonMLAAttention",
        "torch_mla_absorbed_attention",
        "is_hf_deepseek_mla",
        "wrap_hf_deepseek_mla",
    ])
except ImportError:
    _HAS_TORCH_MLA = False

try:
    from horizonkv.vllm_connector import (
        HorizonConnectorMetadata,
        HorizonKVConnector,
        HorizonKVConnectorConfig,
        SessionRegistry,
    )
    _HAS_VLLM_CONNECTOR = True
    __all__.extend([
        "HorizonKVConnector",
        "HorizonKVConnectorConfig",
        "HorizonConnectorMetadata",
        "SessionRegistry",
    ])
except ImportError:
    _HAS_VLLM_CONNECTOR = False

_HAS_TORCH = _HAS_TORCH_MLA or _HAS_VLLM_CONNECTOR

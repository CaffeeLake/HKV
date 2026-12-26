"""Pure-CPU PyTorch unit tests for `horizonkv.torch_mla` (DeepSeek MLA persistent NVMe adapter)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import DeepseekV2Config, DeepseekV3Config, DeepseekV3Model
from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2RotaryEmbedding,
)
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3RotaryEmbedding,
)

from horizonkv.torch_mla import (
    TorchHorizonMLAAttention,
    TorchHorizonMLACache,
    TorchHorizonMLASession,
    torch_mla_absorbed_attention,
    wrap_hf_deepseek_mla,
)


def _tiny_v3_config(*, rope_interleave: bool = True, q_lora_rank: int | None = 64) -> DeepseekV3Config:
    return DeepseekV3Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=2,
        rope_interleave=rope_interleave,
        _attn_implementation="eager",
    )


def _tiny_v2_config(*, q_lora_rank: int | None = 64) -> DeepseekV2Config:
    return DeepseekV2Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=2,
        _attn_implementation="eager",
    )


def _make_causal_4d_mask(seq_len: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask[None, None, :, :]


# ---------------------------------------------------------------------------
# 1. Exact fp32 absorbed-MLA parity vs dense reference MLA attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rope_interleave", [False, True])
def test_absorbed_mla_exact_fp32_parity_vs_dense_deepseek_v3(
    tmp_path: Path, rope_interleave: bool
):
    """Verify absorbed-MLA matches HF DeepseekV3Attention dense reference (hot exact + int8-L4 < 2e-2)."""
    torch.manual_seed(42)
    cfg = _tiny_v3_config(rope_interleave=rope_interleave, q_lora_rank=64)
    ref_attn = DeepseekV3Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV3RotaryEmbedding(cfg)

    T = 160
    x = torch.randn((1, T, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(x, pos_ids)
    causal_mask = _make_causal_4d_mask(T, dtype=torch.float32)

    with torch.no_grad():
        ref_out, _ = ref_attn(
            hidden_states=x,
            position_embeddings=(cos, sin),
            attention_mask=causal_mask,
        )

    # Case A: All-hot fp32 absorbed MLA (zero eviction -> exact algebraic identity!)
    cache_hot = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=16,
        hot_window=256,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
    )
    wrapped_hot = TorchHorizonMLAAttention(ref_attn, layer_cache=cache_hot, l4_query_max_len=0)
    with torch.no_grad():
        # Stream in two chunks (prefill 128 + decode 32) to verify cached causal parity
        out1, _ = wrapped_hot(x[:, :128], position_embeddings=(cos[:, :128], sin[:, :128]))
        out2, _ = wrapped_hot(x[:, 128:], position_embeddings=(cos[:, 128:], sin[:, 128:]))
        hot_out = torch.cat([out1, out2], dim=1)
    max_err_hot = float((hot_out - ref_out).abs().max().item())
    assert max_err_hot < 1e-4, f"All-hot fp32 absorbed MLA parity error too high: {max_err_hot}"

    # Case B: Cold NVMe int8 L4 eviction + full cold retrieval (max_err < 2e-2 vs dense fp32!)
    cache_nvme = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / f"v3_interleave_{int(rope_interleave)}",
        box_block_size=16,
        top_tokens=256,
        k_per_query=256,
        max_l4_tokens=256,
        refresh_interval=1,
    )
    wrapped_nvme = TorchHorizonMLAAttention(ref_attn, layer_cache=cache_nvme, l4_query_max_len=0)
    try:
        with torch.no_grad():
            chunks = []
            # Stream in 32-token chunks so 112 tokens spill into packed B=16 int8 NVMe blocks
            for s0 in range(0, T, 32):
                s1 = min(s0 + 32, T)
                o, _ = wrapped_nvme(x[:, s0:s1], position_embeddings=(cos[:, s0:s1], sin[:, s0:s1]))
                chunks.append(o)
            nvme_out = torch.cat(chunks, dim=1)
        assert cache_nvme.n_cold == T - 16 - 32
        assert cache_nvme.n_blocks == (T - 16 - 32) // 16
        max_err_nvme = float((nvme_out - ref_out).abs().max().item())
        assert max_err_nvme < 2e-2, f"NVMe int8 L4 parity error exceeded 2e-2: {max_err_nvme}"
    finally:
        cache_nvme.close()


def test_absorbed_mla_parity_deepseek_v2_complex_rope():
    """Verify exact absorbed-MLA parity on HF DeepseekV2Attention (complex freqs_cis RoPE + no q_lora)."""
    torch.manual_seed(7)
    cfg = _tiny_v2_config(q_lora_rank=None)
    ref_attn = DeepseekV2Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV2RotaryEmbedding(cfg)

    T = 64
    x = torch.randn((1, T, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
    freqs_cis = rotary(x, pos_ids)
    causal_mask = _make_causal_4d_mask(T, dtype=torch.float32)

    with torch.no_grad():
        ref_out, _ = ref_attn(
            hidden_states=x,
            attention_mask=causal_mask,
            position_embeddings=freqs_cis,
        )

    cache = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=8,
        hot_window=128,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
    )
    wrapped = TorchHorizonMLAAttention(ref_attn, layer_cache=cache, l4_query_max_len=0)
    with torch.no_grad():
        o1, _ = wrapped(x[:, :40], position_embeddings=freqs_cis[:, :40])
        o2, _ = wrapped(x[:, 40:], position_embeddings=freqs_cis[:, 40:])
        got_out = torch.cat([o1, o2], dim=1)

    max_err = float((got_out - ref_out).abs().max().item())
    assert max_err < 1e-4, f"DeepseekV2Attention absorbed parity error: {max_err}"


# ---------------------------------------------------------------------------
# 2. Exact B=16 Box-Bound Upper Bound Mathematical Invariant
# ---------------------------------------------------------------------------


def test_box_bound_zero_underestimation_invariant(tmp_path: Path):
    """Prove UB(q, b) >= max_{t in b} score_int8(q, t) for 100% of (query, block) pairs."""
    torch.manual_seed(123)
    d_c, d_pe, B = 64, 16, 16
    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "ub_test",
        box_block_size=B,
    )
    try:
        # 560 tokens -> 16 sink + 32 hot + 512 cold (= 32 full B=16 blocks)
        c_all = torch.randn((560, d_c), dtype=torch.float32) * 3.0
        pe_all = torch.randn((560, d_pe), dtype=torch.float32) * 5.0
        cache.update(c_all, pe_all)
        assert cache.n_blocks == 32

        q_abs = torch.randn((12, d_c), dtype=torch.float32)
        q_pe = torch.randn((12, d_pe), dtype=torch.float32)
        ub = cache.compute_box_upper_bounds(q_abs, q_pe)  # (12, 32)

        # Read back exact int8 dequantized tokens from disk and compute true block maxima
        blks, _ = cache._read_blocks_disk(np.arange(cache.n_blocks, dtype=np.int32))
        c_hat = torch.from_numpy(
            blks["c"].astype(np.float32) * blks["cs"].astype(np.float32)[:, :, None]
        )  # (32, 16, d_c)
        pe_hat = torch.from_numpy(
            blks["pe"].astype(np.float32) * blks["ps"].astype(np.float32)[:, :, None]
        )  # (32, 16, d_pe)
        true_scores = (
            torch.einsum("qd,btd->qbt", q_abs, c_hat) + torch.einsum("qp,btp->qbt", q_pe, pe_hat)
        )
        true_max = true_scores.amax(dim=-1).numpy()  # (12, 32)

        slack = ub - true_max
        assert float(slack.min()) >= -1e-4, f"Box bound underestimated true max by {-slack.min():.6f}!"
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# 3. Planted Needles + Cross-Block [-1..+4] Span Retrieval over 4,096+ Tokens
#    with host_bytes() < 8 KiB and O(1) GPU KV VRAM
# ---------------------------------------------------------------------------


def test_planted_needles_and_cross_block_span_4096_nvme(tmp_path: Path):
    """Stream 4,096 tokens to NVMe Direct-I/O, assert host_bytes() < 8 KiB, O(1) VRAM,
    strict tier disjointness, and exact multi-needle + cross-block [-1..+4] retrieval."""
    torch.manual_seed(99)
    T = 4096
    d_c, d_pe = 128, 32
    sink, hot_window, B = 16, 512, 16
    H = 8

    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=tmp_path / "l4_4096",
        box_block_size=B,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        expand_lo=-1,
        expand_hi=4,
        max_l4_tokens=512,
        refresh_interval=1,
    )
    try:
        gpu_bytes_init = cache.gpu_kv_bytes()

        # Plant 4 needles across deep cold positions, deliberately hitting BOTH block boundaries:
        #   - cold_idx % 16 == 15 -> [+1..+4] crosses forward into next block!
        #   - cold_idx % 16 == 0  -> [-1] crosses backward into previous block!
        needle_positions = [
            sink + 15 * B + 15,   # pos 271 (last slot of block 15 -> +1..+4 in block 16)
            sink + 80 * B + 0,    # pos 1296 (first slot of block 80 -> -1 in block 79)
            sink + 145 * B + 15,  # pos 2351 (last slot of block 145 -> +1..+4 in block 146)
            sink + 210 * B + 14,  # pos 3390 (second-to-last slot of block 210 -> +2..+4 in block 211)
        ]

        needle_c = F.normalize(torch.randn((len(needle_positions), d_c)), dim=-1) * math.sqrt(d_c)
        needle_pe = F.normalize(torch.randn((len(needle_positions), d_pe)), dim=-1) * math.sqrt(d_pe)

        # Build realistic Gaussian background latents + planted needles & stream in 512-tok chunks
        c_stream = torch.randn((T, d_c), dtype=torch.float32)
        pe_stream = torch.randn((T, d_pe), dtype=torch.float32)
        for ni, pos in enumerate(needle_positions):
            c_stream[pos] = needle_c[ni] * 1.5
            pe_stream[pos] = needle_pe[ni] * 1.5

        for s0 in range(0, T, 512):
            cache.update(c_stream[s0 : s0 + 512], pe_stream[s0 : s0 + 512])
            assert cache.gpu_kv_bytes() == gpu_bytes_init  # strictly O(1) GPU KV VRAM!

        assert cache.offset == T
        assert cache.n_cold == T - sink - hot_window  # 3568 (exact multiple of 16!)
        assert cache.host_bytes() < 8 * 1024, f"host_bytes() must be < 8 KiB, got {cache.host_bytes()}"
        assert cache.host_bytes() == 0  # exact B=16 alignment -> literally 0 B host RAM!
        assert cache.disk_bytes() > 0

        # Verify 100% mathematical tier disjointness across L0, L1_hot, and L4
        tiers = cache.all_tier_positions()
        assert len(tiers["L0"] & tiers["L1_hot"]) == 0
        assert len(tiers["L0"] & tiers["L4"]) == 0
        assert len(tiers["L1_hot"] & tiers["L4"]) == 0
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(T))

        # Query each needle with multi-head queries (head 0 = needle, heads 1..7 = random)
        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        for ni, pos in enumerate(needle_positions):
            q_abs = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
            q_pe = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
            q_abs[0, 0] = needle_c[ni]
            q_pe[0, 0] = needle_pe[ni]

            K_c, K_pe, K_pos = cache.fetch_active_latents(
                q_abs.to(torch.bfloat16),
                q_pe.to(torch.bfloat16),
                query_l4=True,
                return_positions=True,
            )
            pos_set = set(K_pos.tolist())
            expected_span = set(range(pos - 1, pos + 5))
            assert pos in pos_set, f"Needle {ni} at pos {pos} missed!"
            assert expected_span.issubset(pos_set), (
                f"Cross-block [-1..+4] span {sorted(expected_span)} incomplete for pos {pos}; "
                f"missing {sorted(expected_span - pos_set)}"
            )
            assert cache.last_query_stats["prune_ratio"] > 0.25
            assert cache.last_query_stats["pcie_kv_int8_bytes"] < 256 * 1024

            out = torch_mla_absorbed_attention(
                q_abs.to(torch.bfloat16),
                q_pe.to(torch.bfloat16),
                K_c,
                K_pe,
                scale=attn_scale,
            )
            cos = float(
                F.cosine_similarity(out[0, 0].float().unsqueeze(0), needle_c[ni].unsqueeze(0)).item()
            )
            assert cos > 0.99, f"Needle {ni} absorbed attention cosine too low: {cos}"
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# 4. Persistent save_session() -> close() -> load_session() Cold NVMe Resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("total_tokens", [4096, 4105])  # exact B=16 multiple AND non-multiple with tail!
def test_persistent_single_layer_save_close_load_cold_resume(tmp_path: Path, total_tokens: int):
    """Verify TorchHorizonMLACache save_session -> close -> load_session resumes from cold NVMe
    with zero re-prefill, preserves files on close, and retrieves exact planted needles."""
    torch.manual_seed(314)
    d_c, d_pe = 128, 32
    sink, hot_window, B = 16, 512, 16
    session_dir = tmp_path / f"persist_single_{total_tokens}"

    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=session_dir / "layer_000",
        box_block_size=B,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        refresh_interval=1,
        unlink_on_close=True,  # save_session must flip this to False for in-place persistence!
    )

    needle_positions = [sink + 20 * B + 15, sink + 120 * B + 15, sink + 200 * B + 7]
    needle_c = F.normalize(torch.randn((len(needle_positions), d_c)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((len(needle_positions), d_pe)), dim=-1) * math.sqrt(d_pe)

    c_stream = torch.randn((total_tokens, d_c), dtype=torch.float32)
    pe_stream = torch.randn((total_tokens, d_pe), dtype=torch.float32)
    for ni, pos in enumerate(needle_positions):
        c_stream[pos] = needle_c[ni] * 1.5
        pe_stream[pos] = needle_pe[ni] * 1.5

    for s0 in range(0, total_tokens, 512):
        cache.update(c_stream[s0 : s0 + 512], pe_stream[s0 : s0 + 512])

    expected_disk = cache.disk_bytes()
    expected_gpu = cache.gpu_kv_bytes()
    expected_n_cold = cache.n_cold

    # Persist, close completely, and verify NVMe files survive close!
    cache.save_session(session_dir)
    cache.close()
    assert (session_dir / "session_meta.json").exists()
    assert (session_dir / "hot_state.pt").exists()
    assert (session_dir / "layer_000.mla.blk").exists()
    assert (session_dir / "layer_000.mla.box").exists()

    # Cold resume from NVMe with zero re-prefill
    resumed = TorchHorizonMLACache.load_session(session_dir, device="cpu", dtype=torch.bfloat16)
    try:
        assert resumed.offset == total_tokens
        assert resumed.n_cold == expected_n_cold
        assert resumed.disk_bytes() == expected_disk
        assert resumed.gpu_kv_bytes() == expected_gpu
        assert resumed.host_bytes() < 8 * 1024

        # Retrieve every planted needle + [-1..+4] cross-block span directly from cold NVMe!
        for ni, pos in enumerate(needle_positions):
            q_abs = needle_c[ni].view(1, 1, d_c).to(torch.bfloat16)
            q_pe = needle_pe[ni].view(1, 1, d_pe).to(torch.bfloat16)
            _, _, K_pos = resumed.fetch_active_latents(q_abs, q_pe, query_l4=True, return_positions=True)
            pos_set = set(K_pos.tolist())
            assert set(range(pos - 1, pos + 5)).issubset(pos_set)

        # Continue appending new decode tokens after cold resume without corruption
        extra_c = torch.randn((24, d_c), dtype=torch.bfloat16)
        extra_pe = torch.randn((24, d_pe), dtype=torch.bfloat16)
        resumed.update(extra_c, extra_pe)
        assert resumed.offset == total_tokens + 24
        tiers = resumed.all_tier_positions()
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(total_tokens + 24))
    finally:
        resumed.close()
        # Files must still exist after resumed.close() since unlink_on_close=False by default!
        assert (session_dir / "layer_000.mla.blk").exists()


def test_ram_mode_saves_to_persistent_nvme_and_resumes(tmp_path: Path):
    """Verify optional Host RAM mode (`disk_path=None`) retrieves needles and exports cleanly to NVMe."""
    torch.manual_seed(55)
    d_c, d_pe = 64, 16
    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
        pin_memory=True,
        k_per_query=8,
        top_tokens=32,
        refresh_interval=1,
    )
    T = 600
    pos = 215
    c_stream = torch.randn((T, d_c))
    pe_stream = torch.randn((T, d_pe))
    nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_stream[pos] = nc * 1.8
    pe_stream[pos] = np_ * 1.8
    cache.update(c_stream, pe_stream)
    assert cache.disk_bytes() == 0
    assert cache.host_bytes() == cache.n_cold * (d_c + d_pe + 8)

    sdir = tmp_path / "ram_exported"
    cache.save_session(sdir)
    cache.close()

    resumed = TorchHorizonMLACache.load_session(sdir, device="cpu")
    try:
        assert resumed.is_disk
        assert resumed.host_bytes() < 8 * 1024
        _, _, K_pos = resumed.fetch_active_latents(
            nc.view(1, 1, d_c), np_.view(1, 1, d_pe), query_l4=True, return_positions=True
        )
        assert set(range(pos - 1, pos + 5)).issubset(set(K_pos.tolist()))
    finally:
        resumed.close()


# ---------------------------------------------------------------------------
# 5. End-to-End HuggingFace DeepseekV3Model `wrap_hf_deepseek_mla` + Session Resume
# ---------------------------------------------------------------------------


def test_wrap_hf_deepseek_mla_end_to_end_and_session_resume(tmp_path: Path):
    """Wrap a real 2-layer HF DeepseekV3Model, prefill, persist session, close, cold-resume
    into a fresh model instance, and verify exact next-token hidden-state continuity."""
    torch.manual_seed(2026)
    cfg = _tiny_v3_config(rope_interleave=True, q_lora_rank=64)
    model_a = DeepseekV3Model(cfg).eval()
    model_b = copy.deepcopy(model_a).eval()

    sdir = tmp_path / "hf_v3_session"
    sess_a = wrap_hf_deepseek_mla(
        model_a,
        session_dir=sdir,
        sink=8,
        hot_window=16,
        dtype=torch.float32,
        box_block_size=16,
        top_tokens=128,
        k_per_query=128,
        max_l4_tokens=256,
        refresh_interval=1,
        l4_query_max_len=0,
    )

    ids = torch.randint(0, cfg.vocab_size, (1, 96), dtype=torch.long)
    next_tok = torch.randint(0, cfg.vocab_size, (1, 1), dtype=torch.long)

    with torch.no_grad():
        # Prefill 96 tokens in 32-token chunks -> 72 tokens spilled to NVMe per layer
        for s0 in range(0, 96, 32):
            _ = model_a(ids[:, s0 : s0 + 32], cache=sess_a, use_cache=True)
        assert sess_a.get_seq_length() == 96
        assert all(layer.n_cold == 72 for layer in sess_a)
        assert sess_a.host_bytes() < 8 * 1024

        # Persist session at t=96 BEFORE decoding next_tok
        sess_a.save_session(sdir)

        # Decode next_tok live on model_a
        live_out = model_a(next_tok, cache=sess_a, use_cache=True).last_hidden_state

    sess_a.close()

    # Cold-resume the exact saved t=96 session into fresh model_b with ZERO re-prefill!
    sess_b = wrap_hf_deepseek_mla(
        model_b,
        session_dir=sdir,
        dtype=torch.float32,
        refresh_interval=1,
        l4_query_max_len=0,
        resume=True,
    )
    try:
        assert sess_b.get_seq_length() == 96
        with torch.no_grad():
            resumed_out = model_b(next_tok, cache=sess_b, use_cache=True).last_hidden_state
        max_diff = float((resumed_out - live_out).abs().max().item())
        assert max_diff < 1e-5, f"Cold-resumed HF DeepseekV3Model diverged from live decode: {max_diff}"
    finally:
        sess_b.close()

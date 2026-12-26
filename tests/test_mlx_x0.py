"""Unit tests for the fused MLX Metal kernels and O(1)-memory X0 engine."""

from __future__ import annotations

import numpy as np
import pytest
import torch

mlx = pytest.importorskip("mlx.core")

from palimpsest.mlx_x0.engine import X0Config, X0LayerParams, X0LayerState
from palimpsest.mlx_x0.kernels import gated_delta_adm_metal, gated_delta_scan_metal
from palimpsest.operators.fitting import GatedDeltaFitter


def test_metal_gated_delta_read_and_adm_parity():
    torch.manual_seed(42)
    B, G, N_REP, T, DK, DV = 1, 2, 6, 192, 128, 128
    fitter = GatedDeltaFitter(G * N_REP, G, DK, device=torch.device("cpu"))
    k_raw = torch.randn(B, G, T, DK)
    q_raw = torch.randn(B, G * N_REP, T, DK)
    v = torch.randn(B, G, T, DV)
    S0 = torch.randn(B, G, DK, DV) * 0.05

    with torch.no_grad():
        pk, pq = fitter.features(k_raw, q_raw)
        ga, be = fitter.gates(k_raw)
        out_pt, S_pt = fitter.scan(S0.clone(), pk, pq, v, ga, be, torch.ones(B, T))
        S_a = S0[0].clone()
        errs = []
        for t in range(T):
            pred = torch.bmm(pk[0, :, t].unsqueeze(1), S_a).squeeze(1)
            err = v[0, :, t] - pred
            errs.append(err)
            S_a = ga[0, :, t].unsqueeze(2) * S_a + (be[0, :, t].unsqueeze(1) * pk[0, :, t]).unsqueeze(2) * err.unsqueeze(1)
        errs_pt = torch.stack(errs, dim=1)

    out_mx, S_mx = gated_delta_scan_metal(
        mlx.array(S0[0].numpy()),
        mlx.array(pk[0].numpy()),
        mlx.array(pq[0].reshape(G, N_REP, T, DK).numpy()),
        mlx.array(v[0].numpy()),
        mlx.array(ga[0].numpy()),
        mlx.array(be[0].numpy()),
    )
    err_mx, S_adm_mx = gated_delta_adm_metal(
        mlx.array(S0[0].numpy()),
        mlx.array(pk[0].numpy()),
        mlx.array(v[0].numpy()),
        mlx.array(ga[0].numpy()),
        mlx.array(be[0].numpy()),
    )
    mlx.eval(out_mx, S_mx, err_mx, S_adm_mx)

    out_scaled = np.array(out_mx).reshape(1, G * N_REP, T, DV) * fitter.gain.detach().numpy()[None, :, None, :]
    assert float(np.max(np.abs(out_scaled - out_pt.numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(S_mx) - S_pt[0].numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(err_mx) - errs_pt.numpy()))) < 1e-4
    assert float(np.max(np.abs(np.array(S_adm_mx) - S_a.numpy()))) < 1e-4


def test_x0_layer_state_bounded_and_disjoint():
    rng = np.random.default_rng(7)
    G, H, D = 2, 12, 128
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g,
        r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.ones((H, D), dtype=mlx.float32),
        a_wk=eye_g,
        a_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        a_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        a_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        a_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
    )
    cfg = X0Config(w_per_layer=[32], k_ep_per_layer=[24], k_hh_per_layer=[24], nov_mode="kept")
    st = X0LayerState(params, H, G, D, W=32, K_ep=24, K_hh=24, cfg=cfg)
    bytes_init = st.state_bytes()

    # Stream 4 chunks of 64 tokens (256 tokens >> W + K_ep + K_hh)
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, st.ep_pos, st.hh_pos, st.ring_pos)
        assert out.shape == (H, 64, D)
        assert not bool(mlx.any(mlx.isnan(out)).item())

    # Single-token decode step
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    out1 = st.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(out1)
    assert out1.shape == (H, 1, D)
    assert st.t == 257
    assert st.state_bytes() == bytes_init  # strictly O(1) constant state bytes!

    # Verify strict disjointness: no position in both ep_pos and hh_pos, none in sinks (<4), none in ring
    ring_set = set(np.array(st.ring_pos).tolist())
    for g in range(G):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        hh_set = {int(p) for p in np.array(st.hh_pos[g]).tolist() if p >= 0}
        assert len(ep_set & hh_set) == 0
        assert len(ep_set & ring_set) == 0
        assert len(hh_set & ring_set) == 0
        assert all(p >= 4 for p in ep_set | hh_set)


def test_metal_gated_delta_vjp_parity():
    from palimpsest.mlx_x0.kernels import gated_delta_scan_diff

    torch.manual_seed(11)
    BG, N_REP, T, D = 2, 4, 48, 128
    S0_t = torch.randn(BG, D, D, requires_grad=True)
    pk_t = torch.nn.functional.normalize(torch.randn(BG, T, D), dim=-1).detach().requires_grad_(True)
    pq_t = torch.nn.functional.normalize(torch.randn(BG, N_REP, T, D), dim=-1).detach().requires_grad_(True)
    v_t = torch.randn(BG, T, D, requires_grad=True)
    ga_t = torch.sigmoid(torch.randn(BG, T, D) + 2.0).detach().requires_grad_(True)
    be_t = (2.0 * torch.sigmoid(torch.randn(BG, T))).detach().requires_grad_(True)

    S = S0_t
    outs = []
    for t in range(T):
        pred = torch.bmm(pk_t[:, t : t + 1, :], S).squeeze(1)
        err = v_t[:, t, :] - pred
        S = ga_t[:, t, :].unsqueeze(2) * S + (be_t[:, t].unsqueeze(1) * pk_t[:, t, :]).unsqueeze(2) * err.unsqueeze(1)
        outs.append(torch.matmul(pq_t[:, :, t, :], S))
    out_t = torch.stack(outs, dim=2)
    loss_t = (out_t * out_t).sum() * 0.5 + (S * S).sum() * 0.25
    loss_t.backward()

    def loss_mx(S0, pk, pq, v, ga, be):
        out, Sf = gated_delta_scan_diff(S0, pk, pq, v, ga, be)
        return 0.5 * mlx.sum(out * out) + 0.25 * mlx.sum(Sf * Sf)

    vg = mlx.value_and_grad(loss_mx, argnums=(0, 1, 2, 3, 4, 5))
    val_mx, grads_mx = vg(
        mlx.array(S0_t.detach().numpy()),
        mlx.array(pk_t.detach().numpy()),
        mlx.array(pq_t.detach().numpy()),
        mlx.array(v_t.detach().numpy()),
        mlx.array(ga_t.detach().numpy()),
        mlx.array(be_t.detach().numpy()),
    )
    mlx.eval(val_mx, *grads_mx)

    assert abs(float(val_mx.item()) - float(loss_t.item())) / max(1.0, abs(float(loss_t.item()))) < 1e-4
    ref_grads = [S0_t.grad, pk_t.grad, pq_t.grad, v_t.grad, ga_t.grad, be_t.grad]
    for g_mx, g_pt in zip(grads_mx, ref_grads):
        a, b = np.array(g_mx), g_pt.numpy()
        rel = float(np.linalg.norm(a - b) / max(1e-6, np.linalg.norm(b)))
        assert rel < 5e-3


def test_x2_per_group_int8_zero_state_v2_gate_and_sparse_l3():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate

    rng = np.random.default_rng(19)
    G, H, D = 4, 28, 128
    in_dim = 4 * D + FEAT_SCALARS
    hid = 32
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, hid)).astype(np.float32)),
        b1=mlx.zeros((G, hid), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, hid)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0,  # sparse L3 disabled on this layer
        adm_gate=gate,
    )
    k_ep = [128, 32, 64, 16]
    k_hh = [16, 8, 8, 8]
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=True, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg)
    assert not st.use_delta
    assert st.S.size == 0 and st.S_adm.size == 0
    bytes_init = st.state_bytes()

    # Stream chunks larger than W (C=96 > W=32) to test zero-blind-spot prefill + v2 gate exit
    for _ in range(3):
        q = mlx.array(rng.standard_normal((H, 96, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 96, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 96, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, *st.eval_tensors())
        assert out.shape == (H, 96, D)
        assert not bool(mlx.any(mlx.isnan(out)).item())

    assert st.t == 288
    assert st.state_bytes() == bytes_init
    ring_set = set(np.array(st.ring_pos).tolist())
    for g in range(G):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        hh_set = {int(p) for p in np.array(st.hh_pos[g]).tolist() if p >= 0}
        assert len(ep_set) == k_ep[g]
        assert len(ep_set & hh_set) == 0
        assert len(ep_set & ring_set) == 0
        assert all(p >= 16 for p in ep_set | hh_set)


def test_streaming_baselines_int8_bounded():
    from palimpsest.mlx_x0.baselines import BaselineConfig, StreamingKVBaselineState, pyramid_layer_allocation

    ks = pyramid_layer_allocation(28, 28 * 830)
    assert sum(ks) == 28 * 830
    assert ks[0] > ks[-1]

    rng = np.random.default_rng(23)
    G, H, D = 2, 12, 128
    for method in ("streamingllm", "h2o", "streaming_snapkv", "streaming_pyramidkv"):
        K = 0 if method == "streamingllm" else 48
        cfg = BaselineConfig(method=method, w_per_layer=[32], k_per_layer=[K], sink=16, state_dtype=mlx.bfloat16, l2_bits=8)
        st = StreamingKVBaselineState(H, G, D, W=32, K=K, cfg=cfg)
        b0 = st.state_bytes()
        for _ in range(3):
            q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
            k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
            v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
            out = st.forward_chunk(q, k, v)
            mlx.eval(out)
            assert out.shape == (H, 64, D)
            assert not bool(mlx.any(mlx.isnan(out)).item())
        assert st.state_bytes() == b0


def test_compile_kv_group_allocation_7b_safe(tmp_path):
    import json
    from palimpsest.compiler.allocate import compile_kv_group_allocation

    heads = []
    for l in range(28):
        for h in range(28):
            heads.append({"layer": l, "head": h, "retrieval_mass_synth": 1.0 if (l == 22 and h < 7) else 0.05})
    hp_path = tmp_path / "hp_7b.json"
    hp_path.write_text(json.dumps({"summary": {"n_layers": 28}, "heads": heads}))
    plan = compile_kv_group_allocation(hp_path, None, n_kv=4, total_group_slots=93000, min_k=64, max_k=10240, power=1.5)
    assert plan["n_layers"] == 28 and plan["n_kv"] == 4
    assert plan["total_group_slots"] <= 93000
    assert plan["k_per_group"][22][0] > plan["k_per_group"][22][1]


def test_l1_med_ring_disjoint_and_ergodic_l3_clamp():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate
    from palimpsest.mlx_x0.engine import _inverse_rope, extract_rope_inv_freq

    # 1. Verify extract_rope_inv_freq supports Llama3RoPE-style _freqs and exact inversion
    class DummyLlama3RoPE:
        def __init__(self, d):
            self._freqs = 500000.0 ** (mlx.arange(0, d, 2, dtype=mlx.float32) / float(d)) * 2.0

    d = 128
    inv_f = extract_rope_inv_freq(DummyLlama3RoPE(d), d)
    assert inv_f.shape == (d // 2,)
    x = mlx.random.normal((8, d))
    pos = mlx.arange(10000, 10008, dtype=mlx.int32)
    ang = pos.astype(mlx.float32)[:, None] * inv_f[None, :]
    c, s = mlx.cos(ang), mlx.sin(ang)
    x_rot = mlx.concatenate([x[:, : d // 2] * c - x[:, d // 2 :] * s, x[:, d // 2 :] * c + x[:, : d // 2] * s], axis=-1)
    x_rec = _inverse_rope(x_rot, pos, inv_f)
    mlx.eval(x, x_rec)
    assert float(mlx.max(mlx.abs(x - x_rec)).item()) < 1e-4

    # 2. Verify L1_med chronological int8 FIFO disjointness vs L0, L1_hot, and L2_ep + delta_rel_cap
    rng = np.random.default_rng(91)
    G, H, D = 2, 12, 128
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h,
        r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32),
        r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32),
        r_gain=mlx.full((H, D), 5.0, dtype=mlx.float32),  # huge gain to exercise delta_rel_cap!
        r_beta_scale=1.0,
        adm_gate=gate,
    )
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[[48, 24]], k_hh_per_layer=[[0, 0]],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=True, delta_rel_cap=0.20,
        use_sharp=False, state_dtype=mlx.bfloat16, l2_bits=8,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=[48, 24], K_hh=[0, 0], cfg=cfg, inv_freq=inv_f)
    b0 = st.state_bytes()
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v)
        mlx.eval(out, *st.eval_tensors())
        assert not bool(mlx.any(mlx.isnan(out)).item())
    # Single-token decode step
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32))
    out1 = st.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(out1, *st.eval_tensors())
    assert st.t == 257
    assert st.state_bytes() == b0
    ring_set = set(np.array(st.ring_pos).tolist())
    med_set = set(np.array(st.med_pos).tolist())
    assert len(ring_set) == 32 and len(med_set) == 64
    assert len(ring_set & med_set) == 0
    for g, kep in enumerate([48, 24]):
        ep_set = {int(p) for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
        assert len(ep_set) == kep
        assert len(ep_set & ring_set) == 0
        assert len(ep_set & med_set) == 0
        assert all(p >= 16 for p in ep_set)


def test_longbench_official_metrics():
    from palimpsest.mlx_x0.longbench import score_longbench_item

    assert score_longbench_item("hotpotqa", "The Deftones.", ["Deftones"]) == 1.0
    assert score_longbench_item("passage_retrieval_en", "Paragraph 15", ["Paragraph 15"]) == 1.0
    assert score_longbench_item("passage_retrieval_en", "Paragraph 3", ["Paragraph 15"]) == 0.0
    assert score_longbench_item("repobench-p", "return x + 1\n# trailing", ["return x + 1"]) == 1.0


def test_flash_decode_int8_parity_and_decode_slack():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate

    rng = np.random.default_rng(101)
    G, H, D = 4, 16, 128
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h, r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32), r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32), r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0, adm_gate=gate,
    )
    k_ep = [64, 32, 96, 16]
    k_hh = [16, 16, 16, 16]
    cfg_ref = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=False, fast_bf16_backbone=False,
    )
    cfg_fast = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, fast_bf16_backbone=False,
    )
    st_ref = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_ref)
    st_fast = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_fast)

    # Identical prefill chunks
    for _ in range(4):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        o1 = st_ref.forward_chunk(q, k, q, k, v)
        o2 = st_fast.forward_chunk(q, k, q, k, v)
        mlx.eval(o1, o2)

    # Single-token decode parity check (both compute exact same attention over same L0/L1/L2)
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    o_ref = st_ref.forward_chunk(q1, k1.astype(mlx.float32), q1, k1.astype(mlx.float32), v1.astype(mlx.float32))
    o_fast = st_fast.forward_chunk(q1, k1, q1, k1, v1)
    mlx.eval(o_ref, o_fast)
    assert float(mlx.max(mlx.abs(o_fast - o_ref)).item()) < 2e-3

    # Verify decode_slack batches promotion cleanly and stays strictly disjoint & O(1)
    cfg_slack = X0Config(
        w_per_layer=[32], k_ep_per_layer=[k_ep], k_hh_per_layer=[k_hh],
        sink=16, w_med=64, decode_slack=16, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True,
    )
    st_s = X0LayerState(params, H, G, D, W=32, K_ep=k_ep, K_hh=k_hh, cfg=cfg_slack)
    b0 = st_s.state_bytes()
    q_p = mlx.array(rng.standard_normal((H, 256, D)).astype(np.float32))
    k_p = mlx.array(rng.standard_normal((G, 256, D)).astype(np.float32))
    v_p = mlx.array(rng.standard_normal((G, 256, D)).astype(np.float32))
    mlx.eval(st_s.forward_chunk(q_p, k_p, q_p, k_p, v_p))
    for _ in range(25):
        q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
        k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
        v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
        out = st_s.forward_chunk(q1, k1, q1, k1, v1)
        mlx.eval(out)
        assert not bool(mlx.any(mlx.isnan(out)).item())
    assert st_s.state_bytes() == b0
    assert st_s.ring_pos.shape[0] <= 32 + 16


def test_l4_virtual_attention_1bit_sign_and_disjointness():
    from palimpsest.mlx_x0.admission_gate import FEAT_SCALARS, LayerAdmissionGate
    from palimpsest.mlx_x0.engine import _quant_int8_tok
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive, L4Config

    # 1. Per-token 1-bit sign retrieval across 5,000 completely random i.i.d. vectors:
    #    MUST find the exact planted target token at rank #1!
    rng = np.random.default_rng(77)
    D, N_tok = 128, 5000
    arch = GroupL4Archive(D, page_size=32)
    k_raw = rng.standard_normal((N_tok, D)).astype(np.float32)
    v_raw = rng.standard_normal((N_tok, D)).astype(np.float32)
    ki8, ksf = _quant_int8_tok(mlx.array(k_raw))
    vi8, vsf = _quant_int8_tok(mlx.array(v_raw))
    mlx.eval(ki8, ksf, vi8, vsf)
    arch.append_evicted(
        np.array(ki8), np.array(vi8), np.array(ksf).reshape(-1), np.array(vsf).reshape(-1),
        np.arange(100, 100 + N_tok, dtype=np.int32),
    )
    assert arch.n_tokens() == N_tok
    target_tok = 3141
    kf = np.array(ki8, dtype=np.float32) * np.array(ksf, dtype=np.float32)
    q_match = kf[target_tok : target_tok + 1, :]
    res = arch.query_top_tokens(q_match, top_tokens=1)
    assert res is not None and int(res[4][0]) == (100 + target_tok)

    # 2. Full X0LayerState + L4 disjointness: L0, L1_hot, L1_med, L2_ep, L2_hh, L4 strictly disjoint!
    G, H = 2, 8
    in_dim = 4 * D + FEAT_SCALARS
    gate = LayerAdmissionGate(
        w1=mlx.array(rng.normal(0.0, 0.05, size=(G, in_dim, 32)).astype(np.float32)),
        b1=mlx.zeros((G, 32), dtype=mlx.float32),
        w2=mlx.array(rng.normal(0.0, 0.05, size=(G, 32)).astype(np.float32)),
        b2=mlx.zeros((G,), dtype=mlx.float32),
        sc_mean=mlx.zeros((G, FEAT_SCALARS), dtype=mlx.float32),
        sc_std=mlx.ones((G, FEAT_SCALARS), dtype=mlx.float32),
        version=2,
    )
    eye_g = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (G, D, D))
    eye_h = mlx.broadcast_to(mlx.eye(D, dtype=mlx.float32)[None], (H, D, D))
    params = X0LayerParams(
        r_wk=eye_g, r_wq=eye_h, r_bgamma=mlx.full((G, D), -3.0, dtype=mlx.float32),
        r_wgamma=mlx.zeros((G, D), dtype=mlx.float32), r_bbeta=mlx.zeros((G,), dtype=mlx.float32),
        r_wbeta=mlx.zeros((G, D), dtype=mlx.float32), r_gain=mlx.zeros((H, D), dtype=mlx.float32),
        delta_scale=0.0, adm_gate=gate,
    )
    l4_cfg = L4Config(enabled=True, top_tokens=64)
    cfg = X0Config(
        w_per_layer=[32], k_ep_per_layer=[[32, 16]], k_hh_per_layer=[[16, 16]],
        sink=16, w_med=32, nov_mode="none", ep_score_mode="gate",
        span_pool_k=9, span_pool_alpha=0.06, use_delta=False, use_sharp=False,
        state_dtype=mlx.bfloat16, l2_bits=8, use_flash_decode=True, l4_cfg=l4_cfg,
    )
    st = X0LayerState(params, H, G, D, W=32, K_ep=[32, 16], K_hh=[16, 16], cfg=cfg, l4_mask=[True, False])
    gpu_b0 = st.state_bytes()
    for ci in range(6):
        q = mlx.array(rng.standard_normal((H, 64, D)).astype(np.float32))
        k = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        v = mlx.array(rng.standard_normal((G, 64, D)).astype(np.float32))
        out = st.forward_chunk(q, k, q, k, v, query_l4=(ci == 5))
        mlx.eval(out, *st.eval_tensors())
    q1 = mlx.array(rng.standard_normal((H, 1, D)).astype(np.float32))
    k1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    v1 = mlx.array(rng.standard_normal((G, 1, D)).astype(np.float32)).astype(mlx.bfloat16)
    out1 = st.forward_chunk(q1, k1, q1, k1, v1, query_l4=True)
    mlx.eval(out1)
    assert not bool(mlx.any(mlx.isnan(out1)).item())
    assert st.state_bytes() == gpu_b0  # GPU state strictly O(1)
    assert st.l4_archives[0].n_tokens() > 100 and st.l4_archives[1] is None

    # Check 100% disjointness across L0, L1_hot, L1_med, L2_ep, L2_hh, and L4 for group 0!
    ring_s = set(np.array(st.ring_pos).tolist())
    med_s = set(np.array(st.med_pos).tolist())
    ep_s = {int(x) for x in np.array(st.ep_pos[0]).tolist() if x >= 0}
    hh_s = {int(x) for x in np.array(st.hh_pos[0]).tolist() if x >= 0}
    l4_s = st.l4_archives[0].all_positions()
    assert len(l4_s & ep_s) == 0
    assert len(l4_s & hh_s) == 0
    assert len(l4_s & ring_s) == 0
    assert len(l4_s & med_s) == 0
    assert all(p >= 16 for p in l4_s)
    # Every single token from [0..st.t) accounted for without loss!
    all_s = set(range(16)) | ring_s | med_s | ep_s | hh_s | l4_s
    assert all_s == set(range(st.t))

    # Also verify Per-Query-Head Top-K Union + contiguous [-1..+4] neighbor expansion!
    arch2 = GroupL4Archive(d_h=64)
    # Append out-of-order positions deliberately so _ensure_sorted() is exercised
    pos_shuffled = np.arange(100, 1100, dtype=np.int32)
    rng.shuffle(pos_shuffled)
    k_raw2 = rng.standard_normal((1000, 64)).astype(np.float32)
    v_raw2 = rng.standard_normal((1000, 64)).astype(np.float32)
    # Plant a distinct high-alignment target at document position 555
    t_idx = int(np.where(pos_shuffled == 555)[0][0])
    q_needle = rng.standard_normal((1, 64)).astype(np.float32)
    q_needle = q_needle / np.linalg.norm(q_needle) * 10.0
    k_raw2[t_idx] = q_needle[0]
    ki2, ks2 = _quant_int8_tok(mlx.array(k_raw2))
    vi2, vs2 = _quant_int8_tok(mlx.array(v_raw2))
    mlx.eval(ki2, ks2, vi2, vs2)
    arch2.append_evicted(np.array(ki2), np.array(vi2), np.array(ks2), np.array(vs2), pos_shuffled)
    res_u = arch2.query_per_head_topk_union(q_needle, k_per_q=4, expand_lo=-1, expand_hi=4)
    assert res_u is not None
    ret_pos_u = set(res_u[4].tolist())
    # Target 555 AND its entire contiguous [-1..+4] span [554..559] must all be paged in!
    for p_exp in range(554, 560):
        assert p_exp in ret_pos_u


def test_l4_nvme_direct_io_box_bound_parity(tmp_path):
    """Verify NVMe Direct-I/O (F_NOCACHE) + Exact B=16 Min-Max Box-Bound L4 matches RAM parity with ~0 host RAM."""
    import mlx.core as mlx
    from palimpsest.mlx_x0.engine import _quant_int8_tok
    from palimpsest.mlx_x0.l4_archive import GroupL4Archive

    rng = np.random.default_rng(777)
    N = 16389  # not a multiple of 16 -> exercises both full 16-tok disk blocks AND <16 RAM tail!
    D = 128
    k_raw = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    v_raw = rng.standard_normal((N, D)).astype(np.float32) * 0.5
    pos = np.arange(16, 16 + N, dtype=np.int32)

    # Plant 8 needles spanning block boundaries (including index 15, 16, 8191, and inside tail!)
    planted_idx = [15, 16, 1024, 4095, 8191, 12345, 16367, 16386]
    queries = []
    for idx in planted_idx:
        q = rng.standard_normal((D,)).astype(np.float32)
        q = q / np.linalg.norm(q) * 8.0
        k_raw[idx] = q
        queries.append(q)
    q_mat = np.stack(queries, axis=0)  # (8, D)

    ki, ks = _quant_int8_tok(mlx.array(k_raw))
    vi, vs = _quant_int8_tok(mlx.array(v_raw))
    mlx.eval(ki, ks, vi, vs)
    ki_np, vi_np = np.array(ki), np.array(vi)
    ks_np, vs_np = np.array(ks)[:, 0], np.array(vs)[:, 0]

    arch_ram = GroupL4Archive(d_h=D)
    arch_disk = GroupL4Archive(d_h=D, disk_path=tmp_path / "L00_g00", box_block_size=16, box_top_blocks=32)
    try:
        # Append in irregular chunk sizes to stress tail + multi-block flush
        for s0 in range(0, N, 500):
            s1 = min(s0 + 500, N)
            arch_ram.append_evicted(ki_np[s0:s1], vi_np[s0:s1], ks_np[s0:s1], vs_np[s0:s1], pos[s0:s1])
            arch_disk.append_evicted(ki_np[s0:s1], vi_np[s0:s1], ks_np[s0:s1], vs_np[s0:s1], pos[s0:s1])

        assert arch_disk.n_tokens() == N
        assert arch_disk.host_bytes() < 4096  # Strictly O(1) < 4 KiB host RAM even at 16K+ tokens!
        assert arch_disk.disk_bytes() > 4 * 1024 * 1024  # Exact packed blocks + boxes on NVMe
        assert arch_disk.all_positions() == arch_ram.all_positions()

        res_ram = arch_ram.query_per_head_topk_union(q_mat, k_per_q=8, expand_lo=-1, expand_hi=4)
        res_disk = arch_disk.query_per_head_topk_union(q_mat, k_per_q=8, expand_lo=-1, expand_hi=4)
        assert res_ram is not None and res_disk is not None
        pos_disk = set(res_disk[4].tolist())
        # Every single planted needle AND its entire [-1..+4] cross-block span must be retrieved!
        for idx in planted_idx:
            p0 = int(pos[idx])
            for dp in range(-1, 5):
                p_exp = p0 + dp
                if 16 <= p_exp < 16 + N:
                    assert p_exp in pos_disk, f"Missing position {p_exp} around needle idx={idx}"

        # Also test query_top_tokens + truncate rollback across block boundary
        res_top = arch_disk.query_top_tokens(q_mat, top_tokens=64)
        assert res_top is not None and res_top[0].shape[0] == 64
        top_pos = set(res_top[4].tolist())
        for idx in planted_idx:
            assert int(pos[idx]) in top_pos

        arch_disk.truncate(10005)
        assert arch_disk.n_tokens() == 10005
        assert arch_disk.host_bytes() == 5 * (2 * D + 8)
    finally:
        arch_disk.close()






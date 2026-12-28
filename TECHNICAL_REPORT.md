# HorizonKV technical report (v0.7.0)

**Zero-Drop Cold-Tail Value Moment Residuals, Certified Attention Bounds, and Mean-Centered Walsh-Hadamard Cold KV Quantization Across Frozen MLA, MHA, and GQA Transformers**

*Version: `0.7.0` · License: MIT · Repository: [`README.md`](README.md)*

---

## Abstract

Exact causal self-attention over an arbitrary prefix of length $T$ requires $\Omega(T)$ total storage by standard communication-complexity lower bounds: no fixed-size $O(1)$ state can preserve arbitrary exact token recall across unbounded sequences. Tiered KV offloading systems satisfy this bound by keeping an $O(1)$ active GPU working set while archiving evicted tokens in an $O(T)$ cold tier on Host RAM or NVMe SSD. However, existing sparse offloading runtimes hit two operational walls on real frozen models:

1. **Dense-context recall collapse under top-K dropping.** When attention mass is diffuse (as in dense source code, multi-file reasoning, or 32-head MHA), setting pruned cold blocks to zero biases both the softmax denominator and numerator. On real `Phi-3.5-mini-instruct-4bit` (`32L x 32` KV heads, `8,192` unique code tokens), naive `int8` sparse dropping raises perplexity from `1.2559` to `2.3460` (`KL = 0.581278`).
2. **Cold-tier `int8` bandwidth and storage ceiling.** At `fp16`, a 60-layer `DeepSeek-V3` MLA cache at 1M tokens occupies `64.37 GiB` (`32.63 GiB` cold blocks at `int8`). Sub-4-bit KV quantization without mean centering degrades sharply on frozen backbones because real key channels carry large constant offsets (measured up to `39.5x` `||mu_K|| / ||K - mu_K||` on `Qwen2.5-7B-Instruct-1M-4bit`).

HorizonKV `v0.7.0` addresses both walls without modifying pretrained weights:

- **Certified Box-cap-Ball + Jensen bounds and Theorem 2b (Self-Normalized Convex-Hull Bound):** Per-block coordinate-box and Euclidean-ball upper bounds paired with an exact Jensen lower bound yield a deterministic output $L_2$ error certificate (`0.0%` violation across `20/20` real `Qwen2.5-7B` heads and `24/24` Theorem 2b trials, tightening the mean certificate from `124.6` to `12.91`).
- **Zero-Drop Value Moment Residuals:** Pruned cold blocks are never discarded to zero; their first-order moment summaries are merged into GPU softmax via an exact 4-line online log-sum-exp update. In absorbed MLA (`DeepSeek-V2/V3`, `Kimi-K2`), the compressed latent `c_KV` serves as both key and value, so the midpoint already stored in `.mla.box` supplies the residual at **`0 B` extra disk and `0.00 MiB` Host RAM**, with **Gibbs Variational Residual Calibration** across refresh intervals.
- **Streaming Mean-Centered Fast Walsh-Hadamard (RHT) + Lloyd-Max 2/3/4-bit + QJL:** A pure-Zig `@Vector(4, f32)` SIMD codec with frozen streaming per-group mean centering (exact under softmax shift-invariance) and zero-padding power-of-2 dimension chunking (handling non-power-of-2 head dimensions such as Phi-3.5 `head_dim = 96 = 64 + 32`).

Across four live frozen architectures on 100% unique non-repeating source code (`0` corpus wraps, [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json)):
- **Absorbed MLA (`DeepSeek-Coder-V2-Lite-Instruct-4bit`, `16K`, `16.16 MiB` GPU KV vs `4,387.50 MiB` stock = `271.5x`):** Zero-byte latent residual cuts KL `2.11x` (`0.000038 -> 0.000018`) and MAE `35.0%` (`0.6543 -> 0.4255`) at `0.00 MiB` Host RAM; `mla_res_wht4` matches stock perplexity (`1.0004` vs `1.0004`, `32/32` top-1) while cutting `.blk` NVMe bytes `1.97x` (`238.68 -> 120.97 MiB`).
- **Dense 32-head MHA (`Phi-3.5-mini-instruct-4bit`, `8K`, `head_dim=96`, `1,024` NVMe groups):** Zero-Drop Value Moment Residual cuts KL **`238.6x`** (`0.581278 -> 0.002436`, PPL `2.3460 -> 1.2215` vs `1.2559` stock). Even `96=(64,32)` chunked WHT-3 beats `int8` dropping by **`30.0x` KL** (`0.019367`, `32/32` top-1) at `2.38x` smaller `.blk` files.
- **GQA (`Qwen2.5-7B-Instruct-1M-4bit`, `8K` and `16K`):** Live `value_residual=True` cuts KL `4.60x` at `8K` (`0.027691 -> 0.006015`) and `6.84x` on single-step dense code; WHT-4 and WHT-3 beat `int8` dropping on KL, cosine, MAE, and PPL at `1.94x` to `2.54x` smaller cold `.blk` footprints.
- **PyTorch DeepSeek-V3 MLA (`mps` + `60L x 1M` sizing):** `8L` live `DeepseekV3ForCausalLM` cuts KL `2.82x` to `2.93x` and raises top-1 match from `9/16` to `13/16` across `int8`, `wht4`, and `wht3` at `0 B` extra residual storage; `wht4` compresses `60L x 1M` DeepSeek-V3 cold blocks from `64.37 GiB` (`fp16`) to **`16.54 GiB`** (`3.89x`, `296 B/tok`), and `wht3` compresses them to **`12.52 GiB`** (`5.14x`, `224 B/tok`), both with `8/8` needle recall and validated handoff checksums.

We also report negative results explicitly: `refresh_interval=16` on MLA incurs RoPE phase drift (`KL = 0.225` at `23.55 tok/s`), and CPU-side moment-box / WHT decoding currently slows GQA/MHA decode (`42.93 -> 3.30 -> 0.99 tok/s` on Qwen2.5-7B) until fused into Metal and CUDA FlashDecode in `v0.8.0`.

---

## 1. Problem statement and complexity accounting

Consider a single attention head with query $q \in \mathbb{R}^d$, key sequence $K = (k_1, \dots, k_T) \in \mathbb{R}^{T \times d}$, value sequence $V = (v_1, \dots, v_T) \in \mathbb{R}^{T \times d}$, and inverse-temperature scale $s > 0$ (typically $s = 1/\sqrt{d}$). Exact causal attention computes

$$
o_{\text{exact}} = \frac{\sum_{i=1}^{T} \exp(s\, q^\top k_i)\, v_i}{\sum_{i=1}^{T} \exp(s\, q^\top k_i)}.
$$

### Information-theoretic lower bound

For any streaming algorithm answering associative-recall queries over $T$ independent key-value pairs drawn from a vocabulary of size $V_{\text{tok}}$, a standard one-way communication reduction from `INDEX` forces total retained state across all memory tiers to satisfy $\Omega(T)$ bits for lossless exact recall. Any method claiming $O(1)$ total state across all tiers must discard information and fails once independent facts exceed state capacity (demonstrated directly in HorizonKV's `N=500` anti-saturation stress test, where GPU-only eviction methods drop to `0.0%` to `5.0%` recall while tiered NVMe `L4` holds `95.0%`).

HorizonKV therefore maintains explicit tier accounting:
- **Active GPU VRAM (`L0` sinks + `L1` hot window + `L2` working set):** strictly $O(1)$ with respect to $T$ (for example `16.16 MiB` on `DeepSeek-Coder-V2-Lite` at `16K`, `51.83 MiB` full-attention KV on `Qwen4-35B-A3B` at `1M`).
- **Host RAM:** $O(1)$ (`0 B` persistent cold bytes in `tier_policy="nvme"` on chronological streams, or strictly bounded by `host_ram_budget_mib` in `tier_policy="auto"` / `"ram_first"`). Opt-in GQA/MHA moment boxes reside in Host RAM (`host_bytes()`) in `v0.7.0`, while absorbed MLA latent residuals require `0.00 MiB` Host RAM.
- **Cold NVMe archive (`L4`):** $O(T)$ packed quantized blocks (`.blk`), block summaries (`.box` / `.mla.box`), and Level-2 Super-Boxes (`.sbox` / `.mla.sbox`).

### Why naive sparse dropping fails on dense contexts

Partition the $T$ positions into an exact set $E = H \cup S$ (hot window, attention sinks, and fetched cold blocks $S$) and a pruned set $P = \{1, \dots, N_b\} \setminus S$ of cold blocks of size $B$ (default $B=16$). Let $Z_E = \sum_{i \in E} \exp(s\, q^\top k_i)$ and $Z_b = \sum_{i \in b} \exp(s\, q^\top k_i)$. Naive sparse top-K offloading outputs

$$
o_{\text{drop}} = \frac{\sum_{i \in E} \exp(s\, q^\top k_i)\, v_i}{Z_E},
$$

which sets $Z_b \leftarrow 0$ for every $b \in P$. Writing the exact attention output as a convex combination of the exact set and the pruned tail,

$$
o_{\text{exact}} = (1 - \alpha_P)\, o_E + \alpha_P\, o_P, \qquad \alpha_P = \frac{Z_P}{Z_E + Z_P}, \qquad Z_P = \sum_{b \in P} Z_b,
$$

shows that $\|o_{\text{exact}} - o_{\text{drop}}\|_2 = \alpha_P \|o_P - o_E\|_2$. On needle-in-a-haystack prompts, a single matched key spikes $Z_E \gg Z_P$ so $\alpha_P \approx 0$. On dense source code or high-entropy prose, hundreds of cold tokens carry moderate similarity, so $\alpha_P$ is non-trivial even after retrieving the highest-scoring blocks. Zeroing $Z_P$ shifts the layer output toward the local hot window, and errors compound across 28 to 60 transformer layers.

---

## 2. Certified bounds and zero-drop value moment residuals

Implemented in [`horizonkv/eps_attention.py`](horizonkv/eps_attention.py) and accelerated with Zig SIMD in [`horizonkv/_native/hkv_eps.zig`](horizonkv/_native/hkv_eps.zig).

### 2.1 Moment-box record layout

For each cold block $b$ containing $n_b \le B$ tokens $\{(k_i, v_i)\}_{i \in b}$ with dimension $d$, HorizonKV packs one binary record of $4d + 10$ bytes (`moment_box_dtype(d)`):

| Field | Type | Meaning |
|---|---|---|
| `k_min`, `k_max` | `int8[d]` each | Outward-rounded coordinate bounds: $k_{\min} \cdot s_k \le k_i \le k_{\max} \cdot s_k$ |
| `k_mu` | `int8[d]` | Quantized block mean key $\hat{\mu}_b = k_{\mu} \cdot s_k$ |
| `v_bar` | `int8[d]` | Quantized block mean value $\hat{\bar{v}}_b = v_{\text{bar}} \cdot s_v$ |
| `k_scale`, `v_scale` | `float16` each | Outward-ceiling scales (`_fp16_scale_ceil`) ensuring $|x| \le 127 \cdot s$ |
| `r_k` | `float16` | Outward-ceiling Euclidean key radius: $\max_{i \in b} \|k_i - \hat{\mu}_b\|_2 \le r_{k,b}$ |
| `rho_v` | `float16` | Outward-ceiling Euclidean value dispersion: $\max_{i \in b} \|v_i - \hat{\bar{v}}_b\|_2 \le \rho_{v,b}$ |
| `n_tok` | `uint16` | Exact token count $n_b \in [1, B]$ |

### 2.2 Theorem 1: certified Box-cap-Ball upper bound and exact Jensen lower bound

Let $q_+ = \max(q, 0)$, $q_- = \min(q, 0)$, and $c_d = (d + 4)\, 2^{-22}$ (the Higham float32 dot-product rounding margin). Define the two upper bounds on $\max_{i \in b} q^\top k_i$:

$$
U_b^{\text{box}}(q) = s_k \bigl( q_+^\top k_{\max,b} + q_-^\top k_{\min,b} \bigr) + c_d \|q\|_2 \, s_k \|\max(|k_{\min,b}|, |k_{\max,b}|)\|_2,
$$

$$
U_b^{\text{ball}}(q) = q^\top \hat{\mu}_b + \|q\|_2\, r_{k,b} + c_d \|q\|_2 \|\hat{\mu}_b\|_2,
$$

and their intersection $U_b(q) = \min\bigl(U_b^{\text{box}}(q),\, U_b^{\text{ball}}(q)\bigr)$. Define the lower bound on the true block mean inner product $q^\top \bar{k}_b$ accounting for `int8` quantization of $\hat{\mu}_b$ ($|\bar{k}_{b,j} - \hat{\mu}_{b,j}| \le \tfrac{1}{2} s_k$ per coordinate, so $\|\bar{k}_b - \hat{\mu}_b\|_2 \le \tfrac{1}{2}\sqrt{d}\, s_k$):

$$
L_b^J(q) = \min\Bigl(U_b(q),\; q^\top \hat{\mu}_b - c_d \|q\|_2 \|\hat{\mu}_b\|_2 - \tfrac{1}{2}\sqrt{d}\, s_k \|q\|_2 \Bigr).
$$

**Theorem 1 (Certified Block Partition Bounds).** *For every block $b$ of $n_b$ tokens and every query $q \in \mathbb{R}^d$, the true block partition function $Z_b = \sum_{i \in b} \exp(s\, q^\top k_i)$ satisfies*

$$
Z_b^{\min} \;\triangleq\; n_b \exp\bigl(s\, L_b^J(q)\bigr) \;\le\; Z_b \;\le\; n_b \exp\bigl(s\, U_b(q)\bigr) \;\triangleq\; Z_b^{\max}.
$$

*Proof.*
- **Upper bound:** For every $i \in b$, coordinate-wise enclosure gives $q^\top k_i \le q_+^\top (s_k k_{\max,b}) + q_-^\top (s_k k_{\min,b})$, and Cauchy-Schwarz around $\hat{\mu}_b$ gives $q^\top k_i = q^\top \hat{\mu}_b + q^\top (k_i - \hat{\mu}_b) \le q^\top \hat{\mu}_b + \|q\|_2 r_{k,b}$. Adding Higham's float32 accumulation bound $c_d \|q\|_2 \|x\|_2$ yields $q^\top k_i \le U_b(q)$ in exact arithmetic. Summing $\exp(s\, q^\top k_i) \le \exp(s\, U_b(q))$ over $n_b$ tokens gives $Z_b \le Z_b^{\max}$.
- **Lower bound:** By convexity of $t \mapsto \exp(t)$ and Jensen's inequality,

$$
\frac{1}{n_b} \sum_{i \in b} \exp(s\, q^\top k_i) \ge \exp\!\Bigl(s\, q^\top \bigl(\tfrac{1}{n_b}\sum_{i \in b} k_i\bigr)\Bigr) = \exp(s\, q^\top \bar{k}_b).
$$

Since $|\bar{k}_{b,j} - \hat{\mu}_{b,j}| \le \tfrac{1}{2} s_k$ for all $j \in \{1, \dots, d\}$, Cauchy-Schwarz gives $q^\top \bar{k}_b \ge q^\top \hat{\mu}_b - \tfrac{1}{2}\sqrt{d}\, s_k \|q\|_2 \ge L_b^J(q)$, proving $Z_b \ge Z_b^{\min}$. $\square$

### 2.3 Zero-drop value moment estimator

Instead of dropping pruned blocks $b \in P$, assign each pruned block its centroid partition weight clamped to the certified interval:

$$
\tilde{Z}_b = \operatorname{clip}\!\bigl(n_b \exp(s\, q^\top \hat{\mu}_b),\, Z_b^{\min},\, Z_b^{\max}\bigr), \qquad \Delta Z_b = \max\bigl(Z_b^{\max} - \tilde{Z}_b,\, \tilde{Z}_b - Z_b^{\min}\bigr),
$$

so $|Z_b - \tilde{Z}_b| \le \Delta Z_b$ holds deterministically. The Zero-Drop Value Moment estimate is

$$
\hat{o} = \frac{\sum_{i \in E} \exp(s\, q^\top k_i)\, v_i + \sum_{b \in P} \tilde{Z}_b\, \hat{\bar{v}}_b}{Z_E + \sum_{b \in P} \tilde{Z}_b}.
$$

In GPU execution, all pruned blocks collapse into a single virtual key-value pair $(\bar{v}_{\text{res}}, \log \tilde{Z}_P)$ where $\tilde{Z}_P = \sum_{b \in P} \tilde{Z}_b$ and $\bar{v}_{\text{res}} = \tilde{Z}_P^{-1} \sum_{b \in P} \tilde{Z}_b \hat{\bar{v}}_b$, merged into exact softmax over $E$ via a 4-line online log-sum-exp update.

### 2.4 Theorem 2 and Theorem 2b: deterministic output $L_2$ error certificates

Let $Z_{\text{tot}} = Z_E + \sum_{b \in P} Z_b$, $Z_{\text{tot}}^{\min} = Z_E + \sum_{b \in P} Z_b^{\min}$, $Z_P^{\min} = \sum_{b \in P} Z_b^{\min}$, and $Z_P^{\max} = \sum_{b \in P} Z_b^{\max}$.

**Theorem 2 (Linear Partition Error Certificate).** *With $\hat{o}$ defined above, the exact attention output $o_{\text{exact}}$ satisfies*

$$
\|o_{\text{exact}} - \hat{o}\|_2 \;\le\; \mathcal{E}_{\text{lin}} \;\triangleq\; \frac{1}{Z_{\text{tot}}^{\min}} \sum_{b \in P} \Bigl( Z_b^{\max}\, \rho_{v,b} + \Delta Z_b\, \|\hat{\bar{v}}_b - \hat{o}\|_2 \Bigr).
$$

*Proof.* Observe the exact algebraic identity for any vector $\hat{o}$ and numerator $N_{\text{exact}} = Z_{\text{tot}} o_{\text{exact}}$:

$$
Z_{\text{tot}} (o_{\text{exact}} - \hat{o}) = \sum_{i \in E} w_i (v_i - \hat{o}) + \sum_{b \in P} \sum_{i \in b} w_i (v_i - \hat{o}),
$$

where $w_i = \exp(s\, q^\top k_i)$. By definition of $\hat{o}$, $\sum_{i \in E} w_i (v_i - \hat{o}) = -\sum_{b \in P} \tilde{Z}_b (\hat{\bar{v}}_b - \hat{o})$. Substituting this identity and writing $v_i - \hat{o} = (v_i - \hat{\bar{v}}_b) + (\hat{\bar{v}}_b - \hat{o})$ inside each pruned block $b \in P$ yields

$$
Z_{\text{tot}} (o_{\text{exact}} - \hat{o}) = \sum_{b \in P} \sum_{i \in b} w_i (v_i - \hat{\bar{v}}_b) + \sum_{b \in P} (Z_b - \tilde{Z}_b)(\hat{\bar{v}}_b - \hat{o}).
$$

Taking the Euclidean norm, applying the triangle inequality, and using $\|v_i - \hat{\bar{v}}_b\|_2 \le \rho_{v,b}$, $\sum_{i \in b} w_i = Z_b \le Z_b^{\max}$, $|Z_b - \tilde{Z}_b| \le \Delta Z_b$, and $Z_{\text{tot}} \ge Z_{\text{tot}}^{\min}$ gives Theorem 2. $\square$

**Why Theorem 2 alone can be loose, and Theorem 2b (Self-Normalized Convex-Hull Cap).** When $Z_b^{\max} \gg Z_b^{\min}$ across many blocks (which occurs on high-effective-rank keys when $U_b - L_b^J$ is large), the ratio $\sum_{b \in P} Z_b^{\max} / Z_{\text{tot}}^{\min}$ can exceed $1$ even though the true pruned attention mass $\alpha_P = Z_P / (Z_E + Z_P)$ can never exceed $1$. Theorem 2b eliminates this looseness without sacrificing determinism.

Let $\alpha_{\max} = \frac{Z_P^{\max}}{Z_E + Z_P^{\max}}$, $\alpha_{\min} = \frac{Z_P^{\min}}{Z_E + Z_P^{\min}}$, $\tilde{\alpha} = \frac{\tilde{Z}_P}{Z_E + \tilde{Z}_P}$, and $\Delta \alpha = \max(\alpha_{\max} - \tilde{\alpha},\, \tilde{\alpha} - \alpha_{\min})$. When $Z_E > 0$ and $\tilde{Z}_P > 0$, define the exact-set mean $o_E = Z_E^{-1} \sum_{i \in E} w_i v_i$ and the residual-set mean $\hat{o}_P = \tilde{Z}_P^{-1} \sum_{b \in P} \tilde{Z}_b \hat{\bar{v}}_b$.

**Theorem 2b (Self-Normalized Convex-Hull Certificate).** *For any non-empty pruned set $P$,*

$$
\|o_{\text{exact}} - \hat{o}\|_2 \;\le\; \mathcal{E}_{\text{sn}} \;\triangleq\; \alpha_{\max} \max_{b \in P}\bigl(\rho_{v,b} + \|\hat{\bar{v}}_b - \hat{o}_P\|_2\bigr) + \Delta \alpha\, \|o_E - \hat{o}_P\|_2,
$$

*and therefore $\|o_{\text{exact}} - \hat{o}\|_2 \le \min(\mathcal{E}_{\text{lin}},\, \mathcal{E}_{\text{sn}})$.*

*Proof.* Write $o_{\text{exact}} = (1 - \alpha_P) o_E + \alpha_P o_P$ and $\hat{o} = (1 - \tilde{\alpha}) o_E + \tilde{\alpha} \hat{o}_P$. Subtracting gives

$$
o_{\text{exact}} - \hat{o} = \alpha_P (o_P - \hat{o}_P) + (\alpha_P - \tilde{\alpha})(\hat{o}_P - o_E).
$$

Since $t \mapsto \frac{t}{Z_E + t}$ is monotonically increasing for $t \ge 0$ and $Z_P \in [Z_P^{\min}, Z_P^{\max}]$, we have $\alpha_P \in [\alpha_{\min}, \alpha_{\max}]$ and $|\alpha_P - \tilde{\alpha}| \le \Delta \alpha$. In addition, $o_P$ is a convex combination of $\{v_i : i \in b,\, b \in P\}$, so by Jensen's inequality on the convex function $x \mapsto \|x - \hat{o}_P\|_2$:

$$
\|o_P - \hat{o}_P\|_2 \le \max_{b \in P} \max_{i \in b} \|v_i - \hat{o}_P\|_2 \le \max_{b \in P} \bigl(\rho_{v,b} + \|\hat{\bar{v}}_b - \hat{o}_P\|_2\bigr).
$$

Applying the triangle inequality completes the proof. (For naive zero-dropping with $\tilde{\alpha} = 0$, the same derivation yields $\|o_{\text{exact}} - o_E\|_2 \le \alpha_{\max} \max_{b \in P} (\rho_{v,b} + \|\hat{\bar{v}}_b - o_E\|_2)$.) $\square$

**Empirical tightness (`reports/v070_frontier_multimodel_receipt.json`):** Across 24 Theorem 2b audit trials, the certificate held `24/24` (`0.0%` violation) with `mean_actual_l2 = 0.058732` and `mean_certified_l2_bound = 12.9112` (down from `124.6` under the linear bound alone, an order-of-magnitude tightening while staying 100% deterministic).

### 2.5 Value-aware adaptive block fetching

In `certified_eps_exact_attention()`, per-block error contributions $p_b = Z_b^{\max} \rho_{v,b} + \Delta Z_b \|\hat{\bar{v}}_b - \hat{o}\|_2$ rank pruned blocks directly by their worst-case impact on the output vector rather than key similarity alone. A cold block with moderate key similarity but a large orthogonal value vector receives higher priority than a block whose value closely matches the running output $\hat{o}$. Fetching continues in batches until $\min(\mathcal{E}_{\text{lin}}, \mathcal{E}_{\text{sn}}) \le \varepsilon_{\text{out}}$ or the cap `max_blocks` is reached.

---

## 3. Zero-byte latent moment residuals in absorbed MLA

Implemented identically across Apple MLX ([`horizonkv/mla.py`](horizonkv/mla.py)) and PyTorch/CUDA/MPS ([`horizonkv/torch_mla.py`](horizonkv/torch_mla.py)).

### 3.1 Why absorbed MLA needs `0 B` extra value storage

In DeepSeek-V2, DeepSeek-V3, DeepSeek-R1, and Kimi-K2, Multi-Head Latent Attention stores a single compressed latent $c_i \in \mathbb{R}^{d_c}$ ($d_c = 512$) and decoupled rotary key $k_{\text{pe},i} \in \mathbb{R}^{d_{\text{pe}}}$ ($d_{\text{pe}} = 64$) per token. Absorbing $W_{UK}$ into the query yields $q_{\text{abs},h} = q_{\text{nope},h} W_{UK,h} \in \mathbb{R}^{d_c}$ and absorbed attention:

$$
u_h = \sum_{i=1}^{T} \operatorname{softmax}_i\!\bigl(s\, (q_{\text{abs},h}^\top c_i + q_{\text{pe},h}^\top k_{\text{pe},i})\bigr)\, c_i, \qquad o_h = u_h W_{UV,h}.
$$

Because $c_i$ is both the content key and the pre-projection value, every cold `.mla.box` record already holds outward-rounded `int8` bounds $(c_{\min,b}, c_{\max,b}, s_{c,b})$ and $(pe_{\min,b}, pe_{\max,b}, s_{pe,b})$. Its coordinate midpoint

$$
\bar{c}_b = \tfrac{1}{2} s_{c,b} (c_{\min,b} + c_{\max,b}), \qquad \bar{k}_{\text{pe},b} = \tfrac{1}{2} s_{pe,b} (pe_{\min,b} + pe_{\max,b})
$$

provides a zero-extra-byte summary for every pruned block $b \in P$. We also exclude any block containing at least one fetched token ($P = \{b : b \cap S = \emptyset\}$) to prevent both double-counting fetched tokens and pulling the residual midpoint toward an outlier token that was already retrieved exactly. When the box file fits in a single streaming scan (`<= 262,144` tokens), `_inflight_box_raw` reuses the already-read `.mla.box` buffer in memory with zero extra NVMe reads and drops it immediately after computing the residual (`0.00 MiB` persistent Host RAM).

### 3.2 Exact 4-line online log-sum-exp merge before $W_{UV}$

For each head $h$, streaming over pruned blocks $b \in P$ computes

$$
s_{h,b} = s\, (q_{\text{abs},h}^\top \bar{c}_b + q_{\text{pe},h}^\top \bar{k}_{\text{pe},b}), \qquad \tilde{Z}_{P,h} = \sum_{b \in P} B \exp(s_{h,b}),
$$

$$
c_{\text{res},h} = \frac{1}{\tilde{Z}_{P,h}} \sum_{b \in P} B \exp(s_{h,b})\, \bar{c}_b, \qquad pe_{\text{res},h} = \frac{1}{\tilde{Z}_{P,h}} \sum_{b \in P} B \exp(s_{h,b})\, \bar{k}_{\text{pe},b}.
$$

Because $W_{UV,h}$ is linear, merging $(c_{\text{res},h}, \log \tilde{Z}_{P,h})$ with exact active latents $(E)$ in absorbed space before projecting through $W_{UV,h}$ is mathematically exact:

$$
m_{\text{both}} = \max(m_E, \log \tilde{Z}_{P,h}), \qquad u_h = \frac{e^{m_E - m_{\text{both}}} N_E + e^{\log \tilde{Z}_{P,h} - m_{\text{both}}} c_{\text{res},h}}{e^{m_E - m_{\text{both}}} Z_E + e^{\log \tilde{Z}_{P,h} - m_{\text{both}}}},
$$

where $(m_E, Z_E, N_E)$ are the exact log-max, shifted sum, and shifted latent numerator over $E$ (evaluated in `float32` inside `mla_absorbed_attention` and `torch_mla_absorbed_attention`).

### 3.3 Proposition 1: Gibbs variational residual calibration

Between NVMe refreshes (`refresh_interval > 1`), rescanning `.mla.box` on every decode step would defeat the refresh interval. Instead, on the refresh step $t_0$ where $(c_{\text{res},h}, pe_{\text{res},h}, \log \tilde{Z}_{P,h})$ is computed, define the normalized distribution $p_h(b) = \frac{B \exp(s_{h,b})}{\tilde{Z}_{P,h}}$ over $b \in P$ with Shannon entropy $H(p_h) = -\sum_{b \in P} p_h(b) \log p_h(b) \in [0, \log |P|]$.

**Proposition 1 (Gibbs Variational Identity).** *At the refresh query $(q_{\text{abs},h}, q_{\text{pe},h})$, the log-partition function satisfies the exact identity*

$$
\log \tilde{Z}_{P,h} = \underbrace{s\, (q_{\text{abs},h}^\top c_{\text{res},h} + q_{\text{pe},h}^\top pe_{\text{res},h})}_{s_{\text{res},h}(t_0)} + \log B + H(p_h).
$$

*Proof.* By linearity of expectation, $\sum_{b \in P} p_h(b) s_{h,b} = s\, (q_{\text{abs},h}^\top c_{\text{res},h} + q_{\text{pe},h}^\top pe_{\text{res},h}) = s_{\text{res},h}(t_0)$. Expanding the entropy gives

$$
H(p_h) = -\sum_{b \in P} p_h(b) \bigl(\log B + s_{h,b} - \log \tilde{Z}_{P,h}\bigr) = \log \tilde{Z}_{P,h} - \log B - s_{\text{res},h}(t_0). \quad \square
$$

Storing the single scalar $\log N_{\text{eff},h} = \operatorname{clip}\bigl(\log \tilde{Z}_{P,h} - s_{\text{res},h}(t_0),\, \log B,\, \log(B |P|)\bigr)$ allows every intermediate decode step $t \in (t_0, t_0 + \text{ri})$ to recalibrate the residual mass in $O(d_c + d_{\text{pe}})$ GPU operations with `0 B` NVMe I/O:

$$
\log \tilde{Z}_{P,h}(t) = \log N_{\text{eff},h} + s\, \bigl(q_{\text{abs},h}(t)^\top c_{\text{res},h} + q_{\text{pe},h}(t)^\top pe_{\text{res},h}\bigr).
$$

**Honest RoPE Phase-Drift Limit:** Under `refresh_interval = 1`, Proposition 1 is exact at every token. Under `refresh_interval = 16`, RoPE rotates $q_{\text{pe}}(t)$ across 16 positions while $pe_{\text{res}}$ stays fixed at the $t_0$ weighted centroid (and the fetched cold token set stays fixed for 16 steps). In our live `DeepSeek-Coder-V2-Lite` `16K` run (Section 6.1), `mla_res_wht4_ri16` speeds up decode `7.45x` (`3.16 -> 23.55 tok/s`, `31/32` top-1 match), while mean KL rises from `0.000032` (`ri=1`) to `0.225461` (`ri=16`). Users prioritizing maximum fidelity should use `refresh_interval=1`; users prioritizing decode speed can trade KL for `7.45x` throughput via `refresh_interval=16`.

---

## 4. Streaming mean-centered Walsh-Hadamard (RHT) + Lloyd-Max cold quantization

Implemented in [`horizonkv/_native/hkv_wht.zig`](horizonkv/_native/hkv_wht.zig) and [`horizonkv/wht_quant.py`](horizonkv/wht_quant.py), and wired into MLX MLA, PyTorch MLA, and MLX GQA (`cold_quant="int8" | "wht4" | "wht3"`).

### 4.1 The frozen-model key-bias obstacle and softmax shift-invariance

Sub-4-bit scalar quantization after a randomized orthogonal rotation (such as TurboQuant / RHT + Lloyd-Max) assumes rotated coordinates follow an approximately zero-mean Gaussian distribution $\mathcal{N}(0, \sigma^2)$. On real frozen LLMs, however, raw post-RoPE keys contain massive persistent per-channel DC biases. Measuring `Qwen2.5-7B-Instruct-1M-4bit` over `16,384` unique code tokens revealed a mean-to-residual norm ratio $\|\mu_K\|_2 / \|K - \mu_K\|_2$ reaching **`39.49x`** in Layers 0 and 27. Quantizing raw keys spends almost all bit precision encoding the constant vector $\mu_K$, distorting the relative key differences that control softmax weights.

For any constant vector $\mu_K \in \mathbb{R}^d$, softmax is strictly invariant to adding the scalar $s\, q^\top \mu_K$ to every logit:

$$
\operatorname{softmax}_i\!\bigl(s\, q^\top k_i\bigr) = \operatorname{softmax}_i\!\bigl(s\, q^\top (k_i - \mu_K) + s\, q^\top \mu_K\bigr) = \operatorname{softmax}_i\!\bigl(s\, q^\top (k_i - \mu_K)\bigr).
$$

HorizonKV freezes a streaming per-group mean vector $\mu$ from the first cold chunk (64 tokens on GQA, first cold flush on MLA; persisted in session metadata and restored prior to cold hydration) and applies RHT + Lloyd-Max strictly to the centered residuals $\delta x_i = x_i - \mu$, adding $\mu$ back on dequantization so hot and cold tensors remain in the exact same coordinate frame.

### 4.2 Randomized Hadamard transform, optimal Lloyd-Max codebooks, and zero-padding chunking

For any power-of-2 dimension $m \ge 8$, the normalized randomized Hadamard transform $y = H_m \operatorname{diag}(\sigma)\, x$ (with deterministic splitmix64 Rademacher signs $\sigma_j \in \{-1, +1\}$) runs in $O(m \log m)$ additions using `@Vector(4, f32)` SIMD butterflies in Zig with zero learned parameters. Each rotated vector is normalized by its RMS $\hat{\sigma} = \|y\|_2 / \sqrt{m}$ (stored as one `float16`) and quantized element-wise against the optimal $\mathcal{N}(0, 1)$ Lloyd-Max centroids at `2`, `3`, or `4` bits, with optional 1-bit QJL (`with_qjl=True`) for unbiased inner products at 2-bit.

**Zero-Padding Arbitrary Multiple-of-8 Decomposition (`wht_dim_chunks`):** Pretrained models frequently use non-power-of-2 head dimensions such as `Phi-3.5`'s `head_dim = 96` or `192`. Rather than zero-padding `96 -> 128` (which wastes `33%` of NVMe bytes and injects zero-coordinate spikes into the rotated norm), `wht_dim_chunks(d)` greedily decomposes any multiple of 8 into binary power-of-2 sub-blocks $\ge 8$:
- `d = 64, 128, 256, 512` $\rightarrow$ `(d,)` (single zero-overhead Zig SIMD pass),
- `d = 96` (`Phi-3.5`) $\rightarrow$ `(64, 32)` (two Zig SIMD passes, `0` padded channels).

Exact per-vector and per-token cold `.blk` record sizes:

| Architecture / Dim | `fp16` | `int8` `.blk` | `wht4` `.blk` | `wht3` `.blk` | `wht4` vs `fp16` | `wht3` vs `fp16` |
|---|---:|---:|---:|---:|---:|---:|
| GQA `head_dim=128` (K+V) | `512 B` | `264 B` | `132 B` | `100 B` | `3.88x` | `5.12x` |
| Phi-3.5 `head_dim=96=(64,32)` (K+V) | `384 B` | `200 B` | `104 B` | `80 B` | `3.69x` | `4.80x` |
| DeepSeek MLA `d_c=512, d_pe=64` | `1,152 B` | `584 B` | `296 B` | `224 B` | `3.89x` | `5.14x` |

Note that on disk, `.mla.box` (`1,156 B / 16 tok = 72.25 B/tok`) and `.mla.sbox` (`9.0 B/tok`) are computed over the *reconstructed* WHT latents so that Theorem 1 / Higham upper bounds remain 100% sound with respect to the actual values retrieved at query time.

---

## 5. Native Zig SIMD and systems architecture

HorizonKV shares a zero-external-dependency pure-Zig (`0.17+`) native core (`libhkv_native`, compiled on demand via `zig build-lib -dynamic -OReleaseFast`, automatic NumPy/Python fallback under `HKV_DISABLE_NATIVE=1`):

1. **`hkv_native.zig`:** Multi-threaded `std.crypto.aead.aes_gcm.Aes256Gcm` batch encryption/decryption (zeroizing output buffers with `std.crypto.secureZero` on tag failure), 16-thread `4 KiB`-striped POSIX `pread()`, and `@Vector(4, f32)` SIMD Higham-certified `.mla.box` / `.mla.sbox` / Qwen4 `.sbox` scoring.
2. **`hkv_eps.zig`:** Native SIMD `scoreMomentBoxes` (Theorem 1 Box-cap-Ball + Jensen bounds) and `accumulateValueResidual` (weighted moment-box sum directly over packed binary bytes).
3. **`hkv_wht.zig`:** Native SIMD RHT forward/inverse butterflies, Lloyd-Max 2/3/4-bit pack/unpack, and optional 1-bit QJL inner-product scoring.
4. **`hkv_radix.zig`:** Chained SHA-256 `O(page)` radix cold-tier primitives (`.hkvnode` immutable binary framing, cut-point recurrent ancestor lookup for SSM hybrids, `132 B/key` `.xq` INT8 SIMD screening) for cross-engine TensorFold integration (RFC `#28`).
5. **Production Persistence and Resource Guarantees:**
   - **Atomic generation isolation (`gen_<id>/`):** Every checkpoint writes complete cold files into a fresh generation directory, fsyncs, validates, atomically flips the manifest pointer, pins reads to open descriptors, and reclaims unpinned superseded generations (`horizonkv/_gen_gc.py`).
   - Bounded OS file descriptors (`_L4FDPool`): a thread-safe LRU descriptor pool (`256` max open FDs by default, inode-pinning unlinked files) lets full-coverage 32-head MHA (`Phi-3.5` = `1,024` NVMe groups = `2,048` files) run and resume inside macOS's `4,096` FD limit.
   - **Cross-engine handoff integrity (`horizonkv/handoff.py`):** Canonical SHA-256 `model_fingerprint` checks plus exact byte-size verification across `int8`, `wht4`, and `wht3` `.mla.blk` files before loading tensors onto GPU.
   - **Per-session AEAD and crypto-shredding (`horizonkv/crypto.py`, [`SECURITY.md`](SECURITY.md)):** HKDF-SHA256 per-layer keys, AES-256-GCM on every cold `.blk` / `.box` / `.sbox` record, HMAC-SHA256 manifests, and key zeroization on `close()`.

---

## 6. Cross-architecture real-weights evaluation

All live experiments below use 100% unique, non-repeating repository Python and Zig source code (`0` corpus wraps; verified in receipts) on an Apple M5 Max (`128 GiB` unified memory, Python `3.14.5`, MLX `0.33.0`, PyTorch `2.15.0`, Zig `0.17.0`), with isolated fresh caches per arm. Every number matches the committed JSON receipts cell-by-cell (`python -O scripts/verify_receipts.py`).

### 6.1 Real absorbed MLA: `DeepSeek-Coder-V2-Lite-Instruct-4bit` (`16K` unique code)

Receipt: [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json) (`scripts/56_bench_v070_frontier_multimodel.py`). Frozen 27-layer absorbed MLA (`d_c=512, d_pe=64`), `16,384` prefix tokens (`0` wraps), `32` consecutive unseen continuation tokens, `hot_window=512`, `l4_frac=1.0`, `dropped_kv_tokens=0`. Stock full KV consumes `4,387.50 MiB` (`stock_ppl = 1.0004`).

| Arm (`DeepSeek-Coder-V2-Lite-4bit`, `16K`, `32` eval tok) | `ri` | Mean cos | Mean KL | Mean MAE | PPL | Top-1 | GPU KV (`MiB`) | Host L4 (`MiB`) | NVMe `.blk` / Total (`MiB`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mla_drop_int8` (Baseline drop) | `1` | `0.994739` | `0.000038` | `0.6543` | `1.0005` | `32/32` | `16.16` | `0.00` | `238.68` / `268.20` | `6.82` |
| **`mla_res_int8` (`0 B` residual)** | `1` | **`0.996167`** | **`0.000018`** | **`0.4255`** | `1.0005` | **`32/32`** | `16.16` | **`0.00`** | `238.68` / `268.20` | `5.24` |
| **`mla_res_wht4` (`0 B` res + WHT-4)** | `1` | **`0.995612`** | **`0.000032`** | **`0.4415`** | **`1.0004`** | **`32/32`** | `16.16` | **`0.00`** | **`120.97`** / `150.50` | `3.16` |
| `mla_res_wht3` (`0 B` res + WHT-3) | `1` | `0.991493` | `0.000279` | `0.8403` | `1.0009` | `32/32` | `16.16` | `0.00` | **`91.55`** / `121.07` | `3.25` |
| `mla_res_wht4_ri16` (Speed / RoPE tradeoff) | `16` | `0.962971` | `0.225461` | `1.3897` | `1.2546` | `31/32` | `47.24` | `0.00` | `120.97` / `150.50` | **`23.55`** |

Key findings:
- Active GPU KV drops `271.5x` (`4,387.50 -> 16.16 MiB`) with `0.00 MiB` Host RAM across every `ri=1` arm.
- Enabling the zero-byte latent residual (`mla_res_int8`) cuts KL divergence `2.11x` and mean logit MAE `35.0%` at identical disk and RAM footprint.
- `mla_res_wht4` compresses `.blk` storage `1.97x` relative to `int8` while still beating `mla_drop_int8` on cosine (`0.995612` vs `0.994739`), KL (`0.000032` vs `0.000038`), MAE (`0.4415` vs `0.6543`), and exact stock perplexity (`1.0004` vs `1.0004`).

### 6.2 Real dense 32-head MHA: `Phi-3.5-mini-instruct-4bit` (`8K`, `head_dim=96`, `1,024` NVMe groups)

Receipt: [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json). Frozen 32-layer dense MHA (`32` KV heads per layer = `1,024` NVMe archives managed cleanly by `_L4FDPool`, non-power-of-2 `head_dim = 96 = 64 + 32`), `8,192` unique code tokens (`0` wraps), `32` eval tokens, `hot_window=512`, `l2_slots=256`, `l4_frac=1.0`, `ri=16`. Stock KV = `3,168.00 MiB` (`stock_ppl = 1.2559`).

| Arm (`Phi-3.5-mini-4bit`, `8K`, `dim=96`, `ri=16`) | Mean cos | Mean KL | Mean MAE | Max diff | PPL | Top-1 | GPU KV (`MiB`) | Host L4 (`MiB`) | NVMe `.blk` / Total (`MiB`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mha_drop_int8` (Baseline drop) | `0.987597` | `0.581278` | `2.1731` | `39.95` | `2.3460` | `29/32` | `314.07` | `2.15` | `1,496.88` / `1,588.56` | `7.45` |
| **`mha_res_int8` (Zero-Drop Residual)** | **`0.999793`** | **`0.002436`** | `0.8851` | **`8.19`** | **`1.2215`** | `31/32` | `313.55` | `190.94` | `1,496.88` / `1,588.56` | `0.44` |
| **`mha_res_wht4` (`96=(64,32)` WHT-4)** | **`0.999719`** | **`0.005100`** | **`0.8006`** | `12.39` | **`1.2127`** | `31/32` | `313.83` | `190.94` | **`808.31`** / `900.00` | `0.16` |
| **`mha_res_wht3` (`96=(64,32)` WHT-3)** | **`0.999552`** | **`0.019367`** | `1.0288` | `11.19` | `1.3252` | **`32/32`** | `314.22` | `190.94` | **`628.69`** / `720.37` | `0.16` |

This benchmark exposes the dense-code failure mode of naive sparse dropping most starkly: `mha_drop_int8` suffers a `+1.0901` perplexity spike (`1.2559 -> 2.3460`) and `39.95` max logit error. Adding the Value Moment Residual cuts KL **`238.6x`** (`0.581278 -> 0.002436`) and eliminates the perplexity collapse completely. Even `wht3` over `(64, 32)` zero-padding chunks cuts KL **`30.0x`** vs `int8` dropping and hits `32/32` top-1 agreement while shrinking `.blk` disk usage `2.38x`.

### 6.3 Real GQA: `Qwen2.5-7B-Instruct-1M-4bit` (`8K` live attach and `16K` dense-code audit)

Receipts: [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json) (live `horizonkv.attach()` at `8K`, `ri=16`, Stock KV = `462.00 MiB`, `stock_ppl = 10.3173`) and [`reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json`](reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json) (`16K` exact-budget `16/991 = 1.61%` cold blocks read, `stock_ppl = 1.1355`).

**Live `horizonkv.attach()` on `Qwen2.5-7B-Instruct-1M-4bit` (`8,192` unique code tokens, `32` eval tokens, `ri=16`):**

| Arm (`Qwen2.5-7B-1M-4bit`, `8K`, `ri=16`) | Mean cos | Mean KL | Mean MAE | PPL | Top-1 | GPU KV (`MiB`) | Host L4 (`MiB`) | NVMe `.blk` / Total (`MiB`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gqa_drop_int8` (Baseline drop) | `0.995605` | `0.027691` | `0.2573` | `10.8572` | `28/32` | `45.36` | `0.31` | `216.11` / `229.41` | `42.93` |
| **`gqa_res_int8` (Zero-Drop Residual)** | `0.998649` | **`0.006015`** | **`0.1389`** | `10.6984` | **`30/32`** | `55.76` | `27.54` | `216.11` / `229.41` | `3.30` |
| **`gqa_res_wht4` (Residual + WHT-4)** | **`0.998653`** | **`0.007147`** | **`0.1449`** | `10.6318` | **`30/32`** | `55.91` | `27.54` | **`111.33`** / `124.63` | `0.99` |
| **`gqa_res_wht3` (Residual + WHT-3)** | `0.998192` | **`0.007905`** | `0.1592` | **`10.5856`** | **`30/32`** | `56.20` | `27.54` | **`85.13`** / `98.44` | `0.96` |

At `16,384` unique code tokens (`v0.6.0` exact-budget `16/991 = 1.61%` cold blocks read), `fixed_moment_res_int8` cuts KL `3.03x` (`0.00751 -> 0.00248`) and MAE `41.9%` (`1.1438 -> 0.6650`), while `adaptive_moment_res_cwht4` (`3.88x` vs `fp16`) and `adaptive_moment_res_cwht3` (`5.12x` vs `fp16`) both continue to beat `fixed_drop_int8` on cosine, KL, and MAE (`32/32` top-1 across all arms).

### 6.4 PyTorch DeepSeek-V3 MLA: `60L x 1M` cold scaling and live `8L` `mps` parity

Receipt: [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json).

**Part A: Single-layer DeepSeek-V3 geometry (`d_c=512, d_pe=64`, `T=16,384`, `15,856` cold tokens, `991` blocks) projected linearly to `60L x 1,048,576` tokens (`fp16` baseline = `64.37 GiB`):**

| Codec (`TorchHorizonMLACache`) | `.blk` (`B/tok`) | Total (`B/tok`) | `.blk` vs `fp16` | Total vs `fp16` | Projected `60L x 1M` `.blk` | Projected `60L x 1M` Total | Needle recall | Mean query (`ms`) | Handoff valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int8` | `584.0` | `665.22` | `1.97x` | `1.73x` | `32.63 GiB` | `37.17 GiB` | `8/8` | `2.230` | `True` |
| **`wht4`** | **`296.0`** | `377.22` | **`3.89x`** | `3.05x` | **`16.54 GiB`** | **`21.08 GiB`** | **`8/8`** | `6.598` | `True` |
| **`wht3`** | **`224.0`** | `305.22` | **`5.14x`** | `3.77x` | **`12.52 GiB`** | **`17.06 GiB`** | **`8/8`** | `6.448` | `True` |

**Part B: Live 8-layer `transformers.DeepseekV3ForCausalLM` on Apple Silicon `mps` (`T=1,024`, `16` eval tokens, synthetic random weights, `stock_ppl = 508.3401`):**

| Arm (`DeepseekV3ForCausalLM`, `8L`, `mps`, `T=1,024`) | Mean cos | Mean KL | Mean MAE | Max diff | Top-1 vs Stock | `.blk` Disk (`B`) | Total Disk (`B`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `torch_mla_drop_int8` (Baseline drop) | `0.789030` | `0.011237` | `0.1169` | `0.8364` | `9/16` | `798,720` | `903,776` |
| **`torch_mla_res_int8` (`0 B` residual)** | `0.924255` | `0.003985` | `0.0704` | `0.3957` | **`13/16`** | `798,720` | `903,776` |
| **`torch_mla_res_wht4` (`0 B` res + WHT-4)** | **`0.927255`** | **`0.003832`** | **`0.0691`** | `0.3913` | **`13/16`** | **`430,080`** | `535,136` |
| **`torch_mla_res_wht3` (`0 B` res + WHT-3)** | `0.924373` | `0.003980` | `0.0707` | **`0.3807`** | **`13/16`** | **`337,920`** | `442,976` |

Across all three codecs (`int8`, `wht4`, `wht3`), enabling the zero-byte latent residual cuts KL `2.82x` to `2.93x`, halves max logit error (`0.8364 -> 0.3807..0.3957`), raises logit cosine from `0.789` to `0.924..0.927`, and improves top-1 token agreement from `9/16` to `13/16`.

---

## 7. Honest limitations, negative results, and `v0.8.0` kernel roadmap

We publish our empirical limits alongside our gains so practitioners can choose configurations accurately:

1. **CPU-side GQA/MHA residual and WHT decode latency.** On `Qwen2.5-7B-1M` (`8K`, `ri=16`), `gqa_drop_int8` decodes at `42.93 tok/s` through the fused Metal `flash_decode_int8_metal` kernel, while `gqa_res_int8` drops to `3.30 tok/s` and `gqa_res_wht4` drops to `0.99 tok/s` (and `Phi-3.5`'s `1,024` groups drop from `7.45` to `0.44` / `0.16 tok/s`). The cause is pure engineering, not algorithmic: in `v0.7.0`, `value_residual=True` scores moment boxes per head on CPU (bypassing Metal FlashDecode) and WHT decodes candidate blocks via Zig SIMD on CPU before copying to GPU.
2. **GQA/MHA moment-box Host RAM.** Unlike absorbed MLA (`0.00 MiB` Host RAM), GQA and MHA currently retain per-block `moment_box_dtype(d)` arrays in Host RAM when `value_residual=True` (`27.54 MiB` on `Qwen2.5-7B` at `8K`, `190.94 MiB` on `Phi-3.5` at `8K`; reported in `host_bytes()`).
3. **MLA RoPE phase drift under `refresh_interval > 1`.** As measured in Section 6.1 (`mla_res_wht4_ri16`), caching a single rotary centroid $pe_{\text{res}}$ across 16 decode steps increases KL from `0.000032` to `0.225461` while boosting decode `7.45x` (`23.55 tok/s`).
4. **High-effective-rank exact branch-and-bound pruning.** Real frozen `QSAIndexer` keys exhibit high spectral effective rank (`56.1` to `73.2` out of `128`, [`reports/phase11_v040_clustered_qbox_receipt.json`](reports/phase11_v040_clustered_qbox_receipt.json)), yielding `<0.5%` exact top-K pruning. Fixed-budget Dual-Channel selection paired with Zero-Drop Value Moment Residuals is therefore the practical production path, while Theorem 2/2b supplies an exact deterministic error bound when certification is required.
5. **External CUDA hardware coverage.** The live `DeepseekV3ForCausalLM` parity benchmark ran on Apple Silicon `mps` with synthetic weights; pretrained multi-billion `DeepSeek-V2/V3/R1` runs on multi-GPU NVIDIA/AMD CUDA/ROCm servers remain external-hardware verification work (reproducible directly via `scripts/53_bench_hf_torch_mla_e2e.py --device cuda --model deepseek-ai/DeepSeek-V2-Lite-Chat` and `scripts/56_bench_v070_frontier_multimodel.py`).

### `v0.8.0` Kernel Roadmap

1. **Fused Metal and CUDA/HIP FlashDecode with 1-slot residual and inline WHT unpack:** Fold `(v_res, log_z_res)` and fast Walsh-Hadamard 4-bit/3-bit dequantization directly into `palimpsest/mlx_x0/flash_decode.py` and `horizonkv/csrc/flash_decode_int8.cu` to recover `40+ tok/s` GQA/MHA decode speed with `value_residual=True` and `cold_quant="wht4"`.
2. Disk-streamed GQA moment boxes and Level-2 moment super-boxes: move GQA moment boxes onto NVMe beside `.box` so GQA matches absorbed MLA's `0.00 MiB` Host RAM profile at `1M` context.
3. **RoPE-aware intermediate MLA residual updates:** Store a compact low-rank or phase-binned rotary moment for `ri > 1` so `mla_res_wht4_ri16` retains both `23+ tok/s` speed and `<0.005` KL.

---

## 8. Reproduction

```bash
# Full test suite (native Zig SIMD + pure-Python fallback)
pytest -q
HKV_DISABLE_NATIVE=1 pytest -q

# Cell-by-cell receipt verification across all README tables
python -O scripts/verify_receipts.py

# v0.7.0 4-architecture live real-weights receipt (dry-run and full run)
python scripts/56_bench_v070_frontier_multimodel.py --dry-run
python scripts/56_bench_v070_frontier_multimodel.py --out reports/v070_frontier_multimodel_receipt.json

# v0.6.0 Qwen2.5-7B 16K dense-code exact-budget receipt
python scripts/55_bench_v060_certified_eps_real.py --out reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json
```

---

## References

- Chen et al. (2024). *ArkVale: Efficient Generative LLM Inference with Recallable Key-Value Eviction*. NeurIPS 2024.
- DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* and *DeepSeek-V3 Technical Report*.
- Guo et al. (2026). *Delta-Softmax Attention*. arXiv:2612.20844.
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM.
- Liu et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024.
- Sheng et al. (2023). *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*. ICML 2023.
- Sun et al. (2025). *ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference*. ICML 2025.
- Tang et al. (2024). *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*. ICML 2024.
- Xiao et al. (2024). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*. ICLR 2024.
- Xiao et al. (2026). *OasisKV*. arXiv:2608.08097.
- Zandieh et al. (2025). *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* and *TurboQuant*.
- Zhang et al. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS 2023.
- Zheng et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)*. NeurIPS 2024.

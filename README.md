# HorizonKV (HKV)

**Constant-VRAM and Constant-Host-RAM attention for frozen Transformers and MoEs via tomography-compiled tiered KV, single-dispatch Metal `int8` FlashDecoding, and NVMe Direct-I/O (`F_NOCACHE`) `L4` virtual attention.**

HorizonKV (`HKV`, engine codename `PALIMPSEST-X3 + L4`) retrofits stock pretrained dense Transformers, pure full-attention Sparse MoEs, and hybrid linear+sparse-attention MoEs (`Qwen4-35B-A3B`, `Qwen3-30B-A3B-Instruct-2507`, `Meta-Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-1.5B`) in **seconds to ~2 minutes with zero backbone weight retraining**. It replaces the linearly growing GPU KV cache with a flat **`10–56 MiB`** GPU KV working set, evaluates active tiers in a **single Metal `int8` FlashDecode dispatch**, and backs cold evicted KV with **NVMe Direct-I/O (`F_NOCACHE`) `L4` virtual attention (`0.000 MiB` permanent host RAM)** — achieving **strict `O(1)` GPU VRAM + `O(1)` Host RAM** all the way to **`1,048,576` tokens (`1M`)**.

---

## Headline Results (Apple Silicon, Zero Backbone Retraining)

Every number below resolves to a saved JSON receipt in [`reports/`](reports/). Hardware memory is measured via `mx.get_peak_memory()`, `mx.get_active_memory()`, and live OS Process RSS in isolated runs; GPU KV state, `L4` host RAM, and `L4` NVMe disk footprint are all reported explicitly.

### 1. Frontier `Qwen4-35B-A3B` (256 Experts, 1M Native) — Live `1,048,576`-Token Proof

Even with 30 linear-attention layers and Alibaba's built-in `QSAIndexer` sparse compute, stock `Qwen4-35B-A3B` still pins **`25.00 GiB` of GPU KV VRAM** across its 10 `full_attention` layers per 1M-token session (`100 GiB` at `B=4`). HorizonKV drops straight onto those 10 layers with zero weight edits ([`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py)), aligning `F_NOCACHE` NVMe `int8` paging to Qwen4's exact 4-token block granularity.

#### Isolated Stock vs HorizonKV Head-to-Head ([`reports/phase8_qwen4_35b_mem_receipt.json`](reports/phase8_qwen4_35b_mem_receipt.json))

| Mode (`Qwen4-35B-A3B-4bit-text`, `29.14 GiB` weights) | Context / Sessions | Peak GPU RAM | Full-Attn GPU KV (`Ratio`) | `L4` Host RAM | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock `Qwen4-35B-A3B` | `64K, B=1` | `32,732.8 MiB` | `1,600.0 MiB` (`1×`) | `0.000 MiB` | `0.0 MiB` | `1,794.9` | `62.6` |
| **HorizonKV NVMe `L4`** | `64K, B=1` | **`31,714.0 MiB`** | **`10.00 MiB` (`160×`)** | **`0.000 MiB`** | `665.6 MiB` | **`1,916.0` (`1.07×`)** | `58.6` |
| Stock `Qwen4-35B-A3B` | `256K, B=1` | `38,695.5 MiB` | `6,400.0 MiB` (`1×`) | `0.000 MiB` | `0.0 MiB` | `1,451.2` | `55.6` |
| **HorizonKV NVMe `L4`** | `256K, B=1` | **`31,714.8 MiB`** (`+0.8 MiB`!) | **`10.00 MiB` (`640×`)** | **`0.000 MiB`** | `2,662.5 MiB` | **`1,822.8` (`1.26×`)** | **`56.3` (`1.01×`)** |
| Stock `Qwen4-35B-A3B` | `256K, B=4` (`1M` tot) | `58,627.8 MiB` (`57.25 GiB`) | `25,600.0 MiB` (`1×`) | `0.000 MiB` | `0.0 MiB` | `1,193.9` | `59.0` |
| **HorizonKV NVMe `L4`** | **`256K, B=4` (`1M` tot)** | **`33,417.5 MiB` (`32.63 GiB`, `-24.6 GiB`!)** | **`40.00 MiB` (`640×`)** | **`0.000 MiB`** | `10,650.0 MiB` | **`1,733.2` (`1.45×`)** | **`57.1`** |

#### Live `1,048,576`-Token Stream & Multi-Depth Needle Recall on `Qwen4-35B-A3B` ([`reports/phase8_qwen4_35b_1m_receipt.json`](reports/phase8_qwen4_35b_1m_receipt.json))

| Tokens | Peak GPU RAM | Active GPU RAM | OS Process RSS | Full-Attn GPU KV | Stock Qwen4 KV | KV Compression | `L4` Host RAM | `L4` NVMe | Speed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `131,072` | **`30.97 GiB`** | **`30.15 GiB`** | **`29.85 GiB`** | **`10.00 MiB`** | `3.12 GiB` | `320.0×` | **`0.000 GiB`** | `1.30 GiB` | `1,735 t/s` |
| `262,144` | **`30.97 GiB`** | **`30.15 GiB`** | **`29.83 GiB`** | **`10.00 MiB`** | `6.25 GiB` | `640.0×` | **`0.000 GiB`** | `2.60 GiB` | `1,627 t/s` |
| `524,288` | **`30.97 GiB`** | **`30.15 GiB`** | **`29.84 GiB`** | **`10.00 MiB`** | `12.50 GiB` | `1,280.0×` | **`0.000 GiB`** | `5.20 GiB` | `1,303 t/s` |
| `786,432` | **`30.97 GiB`** | **`30.15 GiB`** | **`29.84 GiB`** | **`10.00 MiB`** | `18.75 GiB` | `1,920.0×` | **`0.000 GiB`** | `7.80 GiB` | `1,250 t/s` |
| **`1,048,576`** | **`30.97 GiB`** | **`30.15 GiB`** | **`29.85 GiB`** | **`10.00 MiB`** | **`25.00 GiB`** | **`2,560.0×`** | **`0.000 GiB`** | `10.40 GiB` | **`1,202 t/s`** |

- **`0.000 GiB` growth** in Peak GPU (`30.97 → 30.97 GiB`), Active GPU (`30.149 → 30.149 GiB`), and OS Process RSS (`29.852 → 29.849 GiB`) across **1,048,576 tokens**.
- **Live `1,048,576`-token recall:** **`6/8` (`75.0%`)** exact 7-digit passkeys retrieved live from positions `52K`, `187K`, `456K`, `591K`, `726K`, and `996K` at **`60.4 tok/s` decode** (`1,354.8 tok/s` avg prefill).

---

### 2. Pure 48-Layer Full-Attention Sparse MoE: `Qwen3-30B-A3B-Instruct-2507` (128 Experts, 256K Native)

To prove HorizonKV does not rely on linear-attention layers, we compiled `Qwen3-30B-A3B-Instruct-2507-4bit` (`48/48` pure full-attention layers, `30.5B` total / `3.3B` active) in **12.6 seconds** of tomography with zero weight updates. Receipt: [`reports/phase8_qwen3_30b_moe_receipt.json`](reports/phase8_qwen3_30b_moe_receipt.json).

| Mode (`Qwen3-30B-A3B-2507-4bit`, `48L/4KV`) | Context / Sessions | Peak GPU RAM | GPU KV State (`Ratio`) | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|
| Teacher full-KV | `64K, B=1` | `23,653.2 MiB` | `6,150.0 MiB` (`1×`) | `1,193.3` | `41.9` |
| **HorizonKV (`O(1)`)** | `64K, B=1` | **`16,942.7 MiB`** | **`42.38 MiB` (`145.1×`)** | **`1,822.3` (`1.53×`)** | **`62.0` (`1.48×`)** |
| Teacher full-KV | `128K, B=1` | `29,747.6 MiB` | `12,294.0 MiB` (`1×`) | `603.9` | `22.2` |
| **HorizonKV (`O(1)`)** | `128K, B=1` | **`16,943.0 MiB`** (`+0.3 MiB`) | **`42.38 MiB` (`290.1×`)** | **`1,630.6` (`2.70×`)** | **`56.6` (`2.55×`)** |
| Teacher full-KV | `256K, B=1` | `42,036.1 MiB` (`41.05 GiB`) | `24,582.0 MiB` (`1×`) | `260.8` | `11.5` |
| **HorizonKV (`O(1)`)** | **`256K, B=1`** | **`16,943.5 MiB` (`16.55 GiB`, `-24.5 GiB`!)** | **`42.38 MiB` (`580.0×`)** | **`1,597.6` (`6.13×`)** | **`58.6` (`5.10×`)** |
| Teacher full-KV | `128K, B=4` (`524K` tot) | `66,629.6 MiB` (`65.07 GiB`) | `49,176.0 MiB` (`1×`) | `544.2` | `21.2` |
| **HorizonKV (`O(1)`)** | **`128K, B=4` (`524K` tot)** | **`17,451.3 MiB` (`17.04 GiB`, `3.82×`!)** | **`169.52 MiB` (`290.1×`)** | **`1,581.5` (`2.91×`)** | **`57.4` (`2.71×`)** |

- **Live NVMe Direct-I/O `L4` Recall (`42.4 MiB` GPU KV, `0.000 MiB` permanent `L4` host RAM, zero retraining):**
  - **`128K` (`131,072` tokens, 10 depths):** **`100.0%` (`10/10`)** exact recall, `3.28 GiB` NVMe, **`638.8 tok/s` prefill** (faster than full-KV Teacher `603.9 tok/s`!).
  - **`64K` (`N=50` simultaneous random facts):** **`90.0%` (`9/10`)**, `1.63 GiB` NVMe, `1,009.5 tok/s` prefill.
  - Strict `chunk=1` held-out prose (`2.3K / 8K`): `+7.02% / +6.41%` with zero admission-gate training (`nov_only`).

---

### 3. Dense GQA Peak RAM & Metal FlashDecode Speed (`Llama-3.1-8B` & `Qwen2.5-7B`)

#### `Meta-Llama-3.1-8B-Instruct` (`56.61 MiB` flat GPU KV = **`289.5×` at 128K**, [`reports/phase7_llama31_8b_receipt.json`](reports/phase7_llama31_8b_receipt.json))

| Mode | Context / Sessions | Peak GPU RAM | Active GPU RAM | GPU KV State (`Ratio`) | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `128K, B=1` | `32,846.0 MiB` | `31,709.3 MiB` | `16,388.0 MiB` (`1×`) | `506.6` | `11.4` |
| Teacher full-KV (`bf16`) | `128K, B=3` | `64,994.0 MiB` | `64,493.3 MiB` | `49,155.0 MiB` (`1×`) | `488.4` | `14.1` |
| **`HKV bf16`** | `128K, B=1` | **`15,812.9 MiB`** (`2.08×`) | `15,461.3 MiB` | **`56.61 MiB` (`289.5×`)** | **`1,280.0` (`2.53×`)** | **`26.4` (`2.32×`)** |
| **`HKV int4`** | `128K, B=1` | **`5,288.6 MiB`** (`6.21×`) | `4,953.9 MiB` | **`56.61 MiB` (`289.5×`)** | **`1,124.3` (`2.22×`)** | **`51.4` (`4.51×`)** |
| **`HKV int4`** | **`128K, B=3`** | **`5,288.0 MiB` (`12.29×`)** | **`5,085.7 MiB` (`12.68×`)** | **`169.84 MiB` (`289.4×`)** | **`1,131.3` (`2.32×`)** | **`44.4` (`3.15×`)** |

#### `Qwen/Qwen2.5-7B` (`28.23 MiB` flat GPU KV = **`254.0×` at 128K**, [`reports/phase7_qwen7b_receipt.json`](reports/phase7_qwen7b_receipt.json))

| Mode | Context / Sessions | Peak GPU RAM | Active GPU RAM | GPU KV State (`Ratio`) | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `128K, B=1` | `23,013.6 MiB` | `21,697.9 MiB` | `7,169.8 MiB` (`1×`) | `366.6` | `4.8` |
| Teacher full-KV (`bf16`) | `128K, B=5` | `50,977.6 MiB` | `50,383.9 MiB` | `35,842.2 MiB` (`1×`) | `517.8` | `2.9` |
| **`HKV bf16`** | `128K, B=1` | **`14,842.1 MiB`** | `14,593.9 MiB` | **`28.23 MiB` (`254.0×`)** | **`1,697.2` (`4.63×`)** | **`29.9` (`6.23×`)** |
| **`HKV int4`** | `128K, B=1` | **`4,915.0 MiB`** (`4.68×`) | `4,677.0 MiB` | **`28.23 MiB` (`254.0×`)** | **`1,568.4` (`4.28×`)** | **`61.8` (`12.88×`)** |
| **`HKV int4`** | **`128K, B=5`** | **`4,915.3 MiB` (`10.37×`)** | **`4,810.2 MiB` (`10.47×`)** | **`141.15 MiB` (`253.9×`)** | **`1,567.8` (`3.03×`)** | **`55.9` (`19.28×`)** |

---

### 4. Official `THUDM/LongBench` — All 6 Tasks (`Meta-Llama-3.1-8B-Instruct`, `n=20` each)

All streaming baselines (`H2O-int8`, `Stream-SnapKV-int8`, `Stream-PyramidKV-int8`, `StreamingLLM`) are matched to the exact same `~56 MiB` GPU KV budget (`sink=16`, `int8`). Receipt: [`reports/phase7_llama31_8b_receipt.json`](reports/phase7_llama31_8b_receipt.json).

| Method | GPU KV | `L4` Host (mean) | HotpotQA | 2WikiMQA | Qasper | MultiFieldQA | PassageRetr | RepoBench-P | **6-Task Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `O(T)` | `0 MiB` | `54.50` | `42.33` | `38.49` | `59.53` | `100.00` | `39.67` | **`55.75%`** |
| **`HKV+L4 bf16`** | **`56.6 MiB`** | `282 MiB` | **`52.83`** | **`59.83`** | **`37.88`** | **`57.19`** | **`100.00`** | **`40.98`** | **`58.12%` (`104.2%`)** |
| **`HKV+L4 int4`** | **`56.6 MiB`** | `282 MiB` | `43.33` | `48.17` | `34.16` | `50.55` | **`100.00`** | **`46.59`** | **`53.80%` (`96.5%`)** |
| **`HKV bf16` (`O(1)`, no `L4`)** | **`56.6 MiB`** | **`0 MiB`** | **`48.72`** | `36.54` | `31.59` | `38.91` | **`35.00`** | **`42.78`** | **`38.92%`** |
| `H2O-int8` (`K=706`) | `56.4 MiB` | `0 MiB` | `40.33` | `39.17` | `33.62` | `38.49` | `10.00` | `41.99` | `33.93%` |
| `Stream-SnapKV-int8` | `56.4 MiB` | `0 MiB` | `28.68` | `28.38` | `23.73` | `44.68` | `10.00` | `32.19` | `27.94%` |
| `Stream-PyramidKV-int8` | `56.4 MiB` | `0 MiB` | `33.68` | `25.33` | `23.63` | `34.51` | `5.00` | `35.74` | `26.32%` |
| `StreamingLLM` (`W=432`) | `56.0 MiB` | `0 MiB` | `13.14` | `11.56` | `12.48` | `22.34` | `0.00` | `46.75` | `17.71%` |

---

### 5. Anti-Saturation Stress Benchmark (`64K`, `N ∈ {50, 200, 500}` Independent Random Facts)

Embeds `N` independent random `(entity, 7-digit passkey)` facts uniformly across a `65,536`-token held-out WikiText-2 document, prefills once, and probes 20 depths (`0%–95%`). Receipts: [`reports/phase7_anti_saturation_receipt.json`](reports/phase7_anti_saturation_receipt.json) & [`reports/phase8_nvme_l4_500_receipt.json`](reports/phase8_nvme_l4_500_receipt.json).

| Method (`Meta-Llama-3.1-8B-Instruct`, `T=65,536`) | GPU KV | `L4` Host RAM | `L4` NVMe | Prefill | `N = 50` | `N = 200` | `N = 500` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `8,192.0 MiB` | `0 MiB` | `0 MiB` | `891.6 tok/s` | `100.0%` | `100.0%` | `95.0%` (`19/20`) |
| **`HKV+L4-NVMe` (`F_NOCACHE`, `B=16` box)** | **`56.6 MiB` (`145×`)** | **`0.000 MiB`** | `2,231.1 MiB` | **`1,226.1 tok/s` (`1.38×`)** | — | — | **`95.0%` (`19/20`)** |
| **`HKV+L4-RAM` (`50%` retrieval groups)** | **`56.6 MiB` (`145×`)** | `2,101.7 MiB` | `0 MiB` | **`1,031–1,202 tok/s`** | **`95.0%`** | **`90.0%`** | **`95.0%` (`19/20`)** |
| `HKV bf16` (strict `O(1)`, no `L4`) | `56.6 MiB` | `0 MiB` | `0 MiB` | `1,476–1,708 tok/s` | `0.0%` | `5.0%` | `0.0%` |
| `H2O-int8` / `Stream-PyramidKV-int8` | `56.3 MiB` | `0 MiB` | `0 MiB` | — | **`0.0%`** | **`0.0%`** | **`0.0%`** |

With **NVMe Direct-I/O (`F_NOCACHE`) + Exact `B=16` Min-Max Box-Bound Indexing**, HorizonKV achieves **exact `95.0%` (`19/20`) parity with the `8,192 MiB` full-KV Teacher at `N=500` random facts** while using **`56.6 MiB` GPU KV**, **`0.000 MiB` permanent host RAM**, and **37.5% faster prefill than Teacher**.

---

### 6. RULER (`16K → 128K`), Strict Prose (`2.3K → 32K`), & Llama-3.1-8B 1M Streaming

- **Llama-3.1-8B RULER (`16K / 32K / 64K / 128K`):** Teacher `91.7 / 94.5 / 100.0 / 100.0%` vs **`HKV+L4 bf16` `91.7 / 91.7 / 100.0 / 100.0%`** & **`HKV+L4 int4` `100.0 / 91.7 / 100.0 / 100.0%`** vs `Stream-PyramidKV-int8` & `H2O-int8` **`0.0%`**.
- **Llama-3.1-8B Strict `chunk=1` Prose (`2.3K / 8K / 32K`):** **`HKV bf16` `+0.17% / +3.55% / +4.29%`** (all `< 5%`, vs `H2O +2.65% / +8.51% / +7.44%`).
- **Qwen2.5-7B RULER (`16K / 32K / 64K / 128K`):** `HKV` reaches `82.8 / 72.2 / 87.5 / 53.3%` (`128K` beats full-KV Teacher `44.4%`; all 4 streaming baselines **`0.0%`**). Strict prose: `+3.68% / +6.54% / +6.10%` (`X2`: `+1.13% / +5.95% / +5.28%`).
- **Llama-3.1-8B `1,048,576`-Token Streaming Proof ([`reports/phase7_1m_proof_receipt.json`](reports/phase7_1m_proof_receipt.json)):** Flat **`5.49 GiB` peak GPU RAM** (`56.61 MiB` GPU KV = **`2,315.2×`** vs `128.00 GiB` full KV), `1,068.2 tok/s` prefill, `48.2 tok/s` decode *(stock Llama-3.1-8B native RoPE stops at `128K`: `0/8` at 1M vs `100.0%` at `128K`; see Section 1 for live 1M recall on native-1M `Qwen4-35B-A3B`)*.

---

## Architecture

1. **Per-KV-Group Attention Tomography ([`palimpsest/compiler/allocate.py`](palimpsest/compiler/allocate.py)):** Profiles every `(layer, kv_group)` once (`12–18s`, zero weight edits) and allocates `L2_ep` slots by power law (`power=1.3`) where key-matching and value-copying induction heads live.
2. **Dual Prospective + Retrospective `L2` ([`palimpsest/mlx_x0/engine.py`](palimpsest/mlx_x0/engine.py)):** Splits the fixed `int8` GPU `L2` budget between a zero-state L1-exit learned prospective gate (`L2_ep`) and retrospective heavy-hitter store (`L2_hh`), behind `L0` sinks (`16` tok), `L1_hot` (`48+16`), and `L1_med` (`256`, `int8`). Supports dense GQA and `q_norm/k_norm` Sparse MoE (`Qwen3-MoE`).
3. **Single-Dispatch Fused Metal `int8` FlashDecoding ([`palimpsest/mlx_x0/flash_decode.py`](palimpsest/mlx_x0/flash_decode.py)):** Zero-copy flat `L2` packing + 8-warp Metal kernel (`~0.40 ms` across 32 layers of Llama-3.1-8B, max parity error `4.45e-4` vs fp32 ref).
4. **NVMe Direct-I/O (`F_NOCACHE`) `L4` Virtual Attention ([`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py)):**
   - **Generic Transformers & MoEs (`l4_archive.py`):** Archives strictly evicted `int8` K/V in packed 16-token blocks directly to NVMe (`F_NOCACHE`, `0.000 MiB` permanent host RAM, 100% disjoint across all 6 tiers), indexed by a 16× smaller exact `[floor(min), ceil(max)]` bounding-box file ($\text{UB}(q, b) = s_b (\max(q,0) \cdot b_{\max} + \min(q,0) \cdot b_{\min})$, zero RoPE phase loss) + Layer-by-Layer Flash Prefill + Per-Query-Head Exact Top-K Union (`[-1..+4]` spans).
   - **Hybrid `Qwen4-35B-A3B` (`qwen4_hkv.py`):** Aligns 4-token `int8` K/V + compressed `QSAIndexer` NVMe blocks with QD=16 parallel `F_NOCACHE` `pread` and entity-expanded query handoff, shrinking 1M full-attention GPU KV from `25.00 GiB` to `10.00 MiB` (`2,560×`).

---

## Quickstart & Reproduction

```bash
# Install editable package + pytest
pip install -e ".[dev]"

# Run self-contained unit & Metal kernel parity suite (38 tests)
pytest -q

# Optional: compile tomography + train zero-state admission gate (~2 min, zero backbone updates)
python scripts/35_tomography_mlx.py --model NousResearch/Meta-Llama-3.1-8B-Instruct --out reports/head_profiles_llama31_8b.json
python scripts/33_train_admission_gate.py --model NousResearch/Meta-Llama-3.1-8B-Instruct --out runs/phase6_llama31_8b/adm_gates_v3.npz

# Phase-8 Receipt A: Qwen4-35B-A3B live 1,048,576-token recall & Stock vs HorizonKV comparison
# (requires mlx-lm with qwen4_exp support, e.g. ml-explore/mlx-lm main)
python scripts/42_eval_qwen4_35b_1m.py --parity-test
python scripts/42_eval_qwen4_35b_1m.py --benchmark-1m --tokens 1048576 --chunk-size 1024 --out reports/phase8_qwen4_35b_1m_receipt.json
python scripts/42_eval_qwen4_35b_1m.py --mem-compare

# Phase-8 Receipt B: Qwen3-30B-A3B-Instruct-2507 (48/48 pure full-attention Sparse MoE)
python scripts/35_tomography_mlx.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit --out reports/head_profiles_qwen3_30b_moe.json
python scripts/41_eval_qwen3_30b_moe.py --out reports/phase8_qwen3_30b_moe_receipt.json

# Phase-8 Receipt C: 64K N=500 Anti-Saturation with NVMe Direct-I/O L4 (0.000 MiB host RAM)
python scripts/40_anti_saturation_benchmark.py --nvme-l4-only --densities 500 --out reports/phase8_nvme_l4_500_receipt.json

# Phase-7 Receipts: Llama-3.1-8B & Qwen2.5-7B master receipts (pass --skip-longbench if THUDM/LongBench not downloaded)
python scripts/41_eval_phase7_full_receipt.py --target llama3 --out reports/phase7_llama31_8b_receipt.json
python scripts/41_eval_phase7_full_receipt.py --target qwen7b --out reports/phase7_qwen7b_receipt.json
```

---

## Honest Scope & Known Limits

- **NVMe disk footprint on `L4`:** In NVMe Direct-I/O (`F_NOCACHE`) mode, both GPU VRAM (`10–56 MiB`) and permanent `L4` Host RAM (`0.000 MiB`) stay `O(1)`, while cold `int8` KV resides on NVMe SSD (`2.18 GiB` at `64K` `50%` groups on Llama-3.1-8B; `3.28 GiB` at `128K` on Qwen3-30B; `10.40 GiB` at `1M` on Qwen4-35B-A3B). Pure `O(1)` no-disk mode (`--no-l4`) remains available and outperforms H2O, PyramidKV, SnapKV, and StreamingLLM on LongBench and RULER while honestly saturating under 50–500 incompressible random facts.
- **Dense-attention prefill drift vs hybrid sparse prefill:** On pure dense-attention models (`Llama-3.1-8B`, `Qwen3-30B-A3B`), zero-drift Layer-by-Layer Flash Prefill (`1/L` transient KV on GPU, faster than full-KV Teacher at 64K–128K) yields `95%` at `64K N=500` and `100.0%` (`10/10`) at `128K`, whereas `O(1)` streaming prefill without intermediate `L4` queries drifts at `256K` (`0/8` on Qwen3-30B streaming-only vs `6/8` live at `1,048,576` tokens on `Qwen4-35B-A3B` with `QSAIndexer` + `HorizonKV NVMe L4`).
- **Backbone RoPE & MLA scope:** HorizonKV preserves exact RoPE positions; recall beyond a backbone's native RoPE horizon (`>128K` on stock Llama-3.1-8B, `>64K` on base Qwen2.5-7B without YaRN) is bounded by the frozen weights. Dense GQA, `q_norm/k_norm` Sparse MoE (`Qwen3-MoE`), and hybrid `QSAIndexer` MoE (`Qwen4-MoE`) are empirically receipted; MLA checkpoints (DeepSeek-V2/V3) require an adapter over latent `c_KV` and remain next.

# HorizonKV security architecture and threat model (NVMe L4 cache)

Spilling evicted KV blocks onto NVMe storage turns ephemeral compute state (data in use) into persistent storage (data at rest). For single-user local work on an encrypted laptop volume (FileVault or LUKS), plaintext temporary L4 files may be acceptable. In multi-tenant, enterprise, or sensitive agentic deployments, unencrypted NVMe KV files introduce four concrete risks:

1. Confidentiality (KV inversion): Raw KV tensors are not opaque. With access to the base model and a persisted L4 file, an attacker can mount the cache and prompt it to recover prior conversation text, credentials, or PII.
2. Integrity (out-of-band cache poisoning): Cold NVMe blocks bypass prompt-level guardrails. If a local process alters cold blocks on disk before they are paged back into Metal or CUDA, generation can be corrupted or hijacked.
3. Isolation (cross-session and cross-tenant bleed): Sharing a cache directory across agents or users without cryptographic separation risks cross-session splicing or collision.
4. Lifecycle (SSD wear-leveling): `unlink()` and `rm` do not erase underlying NAND flash pages because of SSD wear-leveling. Gigabytes of evicted state can remain forensically recoverable on flash until overwritten.

## Optional per-session AEAD encryption (`encrypt_l4=True`)

HorizonKV v0.3.0 provides optional hardware-accelerated **AES-256-GCM** authenticated encryption (`horizonkv/crypto.py`), built on `cryptography` (OpenSSL AES-NI on x86_64 and ARMv8 Crypto extensions on Apple Silicon, with zero custom cryptographic primitives).

- Each encrypted session generates a random 128-bit `session_salt` and derives distinct 256-bit subkeys per `(layer_idx, file_kind)` (`.kv`, `.idx`, `.idx_page`, `.sbox`, `.blk`, `.box`, manifest HMAC, and persisted state blobs) using RFC 5869 HKDF-SHA256.
- Record `i` sits at fixed random-access byte offset `i * (record_bytes + 20)` as `[4-byte big-endian write_epoch | ciphertext | 16-byte GCM tag]`, with 96-bit nonce `struct.pack(">IQ", write_epoch, record_idx)`.
  - On `Qwen4-35B-A3B`, encrypted `.idx` blocks are grouped into `16 KiB` (`64`-block) Super-Box pages (`kind="idx_page"`) so NVMe storage overhead stays at `+0.47%` and Python GIL contention stays low during background prefetch.
  - Within a live or continued session, `truncate()` increments `write_epoch` and records persisted `epoch_floors`, preventing nonce reuse and blocking old-epoch record replay at rewritten indices.
  - Resumed sessions open persisted base files read-only (`O_RDONLY`) and isolate post-resume appends into temporary overlay or delta files under fresh ephemeral keys and salts, so concurrent processes resuming the same snapshot never reuse GCM nonces.
- Every record binds `(session_salt, layer_idx, file_kind, record_idx, write_epoch)` in GCM AAD. Persisted manifests (`meta.json` and `session_meta.json`) carry an HKDF-derived HMAC-SHA256 tag (`manifest_mac_hex`) and bind the encrypted hot-state blob (`state.npz.enc` or `hot_state.pt.enc`) by both a per-save `save_id` in GCM AAD and a SHA-256 digest in the signed manifest. Bit-flips, truncations, hot-state swaps across saves, metadata edits, cross-layer or cross-position block swaps, and downgrade attempts (`encryption_key=...` or `require_encryption=True`) fail closed with `L4IntegrityError` before touching attention.
- When `encrypt_l4=True` is set without an explicit persistent key, HorizonKV generates an ephemeral 256-bit CSPRNG key in a mutable `bytearray` and overwrites the master key and derived subkey buffers in place with `ctypes.memset` on `close()` or `shred()`. Ephemeral sessions fail closed if `save_session()` is called without supplying an explicit persistent 32-byte key.
- Pass a 32-byte key (from an OS keychain, KMS, or environment variable via `hkv --encryption-key-env HKV_L4_KEY` or `horizonkv.crypto.key_from_env()`) to `save_session()` and `load_session()`. Persisted manifests store only public `session_salt`, `key_check`, and `manifest_mac_hex` (never the key). `hkv wrap` and `sitecustomize.py` scrub the key variable from `os.environ` after loading it and fail closed if encryption initialization fails.

## Backend coverage

| Backend | Live NVMe AES-256-GCM + crypto-shred | Encrypted `save_session()` / `load_session()` + key rotation | Notes |
|---|---|---|---|
| Apple MLX Qwen4 (`palimpsest/mlx_x0/qwen4_hkv.py`) | Yes | Yes | 16 KiB `.idx_page`, `O_RDONLY` base + RAM overlay |
| PyTorch / CUDA MLA (`horizonkv/torch_mla.py`) | Yes | Yes | `O_RDONLY` base + ephemeral-key NVMe delta overlay |
| Apple MLX DeepSeek MLA (`horizonkv/mla.py`) | Yes | Yes | `O_RDONLY` base + ephemeral-key NVMe delta overlay |
| Apple MLX GQA (`palimpsest/mlx_x0/l4_archive.py`, `horizonkv/gqa_cache.py`) | Yes | No | Session persistence is not yet implemented for GQA |
| Experimental vLLM v1 Connector (`horizonkv/vllm_connector.py`) | No | No | Plaintext prototype; do not use for encrypted L4 workloads |
| External TensorFold CLI wrapper (`hkv tf`) | No | No | Rejects `--encrypt-l4` / `--encryption-key-env` fail-closed |

## Honest security boundaries

- Per-record `epoch_floors` block splicing stale blocks within one live or continued session. If an attacker replaces an entire persisted session directory (manifest, data files, and hot-state blob together) with an older valid snapshot saved under the same persistent key, all internal MAC and AEAD checks still pass. Defending against whole-snapshot rollback requires an external monotonic version counter or per-save key rotation in your KMS or keychain.
- CPython immutable byte buffers, OpenSSL internal AES key schedules, and active Metal or CUDA KV tensors cannot be guaranteed physically zeroed in DRAM from Python alone, and OS paging, swap files, hibernation images, or core dumps can write live process RAM to disk. Crypto-shredding protects evicted NVMe L4 files against post-session and offline disk forensics, not against a privileged attacker inspecting live process memory or swap. On sensitive hosts, disable swap and core dumps (`ulimit -c 0`) or use OS memory locking (`mlock`) and encrypted swap.
- `horizonkv.attach(..., encrypt_l4=True)` requires `nvme_dir` and raises `ValueError` when `nvme_dir=None`, so callers cannot mistakenly assume in-RAM tensors are encrypted.
- `encrypt_l4=False` stays the default for backward compatibility and zero extra dependencies. Install with `pip install 'horizonkv[crypto]'` (or `pip install cryptography`) and enable via `encrypt_l4=True` or `hkv ... --encrypt-l4`.
- Never commit L4 keys to source control or store them beside session files. Supply per-tenant keys from your OS keychain, secrets manager, or HSM.

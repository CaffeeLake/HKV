"""Cross-engine session handoff contract, model fingerprinting, and manifest validation.

Implements the format/model identity contract for cross-engine prefill handoff (Issue #27)
and shares canonical 32-byte model/schema digests with the Zig/Python radix cold tier (Issue #28).

Zero GPU/Torch/MLX imports at module load time so standalone validators and CI checks run
anywhere with Python stdlib alone.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Union

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_SUPPORTED_TORCH_MLA_FORMAT_VERSION = 1
_SUPPORTED_QWEN4_VERSIONS = (1, 2)
_SUPPORTED_MLX_MLA_VERSIONS = (1, 2)
_SUPPORTED_GQA_FORMAT_VERSION = 1
_SUPPORTED_DELTA_SOFTMAX_FORMAT_VERSION = 1

# AEAD per-record framing overhead from horizonkv/crypto.py (4B BE epoch + 16B GCM tag)
_AEAD_RECORD_OVERHEAD = 20


def _canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding for cryptographic digest stability."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _extract_model_spec_from_object(model: Any) -> dict[str, Any]:
    """Extract deterministic architectural identity fields from an HF or MLX model object."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = getattr(model, "args", None)
    spec: dict[str, Any] = {}
    if cfg is not None:
        for attr, key in (
            ("model_type", "arch"),
            ("_name_or_path", "model_id"),
            ("num_hidden_layers", "num_layers"),
            ("num_attention_heads", "num_attention_heads"),
            ("num_key_value_heads", "num_key_value_heads"),
            ("head_dim", "head_dim"),
            ("hidden_size", "hidden_size"),
            ("vocab_size", "vocab_size"),
            ("kv_lora_rank", "kv_lora_rank"),
            ("qk_rope_head_dim", "qk_rope_head_dim"),
            ("qk_nope_head_dim", "qk_nope_head_dim"),
            ("v_head_dim", "v_head_dim"),
            ("rope_theta", "rope_theta"),
            ("max_position_embeddings", "max_position_embeddings"),
        ):
            val = getattr(cfg, attr, None)
            if val is not None and isinstance(val, (str, int, float, bool)):
                spec[key] = val
    if not spec:
        spec["model_class"] = f"{type(model).__module__}.{type(model).__qualname__}"
    return spec


def _parse_raw_sha256(value: str) -> Optional[str]:
    """Return normalized 64-char lowercase hex if `value` is a raw SHA-256 digest (or `sha256:<hex>`)."""
    s = value.strip()
    if s.lower().startswith("sha256:"):
        cand = s[7:].strip()
        if _HEX64_RE.match(cand):
            return cand.lower()
        raise ValueError(f"Invalid sha256 digest string: {value!r}")
    if _HEX64_RE.match(s):
        return s.lower()
    return None


def compute_model_fingerprint(
    model_or_spec: Union[str, Mapping[str, Any], Any],
    *,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a canonical model fingerprint dict containing a deterministic 64-hex `sha256`.

    Accepts:
      - A raw 64-hex SHA-256 digest or `"sha256:<64hex>"` string (preserved without double-hashing).
      - A model identifier string (e.g. `"Qwen/Qwen4-35B-A3B"`), hashed as `{"model_id": s}`.
      - A mapping of model metadata (`arch`, `num_layers`, `head_dim`, `rope_theta`, `kv_quant`,
        `weights_sha256`, `tokenizer_sha256`, etc.). If `"sha256"` is already present alongside
        fields, verifies its integrity and raises `ValueError` on tampering.
      - An HF `PreTrainedModel` or MLX model object (extracts `.config` / `.args` fields).
    """
    if isinstance(model_or_spec, bool) or isinstance(model_or_spec, (int, float)):
        raise TypeError(f"Unsupported model_fingerprint type: {type(model_or_spec).__name__}")

    if isinstance(model_or_spec, str):
        s = model_or_spec.strip()
        if not s:
            raise ValueError("model_fingerprint string must be non-empty.")
        raw_hex = _parse_raw_sha256(s)
        if raw_hex is not None and not extra:
            return {"sha256": raw_hex}
        fields: dict[str, Any] = {"sha256_ref": raw_hex} if raw_hex is not None else {"model_id": s}
        if extra:
            for k, v in extra.items():
                if k == "sha256":
                    raise ValueError("Do not pass 'sha256' inside extra; it is computed deterministically.")
                fields[str(k)] = v
        digest = hashlib.sha256(_canonical_json_bytes(fields)).hexdigest()
        fields["sha256"] = digest
        return fields

    if isinstance(model_or_spec, Mapping):
        clean: dict[str, Any] = {}
        embedded_sha: Optional[str] = None
        for k, v in model_or_spec.items():
            ks = str(k)
            if ks == "sha256":
                if not isinstance(v, str):
                    raise ValueError(f"Invalid model_fingerprint.sha256: {v!r}")
                parsed = _parse_raw_sha256(v)
                if parsed is None:
                    raise ValueError(f"Invalid model_fingerprint.sha256 (expected 64 hex chars): {v!r}")
                embedded_sha = parsed
            else:
                clean[ks] = v
        if extra:
            for k, v in extra.items():
                if str(k) == "sha256":
                    raise ValueError("Do not pass 'sha256' inside extra.")
                clean[str(k)] = v
        if not clean:
            if embedded_sha is None:
                raise ValueError("model_fingerprint mapping must contain at least one field or 'sha256'.")
            return {"sha256": embedded_sha}
        recomputed = hashlib.sha256(_canonical_json_bytes(clean)).hexdigest()
        if embedded_sha is not None and not extra and not hmac.compare_digest(embedded_sha, recomputed):
            raise ValueError(
                f"model_fingerprint integrity mismatch: embedded sha256={embedded_sha} != recomputed={recomputed}"
            )
        out = dict(clean)
        out["sha256"] = recomputed
        return out

    # Model object (HF / MLX)
    fields = _extract_model_spec_from_object(model_or_spec)
    if extra:
        for k, v in extra.items():
            if str(k) == "sha256":
                raise ValueError("Do not pass 'sha256' inside extra.")
            fields[str(k)] = v
    fields["sha256"] = hashlib.sha256(_canonical_json_bytes(fields)).hexdigest()
    return fields


def normalize_model_fingerprint(
    model_or_spec: Union[str, Mapping[str, Any], Any],
) -> dict[str, Any]:
    """Normalize any supported fingerprint input into a validated canonical dict with `sha256`."""
    return compute_model_fingerprint(model_or_spec)


def model_fingerprint_bytes32(model_or_spec: Union[str, Mapping[str, Any], bytes, bytearray, Any]) -> bytes:
    """Return the exact 32-byte raw SHA-256 digest for a model fingerprint (shared with `hkv_radix`)."""
    if isinstance(model_or_spec, (bytes, bytearray)):
        if len(model_or_spec) != 32:
            raise ValueError(f"Raw model fingerprint bytes must be exactly 32 bytes, got {len(model_or_spec)}")
        return bytes(model_or_spec)
    norm = normalize_model_fingerprint(model_or_spec)
    return bytes.fromhex(norm["sha256"])


def compute_layer_schema_hash(schema: Mapping[str, Any]) -> str:
    """Compute a deterministic 64-hex SHA-256 digest of a model's KV layer geometry schema."""
    if not isinstance(schema, Mapping) or not schema:
        raise ValueError("layer_schema must be a non-empty mapping.")
    return hashlib.sha256(_canonical_json_bytes(dict(schema))).hexdigest()


def require_session_model_fingerprint(
    manifest: Mapping[str, Any],
    session_dir: Union[str, Path],
    expected_model_fingerprint: Optional[Union[str, Mapping[str, Any], Any]] = None,
) -> Optional[dict[str, Any]]:
    """Validate a session manifest's `model_fingerprint` / `model_hash` BEFORE reading payloads.

    Always verifies internal consistency if `model_fingerprint` or `model_hash` is present.
    When `expected_model_fingerprint` is supplied, refuses by name if the manifest lacks a
    fingerprint or if its digest differs from the expected model fingerprint.
    """
    sdir = Path(session_dir)
    raw_fp = manifest.get("model_fingerprint")
    raw_hash = manifest.get("model_hash")

    saved_norm: Optional[dict[str, Any]] = None
    saved_hash: Optional[str] = None

    if raw_fp is not None:
        if not isinstance(raw_fp, (str, Mapping)):
            raise ValueError(
                f"Refusing to load session in {sdir}: invalid model_fingerprint type {type(raw_fp).__name__}."
            )
        try:
            saved_norm = normalize_model_fingerprint(raw_fp)
        except ValueError as exc:
            raise ValueError(
                f"Refusing to load session in {sdir}: invalid model_fingerprint ({exc})."
            ) from exc
        saved_hash = saved_norm["sha256"]

    if raw_hash is not None:
        if not isinstance(raw_hash, str):
            raise ValueError(
                f"Refusing to load session in {sdir}: invalid model_hash type {type(raw_hash).__name__}."
            )
        parsed_hash = _parse_raw_sha256(raw_hash)
        if parsed_hash is None:
            raise ValueError(
                f"Refusing to load session in {sdir}: malformed model_hash {raw_hash!r} (expected 64 hex chars)."
            )
        if saved_hash is not None and not hmac.compare_digest(saved_hash, parsed_hash):
            raise ValueError(
                f"Refusing to load session in {sdir}: model_hash ({parsed_hash}) disagrees with "
                f"model_fingerprint.sha256 ({saved_hash})."
            )
        saved_hash = parsed_hash
        if saved_norm is None:
            saved_norm = {"sha256": parsed_hash}

    if expected_model_fingerprint is not None:
        exp_norm = normalize_model_fingerprint(expected_model_fingerprint)
        exp_hash = exp_norm["sha256"]
        if saved_hash is None:
            raise ValueError(
                f"Refusing to load session in {sdir}: missing model_fingerprint/model_hash "
                f"(expected model_hash={exp_hash})."
            )
        if not hmac.compare_digest(saved_hash, exp_hash):
            raise ValueError(
                f"Refusing to load session in {sdir}: model_fingerprint mismatch "
                f"(saved model_hash={saved_hash}, expected model_hash={exp_hash})."
            )
    return saved_norm


def _resolve_strict_relpath(sdir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `sdir` (blocks absolute paths, `..`, external symlinks)."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid empty relative path in manifest under {sdir}: {rel_path!r}")
    p_rel = Path(rel_path)
    if p_rel.is_absolute():
        raise ValueError(f"Refusing absolute path in session manifest under {sdir}: {rel_path!r}")
    root = sdir.resolve()
    target = (root / p_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Session manifest path escapes session directory {sdir}: {rel_path!r}"
        ) from exc
    return target


def _check_file(
    sdir: Path,
    rel_path: str,
    *,
    expected_exact_bytes: Optional[int] = None,
    min_bytes: Optional[int] = None,
    expected_sha256: Optional[str] = None,
) -> int:
    target = _resolve_strict_relpath(sdir, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing session payload file in {sdir}: {rel_path!r}")
    size = target.stat().st_size
    if expected_exact_bytes is not None and size != expected_exact_bytes:
        raise ValueError(
            f"Payload file size mismatch in {sdir} for {rel_path!r}: "
            f"actual={size} bytes, expected={expected_exact_bytes} bytes."
        )
    if min_bytes is not None and size < min_bytes:
        raise ValueError(
            f"Payload file truncated in {sdir} for {rel_path!r}: "
            f"actual={size} bytes < minimum={min_bytes} bytes."
        )
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_sha, str(expected_sha256)):
            raise ValueError(
                f"Payload SHA-256 mismatch in {sdir} for {rel_path!r}: "
                f"actual={actual_sha}, expected={expected_sha256}."
            )
    return size


def _torch_mla_expected_record_sizes(lmeta: Mapping[str, Any], encrypted: bool) -> tuple[int, int, int]:
    """Return `(blk_rec_bytes, box_rec_bytes, sbox_rec_bytes)` for a Torch MLA layer metadata entry."""
    d_c = int(lmeta["kv_lora_rank"])
    d_pe = int(lmeta["qk_rope_head_dim"])
    B = int(lmeta["box_block_size"])
    cq = str(lmeta.get("cold_quant", "int8")).strip().lower()
    if cq in ("wht4", "wht3"):
        from horizonkv.wht_quant import wht_any_record_bytes

        bits = 4 if cq == "wht4" else 3
        blk_plain = B * (wht_any_record_bytes(d_c, bits) + wht_any_record_bytes(d_pe, bits) + 4)
    else:
        blk_plain = B * (d_c + d_pe + 8)
    box_plain = 2 * d_c + 2 * d_pe + 4
    sbox_plain = box_plain
    ov = _AEAD_RECORD_OVERHEAD if encrypted else 0
    return blk_plain + ov, box_plain + ov, sbox_plain + ov


def _qwen4_expected_record_sizes(lmeta: Mapping[str, Any], encrypted: bool) -> tuple[int, int, int, int]:
    """Return `(kv_rec_bytes, idx_rec_bytes, sbox_rec_bytes, idx_page_disk_bytes)` for Qwen4."""
    n_kv = int(lmeta["n_kv_heads"])
    dh = int(lmeta["head_dim"])
    di = int(lmeta["idx_dim"])
    cr = int(lmeta["compress_ratio"])
    sb = int(lmeta.get("sbox_size", 64))
    kv_plain = 2 * n_kv * cr * dh + 4 * n_kv * cr
    idx_plain = 2 * di
    sbox_plain = 2 * di + 2
    ov = _AEAD_RECORD_OVERHEAD if encrypted else 0
    idx_page_plain = sb * idx_plain
    return kv_plain + ov, idx_plain, sbox_plain + ov, idx_page_plain + ov


def validate_session_handoff(
    session_dir: Union[str, Path],
    *,
    expected_family: Optional[str] = None,
    expected_model_fingerprint: Optional[Union[str, Mapping[str, Any], Any]] = None,
    expected_layer_schema: Optional[Mapping[str, Any]] = None,
    check_payload_files: bool = True,
) -> dict[str, Any]:
    """Validate a HorizonKV session directory before loading or after cross-engine prefill handoff.

    Checks manifest structure, strict integer `format_version`/`version`, `model_fingerprint`
    integrity and match, layer offset uniformity, optional `expected_layer_schema` geometry,
    strict path containment, and (when `check_payload_files=True`) exact on-disk payload sizes
    and optional SHA-256 digests without loading weights or tensors onto GPU.
    """
    sdir = Path(session_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Session directory does not exist: {sdir}")

    torch_meta = sdir / "session_meta.json"
    mlx_meta = sdir / "meta.json"
    if torch_meta.is_file():
        manifest_path = torch_meta
        is_torch = True
    elif mlx_meta.is_file():
        manifest_path = mlx_meta
        is_torch = False
    else:
        raise FileNotFoundError(
            f"No session_meta.json or meta.json found in {sdir}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Session manifest in {sdir} must be a JSON object.")

    encrypted = manifest.get("encryption") is not None
    files_checked = 0
    total_payload_bytes = 0
    layer_schema: dict[str, Any] = {}

    if is_torch:
        fv = manifest.get("format_version")
        if type(fv) is not int or fv != _SUPPORTED_TORCH_MLA_FORMAT_VERSION:
            raise ValueError(
                f"Refusing session in {sdir}: unsupported format_version={fv!r} "
                f"(expected {_SUPPORTED_TORCH_MLA_FORMAT_VERSION})."
            )
        stype = manifest.get("session_type")
        if stype not in ("single_layer", "multi_layer"):
            raise ValueError(f"Unsupported Torch MLA session_type={stype!r} in {sdir}")
        family = "torch_mla"
        if expected_family is not None and expected_family != family:
            raise ValueError(
                f"Session family mismatch in {sdir}: saved={family!r}, expected={expected_family!r}."
            )
        saved_fp = require_session_model_fingerprint(manifest, sdir, expected_model_fingerprint)

        layers = [manifest["layer"]] if stype == "single_layer" else list(manifest.get("layers", []))
        if not layers:
            raise ValueError(f"Torch MLA session in {sdir} has no layers.")
        offsets = {int(lm["offset"]) for lm in layers}
        if len(offsets) > 1:
            raise ValueError(
                f"Torch MLA session in {sdir} has skewed layer offsets: {sorted(offsets)}."
            )
        offset = int(layers[0]["offset"])
        first = layers[0]
        layer_schema = {
            "session_type": stype,
            "num_layers": len(layers),
            "kv_lora_rank": int(first["kv_lora_rank"]),
            "qk_rope_head_dim": int(first["qk_rope_head_dim"]),
            "box_block_size": int(first["box_block_size"]),
            "sbox_size": int(first.get("sbox_size", 8)),
            "dtype": str(first.get("dtype", "")),
        }
        if expected_layer_schema:
            for k, v in expected_layer_schema.items():
                actual = layer_schema.get(k)
                if actual != v:
                    raise ValueError(
                        f"Layer schema mismatch in {sdir} on {k!r}: saved={actual!r}, expected={v!r}."
                    )

        hot_file = manifest.get("hot_state_file")
        if not isinstance(hot_file, str) or not hot_file:
            raise ValueError(f"Missing hot_state_file in {sdir}")
        _resolve_strict_relpath(sdir, hot_file)
        if check_payload_files:
            total_payload_bytes += _check_file(
                sdir,
                hot_file,
                min_bytes=1,
                expected_sha256=manifest.get("hot_state_sha256"),
            )
            files_checked += 1

        for lm in layers:
            blk_sz, box_sz, sbox_sz = _torch_mla_expected_record_sizes(lm, encrypted)
            n_blocks = int(lm.get("n_blocks", 0))
            n_sboxes = int(lm.get("n_sboxes", 0))
            for fk, n_rec, rec_sz in (
                ("blk_file", n_blocks, blk_sz),
                ("box_file", n_blocks, box_sz),
                ("sbox_file", n_sboxes, sbox_sz),
            ):
                rel = lm.get(fk)
                if rel is None:
                    if n_rec > 0 and fk != "sbox_file":
                        raise ValueError(
                            f"Torch MLA layer {lm.get('layer_idx')} in {sdir} declares {n_rec} "
                            f"records for {fk} but no file path."
                        )
                    continue
                _resolve_strict_relpath(sdir, str(rel))
                if check_payload_files:
                    total_payload_bytes += _check_file(
                        sdir, str(rel), expected_exact_bytes=n_rec * rec_sz
                    )
                    files_checked += 1

        return {
            "valid": True,
            "family": family,
            "format_version": fv,
            "session_dir": str(sdir),
            "num_layers": len(layers),
            "offset": offset,
            "model_hash": saved_fp["sha256"] if saved_fp is not None else None,
            "model_fingerprint": saved_fp,
            "encrypted": encrypted,
            "files_checked": files_checked,
            "total_payload_bytes": total_payload_bytes,
            "layer_schema": layer_schema,
        }

    # MLX sessions (Qwen4, MLA, GQA, Delta-Softmax)
    if manifest.get("format") == "horizonkv_qwen4_session" or any(
        isinstance(lm, dict) and lm.get("type") == "hkv_full_attn"
        for lm in manifest.get("layers", [])
    ):
        family = "qwen4"
        fv = manifest.get("version")
        if type(fv) is not int or fv not in _SUPPORTED_QWEN4_VERSIONS:
            raise ValueError(
                f"Refusing Qwen4 session in {sdir}: unsupported version={fv!r} (expected 2)."
            )
        if "format_version" in manifest:
            fv2 = manifest["format_version"]
            if type(fv2) is not int or fv2 not in _SUPPORTED_QWEN4_VERSIONS:
                raise ValueError(
                    f"Refusing Qwen4 session in {sdir}: unsupported format_version={fv2!r} (expected 2)."
                )
        if expected_family is not None and expected_family != family:
            raise ValueError(
                f"Session family mismatch in {sdir}: saved={family!r}, expected={expected_family!r}."
            )
        saved_fp = require_session_model_fingerprint(manifest, sdir, expected_model_fingerprint)
        layers = list(manifest.get("layers", []))
        full_layers = [lm for lm in layers if isinstance(lm, dict) and lm.get("type") == "hkv_full_attn"]
        if not full_layers:
            raise ValueError(f"Qwen4 session in {sdir} has no full-attention layers.")
        offsets = {int(lm["offset"]) for lm in full_layers}
        if len(offsets) > 1:
            raise ValueError(
                f"Qwen4 session in {sdir} has skewed full-attention layer offsets: {sorted(offsets)}."
            )
        offset = int(full_layers[0]["offset"])
        fl0 = full_layers[0]
        layer_schema = {
            "num_layers": len(layers),
            "num_full_attn_layers": len(full_layers),
            "n_kv_heads": int(fl0["n_kv_heads"]),
            "head_dim": int(fl0["head_dim"]),
            "idx_dim": int(fl0["idx_dim"]),
            "compress_ratio": int(fl0["compress_ratio"]),
            "sbox_size": int(fl0.get("sbox_size", 64)),
        }
        if expected_layer_schema:
            for k, v in expected_layer_schema.items():
                actual = layer_schema.get(k)
                if actual != v:
                    raise ValueError(
                        f"Layer schema mismatch in {sdir} on {k!r}: saved={actual!r}, expected={v!r}."
                    )
        state_file = str(manifest.get("state_file", "state.npz.enc" if encrypted else "state.npz"))
        _resolve_strict_relpath(sdir, state_file)
        if check_payload_files:
            total_payload_bytes += _check_file(
                sdir,
                state_file,
                min_bytes=1,
                expected_sha256=manifest.get("state_sha256"),
            )
            files_checked += 1
        for lm in full_layers:
            rel_prefix = lm.get("rel_disk_prefix")
            n_blocks = int(lm.get("n_blocks", 0))
            n_sboxes = int(lm.get("n_sboxes", 0))
            if rel_prefix is None:
                continue
            kv_sz, idx_sz, sbox_sz, idx_page_sz = _qwen4_expected_record_sizes(lm, encrypted)
            for ext, exp_bytes in (
                (".kv", n_blocks * kv_sz),
                (".idx", (n_sboxes * idx_page_sz) if encrypted else (n_blocks * idx_sz)),
                (".sbox", n_sboxes * sbox_sz),
            ):
                rel = f"{rel_prefix}{ext}"
                _resolve_strict_relpath(sdir, rel)
                if check_payload_files:
                    total_payload_bytes += _check_file(sdir, rel, expected_exact_bytes=exp_bytes)
                    files_checked += 1
        return {
            "valid": True,
            "family": family,
            "format_version": fv,
            "session_dir": str(sdir),
            "num_layers": len(layers),
            "offset": offset,
            "model_hash": saved_fp["sha256"] if saved_fp is not None else None,
            "model_fingerprint": saved_fp,
            "encrypted": encrypted,
            "files_checked": files_checked,
            "total_payload_bytes": total_payload_bytes,
            "layer_schema": layer_schema,
        }

    # Generic MLX families (mla, gqa, delta_softmax)
    fam = manifest.get("family")
    if fam == "mla" or any(
        isinstance(lm, dict) and lm.get("type") == "hkv_mla" for lm in manifest.get("layers", [])
    ):
        family = "mla"
        fv = manifest.get("version")
        if type(fv) is not int or fv not in _SUPPORTED_MLX_MLA_VERSIONS:
            raise ValueError(f"Refusing MLA session in {sdir}: unsupported version={fv!r} (expected 2).")
        hot_key = "state_file"
        sha_key = "state_sha256"
    elif fam == "gqa" or any(
        isinstance(lm, dict) and lm.get("type") == "hkv_gqa" for lm in manifest.get("layers", [])
    ):
        family = "gqa"
        fv = manifest.get("format_version")
        if type(fv) is not int or fv != _SUPPORTED_GQA_FORMAT_VERSION:
            raise ValueError(f"Refusing GQA session in {sdir}: unsupported format_version={fv!r}.")
        hot_key = "hot_state_file"
        sha_key = "hot_state_sha256"
    elif fam == "delta_softmax":
        family = "delta_softmax"
        fv = manifest.get("format_version")
        if type(fv) is not int or fv != _SUPPORTED_DELTA_SOFTMAX_FORMAT_VERSION:
            raise ValueError(
                f"Refusing Delta-Softmax session in {sdir}: unsupported format_version={fv!r}."
            )
        hot_key = "hot_state_file"
        sha_key = "hot_state_sha256"
    else:
        raise ValueError(f"Unrecognized HorizonKV session manifest in {sdir}: family={fam!r}")

    if expected_family is not None and expected_family != family:
        raise ValueError(
            f"Session family mismatch in {sdir}: saved={family!r}, expected={expected_family!r}."
        )
    saved_fp = require_session_model_fingerprint(manifest, sdir, expected_model_fingerprint)
    layers = list(manifest.get("layers", []))
    typed_layers = [
        lm for lm in layers if isinstance(lm, dict) and str(lm.get("type", "")).startswith("hkv_")
    ]
    offsets = {int(lm["offset"]) for lm in typed_layers if "offset" in lm}
    if len(offsets) > 1:
        raise ValueError(
            f"{family} session in {sdir} has skewed layer offsets: {sorted(offsets)}."
        )
    offset = int(manifest.get("offset", next(iter(offsets), 0)))
    layer_schema = {"num_layers": len(layers), "num_hkv_layers": len(typed_layers)}
    if expected_layer_schema:
        for k, v in expected_layer_schema.items():
            actual = layer_schema.get(k)
            if actual != v:
                raise ValueError(
                    f"Layer schema mismatch in {sdir} on {k!r}: saved={actual!r}, expected={v!r}."
                )
    hot_file = manifest.get(hot_key)
    if isinstance(hot_file, str) and hot_file:
        _resolve_strict_relpath(sdir, hot_file)
        if check_payload_files:
            total_payload_bytes += _check_file(
                sdir, hot_file, min_bytes=1, expected_sha256=manifest.get(sha_key)
            )
            files_checked += 1
    return {
        "valid": True,
        "family": family,
        "format_version": fv,
        "session_dir": str(sdir),
        "num_layers": len(layers),
        "offset": offset,
        "model_hash": saved_fp["sha256"] if saved_fp is not None else None,
        "model_fingerprint": saved_fp,
        "encrypted": encrypted,
        "files_checked": files_checked,
        "total_payload_bytes": total_payload_bytes,
        "layer_schema": layer_schema,
    }


__all__ = [
    "compute_model_fingerprint",
    "normalize_model_fingerprint",
    "model_fingerprint_bytes32",
    "compute_layer_schema_hash",
    "require_session_model_fingerprint",
    "validate_session_handoff",
]

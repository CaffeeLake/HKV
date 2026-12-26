"""HorizonKV CLI (`hkv`): zero-friction runner, chat, OpenAI server, universal wrapper, and TensorFold launcher."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import horizonkv
from horizonkv.attach import attach, cache_stats, close_cache


def get_sitehook_dir() -> Path:
    """Return the absolute path to `horizonkv/sitehook` containing `sitecustomize.py`."""
    return (Path(__file__).resolve().parent / "sitehook").resolve()


def build_wrap_env(
    *,
    nvme_dir: Optional[str | Path] = None,
    l4_frac: float = 0.50,
    hot_window: int = 512,
    l2_slots: int = 256,
    refresh_interval: int = 16,
    head_profiles: Optional[str | Path] = None,
    quiet: bool = False,
    base_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment with `PYTHONPATH` prepended by sitehook + `HKV_BOLT_ON=1`."""
    env = dict(os.environ if base_env is None else base_env)
    hook_dir = str(get_sitehook_dir())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if hook_dir not in parts:
        parts.insert(0, hook_dir)
    # Also ensure repo/package root is importable if running from editable/source tree
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    if pkg_parent not in parts:
        parts.append(pkg_parent)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["HKV_BOLT_ON"] = "1"
    env["HKV_L4_FRAC"] = str(float(l4_frac))
    env["HKV_HOT_WINDOW"] = str(int(hot_window))
    env["HKV_L2_SLOTS"] = str(int(l2_slots))
    env["HKV_REFRESH_INTERVAL"] = str(int(refresh_interval))
    if nvme_dir is not None and str(nvme_dir).strip():
        env["HKV_NVME_DIR"] = str(Path(nvme_dir).expanduser())
    else:
        env.pop("HKV_NVME_DIR", None)
    if head_profiles is not None and str(head_profiles).strip():
        env["HKV_HEAD_PROFILES"] = str(Path(head_profiles).expanduser())
    if quiet:
        env["HKV_QUIET"] = "1"
    return env


def _resolve_tf_bin(bin_name: str) -> str:
    p = Path(bin_name).expanduser()
    if p.is_file():
        return str(p)
    found = shutil.which(bin_name)
    if found:
        return found
    return bin_name


def build_tf_command(
    *,
    bin_name: str = "mlx_tf",
    nvme_dir: Optional[str | Path] = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct TensorFold (`mlx_tf` / `qwen4`) command with `--horizon-kv <dir>` auto-injected."""
    resolved = _resolve_tf_bin(bin_name)
    args = list(extra_args)
    if args and args[0] == "--":
        args = args[1:]

    has_hkv_flag = any(
        a == "--horizon-kv" or a.startswith("--horizon-kv=")
        for a in args
    )
    cmd = [resolved]
    if not has_hkv_flag:
        target_dir = (
            Path(nvme_dir).expanduser()
            if (nvme_dir is not None and str(nvme_dir).strip())
            else Path(tempfile.gettempdir()) / "horizonkv_tf"
        )
        cmd.extend(["--horizon-kv", str(target_dir)])
    cmd.extend(args)
    return cmd


def _register_qwen4_safe() -> None:
    try:
        from palimpsest.mlx_x0.qwen4_hkv import register_qwen4_mlx

        register_qwen4_mlx()
    except Exception:
        pass


def _peak_gpu_gib() -> float:
    try:
        import mlx.core as mx

        return float(mx.get_peak_memory()) / float(1024**3)
    except Exception:
        return 0.0


def _format_prompt(tokenizer: Any, prompt: str, system: Optional[str], use_chat_template: bool) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def _cmd_run(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe()
    mx.reset_peak_memory()

    print(f"[HorizonKV] Loading {args.model} ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Attached ({info.get('family', '?')}, "
        f"{info.get('patched_layers', '?')} layers, L4={info.get('nvme_dir') or 'RAM'})",
        file=sys.stderr,
    )

    prompt_text = _format_prompt(tokenizer, args.prompt, args.system, not args.no_chat_template)
    caches = model.make_cache()
    sampler = make_sampler(temp=float(args.temp))

    last_resp = None
    try:
        for resp in stream_generate(
            model,
            tokenizer,
            prompt=prompt_text,
            max_tokens=int(args.max_tokens),
            sampler=sampler,
            prompt_cache=caches,
            prefill_step_size=int(args.prefill_step_size),
        ):
            print(resp.text, end="", flush=True)
            last_resp = resp
        print()

        stats = cache_stats(caches)
        peak_gib = _peak_gpu_gib()
        prompt_tps = getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0
        gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
        gen_toks = getattr(last_resp, "generation_tokens", 0) if last_resp else 0
        prompt_toks = getattr(last_resp, "prompt_tokens", 0) if last_resp else 0
        print(
            f"\n[HorizonKV Telemetry] "
            f"Tokens: {prompt_toks} prompt + {gen_toks} gen | "
            f"GPU KV: {stats['gpu_kv_mib']:.2f} MiB | "
            f"L4 Host: {stats['l4_host_mib']:.4f} MiB | "
            f"L4 NVMe: {stats['l4_nvme_mib']:.2f} MiB | "
            f"Peak GPU: {peak_gib:.2f} GiB | "
            f"Speed: {prompt_tps:.1f} prefill / {gen_tps:.1f} tok/s",
            file=sys.stderr,
        )
    finally:
        close_cache(caches)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe()
    mx.reset_peak_memory()

    print(f"[HorizonKV] Loading {args.model} for interactive chat ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Ready ({info.get('family', '?')}, {info.get('patched_layers', '?')} layers, "
        f"L4={info.get('nvme_dir') or 'RAM'}). Commands: /clear, /stats, /quit",
        file=sys.stderr,
    )

    sampler = make_sampler(temp=float(args.temp))
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    caches = model.make_cache()

    try:
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                close_cache(caches)
                caches = model.make_cache()
                messages = [{"role": "system", "content": args.system}] if args.system else []
                print("[HorizonKV] Cache cleared.", file=sys.stderr)
                continue
            if user_text == "/stats":
                st = cache_stats(caches)
                print(
                    f"[HorizonKV] Offset: {st['offset']} | GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                    f"L4 Host: {st['l4_host_mib']:.4f} MiB | L4 NVMe: {st['l4_nvme_mib']:.2f} MiB | "
                    f"Peak GPU: {_peak_gpu_gib():.2f} GiB",
                    file=sys.stderr,
                )
                continue

            messages.append({"role": "user", "content": user_text})
            if getattr(tokenizer, "chat_template", None):
                full_prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                full_prompt = "\n".join(f"{m['role'].title()}: {m['content']}" for m in messages) + "\nAssistant:"

            # Rebuild clean cache for exact full conversation prefix (O(1) VRAM / O(1) Host RAM)
            close_cache(caches)
            caches = model.make_cache()

            print("Assistant> ", end="", flush=True)
            reply_parts: list[str] = []
            last_resp = None
            for resp in stream_generate(
                model,
                tokenizer,
                prompt=full_prompt,
                max_tokens=int(args.max_tokens),
                sampler=sampler,
                prompt_cache=caches,
                prefill_step_size=int(args.prefill_step_size),
            ):
                print(resp.text, end="", flush=True)
                reply_parts.append(resp.text)
                last_resp = resp
            print()
            messages.append({"role": "assistant", "content": "".join(reply_parts)})

            st = cache_stats(caches)
            gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
            print(
                f"[HorizonKV] GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                f"L4 Host: {st['l4_host_mib']:.4f} MiB | "
                f"L4 NVMe: {st['l4_nvme_mib']:.2f} MiB | "
                f"Peak GPU: {_peak_gpu_gib():.2f} GiB | {gen_tps:.1f} tok/s",
                file=sys.stderr,
            )
    finally:
        close_cache(caches)
    return 0


def _cmd_serve(args: argparse.Namespace, extra: Sequence[str]) -> int:
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
    )
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        *extra,
    ]
    print(
        f"[HorizonKV] Starting OpenAI-compatible server on http://{args.host}:{args.port} "
        f"(model={args.model}, L4={args.nvme_dir or 'RAM'})",
        file=sys.stderr,
    )
    return subprocess.call(cmd, env=env)


def _cmd_wrap(args: argparse.Namespace, cmd: Sequence[str]) -> int:
    command = list(cmd)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Error: `hkv wrap` requires a command after `--` (e.g. `hkv wrap -- python app.py`).", file=sys.stderr)
        return 2
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        quiet=args.quiet,
    )
    return subprocess.call(command, env=env)


def _cmd_tf(args: argparse.Namespace, extra: Sequence[str]) -> int:
    cmd = build_tf_command(bin_name=args.bin, nvme_dir=args.nvme_dir, extra_args=extra)
    bin_path = cmd[0]
    if not Path(bin_path).is_file() and shutil.which(bin_path) is None:
        print(
            f"Error: TensorFold binary {bin_path!r} not found in PATH. "
            f"Build TensorFold (`zig build -Doptimize=ReleaseFast`) or pass `--bin /path/to/{args.bin}`.",
            file=sys.stderr,
        )
        return 127
    # Ensure NVMe target directory exists if we injected --horizon-kv
    if "--horizon-kv" in cmd:
        idx = cmd.index("--horizon-kv")
        if idx + 1 < len(cmd):
            Path(cmd[idx + 1]).mkdir(parents=True, exist_ok=True)
    return subprocess.call(cmd)


def format_info() -> str:
    """Format HorizonKV installation, MLX/Metal status, and supported adapter summary."""
    mlx_ver = "not installed"
    mlx_lm_ver = "not installed"
    metal_status = "unavailable"
    device_str = "unknown"

    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "installed")
        device_str = str(mx.default_device())
        try:
            info = mx.device_info()
            arch = info.get("architecture", "Apple Silicon")
            max_mem_gib = info.get("memory_size", 0) / float(1024**3)
            metal_status = f"active ({arch}, {max_mem_gib:.1f} GiB unified)"
        except Exception:
            metal_status = "active" if "gpu" in device_str.lower() else "cpu-only"
    except Exception:
        pass

    try:
        import mlx_lm

        mlx_lm_ver = getattr(mlx_lm, "__version__", "installed")
    except Exception:
        pass

    lines = [
        f"HorizonKV v{horizonkv.__version__}",
        f"  Python       : {platform.python_version()} ({platform.system()} {platform.machine()})",
        f"  MLX          : {mlx_ver}  |  mlx-lm: {mlx_lm_ver}",
        f"  Metal Device : {device_str}  ({metal_status})",
        f"  Sitehook     : {get_sitehook_dir() / 'sitecustomize.py'}",
        "",
        "Supported Engine Adapters:",
        "  1. MLX Standard GQA   (Llama, Qwen2, Qwen3, Mistral, Gemma, Phi3)",
        "     -> HorizonGQACache + Metal int8 FlashDecoding + NVMe Direct-I/O L4",
        "  2. MLX Sparse MoE     (Qwen3-MoE, Mixtral)",
        "     -> HorizonGQACache + Tomography-Compiled Per-Group L2/L4",
        "  3. MLX Hybrid QSA     (Qwen4-MoE / qwen4_exp)",
        "     -> HorizonQwen4LayerCache + QD=16 NVMe Direct-I/O L4",
        "  4. MLX Latent MLA     (DeepSeek-V2, DeepSeek-V3, Kimi-K2)",
        "     -> HorizonMLACache + Absorbed-Space B=16 Box-Bound NVMe Direct-I/O L4",
        "  5. PyTorch / CUDA MLA (DeepSeek-V2, DeepSeek-V3, DeepSeek-V4)",
        "     -> horizonkv.torch_mla.HorizonTorchMLACache + Persistent NVMe Sessions",
        "  6. TensorFold Zig     (mlx_tf, qwen4)",
        "     -> `hkv tf` auto-injecting `--horizon-kv <dir>` Direct-I/O L4",
    ]
    return "\n".join(lines)


def _add_common_hkv_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--nvme-dir", type=str, default=None, help="Directory for Darwin F_NOCACHE NVMe Direct-I/O L4 store (RAM if omitted).")
    p.add_argument("--hot-window", type=int, default=512, help="L1_hot GPU sliding window tokens (default: 512).")
    p.add_argument("--l2-slots", type=int, default=256, help="Per-KV-group int8 L2 slots for GQA models (default: 256).")
    p.add_argument("--l4-frac", type=float, default=0.50, help="Fraction of GQA KV groups with L4 cold archive (default: 0.50).")
    p.add_argument("--refresh-interval", type=int, default=16, help="Decode working-set L4 refresh interval (default: 16).")
    p.add_argument("--head-profiles", type=str, default=None, help="Optional tomography head_profiles.json for GQA compilation.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkv",
        description="HorizonKV: Constant-VRAM & Constant-Host-RAM attention for MLX & TensorFold.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # hkv run
    p_run = sub.add_parser("run", help="Load any MLX model with HorizonKV bolted on and generate.")
    p_run.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_run.add_argument("--prompt", "-p", type=str, required=True, help="Input prompt text.")
    p_run.add_argument("--max-tokens", "-m", type=int, default=256, help="Maximum tokens to generate.")
    p_run.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy).")
    p_run.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_run.add_argument("--no-chat-template", action="store_true", help="Send raw prompt without chat template.")
    p_run.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size (default: 512).")
    _add_common_hkv_args(p_run)

    # hkv chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat with live HorizonKV telemetry.")
    p_chat.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_chat.add_argument("--max-tokens", "-m", type=int, default=512, help="Max tokens per turn.")
    p_chat.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (default: 0.6).")
    p_chat.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_chat.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size (default: 512).")
    _add_common_hkv_args(p_chat)

    # hkv serve
    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible mlx_lm.server with HorizonKV bolted on.")
    p_serve.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    _add_common_hkv_args(p_serve)

    # hkv wrap
    p_wrap = sub.add_parser("wrap", help="Run any command with HorizonKV sitehook bolted on automatically.")
    _add_common_hkv_args(p_wrap)
    p_wrap.add_argument("--quiet", action="store_true", help="Suppress HorizonKV stderr bolt-on banner.")
    p_wrap.add_argument("wrapped_cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with `--`).")

    # hkv tf
    p_tf = sub.add_parser("tf", help="Launch TensorFold (`mlx_tf` or `qwen4`) with `--horizon-kv` injected.")
    p_tf.add_argument("--bin", type=str, default="mlx_tf", help="TensorFold binary name or path (default: mlx_tf).")
    p_tf.add_argument("--nvme-dir", type=str, default=None, help="NVMe directory passed to `--horizon-kv`.")

    # hkv info
    sub.add_parser("info", help="Show HorizonKV version, MLX/Metal status, and supported engine adapters.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # For `wrap`, split cleanly at `--` so child flags like `--nvme-dir` or `--model` are never stolen
    if raw_argv and raw_argv[0] == "wrap" and "--" in raw_argv:
        sep = raw_argv.index("--")
        args = parser.parse_args(raw_argv[:sep])
        return _cmd_wrap(args, raw_argv[sep + 1 :])

    # For `serve` and `tf`, allow arbitrary pass-through arguments to the downstream server/binary
    if raw_argv and raw_argv[0] in ("serve", "tf"):
        args, extra = parser.parse_known_args(raw_argv)
        if args.command == "serve":
            return _cmd_serve(args, extra)
        return _cmd_tf(args, extra)

    args = parser.parse_args(raw_argv)
    if args.command == "info":
        print(format_info())
        return 0
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "chat":
        return _cmd_chat(args)
    if args.command == "wrap":
        return _cmd_wrap(args, args.wrapped_cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

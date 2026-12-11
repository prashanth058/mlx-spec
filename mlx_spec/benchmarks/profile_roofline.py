"""Profile Apple Silicon Metal verify-batch latency roofline (T = 1..32) for any MLX model."""

from __future__ import annotations

import argparse
import platform
import subprocess
import time


def _apple_chip_info() -> tuple[str, str]:
    chip = platform.machine()
    ram_gb = "unknown"
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        ram_gb = f"{round(mem_bytes / (1024**3))} GB"
    except Exception:
        pass
    return chip, ram_gb


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile MLX Metal speculative verify-batch roofline")
    parser.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--batches", default="1,2,4,6,8,12,16,24,32")
    args = parser.parse_args()

    import mlx.core as mx  # type: ignore
    from mlx_lm import load  # type: ignore
    from mlx_lm.models.cache import make_prompt_cache  # type: ignore

    chip, ram = _apple_chip_info()
    print(f"Hardware: {chip} ({ram} unified memory) | MLX {mx.__version__} | Model: {args.model}")

    model, _ = load(args.model)
    prompt = mx.array([100] * args.prompt_len, dtype=mx.uint32)[None]
    cache = make_prompt_cache(model)
    model(prompt, cache=cache)
    mx.eval([c.state for c in cache])

    batch_sizes = [int(x.strip()) for x in args.batches.split(",") if x.strip()]
    print()
    print("| Verify Batch `T` | Mean Step (ms) | Ratio vs `T=1` | Break-even Tok/Step |")
    print("| ---: | ---: | ---: | ---: |")

    t1_ms: float | None = None
    for T in batch_sizes:
        x = mx.array([200] * T, dtype=mx.uint32)[None]
        # Warmup kernel shape
        out = model(x, cache=cache)
        mx.eval(out)
        for c in cache:
            c.trim(T)

        times: list[float] = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            out = model(x, cache=cache)
            mx.eval(out)
            times.append((time.perf_counter() - t0) * 1000.0)
            for c in cache:
                c.trim(T)

        mean_ms = sum(times) / len(times)
        if t1_ms is None:
            t1_ms = mean_ms
        ratio = mean_ms / max(1e-6, t1_ms)
        print(f"| {T} | {mean_ms:.2f} ms | {ratio:.2f}× | >{ratio:.2f} |")


if __name__ == "__main__":
    main()

"""Reproducible benchmark on public llamaindex/ExtractBench (short split, Apache-2.0)."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from typing import Any

from ..engine import SpeculativeEngine
from ..proposers.suffix import SuffixCorpus, SuffixProposer


def _compact_schema(schema: Any) -> Any:
    """Strip long prose descriptions so schemas stay compact while preserving exact structure."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if k in ("description", "title", "examples", "$comment"):
                continue
            out[k] = _compact_schema(v)
        return out
    if isinstance(schema, list):
        return [_compact_schema(x) for x in schema]
    return schema


def _extract_pdf_text(pdf_path: str, max_chars: int = 16_000) -> str:
    import fitz  # type: ignore

    doc = fitz.open(pdf_path)
    parts: list[str] = []
    for idx, page in enumerate(doc, start=1):
        txt = page.get_text("text").strip()
        if txt:
            parts.append(f"--- Page {idx} ---\n{txt}")
    doc.close()
    return "\n\n".join(parts)[:max_chars]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _is_valid_json(text: str) -> bool:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        json.loads(t)
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark mlx-spec on llamaindex/ExtractBench (short split)")
    parser.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    parser.add_argument("--num-docs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-prompt-chars", type=int, default=14_000)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download  # type: ignore

    jsonl_path = hf_hub_download("llamaindex/ExtractBench", "short.jsonl", repo_type="dataset")
    all_rows = [json.loads(line) for line in open(jsonl_path, encoding="utf-8")]

    rng = random.Random(args.seed)
    candidates = list(all_rows)
    rng.shuffle(candidates)

    selected: list[dict[str, Any]] = []
    for row in candidates:
        if len(selected) >= args.num_docs:
            break
        pdf_local = hf_hub_download("llamaindex/ExtractBench", row["pdf"], repo_type="dataset")
        text = _extract_pdf_text(pdf_local, max_chars=args.max_prompt_chars)
        # Skip pure image scans without embedded text layer (OCR is outside decoding scope)
        if len(text.strip()) < 300:
            continue
        raw_schema = json.loads(row["data_schema"])
        compact = json.dumps(_compact_schema(raw_schema), separators=(",", ":"))
        if len(compact) > 12_000:
            continue
        selected.append(
            {
                "id": row["id"],
                "text": text,
                "schema_str": compact,
            }
        )

    print(f"Selected {len(selected)} born-digital documents from llamaindex/ExtractBench (short split, seed={args.seed})")
    print(f"Loading MLX model: {args.model} ...")
    engine = SpeculativeEngine(args.model)

    # Warmup GPU
    _ = engine.generate("Hi", max_tokens=4)

    configs = [
        ("Plain mlx-lm", "plain"),
        ("N-gram lookup (fixed K=32)", "fixed32"),
        ("N-gram lookup (adaptive Metal K<=15)", "adaptive"),
        ("N-gram + Schema Corpus (adaptive K<=15)", "corpus"),
    ]

    results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in configs}
    corpus = SuffixCorpus()

    for idx, doc in enumerate(selected, start=1):
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract all requested fields from the document into a single compact JSON object "
                    "matching the schema below. Use null for missing values. Output ONLY valid JSON.\n\n"
                    f"Schema:\n{doc['schema_str']}"
                ),
            },
            {"role": "user", "content": doc["text"]},
        ]

        base_tokens = None
        for cfg_name, mode in configs:
            if mode == "plain":
                res = engine.generate(messages, proposer=None, max_tokens=args.max_tokens)
                base_tokens = res.tokens
            elif mode == "fixed32":
                p = SuffixProposer(max_draft=32, adaptive_draft_len=False)
                res = engine.generate(messages, proposer=p, max_tokens=args.max_tokens, max_draft_tokens=32)
            elif mode == "adaptive":
                p = SuffixProposer(max_draft=15, adaptive_draft_len=True)
                res = engine.generate(messages, proposer=p, max_tokens=args.max_tokens, max_draft_tokens=15)
            else:
                p = SuffixProposer(max_draft=15, adaptive_draft_len=True, corpus=corpus)
                res = engine.generate(messages, proposer=p, max_tokens=args.max_tokens, max_draft_tokens=15)
                p.commit_to_corpus()

            results[cfg_name].append(
                {
                    "id": doc["id"],
                    "prompt_tokens": res.stats.prompt_tokens,
                    "gen_tokens": res.stats.generated_tokens,
                    "steps": res.stats.target_steps,
                    "tok_per_step": res.stats.tokens_per_step,
                    "decode_s": res.stats.decode_time_s,
                    "wall_s": res.stats.wall_time_s,
                    "tps": res.stats.generation_tps,
                    "exact": (res.tokens == base_tokens),
                    "valid_json": _is_valid_json(res.text),
                }
            )
        plain_r = results["Plain mlx-lm"][-1]
        adap_r = results["N-gram lookup (adaptive Metal K<=15)"][-1]
        print(
            f"[{idx:02d}/{len(selected)}] {doc['id']} | "
            f"prompt={plain_r['prompt_tokens']}t gen={plain_r['gen_tokens']}t | "
            f"plain={plain_r['decode_s']:.2f}s ({plain_r['tps']:.1f} t/s) -> "
            f"adaptive={adap_r['decode_s']:.2f}s ({adap_r['tps']:.1f} t/s, {adap_r['tok_per_step']:.2f} t/step, "
            f"{plain_r['decode_s']/max(1e-6, adap_r['decode_s']):.2f}x) exact={adap_r['exact']}"
        )

    # Print summary table
    print("\n### ExtractBench (`short` split, N=%d docs, seed=%d, model=%s)\n" % (len(selected), args.seed, args.model))
    print("| Configuration | Mean Decode (s) | Median (s) | P90 (s) | Mean Tok/Step | Mean Gen tok/s | Speedup | Exact Match |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    base_mean = statistics.mean(r["decode_s"] for r in results["Plain mlx-lm"])
    for cfg_name, _ in configs:
        rs = results[cfg_name]
        decs = [r["decode_s"] for r in rs]
        mean_d = statistics.mean(decs)
        med_d = statistics.median(decs)
        p90_d = _percentile(decs, 90)
        mean_tps_step = statistics.mean(r["tok_per_step"] for r in rs)
        mean_gen_tps = statistics.mean(r["tps"] for r in rs)
        speedup = base_mean / max(1e-6, mean_d)
        exact_pct = 100.0 * sum(1 for r in rs if r["exact"]) / len(rs)
        exact_str = "—" if cfg_name == "Plain mlx-lm" else f"{exact_pct:.0f}%"
        print(
            f"| {cfg_name} | {mean_d:.2f}s | {med_d:.2f}s | {p90_d:.2f}s "
            f"| {mean_tps_step:.2f} | {mean_gen_tps:.1f} | **{speedup:.2f}×** | {exact_str} |"
        )


if __name__ == "__main__":
    main()

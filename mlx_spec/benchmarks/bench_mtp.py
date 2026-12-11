"""Benchmark Stage 2: Native Qwen3.5 MTP draft head + 16k dynamic vocab + 8-bit draft on Apple Silicon MLX."""

from __future__ import annotations

import argparse
import json

from ..benchmarks.run_bench import INVOICE_DOCUMENT, LEASE_DOCUMENT, InvoiceExtractionSchema, LeaseAbstractSchema
from ..mtp_engine import MTPSpeculativeEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark native Qwen3.5 MTP speculative decoding on Apple Silicon MLX")
    parser.add_argument("--target-model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--mtp-source", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--draft-k", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    print(f"Loading target={args.target_model} + native MTP weights from {args.mtp_source} (8-bit quantized)...")
    engine = MTPSpeculativeEngine(
        args.target_model,
        mtp_source_repo=args.mtp_source,
        mtp_quantize_bits=8,
        restricted_vocab_size=16_384,
    )

    # Warmup
    _ = engine.generate_plain("Say ok.", max_tokens=4)

    lease_schema = json.dumps(LeaseAbstractSchema.model_json_schema(), separators=(",", ":"))
    inv_schema = json.dumps(InvoiceExtractionSchema.model_json_schema(), separators=(",", ":"))

    cases = [
        (
            "Lease JSON Extraction",
            [
                {"role": "system", "content": f"Extract fields as compact valid JSON matching this schema. Output JSON only.\n{lease_schema}"},
                {"role": "user", "content": LEASE_DOCUMENT},
            ],
            lease_schema,
        ),
        (
            "Invoice Table JSON",
            [
                {"role": "system", "content": f"Extract every field and all line items as compact valid JSON matching this schema. Output JSON only.\n{inv_schema}"},
                {"role": "user", "content": INVOICE_DOCUMENT},
            ],
            inv_schema,
        ),
    ]

    print()
    print("| Task | Config | Tokens | Steps | Tok/Step | Draft ms/tok | Gen tok/s | Decode (s) | Speedup | Exact |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for name, messages, schema_str in cases:
        schema_toks = engine.encode_prompt(schema_str)

        base = engine.generate_plain(messages, max_tokens=args.max_tokens)
        base_tps = base.stats.generation_tps
        print(
            f"| {name} | Plain Qwen3.5-4B | {base.stats.generated_tokens} | {base.stats.target_steps} "
            f"| {base.stats.tokens_per_step:.2f} | — | {base_tps:.1f} | {base.stats.decode_time_s:.2f}s | 1.00× | — |"
        )

        # Native MTP with full 248k vocab
        res_full = engine.generate_mtp(
            messages,
            num_draft_tokens=args.draft_k,
            max_tokens=args.max_tokens,
            use_restricted_vocab=False,
        )
        sp_full = res_full.stats.generation_tps / max(1e-6, base_tps)
        ex_full = "✓" if res_full.tokens == base.tokens else "≈"
        print(
            f"| {name} | + Native MTP (248k vocab, 8-bit) | {res_full.stats.generated_tokens} | {res_full.stats.target_steps} "
            f"| {res_full.stats.tokens_per_step:.2f} | {res_full.stats.draft_step_ms:.2f} ms "
            f"| {res_full.stats.generation_tps:.1f} | {res_full.stats.decode_time_s:.2f}s | **{sp_full:.2f}×** | {ex_full} |"
        )

        # Native MTP with dynamic 16k restricted vocab
        res_16k = engine.generate_mtp(
            messages,
            num_draft_tokens=args.draft_k,
            max_tokens=args.max_tokens,
            use_restricted_vocab=True,
            schema_tokens=schema_toks,
        )
        sp_16k = res_16k.stats.generation_tps / max(1e-6, base_tps)
        ex_16k = "✓" if res_16k.tokens == base.tokens else "≈"
        print(
            f"| {name} | + Native MTP (16k vocab, 8-bit) | {res_16k.stats.generated_tokens} | {res_16k.stats.target_steps} "
            f"| {res_16k.stats.tokens_per_step:.2f} | {res_16k.stats.draft_step_ms:.2f} ms "
            f"| {res_16k.stats.generation_tps:.1f} | {res_16k.stats.decode_time_s:.2f}s | **{sp_16k:.2f}×** | {ex_16k} |"
        )


if __name__ == "__main__":
    main()

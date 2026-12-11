"""Reproducible Stage 2 benchmark on public llamaindex/ExtractBench (short split) with Qwen3.5-4B native MTP.

Measures both latency/throughput AND ExtractBench deterministic field-level accuracy
(Unified Value F1, Non-Null Value F1, Valid JSON %, Truncation %, and Exact Parity).
Supports resumable JSONL checkpointing for full-split sweeps (all 115 born-digital docs).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

from .bench_extractbench import _compact_schema, _extract_pdf_text, _percentile
from .extractbench_eval import score_extractbench_doc
from ..mtp_engine import MTPSpeculativeEngine


DOMAIN_NAMES = {
    "domain:D1": "D1 Finance / Holdings",
    "domain:D2": "D2 Energy Regulatory",
    "domain:D3": "D3 Gov / Procurement",
    "domain:D4": "D4 Auto Valuation",
    "domain:D5": "D5 Supply Chain / Tx",
    "domain:D6": "D6 Healthcare EOB",
    "domain:D7": "D7 Legal / Bankruptcy",
    "domain:D8": "D8 Real Estate",
}


def _load_born_digital_short_docs(
    *,
    num_docs: int | None,
    seed: int,
    max_prompt_chars: int,
    max_schema_chars: int | None,
    use_all: bool,
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download  # type: ignore

    jsonl_path = hf_hub_download("llamaindex/ExtractBench", "short.jsonl", repo_type="dataset")
    all_rows = [json.loads(line) for line in open(jsonl_path, encoding="utf-8")]

    # Filter to born-digital documents (exclude P1/P2/P3 scanned/degraded/handwritten image-only PDFs)
    candidates = [
        r for r in all_rows if not any(t.startswith("perception:") for t in r.get("tags", []))
    ]
    if not use_all:
        rng = random.Random(seed)
        rng.shuffle(candidates)

    selected: list[dict[str, Any]] = []
    for row in candidates:
        if not use_all and num_docs is not None and len(selected) >= num_docs:
            break
        pdf_local = hf_hub_download("llamaindex/ExtractBench", row["pdf"], repo_type="dataset")
        text = _extract_pdf_text(pdf_local, max_chars=max_prompt_chars)
        if len(text.strip()) < 100:
            continue
        raw_schema = json.loads(row["data_schema"])
        compact = json.dumps(_compact_schema(raw_schema), separators=(",", ":"))
        if max_schema_chars is not None and len(compact) > max_schema_chars:
            compact = compact[:max_schema_chars]
        domain = next((t for t in row.get("tags", []) if t.startswith("domain:")), "domain:other")
        selected.append(
            {
                "id": row["id"],
                "domain": domain,
                "tags": row.get("tags", []),
                "text": text,
                "schema_str": compact,
                "expected_obj": json.loads(row["expected_output"]),
                "field_rules": json.loads(row["field_rules"]),
            }
        )
    return selected


def _summarize(
    configs: list[tuple[str, str]],
    results: dict[str, list[dict[str, Any]]],
    *,
    n_docs: int,
    target_model: str,
    draft_k: int,
    max_tokens: int,
) -> None:
    print(
        f"\n### ExtractBench (`short` born-digital, N={n_docs} docs, "
        f"model={target_model}, draft_k={draft_k}, max_tokens={max_tokens})\n"
    )
    print(
        "| Configuration | Mean E2E (s) | Mean Prefill (s) | Mean Decode (s) | Median Dec (s) | P90 Dec (s) "
        "| Mean Tok/Step | Draft ms/tok | Mean Gen tok/s | Decode Speedup | E2E Speedup |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    plain_key = configs[0][0] if configs[0][1] == "plain" else None
    base_dec = statistics.mean(r["decode_s"] for r in results[plain_key]) if plain_key and results[plain_key] else None
    base_e2e = statistics.mean(r["e2e_s"] for r in results[plain_key]) if plain_key and results[plain_key] else None

    for cfg_name, mode in configs:
        rs = results[cfg_name]
        if not rs:
            continue
        e2es = [r["e2e_s"] for r in rs]
        prefs = [r["prompt_s"] for r in rs]
        decs = [r["decode_s"] for r in rs]
        mean_e2e = statistics.mean(e2es)
        mean_pref = statistics.mean(prefs)
        mean_dec = statistics.mean(decs)
        med_dec = statistics.median(decs)
        p90_dec = _percentile(decs, 90)
        mean_step = statistics.mean(r["tok_per_step"] for r in rs)
        mean_dr = statistics.mean(r["draft_ms"] for r in rs)
        mean_tps = statistics.mean(r["tps"] for r in rs)
        dec_sp = (base_dec / max(1e-6, mean_dec)) if base_dec is not None else 1.0
        e2e_sp = (base_e2e / max(1e-6, mean_e2e)) if base_e2e is not None else 1.0
        dr_str = "—" if mode == "plain" else f"{mean_dr:.2f} ms"
        print(
            f"| {cfg_name} | {mean_e2e:.2f}s | {mean_pref:.2f}s | {mean_dec:.2f}s | {med_dec:.2f}s | {p90_dec:.2f}s "
            f"| {mean_step:.2f} | {dr_str} | {mean_tps:.1f} | **{dec_sp:.2f}×** | **{e2e_sp:.2f}×** |"
        )

    print("\n#### Extraction Accuracy & Parity\n")
    print(
        "| Configuration | Valid JSON | Truncated | Unified Value F1 | Unified P / R | Non-Null F1 "
        "| Valid-Only Unified F1 | Valid-Only Non-Null F1 | Exact Token Parity |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for cfg_name, mode in configs:
        rs = results[cfg_name]
        if not rs:
            continue
        valid_pct = 100.0 * sum(1 for r in rs if r["valid_json"]) / len(rs)
        trunc_pct = 100.0 * sum(1 for r in rs if r["truncated"]) / len(rs)
        u_f1 = 100.0 * statistics.mean(r["unified_f1"] for r in rs)
        u_p = 100.0 * statistics.mean(r["unified_precision"] for r in rs)
        u_r = 100.0 * statistics.mean(r["unified_recall"] for r in rs)
        nn_f1 = 100.0 * statistics.mean(r["non_null_f1"] for r in rs)
        valid_rs = [r for r in rs if r["valid_json"]]
        vu_f1 = 100.0 * statistics.mean(r["unified_f1"] for r in valid_rs) if valid_rs else 0.0
        vnn_f1 = 100.0 * statistics.mean(r["non_null_f1"] for r in valid_rs) if valid_rs else 0.0
        if mode == "plain" or plain_key is None:
            ex_str = "—"
        else:
            ex_known = [r for r in rs if r["exact"] is not None]
            ex_str = f"{100.0 * sum(1 for r in ex_known if r['exact']) / len(ex_known):.1f}%" if ex_known else "—"
        print(
            f"| {cfg_name} | {valid_pct:.1f}% | {trunc_pct:.1f}% | **{u_f1:.1f}%** | {u_p:.1f}% / {u_r:.1f}% "
            f"| **{nn_f1:.1f}%** | {vu_f1:.1f}% | {vnn_f1:.1f}% | {ex_str} |"
        )

    # Per-domain breakdown for the last config (typically MTP 16k)
    primary_name, primary_mode = configs[-1]
    primary_rs = results[primary_name]
    plain_by_id = {r["id"]: r for r in results[plain_key]} if plain_key else {}
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in primary_rs:
        by_dom[r["domain"]].append(r)

    if len(by_dom) > 1:
        print(f"\n#### Per-Domain Breakdown ({primary_name})\n")
        print(
            "| Domain | Docs | Valid JSON | Unified F1 | Non-Null F1 | Mean Tok/Step | Mean Gen tok/s | Decode Speedup |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for dom in sorted(by_dom.keys()):
            drs = by_dom[dom]
            label = DOMAIN_NAMES.get(dom, dom)
            v_pct = 100.0 * sum(1 for r in drs if r["valid_json"]) / len(drs)
            uf1 = 100.0 * statistics.mean(r["unified_f1"] for r in drs)
            nnf1 = 100.0 * statistics.mean(r["non_null_f1"] for r in drs)
            step = statistics.mean(r["tok_per_step"] for r in drs)
            tps = statistics.mean(r["tps"] for r in drs)
            if plain_by_id:
                p_decs = [plain_by_id[r["id"]]["decode_s"] for r in drs if r["id"] in plain_by_id]
                m_decs = [r["decode_s"] for r in drs if r["id"] in plain_by_id]
                sp_str = f"{sum(p_decs)/max(1e-6, sum(m_decs)):.2f}×" if p_decs else "—"
            else:
                sp_str = "—"
            print(f"| {label} | {len(drs)} | {v_pct:.0f}% | {uf1:.1f}% | {nnf1:.1f}% | {step:.2f} | {tps:.1f} | {sp_str} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Qwen3.5 native MTP + 16k vocab on llamaindex/ExtractBench")
    parser.add_argument("--target-model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--mtp-source", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--num-docs", type=int, default=6, help="Number of docs (ignored if --all is set)")
    parser.add_argument("--all", action="store_true", help="Run on ALL born-digital documents in ExtractBench short split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--draft-k", type=int, default=7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-prompt-chars", type=int, default=24_000)
    parser.add_argument("--max-schema-chars", type=int, default=24_000)
    parser.add_argument(
        "--modes",
        default="plain,mtp_16k",
        help="Comma-separated modes from: plain, mtp_full, mtp_16k",
    )
    parser.add_argument(
        "--output-jsonl",
        default=None,
        help="Optional path to stream/resume per-doc JSONL results",
    )
    args = parser.parse_args()

    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    mode_labels = {
        "plain": "Plain Qwen3.5-4B",
        "mtp_full": f"Native MTP 8-bit (248k vocab, K={args.draft_k})",
        "mtp_16k": f"Native MTP 8-bit (16k vocab, K={args.draft_k})",
    }
    configs = [(mode_labels[m], m) for m in mode_list]

    selected = _load_born_digital_short_docs(
        num_docs=args.num_docs,
        seed=args.seed,
        max_prompt_chars=args.max_prompt_chars,
        max_schema_chars=args.max_schema_chars,
        use_all=args.all,
    )
    print(
        f"Loaded {len(selected)} born-digital ExtractBench short docs "
        f"(modes={mode_list}, max_tokens={args.max_tokens}, draft_k={args.draft_k})",
        flush=True,
    )

    # Load existing checkpoint if resuming
    checkpoint_path = Path(args.output_jsonl) if args.output_jsonl else None
    cached: dict[tuple[str, str], dict[str, Any]] = {}
    if checkpoint_path and checkpoint_path.exists():
        with open(checkpoint_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cached[(rec["id"], rec["mode"])] = rec
        print(f"Resumed {len(cached)} cached (doc, mode) entries from {checkpoint_path}", flush=True)

    # Only load model if there is unfinished work
    need_model = any((doc["id"], m) not in cached for doc in selected for _, m in configs)
    engine: MTPSpeculativeEngine | None = None
    if need_model:
        engine = MTPSpeculativeEngine(
            args.target_model,
            mtp_source_repo=args.mtp_source,
            mtp_quantize_bits=8,
            restricted_vocab_size=16_384,
        )
        # GPU warmup on both plain and MTP paths
        warm_msgs = [{"role": "user", "content": 'Output {"ok": true}'}]
        if "plain" in mode_list:
            _ = engine.generate_plain(warm_msgs, max_tokens=16)
        if "mtp_full" in mode_list or "mtp_16k" in mode_list:
            _ = engine.generate_mtp(warm_msgs, num_draft_tokens=args.draft_k, max_tokens=16, use_restricted_vocab=True)

    results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in configs}
    t_run_start = time.perf_counter()

    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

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

        base_tokens: list[int] | None = None
        schema_toks: list[int] | None = None

        for cfg_name, mode in configs:
            key = (doc["id"], mode)
            if key in cached:
                rec = cached[key]
                if mode == "plain":
                    base_tokens = rec.get("_tokens")
                results[cfg_name].append(rec)
                continue

            assert engine is not None
            if mode == "plain":
                res = engine.generate_plain(messages, max_tokens=args.max_tokens)
                base_tokens = res.tokens
            elif mode == "mtp_full":
                res = engine.generate_mtp(
                    messages,
                    num_draft_tokens=args.draft_k,
                    max_tokens=args.max_tokens,
                    use_restricted_vocab=False,
                )
            else:
                if schema_toks is None:
                    schema_toks = engine.encode_prompt(doc["schema_str"])
                res = engine.generate_mtp(
                    messages,
                    num_draft_tokens=args.draft_k,
                    max_tokens=args.max_tokens,
                    use_restricted_vocab=True,
                    schema_tokens=schema_toks,
                )

            ev = score_extractbench_doc(res.text, doc["expected_obj"], doc["field_rules"])
            exact = (res.tokens == base_tokens) if (base_tokens is not None and mode != "plain") else None
            rec = {
                "id": doc["id"],
                "domain": doc["domain"],
                "mode": mode,
                "prompt_tokens": res.stats.prompt_tokens,
                "gen_tokens": res.stats.generated_tokens,
                "truncated": res.stats.generated_tokens >= args.max_tokens,
                "steps": res.stats.target_steps,
                "tok_per_step": res.stats.tokens_per_step,
                "draft_ms": getattr(res.stats, "draft_step_ms", 0.0),
                "prompt_s": res.stats.prompt_time_s,
                "decode_s": res.stats.decode_time_s,
                "e2e_s": res.stats.prompt_time_s + res.stats.decode_time_s,
                "tps": res.stats.generation_tps,
                "exact": exact,
                "valid_json": ev.valid_json,
                "unified_precision": ev.unified_precision,
                "unified_recall": ev.unified_recall,
                "unified_f1": ev.unified_f1,
                "non_null_precision": ev.non_null_precision,
                "non_null_recall": ev.non_null_recall,
                "non_null_f1": ev.non_null_f1,
                "tp": ev.tp,
                "pred_cells": ev.pred_cells,
                "gt_cells": ev.gt_cells,
                "nn_tp": ev.nn_tp,
                "nn_pred_cells": ev.nn_pred_cells,
                "nn_gt_cells": ev.nn_gt_cells,
            }
            if mode == "plain":
                # Keep token hash/list out of disk bloat, just compare within same run; store sha1 for resumed parity
                import hashlib

                tok_hash = hashlib.sha1(json.dumps(res.tokens).encode()).hexdigest()
                rec["tok_sha1"] = tok_hash
            else:
                import hashlib

                tok_hash = hashlib.sha1(json.dumps(res.tokens).encode()).hexdigest()
                rec["tok_sha1"] = tok_hash
                if exact is None and (doc["id"], "plain") in cached and "tok_sha1" in cached[(doc["id"], "plain")]:
                    rec["exact"] = (tok_hash == cached[(doc["id"], "plain")]["tok_sha1"])

            cached[key] = rec
            results[cfg_name].append(rec)
            if checkpoint_path:
                with open(checkpoint_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

            # Keep Metal allocator cache clean across 100+ long-context documents on 18 GB Macs
            import mlx.core as mx  # type: ignore

            mx.clear_cache()

        # Progress line
        p_r = results[configs[0][0]][-1]
        m_r = results[configs[-1][0]][-1]
        elapsed_m = (time.perf_counter() - t_run_start) / 60.0
        if len(configs) > 1 and configs[0][1] == "plain":
            sp = p_r["decode_s"] / max(1e-6, m_r["decode_s"])
            print(
                f"[{idx:03d}/{len(selected)} | {elapsed_m:5.1f}m] {doc['id']} | "
                f"pt={m_r['prompt_tokens']}t gen={m_r['gen_tokens']}t{'*' if m_r['truncated'] else ''} | "
                f"plain={p_r['decode_s']:.2f}s -> mtp16k={m_r['decode_s']:.2f}s "
                f"({m_r['tps']:.1f} t/s, {m_r['tok_per_step']:.2f} t/step, {sp:.2f}x) | "
                f"F1={100*m_r['unified_f1']:.1f}% (nn={100*m_r['non_null_f1']:.1f}%) "
                f"valid={m_r['valid_json']} exact={m_r['exact']}",
                flush=True,
            )
        else:
            print(
                f"[{idx:03d}/{len(selected)} | {elapsed_m:5.1f}m] {doc['id']} | "
                f"pt={m_r['prompt_tokens']}t gen={m_r['gen_tokens']}t{'*' if m_r['truncated'] else ''} | "
                f"dec={m_r['decode_s']:.2f}s ({m_r['tps']:.1f} t/s, {m_r['tok_per_step']:.2f} t/step) | "
                f"F1={100*m_r['unified_f1']:.1f}% (nn={100*m_r['non_null_f1']:.1f}%) valid={m_r['valid_json']}",
                flush=True,
            )

    _summarize(
        configs,
        results,
        n_docs=len(selected),
        target_model=args.target_model,
        draft_k=args.draft_k,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()

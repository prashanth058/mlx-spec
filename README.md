# mlx-spec

**Native MTP speculative decoding, 16k dynamic vocabulary slicing, 1-copy hybrid recurrent-state rollback, and Metal-tuned n-gram lookup for Apple Silicon MLX (`mlx-lm`).**

> **3.80× faster decode (`39.7 → 153.6 tok/s`, `6.99 tok/step`, `2.38×` end-to-end) on [`llamaindex/ExtractBench`](https://huggingface.co/datasets/llamaindex/ExtractBench) (`short` split, `N = 27`, `max_tokens = 2048`) on an Apple M3 Pro (18 GB) using stock `Qwen3.5-4B` native `mtp.*` weights — zero fine-tuning, `0.05%` F1 delta vs. plain decoding.**

---

## Why `mlx-spec`?

Apple Silicon Macs run at **batch size = 1** and are heavily **memory-bandwidth bound** during decoding — the theoretical optimum for speculative decoding. Yet stock `mlx-lm` currently:

1. **Drops native `mtp.*` weights on load** (`qwen3_5.py:354`, `qwen3_next.py:489`),
2. **Rejects hybrid recurrent/linear-attention caches (`ArraysCache`)** in `speculative_generate_step()`, and
3. **Has no dynamic per-request `lm_head` row slicing** (scoring all 248,320 vocab rows on every draft step) and **no model-free n-gram lookup**.

`mlx-spec` closes all of those gaps natively on Apple Silicon Metal:

* **Zero-Waste Native `mtp.*` Loader ([mtp_loader.py](mlx_spec/mtp_loader.py)):** Extracts *only* the ~230 MB of `mtp.*` tensors via HTTP byte-range requests from Hugging Face (without downloading multi-GB BF16 base shards) and quantizes the draft layer to **8-bit in MLX (~125 MB)**.
* **Native `Qwen35MTPHead` + Explicit Citation Attention Capture ([mtp_qwen35.py](mlx_spec/mtp_qwen35.py)):** Exact Qwen3.5/Qwen3-Next 1-layer MTP block with optional explicit softmax attention capture on selected heads + 2-layer `CitationSpanHead` for zero-extra-call word grounding.
* **Dynamic 16k Restricted Draft Vocabulary ([mtp.py](mlx_spec/proposers/mtp.py)):** Slices `lm_head` / `QuantizedEmbedding` per request to `16,384` tokens (`schema ∪ document ∪ top_8192`), cutting draft latency by **2.6×** (`4.47 ms → 1.73 ms/tok`) with full-vocab target verification.
* **Zero-Target-Replay 1-Copy Hybrid `GatedDeltaNet` Rollback ([mtp_engine.py](mlx_spec/mtp_engine.py)):** Keeps **1 copy** of each linear layer's recurrent state (instead of `K` copies) and commits only the `n_accept + 1` accepted slices via `gated_delta_update` — avoiding both state memory blowup and full Transformer replay.
* **Metal-Tuned N-gram Prompt Lookup ([suffix.py](mlx_spec/proposers/suffix.py)) + Schema Fast-Forward ([grammar.py](mlx_spec/proposers/grammar.py)):** 0 MB extra RAM fallback for models without MTP heads.

### How One Speculative Step Works

```text
1. Draft K=7 tokens (8-bit Qwen35MTPHead + 16k sliced lm_head -> ~1.7 ms/tok)
   [norm(embed(tok)), norm(h_target)] -> fc -> 1-layer Attention+MLP -> 16k lm_head -> d_1..d_7

2. Single target verify forward (T = K+1 = 8 tokens -> hits Metal 8-token sweet spot)
   - Full-attention layers (KVCache): append 8 tokens, trim rejected tail in O(1)
   - Linear layers (GatedDeltaNet / ArraysCache):
       save 1 pre-verify snapshot (conv_state, S_0) + tiny per-step inputs (q, k, v, g, beta)
       verify all 8 tokens against full 248k target vocab -> accept n in [0..7] + 1 bonus token

3. Zero-target-replay 1-copy rollback (only when n < K)
   restore (conv_state, S_0) -> replay ONLY gated_delta_update on accepted slices [0 : n+1]
   (zero full-Transformer replay, 1 state copy per linear layer instead of K)
```

---

## Measured Benchmarks — Apple M3 Pro (18 GB Unified Memory)

**Environment:** Apple M3 Pro (18 GB) • macOS 26 • `mlx 0.32.5` • `mlx-lm 0.32.2` • Greedy (`temp = 0.0`)

### 1. Stage 2 — Native `Qwen3.5-4B` 8-bit MTP + 16k Dynamic Vocab on `llamaindex/ExtractBench` (`short` split)

Born-digital PDF text extracted via PyMuPDF (`N = 27` paired docs — 5 `seed = 42` calibration docs + first 22 sequential born-digital `short.jsonl` docs, `max_tokens = 2048`, `draft_k = 7`, `mlx-community/Qwen3.5-4B-MLX-4bit` + stock `mtp.*` from `Qwen/Qwen3.5-4B`). Accuracy scored deterministically using ExtractBench `field_rules` comparators + Hungarian array-record alignment ([extractbench_eval.py](mlx_spec/benchmarks/extractbench_eval.py)).

#### Latency & Throughput (`N = 27`)

| Configuration | Mean E2E | Mean Prefill | Mean Decode | Median Dec | P90 Dec | Mean Tok/Step | Draft ms/tok | Mean Gen tok/s | Decode Speedup | E2E Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain `Qwen3.5-4B-MLX-4bit` | 28.15s | 5.72s | 22.43s | 18.70s | 50.43s | 1.00 | — | 39.7 | 1.00× | 1.00× |
| + Native MTP 8-bit (**16k vocab, `K=7`**) | **11.83s** | 5.92s | **5.91s** | **4.79s** | **12.66s** | **6.99** | **1.82 ms** | **153.6** | **3.80×** | **2.38×** |

*Peak decode speedup hit **4.27×** (`151.0 tok/s`, `7.33 tok/step` on `short/00581-2011-p0052`).*

#### Extraction Accuracy & Lossless Parity (`N = 27`)

| Configuration | Valid JSON | Truncated | Unified Value F1 | Unified P / R | Non-Null F1 | Valid-Only Unified F1 | Valid-Only Non-Null F1 | Exact Token Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Plain `Qwen3.5-4B-MLX-4bit` | 85.2% | 14.8% | **58.4%** | 60.4% / 56.7% | **40.6%** | 68.5% | 47.7% | — |
| + Native MTP 8-bit (**16k vocab, `K=7`**) | 85.2% | 14.8% | **58.3%** | 60.3% / 56.6% | **40.4%** | **68.5%** | 47.5% | 74.1% |

*Mean `|F1_plain − F1_mtp16k| = 0.05%` across all 27 docs (`20/27` bit-for-bit identical tokens; the remaining 7 diverge only on near-tie fp16 GEMV vs. GEMM rounding boundaries, known `mlx-lm` #1423 behavior).*

#### Ablation: Full 248k Vocab vs. 16k Dynamic Vocab (`N = 6`, `seed = 42`, `max_tokens = 512`)

| Configuration | Mean Decode (s) | Median (s) | Mean Tok/Step | Draft ms/tok | Mean Gen tok/s | Decode Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain `Qwen3.5-4B-MLX-4bit` | 12.86s | 12.65s | 1.00 | — | 38.7 | 1.00× |
| + Native MTP 8-bit (248k vocab, `K=7`) | 5.31s | 5.58s | 6.85 | 4.47 ms | 93.3 | **2.42×** |
| + Native MTP 8-bit (**16k dynamic vocab**, `K=7`) | **3.78s** | **4.01s** | **6.77** | **1.73 ms** | **131.9** | **3.41×** |

*Slicing `lm_head` per request from 248,320 → 16,384 rows cuts draft latency by **2.6×** (`4.47 ms → 1.73 ms/tok`) with negligible acceptance loss (`6.85 → 6.77 tok/step`).*

### 2. Stage 1 — Model-Free N-gram Prompt Lookup on `llamaindex/ExtractBench` (`short` split, `Qwen3-4B-Instruct-2507-4bit`)

For models **without** MTP heads (`N = 10` docs, `seed = 42`, `max_tokens = 1024`, **0 MB extra RAM**):

| Configuration | Mean Decode (s) | Median (s) | P90 (s) | Mean Tok/Step | Mean Gen tok/s | Speedup | Exact Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Plain `mlx-lm` | 19.05s | 19.96s | 29.07s | 1.00 | 37.2 | 1.00× | — |
| N-gram lookup (fixed `K=32`, CUDA default) | 31.42s | 29.71s | 46.26s | 2.51 | 22.4 | **0.61×** | 90% |
| N-gram lookup (adaptive `K≤15` for Metal) | 13.47s | 12.98s | 22.81s | 2.32 | 53.1 | **1.41×** | 90% |
| N-gram + Cross-Doc Corpus (adaptive `K≤15`) | **11.71s** | **10.80s** | **17.00s** | **2.60** | **60.5** | **1.63×** | 90% |

#### Why Fixed `K=32` Slows Down Apple Silicon (M3 Pro Metal Verify-Batch Profile)

| Verify Batch `T` | Mean Step (ms) | Ratio vs `T=1` | Break-even Tok/Step |
| ---: | ---: | ---: | ---: |
| 1 | 21.45 ms | 1.00× | >1.00 |
| **8** | **27.83 ms** | **1.30×** | **>1.30** |
| 16 | 43.14 ms | 2.01× | >2.01 |
| 32 | 77.09 ms | 3.59× | >3.59 |

On M3 Pro, Metal quantized GEMM latency jumps in **8-token staircases**. Keeping `K=7` (`T=8`) for MTP and adaptive `K≤15` for n-gram lookup stays in the sweet spot.

---

## Quick Start

```bash
pip install -e ".[bench,dev]"
```

### Native Qwen3.5 MTP + 16k Dynamic Vocab

```python
from mlx_spec import MTPSpeculativeEngine

engine = MTPSpeculativeEngine(
    "mlx-community/Qwen3.5-4B-MLX-4bit",
    mtp_source_repo="Qwen/Qwen3.5-4B",   # downloads ONLY the ~230 MB mtp.* tensors
    mtp_quantize_bits=8,
    restricted_vocab_size=16_384,
)

result = engine.generate_mtp(
    [{"role": "user", "content": "Extract JSON from: Invoice #42, Acme Corp, Total $1,250.00"}],
    num_draft_tokens=7,
    max_tokens=256,
    use_restricted_vocab=True,
)
print(result.text)
print(f"{result.stats.tokens_per_step:.2f} tok/step | {result.stats.generation_tps:.1f} tok/s | draft {result.stats.draft_step_ms:.2f} ms/tok")
```

### Reproduce All Benchmarks on Your Mac

```bash
# 1. Profile your Mac's Metal verify-batch roofline (M1/M2/M3/M4)
mlx-spec-profile --model mlx-community/Qwen3-4B-Instruct-2507-4bit

# 2. Reproduce Stage 2: Native Qwen3.5 MTP + 16k vocab on ExtractBench (latency + Unified Value F1, resumable)
mlx-spec-extractbench-mtp --num-docs 27 --max-tokens 2048 --draft-k 7 --modes plain,mtp_16k --output-jsonl results.jsonl
# Or run the full 115 born-digital short split (resumes automatically if interrupted):
mlx-spec-extractbench-mtp --all --max-tokens 2048 --draft-k 7 --modes plain,mtp_16k --output-jsonl results.jsonl

# 3. Reproduce Stage 1: Model-free n-gram lookup on ExtractBench (short)
mlx-spec-extractbench --num-docs 10 --seed 42

# 4. Run unit & parity tests
pytest -v
```

## Current Scope & Limitations

* **Supported MTP models:** Verified on dense `Qwen3.5-4B-MLX-4bit` (architecture also supports dense `Qwen3.5-9B` / `27B`). Sparse MoE MTP checkpoints (e.g., `Qwen3.5-35B-A3B`) are not wired yet.
* **Sampling:** Currently greedy (`temp = 0.0`) for deterministic structured extraction; lossless stochastic rejection sampling (`temp > 0`) is next.
* **Citation grounding:** `MTPAttentionWithCapture` and `CitationSpanHead` implement the draft-layer attention capture and inference path (with an untrained peak-attention fallback); fine-tuned citation span weights are planned for Stage 3.
* **ExtractBench scope:** Benchmarks cover born-digital PDFs with embedded text (`115/252` in the `short` split); scanned/handwritten image-only PDFs require OCR or VLM vision encoding, which is outside text decoding.

## Roadmap

* [x] **Stage 1:** Lossless MLX verification engine, Metal verify-batch profiler, adaptive n-gram lookup + cross-doc corpus, JSON schema fast-forwarding.
* [x] **Stage 2:** Zero-waste range-request `mtp.*` loader, native `Qwen35MTPHead` (8-bit quantized), per-request 16k dynamic `lm_head` slicing, zero-target-replay 1-copy hybrid `GatedDeltaNet` rollback, draft-layer attention capture + 2-layer `CitationSpanHead`, ExtractBench benchmarks.
* [ ] **Stage 3:** Drop-in `Eagle3Proposer` for Hugging Face EAGLE-3 checkpoints + fine-tuned extraction MTP/citation weights for 4B/9B/27B MLX checkpoints.

## License

MIT

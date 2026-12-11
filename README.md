# mlx-spec

Native Qwen3.5 MTP speculative decoding, per-request 16k vocab slicing, and 1-copy hybrid `GatedDeltaNet` rollback for Apple Silicon MLX (`mlx-lm`).

## Benchmarks (Apple M3 Pro, 18 GB)

Tested on born-digital PDFs from [`llamaindex/ExtractBench`](https://huggingface.co/datasets/llamaindex/ExtractBench) (`short` split, `N = 27`, `max_tokens = 2048`, greedy `temp = 0.0`) using `mlx-community/Qwen3.5-4B-MLX-4bit` + stock `mtp.*` weights from `Qwen/Qwen3.5-4B` (no fine-tuning):

| Mode | Mean E2E | Mean Decode | Tok/Step | Gen tok/s | Decode Speedup | Unified Value F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain `Qwen3.5-4B-MLX-4bit` | 28.15s | 22.43s | 1.00 | 39.7 | 1.00× | 58.4% |
| + Native MTP 8-bit (`16k vocab`, `K=7`) | **11.83s** | **5.91s** | **6.99** | **153.6** | **3.80×** | **58.3%** |

* **End-to-end speedup (including ~5.8s prefill):** `2.38×` (`P90` decode: `50.43s → 12.66s`, peak `4.27×`).
* **Accuracy parity:** Valid JSON is `85.2%` for both (`68.5%` Unified F1 on non-truncated docs; mean `|ΔF1| = 0.05%`, `20/27` bit-for-bit identical tokens).
* **Why 16k vocab slicing matters:** On `N = 6` (`max_tokens = 512`), projecting all 248,320 tokens took `4.47 ms/tok` (`2.42×` speedup); slicing `lm_head` per request to 16,384 tokens cut draft latency to `1.73 ms/tok` (`3.41×` speedup, `6.85 → 6.77 tok/step`).
* **Why `K = 7` on M3 Pro:** Verify-step latency jumps in 8-token steps (`T=1`: `21.5 ms`, `T=8`: `27.8 ms`, `T=16`: `43.1 ms`, `T=32`: `77.1 ms`). Large CUDA draft lengths (`K=32`) actually slow Apple Silicon down (`0.61×` on n-gram lookup); keeping `T=8` (`K=7`) stays in the sweet spot.

## What this adds over stock `mlx-lm`

Stock `mlx-lm` drops `mtp.*` weights on load (`qwen3_5.py:354`, `qwen3_next.py:489`) and rejects hybrid `ArraysCache` (`GatedDeltaNet`) layers in `speculative_generate_step()`. `mlx-spec` adds:

* **Byte-range `mtp.*` loader** ([mtp_loader.py](mlx_spec/mtp_loader.py)) — downloads only the ~230 MB of `mtp.*` tensors from Hugging Face (skipping multi-GB BF16 base shards) and quantizes the draft layer to 8-bit (~125 MB in RAM).
* **16k dynamic vocab slicing** ([mtp.py](mlx_spec/proposers/mtp.py)) — slices `lm_head` / `QuantizedEmbedding` per request to `schema ∪ prompt ∪ top 8k` tokens during drafting while verifying against the full 248k target vocab.
* **1-copy hybrid `GatedDeltaNet` rollback** ([mtp_engine.py](mlx_spec/mtp_engine.py)) — saves 1 pre-verify snapshot per linear layer and replays only `gated_delta_update` on the `n + 1` accepted tokens (no `K` state copies, no full-model replay).
* **N-gram prompt lookup fallback** ([suffix.py](mlx_spec/proposers/suffix.py)) — 0 MB extra RAM fallback for models without MTP heads (`1.41×–1.63×` on ExtractBench with `Qwen3-4B-Instruct-2507-4bit` when capped at `K ≤ 15`).

## Quick Start

```bash
pip install -e ".[bench,dev]"
```

```python
from mlx_spec import MTPSpeculativeEngine

engine = MTPSpeculativeEngine(
    "mlx-community/Qwen3.5-4B-MLX-4bit",
    mtp_source_repo="Qwen/Qwen3.5-4B",  # fetches only ~230 MB of mtp.* weights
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
print(f"{result.stats.tokens_per_step:.2f} tok/step | {result.stats.generation_tps:.1f} tok/s")
```

## Reproduce Benchmarks

```bash
# Profile verify-batch latency on your Mac (M1/M2/M3/M4)
mlx-spec-profile --model mlx-community/Qwen3-4B-Instruct-2507-4bit

# Run Qwen3.5 MTP + 16k vocab on ExtractBench (resumable JSONL checkpoint)
mlx-spec-extractbench-mtp --num-docs 10 --max-tokens 2048 --draft-k 7 --modes plain,mtp_16k --output-jsonl results.jsonl

# Run n-gram lookup fallback on ExtractBench (models without MTP heads)
mlx-spec-extractbench --num-docs 10 --seed 42

# Unit tests
pytest -v
```

## Limitations

* Tested on dense `Qwen3.5-4B` (dense `9B`/`27B` share the same layout); sparse MoE (`35B-A3B`) MTP is not wired yet.
* Greedy decoding (`temp = 0.0`) only for now; stochastic rejection sampling (`temp > 0`) is next.
* `MTPAttentionWithCapture` and `CitationSpanHead` ([mtp_qwen35.py](mlx_spec/mtp_qwen35.py)) provide the draft-layer attention capture/inference path, without trained citation weights yet.
* ExtractBench runs cover born-digital PDFs with embedded text (`115/252` in `short`); scanned image-only PDFs require OCR/VLM vision encoding.

## License

MIT

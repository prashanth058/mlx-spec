"""Stage 2 unit tests: native Qwen3.5 MTP head, 8-bit quant, dynamic 16k vocab, attention capture & span head."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from mlx_spec.mtp_qwen35 import CitationSpanHead, Qwen35MTPHead
from mlx_spec.proposers.mtp import DynamicVocabSlicer


@dataclass
class TinyTextArgs:
    hidden_size: int = 128
    intermediate_size: int = 256
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    rms_norm_eps: float = 1e-6
    vocab_size: int = 1024
    max_position_embeddings: int = 512
    attention_bias: bool = False
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = True


def test_qwen35_mtp_head_forward_and_8bit_quant():
    args = TinyTextArgs()
    mtp = Qwen35MTPHead(args)
    cache = mtp.make_cache()

    emb = mx.random.normal((1, 5, args.hidden_size))
    hid = mx.random.normal((1, 5, args.hidden_size))
    out, attn = mtp(emb, hid, cache=cache)
    mx.eval(out)
    assert out.shape == (1, 5, args.hidden_size)
    assert attn is None
    assert cache[0].offset == 5

    # Step 1 token with attention capture on heads [0, 2]
    emb1 = mx.random.normal((1, 1, args.hidden_size))
    hid1 = mx.random.normal((1, 1, args.hidden_size))
    out1, attn1 = mtp(emb1, hid1, cache=cache, capture_heads=[0, 2])
    mx.eval(out1, attn1)
    assert out1.shape == (1, 1, args.hidden_size)
    assert attn1 is not None
    assert attn1.shape == (1, 2, 1, 6)
    # Softmax probabilities across key positions must sum to 1.0
    sums = mx.sum(attn1, axis=-1)
    mx.eval(sums)
    assert float(mx.max(mx.abs(sums - 1.0)).item()) < 1e-4

    # Quantize MTP linear layers to 8-bit and verify forward still matches shape
    nn.quantize(mtp, group_size=64, bits=8, class_predicate=lambda _p, m: isinstance(m, nn.Linear))
    cache_q = mtp.make_cache()
    out_q, _ = mtp(emb, hid, cache=cache_q)
    mx.eval(out_q)
    assert out_q.shape == (1, 5, args.hidden_size)


def test_dynamic_vocab_slicer_on_quantized_embedding():
    emb = nn.Embedding(1024, 128)
    nn.quantize(emb, group_size=64, bits=4)
    mx.eval(emb.parameters())

    slicer = DynamicVocabSlicer(max_vocab=64, vocab_size=1024)
    view = slicer.slice_lm_head(emb, document_tokens=[12, 42, 99], schema_tokens=[7, 8, 9])
    assert view.size == 64

    h = mx.random.normal((1, 2, 128))
    full_logits = emb.as_linear(h)
    sliced_logits = view.project(h)
    mx.eval(full_logits, sliced_logits)

    assert sliced_logits.shape == (1, 2, 64)
    # Sliced logits must exactly match the corresponding rows of full_logits!
    expected = full_logits[:, :, mx.array(view.global_ids)]
    max_diff = float(mx.max(mx.abs(sliced_logits - expected)).item())
    assert max_diff < 1e-3


def test_citation_span_head_and_peak_fallback():
    span_head = CitationSpanHead(num_heads=3, hidden_dim=16)
    word_attn = mx.array(
        [
            [0.01, 0.01, 0.02],
            [0.02, 0.02, 0.01],
            [0.40, 0.35, 0.38],
            [0.45, 0.48, 0.42],
            [0.05, 0.04, 0.03],
        ],
        dtype=mx.float32,
    )
    probs = span_head(word_attn)
    mx.eval(probs)
    assert probs.shape == (5, 3)
    assert float(mx.min(probs).item()) >= 0.0
    assert float(mx.max(probs).item()) <= 1.0

    start, end = CitationSpanHead.extract_peak_span(word_attn, threshold_ratio=0.5)
    assert (start, end) == (2, 3)


def test_extractbench_eval_scoring() -> None:
    from mlx_spec.benchmarks.extractbench_eval import score_extractbench_doc

    expected = {
        "total": 1250.0,
        "date": "2024-01-15",
        "optional_note": None,
        "items": [
            {"sku": "A1", "amount": 100.0},
            {"sku": "B2", "amount": 200.0},
        ],
    }
    rules = {
        "total": {"comparator": "currency", "evidence": [{"value": "$1,250.00"}]},
        "date": {"comparator": "date"},
        "optional_note": {"comparator": "case_insensitive"},
        "items": {"comparator": {"sku": "case_insensitive", "amount": "currency"}},
    }
    # Reordered array rows, formatted currency/date, exact null -> 1.000 F1
    pred = (
        '```json\n'
        '{"total": "$1,250.00", "date": "01/15/2024", "optional_note": null, '
        '"items": [{"sku": "b2", "amount": "$200"}, {"sku": "a1", "amount": 100.0}]}\n'
        '```'
    )
    sc = score_extractbench_doc(pred, expected, rules)
    assert sc.valid_json
    assert abs(sc.unified_f1 - 1.0) < 1e-9
    assert abs(sc.non_null_f1 - 1.0) < 1e-9

    # Truncated invalid JSON -> 0.0 F1
    bad = score_extractbench_doc('{"total": 1250.0, "items": [{"sku":', expected, rules)
    assert not bad.valid_json
    assert bad.unified_f1 == 0.0

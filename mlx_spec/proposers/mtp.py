"""Dynamic per-request restricted vocabulary slicing & Stage-2 MTP head foundation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass
class RestrictedVocabView:
    """Per-request subset of vocabulary IDs and sliced lm_head projection parameters."""

    # Sorted 1D int32 array mapping local draft row index [0..K-1] -> global vocab ID
    global_ids: np.ndarray
    # Global vocab ID -> local row index (for fast lookup/testing)
    global_to_local: dict[int, int]
    # Sliced MLX arrays (weight, optional scales/biases if QuantizedLinear)
    weight: Any
    scales: Any = None
    biases: Any = None
    group_size: int | None = None
    bits: int | None = None

    @property
    def size(self) -> int:
        return int(self.global_ids.shape[0])

    def project(self, hidden: Any) -> Any:
        """Score hidden states [..., d_model] against ONLY the restricted K rows in MLX."""
        import mlx.core as mx  # type: ignore

        if self.scales is not None and self.bits is not None and self.group_size is not None:
            return mx.quantized_matmul(
                hidden,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return hidden @ self.weight.T

    def map_to_global(self, local_token_ids: Sequence[int]) -> list[int]:
        return [int(self.global_ids[i]) for i in local_token_ids]


class DynamicVocabSlicer:
    """Builds a per-request restricted draft vocabulary (e.g. 16,384 tokens out of 248,000).

    Follows the zero-training document/schema vocabulary restriction strategy:
      V_req = unique(document_tokens ∪ schema_tokens ∪ top_frequent_output_tokens)[:max_vocab]

    The target model still verifies against the FULL vocabulary at full precision, so
    restricting the draft head's lm_head rows is 100% lossless while cutting the draft
    head's largest matmul by ~15x.
    """

    def __init__(
        self,
        *,
        max_vocab: int = 16_384,
        frequent_token_ids: Sequence[int] | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self.max_vocab = max_vocab
        self.vocab_size = vocab_size
        # Default fallback frequent tokens: lowest IDs (ASCII digits, JSON punctuation, common subwords)
        if frequent_token_ids is not None:
            self._frequent = [int(t) for t in frequent_token_ids]
        else:
            self._frequent = list(range(min(8_192, max_vocab)))

    def build_token_ids(
        self,
        *,
        document_tokens: Sequence[int],
        schema_tokens: Sequence[int] = (),
        extra_tokens: Sequence[int] = (),
    ) -> np.ndarray:
        """Compute deduplicated sorted global token IDs capped at `self.max_vocab`."""
        seen: set[int] = set()
        selected: list[int] = []

        def _add(seq: Sequence[int]) -> None:
            for tok in seq:
                tid = int(tok)
                if tid < 0:
                    continue
                if self.vocab_size is not None and tid >= self.vocab_size:
                    continue
                if tid not in seen:
                    seen.add(tid)
                    selected.append(tid)
                    if len(selected) >= self.max_vocab:
                        return

        # Priority: schema tokens first (guaranteed JSON keys/syntax), then doc tokens, then frequent tokens
        _add(schema_tokens)
        if len(selected) < self.max_vocab:
            _add(document_tokens)
        if len(selected) < self.max_vocab:
            _add(extra_tokens)
        if len(selected) < self.max_vocab:
            _add(self._frequent)

        arr = np.array(sorted(selected), dtype=np.int32)
        return arr

    def slice_lm_head(
        self,
        lm_head: Any,
        *,
        document_tokens: Sequence[int],
        schema_tokens: Sequence[int] = (),
        extra_tokens: Sequence[int] = (),
    ) -> RestrictedVocabView:
        """Slice an MLX `nn.Linear` or `nn.QuantizedLinear` lm_head along output rows."""
        import mlx.core as mx  # type: ignore

        global_ids = self.build_token_ids(
            document_tokens=document_tokens,
            schema_tokens=schema_tokens,
            extra_tokens=extra_tokens,
        )
        idx_mx = mx.array(global_ids)
        w = lm_head.weight[idx_mx]

        scales = getattr(lm_head, "scales", None)
        biases = getattr(lm_head, "biases", None)
        group_size = getattr(lm_head, "group_size", None)
        bits = getattr(lm_head, "bits", None)

        if scales is not None:
            scales = scales[idx_mx]
        if biases is not None:
            biases = biases[idx_mx]

        return RestrictedVocabView(
            global_ids=global_ids,
            global_to_local={int(g): i for i, g in enumerate(global_ids)},
            weight=w,
            scales=scales,
            biases=biases,
            group_size=group_size,
            bits=bits,
        )

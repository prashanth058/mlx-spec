"""Native Apple MLX implementation of Qwen3.5 / Qwen3-Next MTP draft head + Citation Span Head."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP


class MTPAttentionWithCapture(Qwen3NextAttention):
    """Qwen3.5/Qwen3-Next full-attention layer with optional attention-weight capture for citations.

    - When `capture_heads` is None: uses fused Metal SDPA (`mx.fast.scaled_dot_product_attention`).
    - When `capture_heads` is provided (e.g. `[0, 3, 7]`): materializes explicit attention weights
      for ONLY those heads in this single lightweight draft layer so a 2-layer `CitationSpanHead`
      can map drafted values directly to document words with zero extra forward passes.
    """

    def forward_with_attn(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        capture_heads: Optional[Sequence[int]] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        B, L, _ = x.shape

        q_proj_output = self.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        keys, values = self.k_proj(x), self.v_proj(x)

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)  # [B, H_q, L, D]
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        captured_attn: Optional[mx.array] = None
        if capture_heads is not None and len(capture_heads) > 0:
            # Compute explicit softmax attention ONLY for the selected citation heads
            n_rep = self.num_attention_heads // self.num_key_value_heads
            head_idx = mx.array(list(capture_heads), dtype=mx.int32)
            kv_idx = mx.array([h // n_rep for h in capture_heads], dtype=mx.int32)
            q_sel = queries[:, head_idx, :, :]  # [B, H_sel, L_q, D]
            k_sel = keys[:, kv_idx, :, :]       # [B, H_sel, L_k, D]
            scores = (q_sel @ k_sel.swapaxes(-1, -2)) * self.scale
            if isinstance(mask, mx.array):
                scores = scores + mask
            elif mask == "causal" and L > 1:
                L_k = keys.shape[2]
                q_pos = mx.arange(L_k - L, L_k)[:, None]
                k_pos = mx.arange(L_k)[None, :]
                causal = mx.where(k_pos > q_pos, mx.array(-1e9, dtype=scores.dtype), mx.array(0.0, dtype=scores.dtype))
                scores = scores + causal
            captured_attn = mx.softmax(scores.astype(mx.float32), axis=-1)

        # Standard fused Metal SDPA for the actual attention output
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate)), captured_attn


class MTPDecoderLayer(nn.Module):
    """Single full-attention Transformer block used inside Qwen3.5 / Qwen3-Next MTP heads."""

    def __init__(self, args: Any) -> None:
        super().__init__()
        self.self_attn = MTPAttentionWithCapture(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp = Qwen3NextMLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        capture_heads: Optional[Sequence[int]] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        r, attn = self.self_attn.forward_with_attn(
            self.input_layernorm(x), mask=mask, cache=cache, capture_heads=capture_heads
        )
        h = x + r
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out, attn


class Qwen35MTPHead(nn.Module):
    """Native MLX Qwen3.5 / Qwen3-Next Multi-Token Prediction (MTP) draft head.

    Exact forward formula:
      1. e = pre_fc_norm_embedding(embed_tokens(token_ids))
      2. h = pre_fc_norm_hidden(prev_hidden_states)
      3. x = fc(concat([e, h], axis=-1))
      4. x, attn = layers[0](x, mask, cache, capture_heads)
      5. out_hidden = norm(x)
    """

    def __init__(self, text_args: Any) -> None:
        super().__init__()
        self.args = text_args
        self.pre_fc_norm_embedding = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)
        self.pre_fc_norm_hidden = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)
        self.fc = nn.Linear(text_args.hidden_size * 2, text_args.hidden_size, bias=False)
        self.layers = [MTPDecoderLayer(text_args)]
        self.norm = nn.RMSNorm(text_args.hidden_size, eps=text_args.rms_norm_eps)

    def make_cache(self) -> list[KVCache]:
        return [KVCache()]

    def __call__(
        self,
        input_embeddings: mx.array,
        prev_hidden: mx.array,
        cache: Optional[list[KVCache]] = None,
        capture_heads: Optional[Sequence[int]] = None,
    ) -> tuple[mx.array, Optional[mx.array]]:
        e = self.pre_fc_norm_embedding(input_embeddings)
        h = self.pre_fc_norm_hidden(prev_hidden)
        x = self.fc(mx.concatenate([e, h], axis=-1))

        layer_cache = cache[0] if cache is not None else None
        mask = create_attention_mask(x, layer_cache)
        x, attn = self.layers[0](x, mask=mask, cache=layer_cache, capture_heads=capture_heads)
        return self.norm(x), attn

    @classmethod
    def from_raw_hf_weights(
        cls,
        text_args: Any,
        raw_weights: dict[str, mx.array],
        *,
        quantize_bits: int | None = 8,
        quantize_group_size: int = 64,
        shift_rmsnorm_by_one: bool | None = None,
    ) -> "Qwen35MTPHead":
        """Load raw `mtp.*` HuggingFace weights into an MLX `Qwen35MTPHead` and optionally quantize."""
        module = cls(text_args)

        norm_suffixes = (
            "pre_fc_norm_embedding.weight",
            "pre_fc_norm_hidden.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "q_norm.weight",
            "k_norm.weight",
            "norm.weight",
        )

        # Auto-detect HF 0-centered Qwen3_5RMSNorm weights (pre_fc_norm_embedding is centered ~0 / negative)
        if shift_rmsnorm_by_one is None:
            sample = raw_weights.get("mtp.pre_fc_norm_embedding.weight")
            if sample is not None:
                mean_val = float(mx.mean(sample.astype(mx.float32)).item())
                shift_rmsnorm_by_one = mean_val < 0.5
            else:
                shift_rmsnorm_by_one = True

        cleaned: list[tuple[str, mx.array]] = []
        for k, v in raw_weights.items():
            sub_key = k[4:] if k.startswith("mtp.") else k
            if shift_rmsnorm_by_one and v.ndim == 1 and any(sub_key.endswith(s) for s in norm_suffixes):
                v = v + 1.0
            cleaned.append((sub_key, v))

        module.load_weights(cleaned, strict=True)

        if quantize_bits is not None:
            nn.quantize(
                module,
                group_size=quantize_group_size,
                bits=quantize_bits,
                class_predicate=lambda _p, m: isinstance(m, nn.Linear),
            )

        mx.eval(module.parameters())
        return module


class CitationSpanHead(nn.Module):
    """2-layer BIO (start / continue / end) word-span classifier over draft-head attention.

    Takes aggregated per-word attention over a local neighbor window `[w-1, w, w+1]`
    from `num_heads` selected draft-layer attention heads -> `[W, 3]` logits for
    `(is_start, is_continue, is_end)`.
    """

    def __init__(self, num_heads: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.num_heads = num_heads
        # Input per word: 3 neighbor positions (prev, curr, next) * num_heads
        self.fc1 = nn.Linear(num_heads * 3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 3)

    def __call__(self, word_attn: mx.array) -> mx.array:
        """word_attn: [W, H] mean attention per document word across selected heads -> [W, 3] probs."""
        W, H = word_attn.shape
        zero = mx.zeros((1, H), dtype=word_attn.dtype)
        prev_w = mx.concatenate([zero, word_attn[:-1]], axis=0) if W > 1 else zero
        next_w = mx.concatenate([word_attn[1:], zero], axis=0) if W > 1 else zero
        feats = mx.concatenate([prev_w, word_attn, next_w], axis=-1)
        return mx.sigmoid(self.fc2(nn.silu(self.fc1(feats))))

    @staticmethod
    def extract_peak_span(
        word_attn: mx.array,
        threshold_ratio: float = 0.45,
    ) -> tuple[int, int]:
        """Zero-training fallback: extract contiguous word span around peak draft-head attention."""
        scores = mx.mean(word_attn, axis=-1).tolist()
        if not scores:
            return (0, 0)
        peak_idx = max(range(len(scores)), key=lambda i: scores[i])
        peak_val = scores[peak_idx]
        if peak_val <= 0:
            return (peak_idx, peak_idx)
        cutoff = peak_val * threshold_ratio
        start = peak_idx
        while start > 0 and scores[start - 1] >= cutoff:
            start -= 1
        end = peak_idx
        while end + 1 < len(scores) and scores[end + 1] >= cutoff:
            end += 1
        return (start, end)

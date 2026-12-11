"""Native Apple MLX implementation of the Qwen3.5 / Qwen3-Next MTP draft head."""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3_next import Qwen3NextAttention, Qwen3NextMLP


class MTPDecoderLayer(nn.Module):
    """Single full-attention Transformer block used inside Qwen3.5 / Qwen3-Next MTP heads."""

    def __init__(self, args: Any) -> None:
        super().__init__()
        self.self_attn = Qwen3NextAttention(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.mlp = Qwen3NextMLP(args.hidden_size, args.intermediate_size)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen35MTPHead(nn.Module):
    """Native MLX Qwen3.5 / Qwen3-Next Multi-Token Prediction (MTP) draft head.

    Exact forward formula:
      1. e = pre_fc_norm_embedding(embed_tokens(token_ids))
      2. h = pre_fc_norm_hidden(prev_hidden_states)
      3. x = fc(concat([e, h], axis=-1))
      4. x = layers[0](x, mask, cache)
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
    ) -> mx.array:
        e = self.pre_fc_norm_embedding(input_embeddings)
        h = self.pre_fc_norm_hidden(prev_hidden)
        x = self.fc(mx.concatenate([e, h], axis=-1))

        layer_cache = cache[0] if cache is not None else None
        mask = create_attention_mask(x, layer_cache)
        x = self.layers[0](x, mask=mask, cache=layer_cache)
        return self.norm(x)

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

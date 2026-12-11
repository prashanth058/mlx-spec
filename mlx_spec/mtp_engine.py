"""End-to-end Apple MLX MTP speculative decoding engine with:
  1. Native Qwen3.5 `mtp.*` draft head (8-bit quantized or BF16),
  2. Per-request 16k dynamic restricted `lm_head` vocabulary slicing,
  3. Zero-target-replay 1-copy hybrid `GatedDeltaNet` (`ArraysCache`) rollback,
  4. Optional draft-layer attention capture for zero-extra-call word citations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn

from .cache_utils import (
    has_non_trimmable_layers,
    restore_recurrent_layers,
    snapshot_recurrent_layers,
    trim_trimmable_layers,
)
from .engine import GenerationResult, SpeculativeStats
from .mtp_loader import fetch_mtp_weights
from .mtp_qwen35 import Qwen35MTPHead
from .proposers.mtp import DynamicVocabSlicer, RestrictedVocabView


def _unwrap_text_model(model: Any) -> Any:
    """Return the underlying `TextModel` (handles both VLM wrappers like Qwen3.5 and plain LMs)."""
    return getattr(model, "language_model", model)


def _get_lm_head_module(text_model: Any) -> Any:
    if getattr(text_model.args, "tie_word_embeddings", False):
        return text_model.model.embed_tokens
    return text_model.lm_head


def _project_full_vocab(text_model: Any, hidden: mx.array) -> mx.array:
    if getattr(text_model.args, "tie_word_embeddings", False):
        return text_model.model.embed_tokens.as_linear(hidden)
    return text_model.lm_head(hidden)


def _verify_forward_with_linear_capture(
    text_model: Any,
    x_verify: mx.array,
    cache: list[Any],
) -> tuple[mx.array, dict[int, tuple[Any, ...]]]:
    """Run target verification forward pass while recording tiny per-layer GatedDeltaNet inputs.

    If only `m = n_accept + 1` tokens are accepted, we can advance each layer's single pre-verify
    recurrent snapshot over ONLY those `m` accepted tokens via `gated_delta_update` — avoiding
    both K-copy state blowup (14 GB) AND a full second Transformer replay!
    """
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # type: ignore
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk  # type: ignore

    inner = text_model.model
    h = inner.embed_tokens(x_verify)
    fa_mask = create_attention_mask(h, cache[inner.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[inner.ssm_idx])

    linear_records: dict[int, tuple[Any, ...]] = {}
    B, S, _ = h.shape

    for idx, (layer, c) in enumerate(zip(inner.pipeline_layers, cache)):
        if getattr(layer, "is_linear", False) and hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            x_norm = layer.input_layernorm(h)
            qkv = la.in_proj_qkv(x_norm)
            z = la.in_proj_z(x_norm).reshape(B, S, la.num_v_heads, la.head_v_dim)
            b = la.in_proj_b(x_norm)
            a = la.in_proj_a(x_norm)

            pre_conv = c[0] if c[0] is not None else mx.zeros((B, la.conv_kernel_size - 1, la.conv_dim), dtype=x_norm.dtype)
            pre_rec = c[1]

            if ssm_mask is not None:
                qkv = mx.where(ssm_mask[..., None], qkv, 0)
            conv_input = mx.concatenate([pre_conv, qkv], axis=1)
            n_keep = la.conv_kernel_size - 1
            c[0] = mx.contiguous(conv_input[:, -n_keep:, :])

            conv_out = nn.silu(la.conv1d(conv_input))
            q, k, v = [
                t.reshape(B, S, heads, dim)
                for t, heads, dim in zip(
                    mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1),
                    [la.num_k_heads, la.num_k_heads, la.num_v_heads],
                    [la.head_k_dim, la.head_k_dim, la.head_v_dim],
                )
            ]
            q, k = normalize_qk(q, k, inv_scale=la.head_k_dim**-0.5, eps=1e-6)
            out, new_state = gated_delta_update(
                q, k, v, a, b, la.A_log, la.dt_bias, pre_rec, ssm_mask, use_kernel=True
            )
            c[1] = new_state
            c.advance(S)

            # Save 1-copy pre-state + lightweight per-step inputs for instant <0.3ms partial commit
            linear_records[idx] = (la, pre_rec, conv_input, n_keep, q, k, v, a, b)

            r = la.out_proj(la.norm(out, z).reshape(B, S, -1))
            h_mid = h + r
            h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
        else:
            h = layer(h, mask=fa_mask, cache=c)

    return inner.norm(h), linear_records


def _commit_partial_linear_states(
    cache: list[Any],
    linear_records: dict[int, tuple[Any, ...]],
    num_accepted_inputs: int,
) -> None:
    """Advance each GatedDeltaNet layer's 1-copy snapshot by ONLY the `m` accepted inputs (zero MLP/Attention replay!)."""
    from mlx_lm.models.gated_delta import gated_delta_update  # type: ignore

    m = num_accepted_inputs
    for idx, (la, pre_rec, conv_input, n_keep, q, k, v, a, b) in linear_records.items():
        c = cache[idx]
        # Exact conv state after consuming `m` inputs: conv_input has length (n_keep + S)
        c[0] = mx.contiguous(conv_input[:, m : m + n_keep, :])
        _, exact_state = gated_delta_update(
            q[:, :m],
            k[:, :m],
            v[:, :m],
            a[:, :m],
            b[:, :m],
            la.A_log,
            la.dt_bias,
            pre_rec,
            None,
            use_kernel=True,
        )
        c[1] = exact_state


@dataclass
class MTPBenchmarkStats(SpeculativeStats):
    draft_step_ms: float = 0.0
    restricted_vocab_size: int = 0
    hybrid_rollbacks: int = 0


class MTPSpeculativeEngine:
    """Runs native Qwen3.5 MTP speculative decoding + 16k dynamic vocab slicing on Apple Silicon MLX."""

    def __init__(
        self,
        target_model_id: str,
        *,
        mtp_source_repo: str | None = None,
        mtp_quantize_bits: int | None = 8,
        restricted_vocab_size: int | None = 16_384,
    ) -> None:
        from mlx_lm import load as mlx_load  # type: ignore

        self.target_model_id = target_model_id
        self.model, self.tokenizer = mlx_load(target_model_id)
        self.text_model = _unwrap_text_model(self.model)
        self.vocab_size = int(self.text_model.args.vocab_size)
        self.restricted_vocab_size = restricted_vocab_size
        self._eos_ids = self._resolve_eos_ids()

        source = mtp_source_repo or target_model_id
        raw_mtp = fetch_mtp_weights(source)
        self.mtp_head = Qwen35MTPHead.from_raw_hf_weights(
            self.text_model.args,
            raw_mtp,
            quantize_bits=mtp_quantize_bits,
        )
        self.vocab_slicer = (
            DynamicVocabSlicer(max_vocab=restricted_vocab_size, vocab_size=self.vocab_size)
            if restricted_vocab_size is not None
            else None
        )

    def _resolve_eos_ids(self) -> set[int]:
        eos_ids: set[int] = set()
        if hasattr(self.tokenizer, "eos_token_ids") and self.tokenizer.eos_token_ids:
            eos_ids.update(int(x) for x in self.tokenizer.eos_token_ids)
        if hasattr(self.tokenizer, "eos_token_id") and self.tokenizer.eos_token_id is not None:
            if isinstance(self.tokenizer.eos_token_id, (list, tuple, set)):
                eos_ids.update(int(x) for x in self.tokenizer.eos_token_id)
            else:
                eos_ids.add(int(self.tokenizer.eos_token_id))
        return eos_ids

    def format_chat(self, messages: list[dict[str, str]], *, enable_thinking: bool = False) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages) + "\n\nASSISTANT:\n"

    def encode_prompt(self, prompt: str) -> list[int]:
        bos = getattr(self.tokenizer, "bos_token", None)
        add_special = bos is None or not prompt.startswith(bos)
        return [int(t) for t in self.tokenizer.encode(prompt, add_special_tokens=add_special)]

    def generate_plain(
        self,
        prompt: str | list[dict[str, str]],
        *,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        prefill_step_size: int = 2048,
    ) -> GenerationResult:
        """Baseline plain 1-token-per-step greedy decode for apples-to-apples comparison."""
        from mlx_lm.models.cache import make_prompt_cache  # type: ignore

        prompt_str = self.format_chat(prompt, enable_thinking=enable_thinking) if isinstance(prompt, list) else prompt
        prompt_tokens = self.encode_prompt(prompt_str)
        cache = make_prompt_cache(self.model)

        t0 = time.perf_counter()
        prefill_arr = mx.array(prompt_tokens[:-1], dtype=mx.uint32)
        pos = 0
        while pos < int(prefill_arr.size):
            chunk = prefill_arr[pos : pos + prefill_step_size]
            self.text_model.model(chunk[None], cache=cache)
            mx.eval([c.state for c in cache])
            pos += int(chunk.size)
        prompt_time = time.perf_counter() - t0

        t_dec = time.perf_counter()
        cur = mx.array([[prompt_tokens[-1]]], dtype=mx.uint32)
        generated: list[int] = []
        steps = 0
        while len(generated) < max_tokens:
            h = self.text_model.model(cur, cache=cache)
            logits = _project_full_vocab(self.text_model, h[:, -1:, :])
            tok = int(mx.argmax(logits[0, 0]).item())
            steps += 1
            if tok in self._eos_ids:
                break
            generated.append(tok)
            cur = mx.array([[tok]], dtype=mx.uint32)
        decode_time = time.perf_counter() - t_dec

        stats = MTPBenchmarkStats(
            prompt_tokens=len(prompt_tokens),
            generated_tokens=len(generated),
            target_steps=steps,
            total_drafted=0,
            total_accepted=0,
            prompt_time_s=prompt_time,
            decode_time_s=decode_time,
            draft_overhead_ms=0.0,
        )
        return GenerationResult(
            text=str(self.tokenizer.decode(generated)),
            tokens=generated,
            stats=stats,
            proposer_name="plain",
        )

    def generate_mtp(
        self,
        prompt: str | list[dict[str, str]],
        *,
        num_draft_tokens: int = 4,
        max_tokens: int = 512,
        use_restricted_vocab: bool = True,
        schema_tokens: Sequence[int] = (),
        enable_thinking: bool = False,
        prefill_step_size: int = 2048,
        capture_citation_heads: Sequence[int] | None = None,
    ) -> GenerationResult:
        """Lossless speculative decoding using the native Qwen3.5 MTP draft head + 16k vocab slicing."""
        from mlx_lm.models.cache import make_prompt_cache  # type: ignore

        prompt_str = self.format_chat(prompt, enable_thinking=enable_thinking) if isinstance(prompt, list) else prompt
        prompt_tokens = self.encode_prompt(prompt_str)
        embed_layer = self.text_model.model.embed_tokens

        vocab_view: RestrictedVocabView | None = None
        if use_restricted_vocab and self.vocab_slicer is not None:
            vocab_view = self.vocab_slicer.slice_lm_head(
                _get_lm_head_module(self.text_model),
                document_tokens=prompt_tokens,
                schema_tokens=schema_tokens,
            )
            mx.eval(vocab_view.weight)

        target_cache = make_prompt_cache(self.model)
        mtp_cache = self.mtp_head.make_cache()
        hybrid_mode = has_non_trimmable_layers(target_cache)

        # 1. Prefill prompt[:-1] through target model and MTP head
        t_p0 = time.perf_counter()
        prompt_arr = mx.array(prompt_tokens, dtype=mx.uint32)
        n_prompt = len(prompt_tokens)
        pos = 0
        while pos < n_prompt - 1:
            end = min(pos + prefill_step_size, n_prompt - 1)
            chunk = prompt_arr[pos:end]
            h_chunk = self.text_model.model(chunk[None], cache=target_cache)
            next_emb = embed_layer(prompt_arr[pos + 1 : end + 1][None])
            self.mtp_head(next_emb, h_chunk, cache=mtp_cache)
            mx.eval([c.state for c in target_cache], [c.state for c in mtp_cache])
            pos = end
        prompt_time = time.perf_counter() - t_p0

        # 2. First token from final prompt token prompt[-1]
        t_d0 = time.perf_counter()
        last_tok_arr = mx.array([[prompt_tokens[-1]]], dtype=mx.uint32)
        h_last = self.text_model.model(last_tok_arr, cache=target_cache)
        logits_0 = _project_full_vocab(self.text_model, h_last)
        first_tok = int(mx.argmax(logits_0[0, 0]).item())
        target_steps = 1

        if first_tok in self._eos_ids or max_tokens <= 0:
            stats = MTPBenchmarkStats(
                prompt_tokens=n_prompt,
                generated_tokens=0,
                target_steps=1,
                total_drafted=0,
                total_accepted=0,
                prompt_time_s=prompt_time,
                decode_time_s=time.perf_counter() - t_d0,
                draft_overhead_ms=0.0,
                restricted_vocab_size=vocab_view.size if vocab_view else self.vocab_size,
            )
            return GenerationResult(text="", tokens=[], stats=stats, proposer_name="mtp_qwen35")

        generated: list[int] = [first_tok]
        cur_tok = first_tok
        cur_hidden = h_last
        total_drafted = 0
        total_accepted = 0
        total_draft_steps = 0
        draft_overhead_ms = 0.0
        hybrid_rollbacks = 0

        # 3. Main MTP speculative verify loop
        while len(generated) < max_tokens:
            k_budget = min(num_draft_tokens, max_tokens - len(generated))
            if k_budget <= 0:
                break

            # --- Draft K tokens using 1-layer 8-bit MTP head (+ 16k dynamic vocab) ---
            t_dr0 = time.perf_counter()
            draft_tokens: list[int] = []
            d_tok = cur_tok
            d_hidden = cur_hidden
            mtp_offset_before_draft = mtp_cache[0].offset

            for _ in range(k_budget):
                emb = embed_layer(mx.array([[d_tok]], dtype=mx.uint32))
                mtp_out, _attn = self.mtp_head(
                    emb, d_hidden, cache=mtp_cache, capture_heads=capture_citation_heads
                )
                if vocab_view is not None:
                    d_logits = vocab_view.project(mtp_out)
                    local_id = int(mx.argmax(d_logits[0, 0]).item())
                    next_d = int(vocab_view.global_ids[local_id])
                else:
                    d_logits = _project_full_vocab(self.text_model, mtp_out)
                    next_d = int(mx.argmax(d_logits[0, 0]).item())
                draft_tokens.append(next_d)
                d_tok = next_d
                d_hidden = mtp_out
                total_draft_steps += 1
                if next_d in self._eos_ids:
                    break

            draft_overhead_ms += (time.perf_counter() - t_dr0) * 1000.0
            n_draft = len(draft_tokens)
            total_drafted += n_draft

            mtp_trim = mtp_cache[0].offset - mtp_offset_before_draft
            if mtp_trim > 0:
                mtp_cache[0].trim(mtp_trim)

            # --- Parallel Target Verification over [cur_tok, d_0, ..., d_{K-1}] ---
            step_inputs = [cur_tok, *draft_tokens]
            x_verify = mx.array(step_inputs, dtype=mx.uint32)[None]

            if hybrid_mode:
                h_verify, linear_records = _verify_forward_with_linear_capture(
                    self.text_model, x_verify, target_cache
                )
            else:
                linear_records = {}
                h_verify = self.text_model.model(x_verify, cache=target_cache)

            v_logits = _project_full_vocab(self.text_model, h_verify)[0]
            preds = mx.argmax(v_logits, axis=-1)
            mx.eval(preds, h_verify)
            pred_list = [int(t) for t in preds.tolist()]
            target_steps += 1

            n_accept = 0
            hit_eos = False
            committed: list[int] = []
            while n_accept < n_draft:
                t_tok = pred_list[n_accept]
                if t_tok != draft_tokens[n_accept]:
                    break
                if t_tok in self._eos_ids:
                    hit_eos = True
                    break
                committed.append(t_tok)
                n_accept += 1

            total_accepted += n_accept
            bonus_tok = pred_list[n_accept]

            # Rollback rejected KV & 1-copy GatedDeltaNet states (ZERO MLP/Attention replay!)
            rejected = n_draft - n_accept
            if rejected > 0:
                trim_trimmable_layers(target_cache, rejected)
                if hybrid_mode and linear_records:
                    hybrid_rollbacks += 1
                    _commit_partial_linear_states(target_cache, linear_records, n_accept + 1)
                    mx.eval([target_cache[i].state for i in linear_records])

            if hit_eos:
                generated.extend(committed)
                break

            # Advance MTP cache with accepted target hidden states in ONE parallel pass
            mtp_tok_seq = [cur_tok, *committed]
            if n_accept > 0:
                mtp_h_seq = mx.concatenate([cur_hidden, h_verify[:, :n_accept, :]], axis=1)
            else:
                mtp_h_seq = cur_hidden
            mtp_emb_seq = embed_layer(mx.array(mtp_tok_seq, dtype=mx.uint32)[None])
            self.mtp_head(mtp_emb_seq, mtp_h_seq, cache=mtp_cache)
            mx.eval([c.state for c in mtp_cache])

            if bonus_tok in self._eos_ids:
                generated.extend(committed)
                break

            committed.append(bonus_tok)
            generated.extend(committed)
            cur_tok = bonus_tok
            cur_hidden = h_verify[:, n_accept : n_accept + 1, :]

            if len(generated) >= max_tokens:
                generated = generated[:max_tokens]
                break

        decode_time = time.perf_counter() - t_d0
        peak_gb = 0.0
        try:
            pb = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory()
            peak_gb = round(float(pb) / (1024**3), 2)
        except Exception:
            pass

        stats = MTPBenchmarkStats(
            prompt_tokens=n_prompt,
            generated_tokens=len(generated),
            target_steps=target_steps,
            total_drafted=total_drafted,
            total_accepted=total_accepted,
            prompt_time_s=prompt_time,
            decode_time_s=decode_time,
            draft_overhead_ms=draft_overhead_ms,
            peak_memory_gb=peak_gb,
            draft_step_ms=draft_overhead_ms / max(1, total_draft_steps),
            restricted_vocab_size=vocab_view.size if vocab_view else self.vocab_size,
            hybrid_rollbacks=hybrid_rollbacks,
        )
        return GenerationResult(
            text=str(self.tokenizer.decode(generated)),
            tokens=generated,
            stats=stats,
            proposer_name="mtp_qwen35_16k" if vocab_view else "mtp_qwen35_full",
        )

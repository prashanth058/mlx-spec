"""Lossless speculative & constrained decoding engine for Apple Silicon MLX."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence, Type

from .cache_utils import (
    has_non_trimmable_layers,
    restore_recurrent_layers,
    snapshot_recurrent_layers,
    trim_trimmable_layers,
)
from .proposers.base import CompositeProposer, DraftProposer
from .proposers.grammar import GrammarConstraint, JSONSchemaFastForwardProposer


@dataclass
class SpeculativeStats:
    prompt_tokens: int
    generated_tokens: int
    target_steps: int
    total_drafted: int
    total_accepted: int
    prompt_time_s: float
    decode_time_s: float
    draft_overhead_ms: float
    peak_memory_gb: float = 0.0

    @property
    def tokens_per_step(self) -> float:
        return self.generated_tokens / max(1, self.target_steps)

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(1, self.total_drafted)

    @property
    def prompt_tps(self) -> float:
        return self.prompt_tokens / max(1e-6, self.prompt_time_s)

    @property
    def generation_tps(self) -> float:
        return self.generated_tokens / max(1e-6, self.decode_time_s)

    @property
    def wall_time_s(self) -> float:
        return self.prompt_time_s + self.decode_time_s


@dataclass
class GenerationResult:
    text: str
    tokens: list[int]
    stats: SpeculativeStats
    proposer_name: str


def run_lossless_speculative_loop(
    *,
    prompt_tokens: Sequence[int],
    max_tokens: int,
    eos_token_ids: set[int],
    proposer: DraftProposer | None,
    max_draft_tokens: int,
    forward_and_sample: Callable[[list[int]], list[int]],
    rollback_cache: Callable[[int, int, list[int]], None],
) -> tuple[list[int], int, int, int, float]:
    """Backend-agnostic greedy lossless speculative verification loop.

    Contract:
      - `forward_and_sample(input_tokens)` advances the model cache by `len(input_tokens)`
        and returns `len(input_tokens)` next-token predictions (position `i` predicts the
        token immediately following `input_tokens[i]`).
      - `rollback_cache(num_draft, num_accept, accepted_step_inputs)` trims/restores the
        cache so it ends strictly after the last accepted draft token (ready for the next
        step to feed the bonus/correction token).

    Returns: (generated_tokens, target_steps, total_drafted, total_accepted, draft_ms).
    """
    if max_tokens <= 0:
        return [], 0, 0, 0, 0.0

    context = list(prompt_tokens)
    if proposer is not None:
        proposer.reset(context)

    # Emit first token from the last prompt token (prompt is already prefilled up to -1)
    generated: list[int] = []
    target_steps = 0
    total_drafted = 0
    total_accepted = 0
    draft_ms = 0.0

    # Step 0: get the very first token from the prefilled prompt's final token
    first_preds = forward_and_sample([context[-1]])
    target_steps += 1
    first_tok = int(first_preds[-1])
    if first_tok in eos_token_ids:
        return generated, target_steps, total_drafted, total_accepted, draft_ms

    generated.append(first_tok)
    context.append(first_tok)
    if proposer is not None:
        proposer.on_accept([first_tok])

    last_committed_tok = first_tok

    while len(generated) < max_tokens:
        remaining = max_tokens - len(generated)
        draft_budget = min(max_draft_tokens, remaining - 1)

        draft_tokens: list[int] = []
        if proposer is not None and draft_budget > 0:
            t_d0 = time.perf_counter()
            proposal = proposer.propose(context, draft_budget)
            draft_ms += (time.perf_counter() - t_d0) * 1000.0
            draft_tokens = [int(t) for t in proposal.tokens[:draft_budget]]

        num_draft = len(draft_tokens)
        total_drafted += num_draft

        # Parallel verification pass over [last_committed_tok, d_0, d_1, ..., d_{K-1}]
        step_inputs = [last_committed_tok, *draft_tokens]
        preds = forward_and_sample(step_inputs)
        target_steps += 1

        # Greedy verification: accept matching prefix d_0..d_{n-1} + 1 bonus/correction token preds[n]
        n_accept = 0
        hit_eos = False
        committed: list[int] = []

        while n_accept < num_draft:
            target_tok = int(preds[n_accept])
            draft_tok = draft_tokens[n_accept]
            if target_tok != draft_tok:
                break
            if target_tok in eos_token_ids:
                hit_eos = True
                break
            committed.append(target_tok)
            n_accept += 1

        total_accepted += n_accept

        if hit_eos:
            generated.extend(committed)
            context.extend(committed)
            if proposer is not None and committed:
                proposer.on_accept(committed)
            # Rollback rejected tail
            if num_draft - n_accept > 0:
                rollback_cache(num_draft, n_accept, [last_committed_tok, *committed])
            break

        # Bonus / correction token from target model at position `n_accept`
        bonus_tok = int(preds[n_accept])

        # Rewind KV cache for the (num_draft - n_accept) rejected draft tokens
        if num_draft > n_accept:
            rollback_cache(num_draft, n_accept, [last_committed_tok, *committed])

        if bonus_tok in eos_token_ids:
            generated.extend(committed)
            context.extend(committed)
            if proposer is not None and committed:
                proposer.on_accept(committed)
            break

        committed.append(bonus_tok)
        generated.extend(committed)
        context.extend(committed)
        if proposer is not None:
            proposer.on_accept(committed)

        last_committed_tok = bonus_tok

        if len(generated) >= max_tokens:
            generated = generated[:max_tokens]
            break

    return generated, target_steps, total_drafted, total_accepted, draft_ms


class SpeculativeEngine:
    """High-level Apple Silicon MLX speculative + constrained decoding engine."""

    def __init__(
        self,
        model_or_path: str | Any,
        tokenizer: Any | None = None,
        *,
        kv_bits: int | None = None,
        kv_group_size: int = 64,
    ) -> None:
        if isinstance(model_or_path, str):
            from mlx_lm import load as mlx_load  # type: ignore

            self.model, self.tokenizer = mlx_load(model_or_path)
            self.model_id = model_or_path
        else:
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing a pre-loaded model")
            self.model = model_or_path
            self.tokenizer = tokenizer
            self.model_id = getattr(model_or_path, "model_type", "custom-mlx")

        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size
        self._eos_ids = self._resolve_eos_ids()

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

    def format_chat(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> str:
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

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        *,
        proposer: DraftProposer | None = None,
        schema: dict[str, Any] | Type[Any] | None = None,
        max_tokens: int = 1024,
        max_draft_tokens: int = 32,
        enable_thinking: bool = False,
        prefill_step_size: int = 2048,
    ) -> GenerationResult:
        """Run lossless greedy generation with optional speculative proposer & JSON Schema."""
        import mlx.core as mx  # type: ignore
        from mlx_lm.models.cache import make_prompt_cache  # type: ignore

        prompt_str = self.format_chat(prompt, enable_thinking=enable_thinking) if isinstance(prompt, list) else prompt
        prompt_tokens = self.encode_prompt(prompt_str)
        if not prompt_tokens:
            raise ValueError("Prompt encoded to 0 tokens")

        constraint: GrammarConstraint | None = None
        active_proposer = proposer

        if schema is not None:
            constraint = GrammarConstraint(self.tokenizer, schema)
            ff_proposer = JSONSchemaFastForwardProposer(self.tokenizer, schema, constraint=constraint)
            if active_proposer is not None:
                active_proposer = CompositeProposer([ff_proposer, active_proposer])
            else:
                active_proposer = ff_proposer

        cache = make_prompt_cache(self.model)
        hybrid_mode = has_non_trimmable_layers(cache)

        # 1. Prefill prompt[:-1] in chunks to keep memory smooth on long documents
        t_prefill_0 = time.perf_counter()
        prefill_tokens = mx.array(prompt_tokens[:-1], dtype=mx.uint32)
        pos = 0
        n_prefill = int(prefill_tokens.size)
        while pos < n_prefill:
            chunk = prefill_tokens[pos : pos + prefill_step_size]
            self.model(chunk[None], cache=cache)
            mx.eval([c.state for c in cache])
            pos += int(chunk.size)
        prompt_time_s = time.perf_counter() - t_prefill_0

        # 2. Lossless speculative decode loop
        last_snapshot = [None]

        def _forward_and_sample(step_inputs: list[int]) -> list[int]:
            if hybrid_mode and len(step_inputs) > 1:
                last_snapshot[0] = snapshot_recurrent_layers(cache)

            x = mx.array(step_inputs, dtype=mx.uint32)[None]
            logits = self.model(x, cache=cache)[0]  # [T, vocab]

            # Apply grammar bitmask if llguidance is active (step-by-step exact masking)
            if constraint is not None and constraint.is_active and len(step_inputs) == 1:
                logits = constraint.mask_logits_mx(logits)

            preds = mx.argmax(logits, axis=-1)
            mx.eval(preds)
            return [int(t) for t in preds.tolist()]

        def _rollback_cache(num_draft: int, num_accept: int, accepted_inputs: list[int]) -> None:
            rejected = num_draft - num_accept
            if rejected <= 0:
                return
            if not hybrid_mode:
                trim_trimmable_layers(cache, rejected)
            else:
                # Hybrid 1-copy rollback: restore single recurrent snapshot & trim attention KVs
                trim_trimmable_layers(cache, num_draft + 1)
                restore_recurrent_layers(cache, last_snapshot[0])
                if accepted_inputs:
                    x = mx.array(accepted_inputs, dtype=mx.uint32)[None]
                    self.model(x, cache=cache)
                    mx.eval([c.state for c in cache])

        t_dec_0 = time.perf_counter()
        gen_tokens, steps, drafted, accepted, draft_ms = run_lossless_speculative_loop(
            prompt_tokens=prompt_tokens,
            max_tokens=max_tokens,
            eos_token_ids=self._eos_ids,
            proposer=active_proposer,
            max_draft_tokens=max_draft_tokens if active_proposer is not None else 0,
            forward_and_sample=_forward_and_sample,
            rollback_cache=_rollback_cache,
        )
        decode_time_s = time.perf_counter() - t_dec_0

        peak_gb = 0.0
        try:
            peak_bytes = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else mx.metal.get_peak_memory()
            peak_gb = round(float(peak_bytes) / (1024**3), 2)
        except Exception:
            pass

        text = str(self.tokenizer.decode(gen_tokens))
        stats = SpeculativeStats(
            prompt_tokens=len(prompt_tokens),
            generated_tokens=len(gen_tokens),
            target_steps=steps,
            total_drafted=drafted,
            total_accepted=accepted,
            prompt_time_s=prompt_time_s,
            decode_time_s=decode_time_s,
            draft_overhead_ms=draft_ms,
            peak_memory_gb=peak_gb,
        )
        return GenerationResult(
            text=text,
            tokens=gen_tokens,
            stats=stats,
            proposer_name=active_proposer.name if active_proposer is not None else "plain",
        )

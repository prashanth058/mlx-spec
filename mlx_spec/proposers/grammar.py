"""Structured JSON Schema constrained decoding + deterministic fast-forward proposer.

Supports two backends seamlessly:
1. `llguidance` (optional Rust backend, `pip install mlx-spec[grammar]`): full zero-overhead
   JSON Schema / CFG token bitmasking AND native `compute_ff_tokens()` forced-token fast-forwarding.
2. Pure-Python `JSONSchemaFastForwardProposer` (zero extra dependencies): deterministically
   proposes schema key boilerplate (e.g. `{"tenant_name": `, `, "annual_rent": `) straight into
   the speculative verification batch.
"""

from __future__ import annotations

import json
from typing import Any, Sequence, Type

import numpy as np

from .base import DraftProposal

try:
    import llguidance  # type: ignore

    HAS_LLGUIDANCE = True
except Exception:
    llguidance = None
    HAS_LLGUIDANCE = False


def schema_to_dict(schema: dict[str, Any] | Type[Any]) -> dict[str, Any]:
    """Accept either a JSON Schema dict or a Pydantic BaseModel class."""
    if isinstance(schema, dict):
        return schema
    if hasattr(schema, "model_json_schema"):
        return schema.model_json_schema()
    raise TypeError("Expected a JSON Schema dict or Pydantic BaseModel subclass")


class GrammarConstraint:
    """Optional `llguidance`-backed logit mask + forced-token engine for MLX."""

    def __init__(self, tokenizer: Any, schema: dict[str, Any] | Type[Any]) -> None:
        self.schema = schema_to_dict(schema)
        self.tokenizer = tokenizer
        self._matcher: Any = None
        self._ll_tok: Any = None

        if HAS_LLGUIDANCE:
            self._init_llguidance()

    @property
    def is_active(self) -> bool:
        return self._matcher is not None

    def _init_llguidance(self) -> None:
        try:
            # Handle both raw HF tokenizers and mlx_lm TokenizerWrapper
            inner = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
            if hasattr(llguidance, "hf") and hasattr(llguidance.hf, "from_tokenizer"):
                self._ll_tok = llguidance.hf.from_tokenizer(inner)
            else:
                return
            grammar = llguidance.LLMatcher.grammar_from_json_schema(json.dumps(self.schema))
            self._matcher = llguidance.LLMatcher(self._ll_tok, grammar)
        except Exception:
            self._matcher = None

    def reset(self) -> None:
        if self._matcher is not None:
            self._matcher.reset()

    def forced_tokens(self, max_tokens: int = 32) -> list[int]:
        """Return deterministic grammar-forced tokens (e.g., JSON keys, quotes, colons)."""
        if self._matcher is None or max_tokens <= 0:
            return []
        try:
            ff = list(self._matcher.compute_ff_tokens())
            return ff[:max_tokens]
        except Exception:
            return []

    def commit_tokens(self, tokens: Sequence[int]) -> None:
        if self._matcher is None:
            return
        for tok in tokens:
            try:
                if self._matcher.is_stopped():
                    break
                self._matcher.consume_token(int(tok))
            except Exception:
                break

    def mask_logits_mx(self, logits: Any) -> Any:
        """Apply llguidance valid-token bitmask to an MLX logits array [vocab] or [1, vocab]."""
        if self._matcher is None:
            return logits
        try:
            import mlx.core as mx  # type: ignore

            mask_bytes = self._matcher.compute_bitmask()
            if mask_bytes is None:
                return logits
            # Unpack u32 bitmask into boolean mask over vocab size
            vocab_size = logits.shape[-1]
            arr = np.frombuffer(mask_bytes, dtype=np.uint32)
            bits = np.unpackbits(arr.view(np.uint8), bitorder="little")[:vocab_size]
            allowed = mx.array(bits.astype(np.bool_))
            neg_inf = mx.array(-1e9, dtype=logits.dtype)
            return mx.where(allowed, logits, neg_inf)
        except Exception:
            return logits


class JSONSchemaFastForwardProposer:
    """Proposes deterministic JSON schema boilerplate tokens directly into the verify batch.

    - When `llguidance` is installed, delegates directly to `GrammarConstraint.forced_tokens()`
      for full CFG/JSONSchema fast-forwarding (keys, enums, fixed punctuation, closing braces).
    - Otherwise, uses a lightweight pure-Python JSON object key-transition fast-forwarder that
      works with zero extra dependencies on any tokenizer.
    """

    def __init__(
        self,
        tokenizer: Any,
        schema: dict[str, Any] | Type[Any],
        *,
        indent: int | None = None,
        constraint: GrammarConstraint | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.schema = schema_to_dict(schema)
        self.indent = indent
        self.constraint = constraint or GrammarConstraint(tokenizer, self.schema)
        self.name = "grammar_ff"

        self._keys: list[str] = list((self.schema.get("properties") or {}).keys())
        self._prop_types: dict[str, str] = {
            k: str((v or {}).get("type", "string"))
            for k, v in (self.schema.get("properties") or {}).items()
        }
        self._prompt_len: int = 0
        self._generated_text: str = ""
        self._next_key_idx: int = 0

    def _encode_no_special(self, text: str) -> list[int]:
        inner = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        try:
            return list(inner.encode(text, add_special_tokens=False))
        except TypeError:
            return list(inner.encode(text))

    def _decode(self, tokens: Sequence[int]) -> str:
        inner = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        return str(inner.decode(list(tokens)))

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        self._prompt_len = len(prompt_tokens)
        self._generated_text = ""
        self._next_key_idx = 0
        self.constraint.reset()

    def propose(self, context_tokens: Sequence[int], max_draft: int) -> DraftProposal:
        if max_draft <= 0:
            return DraftProposal()

        # Fast path: Rust llguidance engine
        if self.constraint.is_active:
            ff = self.constraint.forced_tokens(max_tokens=max_draft)
            if ff:
                return DraftProposal(tokens=ff, source="llguidance_ff", is_forced=True)
            return DraftProposal()

        # Zero-dependency fallback: propose exact next top-level JSON key prefix
        if not self._keys:
            return DraftProposal()

        gen = self._generated_text
        stripped = gen.rstrip()

        # 1. Start of JSON object
        if not stripped:
            first_key = self._keys[0]
            prefix = self._format_opening_key(first_key)
            toks = self._encode_no_special(prefix)[:max_draft]
            if toks:
                return DraftProposal(tokens=toks, source="schema_ff", is_forced=True)
            return DraftProposal()

        # 2. If the model just emitted a comma or opening brace at top-level depth,
        #    propose the next unseen schema key.
        depth = self._brace_depth(stripped)
        if depth == 1 and stripped.endswith((",", "{")):
            next_key = self._find_next_unseen_key(gen)
            if next_key is not None:
                key_fragment = self._format_key_after_delim(next_key, after_open=stripped.endswith("{"))
                toks = self._encode_no_special(key_fragment)[:max_draft]
                if toks:
                    return DraftProposal(tokens=toks, source="schema_ff", is_forced=True)

        return DraftProposal()

    def on_accept(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        self.constraint.commit_tokens(new_tokens)
        self._generated_text += self._decode(new_tokens)

    def _format_opening_key(self, key: str) -> str:
        val_open = '"' if self._prop_types.get(key) == "string" else ""
        if self.indent is not None:
            pad = " " * self.indent
            return f'{{\n{pad}"{key}": {val_open}'
        return f'{{"{key}": {val_open}'

    def _format_key_after_delim(self, key: str, *, after_open: bool) -> str:
        val_open = '"' if self._prop_types.get(key) == "string" else ""
        if self.indent is not None:
            pad = " " * self.indent
            return f'\n{pad}"{key}": {val_open}'
        sep = "" if after_open else " "
        return f'{sep}"{key}": {val_open}'

    def _find_next_unseen_key(self, text: str) -> str | None:
        for k in self._keys:
            if f'"{k}"' not in text:
                return k
        return None

    @staticmethod
    def _brace_depth(text: str) -> int:
        depth = 0
        in_str = False
        escaped = False
        for ch in text:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_str:
                escaped = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
        return depth

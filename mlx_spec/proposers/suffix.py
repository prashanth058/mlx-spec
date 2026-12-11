"""Model-free SuffixDecoding & Prompt Lookup proposer (0 extra GPU RAM)."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from .base import DraftProposal


class SuffixCorpus:
    """Cross-request suffix index inspired by SuffixDecoding (NeurIPS Spotlight).

    Stores recent committed outputs / schema templates across requests so repeated
    JSON structures, boilerplate, or agentic trajectories can be drafted with zero
    neural overhead.
    """

    def __init__(
        self,
        *,
        max_tokens: int = 128_000,
        min_match_len: int = 2,
        max_match_len: int = 8,
    ) -> None:
        self.max_tokens = max_tokens
        self.min_match_len = min_match_len
        self.max_match_len = max_match_len
        self._tokens: list[int] = []
        # Maps n-gram tuple -> index immediately AFTER the n-gram in self._tokens
        self._index: dict[tuple[int, ...], int] = {}
        self._history_keys: deque[tuple[tuple[int, ...], int]] = deque()

    def add_sequence(self, tokens: Sequence[int]) -> None:
        if len(tokens) <= self.min_match_len:
            return
        start_offset = len(self._tokens)
        # Insert a sentinel (-1) boundary so n-grams never cross unrelated documents
        if start_offset > 0:
            self._tokens.append(-1)
            start_offset += 1
        self._tokens.extend(tokens)

        end_offset = len(self._tokens)
        for pos in range(start_offset, end_offset):
            for n in range(self.min_match_len, self.max_match_len + 1):
                if pos - n < start_offset:
                    break
                key = tuple(self._tokens[pos - n : pos])
                self._index[key] = pos
                self._history_keys.append((key, pos))

        # Bound memory if corpus grows very large
        if len(self._tokens) > self.max_tokens * 2:
            self._compact()

    def lookup(self, tail: Sequence[int], max_draft: int) -> list[int]:
        if not self._tokens or max_draft <= 0:
            return []
        tail_len = len(tail)
        for n in range(min(self.max_match_len, tail_len), self.min_match_len - 1, -1):
            key = tuple(tail[-n:])
            next_pos = self._index.get(key)
            if next_pos is None or next_pos >= len(self._tokens):
                continue
            out: list[int] = []
            limit = min(len(self._tokens), next_pos + max_draft)
            for i in range(next_pos, limit):
                tok = self._tokens[i]
                if tok < 0:  # document boundary sentinel
                    break
                out.append(tok)
            if out:
                return out
        return []

    def _compact(self) -> None:
        keep = self._tokens[-self.max_tokens :]
        self._tokens = []
        self._index.clear()
        self._history_keys.clear()
        self.add_sequence([t for t in keep if t >= 0])


class SuffixProposer:
    """Fast O(1) amortized multi-order suffix matcher over prompt + output (+ optional corpus).

    Prefers the longest matching n-gram suffix (from `max_match_len` down to `min_match_len`)
    and most recent occurrence on ties, matching both prompt-lookup (verbatim copying from
    source documents/code) and self-repetition within the current generation.
    """

    def __init__(
        self,
        *,
        min_match_len: int = 2,
        max_match_len: int = 10,
        max_draft: int = 15,
        # Roofline-aware adaptive draft scaling for Apple Silicon Metal 8-token GEMM tiles:
        #   match_len <= 2 -> draft up to 4 (stays inside T<=8 @ ~1.3x cost)
        #   match_len 3..4 -> draft up to 7 (T=8 @ ~1.3x cost)
        #   match_len >= 5 -> draft up to max_draft (e.g. 15 => T=16 @ ~2.0x cost)
        adaptive_draft_len: bool = True,
        alpha: float = 2.5,
        corpus: SuffixCorpus | None = None,
        update_corpus_on_finish: bool = False,
    ) -> None:
        if min_match_len < 1 or max_match_len < min_match_len:
            raise ValueError("Invalid n-gram match bounds")
        self.min_match_len = min_match_len
        self.max_match_len = max_match_len
        self.max_draft = max_draft
        self.adaptive_draft_len = adaptive_draft_len
        self.alpha = alpha
        self.corpus = corpus
        self.update_corpus_on_finish = update_corpus_on_finish
        self.name = "suffix"

        self._tokens: list[int] = []
        self._index: dict[tuple[int, ...], int] = {}
        self._prompt_len: int = 0

    def _adaptive_budget(self, match_len: int, budget: int) -> int:
        if not self.adaptive_draft_len:
            return budget
        if match_len <= 2:
            # Weak bigram match: keep total verify batch T <= 8 (1.30x on M3 Pro Metal)
            return min(budget, 4)
        if match_len <= 4:
            # Medium match: stay inside the T = 8 tile (1 + 7 = 8)
            return min(budget, 7)
        # Strong match (>= 5 tokens): allow proportional scaling up to budget (e.g. T = 16)
        return min(budget, max(7, int(round(match_len * self.alpha))))

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        self._tokens = list(prompt_tokens)
        self._prompt_len = len(self._tokens)
        self._index.clear()
        self._index_range(0, len(self._tokens))

    def _index_range(self, start: int, end: int) -> None:
        tokens = self._tokens
        min_n = self.min_match_len
        max_n = self.max_match_len
        # For position `pos` (where tokens[pos] is the token AFTER the n-gram),
        # store `pos` so lookup returns tokens[pos : pos + k].
        for pos in range(max(start, min_n), end):
            upper = min(max_n, pos)
            for n in range(min_n, upper + 1):
                key = tuple(tokens[pos - n : pos])
                self._index[key] = pos

    def propose(self, context_tokens: Sequence[int], max_draft: int) -> DraftProposal:
        budget = min(max_draft, self.max_draft)
        if budget <= 0 or len(context_tokens) < self.min_match_len:
            return DraftProposal()

        # 1. Search in-request index (prompt + already-generated output)
        tail_len = len(context_tokens)
        upper = min(self.max_match_len, tail_len)
        tokens = self._tokens
        total_indexed = len(tokens)

        for n in range(upper, self.min_match_len - 1, -1):
            key = tuple(context_tokens[-n:])
            next_pos = self._index.get(key)
            if next_pos is None or next_pos >= total_indexed:
                continue
            step_budget = self._adaptive_budget(n, budget)
            end_pos = min(total_indexed, next_pos + step_budget)
            candidate = tokens[next_pos:end_pos]
            if candidate:
                return DraftProposal(tokens=list(candidate), source="suffix_prompt", is_forced=False)

        # 2. Fallback to cross-request SuffixCorpus if provided
        if self.corpus is not None:
            candidate = self.corpus.lookup(context_tokens, min(budget, 7))
            if candidate:
                return DraftProposal(tokens=candidate, source="suffix_corpus", is_forced=False)

        return DraftProposal()

    def on_accept(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        prev_len = len(self._tokens)
        self._tokens.extend(new_tokens)
        # Index n-grams whose continuation now exists in self._tokens
        self._index_range(max(self.min_match_len, prev_len), len(self._tokens))

    def commit_to_corpus(self) -> None:
        """Persist generated tokens into the shared cross-request corpus."""
        if self.corpus is not None and len(self._tokens) > self._prompt_len:
            self.corpus.add_sequence(self._tokens[self._prompt_len :])

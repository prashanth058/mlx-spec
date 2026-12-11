"""Composable draft proposer protocol for mlx-spec."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence


@dataclass(slots=True)
class DraftProposal:
    """Candidate token sequence proposed for parallel verification by the target model."""

    tokens: list[int] = field(default_factory=list)
    source: str = "none"
    # True when tokens are 100% grammar-forced (still verified to advance KV cache,
    # and skipped from redundant draft scoring).
    is_forced: bool = False


class DraftProposer(Protocol):
    """Pluggable drafter interface (model-free, grammar-driven, or neural MTP/EAGLE)."""

    name: str

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        """Initialize per-request state from the encoded prompt tokens."""
        ...

    def propose(self, context_tokens: Sequence[int], max_draft: int) -> DraftProposal:
        """Propose up to `max_draft` candidate next tokens given the full token history."""
        ...

    def on_accept(self, new_tokens: Sequence[int]) -> None:
        """Notify proposer of newly committed tokens after target verification."""
        ...


class CompositeProposer:
    """Chains multiple proposers in priority order (e.g., GrammarFastForward -> Suffix -> MTP).

    If an earlier proposer returns forced tokens (e.g. deterministic JSON schema keys),
    subsequent proposers can optionally extend the draft buffer from the simulated
    post-forced context, maximizing tokens verified per target forward pass.
    """

    def __init__(self, proposers: Sequence[DraftProposer], chain_extensions: bool = True) -> None:
        self.proposers = list(proposers)
        self.chain_extensions = chain_extensions
        self.name = "+".join(p.name for p in self.proposers) or "empty"

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        for p in self.proposers:
            p.reset(prompt_tokens)

    def propose(self, context_tokens: Sequence[int], max_draft: int) -> DraftProposal:
        if max_draft <= 0 or not self.proposers:
            return DraftProposal()

        combined: list[int] = []
        sources: list[str] = []
        all_forced = True
        sim_context = list(context_tokens)

        for proposer in self.proposers:
            remaining = max_draft - len(combined)
            if remaining <= 0:
                break

            prop = proposer.propose(sim_context, remaining)
            if not prop.tokens:
                continue

            combined.extend(prop.tokens[:remaining])
            sources.append(prop.source)
            all_forced = all_forced and prop.is_forced

            if not self.chain_extensions or not prop.is_forced:
                # Once a probabilistic drafter proposes tokens, stop chaining unless
                # we only appended deterministic forced tokens.
                break

            sim_context.extend(prop.tokens[:remaining])

        return DraftProposal(
            tokens=combined,
            source="+".join(sources) if sources else "none",
            is_forced=all_forced and bool(combined),
        )

    def on_accept(self, new_tokens: Sequence[int]) -> None:
        for p in self.proposers:
            p.on_accept(new_tokens)

"""KV cache trimming and 1-copy hybrid recurrent-state rollback helpers for MLX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class HybridCacheSnapshot:
    """Single-copy snapshot of non-trimmable recurrent states (e.g. ArraysCache).

    Avoids storing K full copies of recurrent state for K drafted tokens (which can cost
    ~14 GB on 27B hybrid models). Instead, we keep 1 copy before verification and, if
    only `n_accept < n_draft` tokens are accepted, restore the single snapshot and replay
    only the accepted prefix.
    """

    recurrent_indices: list[int]
    saved_states: list[Any]


def has_non_trimmable_layers(cache: Sequence[Any]) -> bool:
    return any(not getattr(layer, "is_trimmable", lambda: False)() for layer in cache)


def snapshot_recurrent_layers(cache: Sequence[Any]) -> HybridCacheSnapshot | None:
    """Snapshot any non-trimmable recurrent/SSM layers (1 copy only)."""
    indices: list[int] = []
    states: list[Any] = []
    for idx, layer in enumerate(cache):
        is_trim = getattr(layer, "is_trimmable", lambda: False)()
        if not is_trim and hasattr(layer, "state"):
            indices.append(idx)
            st = layer.state
            # Shallow clone list/tuple containers; MLX arrays are immutable copy-on-write
            if isinstance(st, tuple):
                states.append(tuple(list(x) if isinstance(x, list) else x for x in st))
            elif isinstance(st, list):
                states.append(list(st))
            else:
                states.append(st)
    if not indices:
        return None
    return HybridCacheSnapshot(recurrent_indices=indices, saved_states=states)


def trim_trimmable_layers(cache: Sequence[Any], num_tokens: int) -> None:
    if num_tokens <= 0:
        return
    for layer in cache:
        if getattr(layer, "is_trimmable", lambda: False)():
            layer.trim(num_tokens)


def restore_recurrent_layers(cache: Sequence[Any], snapshot: HybridCacheSnapshot | None) -> None:
    if snapshot is None:
        return
    for idx, st in zip(snapshot.recurrent_indices, snapshot.saved_states):
        if isinstance(st, tuple):
            cache[idx].state = tuple(list(x) if isinstance(x, list) else x for x in st)
        elif isinstance(st, list):
            cache[idx].state = list(st)
        else:
            cache[idx].state = st

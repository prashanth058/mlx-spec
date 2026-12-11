"""mlx-spec: Modular speculative decoding & native MTP for Apple Silicon MLX."""

from .engine import GenerationResult, SpeculativeEngine, SpeculativeStats
from .mtp_engine import MTPBenchmarkStats, MTPSpeculativeEngine
from .mtp_loader import fetch_mtp_weights
from .mtp_qwen35 import CitationSpanHead, Qwen35MTPHead
from .proposers.base import CompositeProposer, DraftProposal, DraftProposer
from .proposers.grammar import GrammarConstraint, JSONSchemaFastForwardProposer
from .proposers.mtp import DynamicVocabSlicer, RestrictedVocabView
from .proposers.suffix import SuffixCorpus, SuffixProposer

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "CitationSpanHead",
    "CompositeProposer",
    "DraftProposal",
    "DraftProposer",
    "DynamicVocabSlicer",
    "GenerationResult",
    "GrammarConstraint",
    "JSONSchemaFastForwardProposer",
    "MTPBenchmarkStats",
    "MTPSpeculativeEngine",
    "Qwen35MTPHead",
    "RestrictedVocabView",
    "SpeculativeEngine",
    "SpeculativeStats",
    "SuffixCorpus",
    "SuffixProposer",
    "fetch_mtp_weights",
]

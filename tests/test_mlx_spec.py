"""Unit & parity tests for mlx-spec (proposers, vocab slicing, and lossless verification)."""

from __future__ import annotations

from pydantic import BaseModel

from mlx_spec.engine import run_lossless_speculative_loop
from mlx_spec.proposers.base import CompositeProposer
from mlx_spec.proposers.grammar import JSONSchemaFastForwardProposer
from mlx_spec.proposers.mtp import DynamicVocabSlicer
from mlx_spec.proposers.suffix import SuffixCorpus, SuffixProposer


class FakeByteTokenizer:
    """Deterministic ASCII byte tokenizer for dependency-free unit tests."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="ignore")


class SampleSchema(BaseModel):
    tenant: str
    rent: int
    active: bool


def test_suffix_proposer_longest_match_and_recency():
    # Prompt has two occurrences of [10, 11]; second occurrence is more recent
    prompt = [10, 11, 20, 21, 22, 99, 10, 11, 30, 31, 32]
    proposer = SuffixProposer(min_match_len=2, max_match_len=6, max_draft=4)
    proposer.reset(prompt)

    # Context ending in [10, 11] should pick the most recent continuation [30, 31, 32]
    prop = proposer.propose(prompt + [10, 11], max_draft=4)
    assert prop.tokens == [30, 31, 32]
    assert prop.source == "suffix_prompt"

    # Context ending in [10, 11, 20] should match the longer 3-gram [21, 22, 99, 10]
    prop_long = proposer.propose(prompt + [10, 11, 20], max_draft=4)
    assert prop_long.tokens == [21, 22, 99, 10]


def test_suffix_corpus_cross_request():
    corpus = SuffixCorpus(min_match_len=2, max_match_len=6)
    corpus.add_sequence([1, 2, 3, 4, 5, 6])

    proposer = SuffixProposer(min_match_len=2, max_match_len=6, max_draft=4, corpus=corpus)
    proposer.reset([50, 51, 52])

    prop = proposer.propose([50, 51, 1, 2, 3], max_draft=4)
    assert prop.tokens == [4, 5, 6]
    assert prop.source == "suffix_corpus"


def test_json_schema_fast_forward_proposer():
    tok = FakeByteTokenizer()
    proposer = JSONSchemaFastForwardProposer(tok, SampleSchema)
    proposer.reset(tok.encode("Extract JSON:"))

    # Opening brace + first key
    p0 = proposer.propose(tok.encode("Extract JSON:"), max_draft=32)
    assert p0.is_forced is True
    assert tok.decode(p0.tokens) == '{"tenant": "'

    # Simulate model completing tenant value and comma
    emitted = tok.encode('{"tenant": "Acme",')
    proposer.on_accept(emitted)

    p1 = proposer.propose(tok.encode("Extract JSON:") + emitted, max_draft=32)
    assert p1.is_forced is True
    assert tok.decode(p1.tokens) == ' "rent": '


def test_composite_proposer_chains_forced_and_suffix():
    tok = FakeByteTokenizer()
    prompt_text = 'Doc: {"tenant": "Northstar Logistics", "rent": 64125}'
    prompt_toks = tok.encode(prompt_text)

    ff = JSONSchemaFastForwardProposer(tok, SampleSchema)
    suf = SuffixProposer(min_match_len=3, max_match_len=12, max_draft=24)
    comp = CompositeProposer([ff, suf], chain_extensions=True)
    comp.reset(prompt_toks)

    # GrammarFF proposes '{"tenant": "' (forced), then SuffixProposer extends with 'Northstar Logistics", ...'
    prop = comp.propose(prompt_toks, max_draft=32)
    decoded = tok.decode(prop.tokens)
    assert decoded.startswith('{"tenant": "Northstar Logistics')
    assert "suffix_prompt" in prop.source


def test_dynamic_vocab_slicer_priority_and_cap():
    slicer = DynamicVocabSlicer(max_vocab=10, frequent_token_ids=list(range(100)), vocab_size=50_000)
    ids = slicer.build_token_ids(
        document_tokens=[500, 501, 502, 500],
        schema_tokens=[9000, 9001, 500],
    )
    assert len(ids) == 10
    # Schema and document tokens must be preserved before frequent fillers
    for must_have in (500, 501, 502, 9000, 9001):
        assert must_have in ids
    # Output must be strictly sorted & deduplicated
    assert list(ids) == sorted(set(ids.tolist()))


def test_lossless_speculative_loop_bit_exact_parity():
    """Verify speculative loop matches plain greedy decoding bit-for-bit across partial/full accepts & EOS."""
    EOS = 999
    # Target sequence to generate deterministically from prompt
    prompt = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    ground_truth = [11, 12, 13, 14, 15, 88, 16, 17, 18, 19, 20, 77, EOS]

    def run_with_proposer(proposer, max_draft):
        cache_state = list(prompt[:-1])  # prefilled up to prompt[-1]

        def forward_and_sample(step_inputs: list[int]) -> list[int]:
            preds = []
            for tok in step_inputs:
                cache_state.append(tok)
                gen_idx = len(cache_state) - len(prompt)
                if 0 <= gen_idx < len(ground_truth):
                    preds.append(ground_truth[gen_idx])
                else:
                    preds.append(EOS)
            return preds

        def rollback(num_draft: int, num_accept: int, _accepted_inputs: list[int]) -> None:
            rejected = num_draft - num_accept
            del cache_state[-rejected:]

        return run_lossless_speculative_loop(
            prompt_tokens=prompt,
            max_tokens=64,
            eos_token_ids={EOS},
            proposer=proposer,
            max_draft_tokens=max_draft,
            forward_and_sample=forward_and_sample,
            rollback_cache=rollback,
        )

    plain_toks, plain_steps, _, _, _ = run_with_proposer(None, 0)
    suf = SuffixProposer(min_match_len=2, max_match_len=6, max_draft=8)
    spec_toks, spec_steps, drafted, accepted, _ = run_with_proposer(suf, 8)

    assert plain_toks == ground_truth[:-1]
    assert spec_toks == plain_toks, "Speculative output must be bit-identical to plain greedy decoding"
    assert spec_steps < plain_steps
    assert accepted > 0 and drafted >= accepted

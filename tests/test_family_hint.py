"""No network or private fixtures. Preserve abstentions and permutation reproducibility."""

from __future__ import annotations

import pytest

from verityprobe.coded import CodedRow, answer_code
from verityprobe.family_hint import stable_lead, with_family_hint
from verityprobe.library import BUNDLED, decode_release
from verityprobe.models import SingleTokenDistribution, TokenizerProfile
from verityprobe.routing import routing_test
from verityprobe.stats import (
    assess_identification,
    compare_single_token_profiles,
    compute_api_tail_audit,
    rank_candidate_models,
)


def panel():
    refs = list(decode_release(BUNDLED.read_bytes()).profiles)
    anchor = next(p for p in refs if p.family == "anthropic")
    query = anchor.model_copy(
        deep=True, update={"profile_id": "query", "family": "unknown", "model_id": "masked"}
    )
    for pid, row in list(query.single_token.items())[:3]:
        key = max(row.counts, key=row.counts.get)
        row.counts[key] -= 1
        if not row.counts[key]:
            del row.counts[key]
        row.counts[answer_code(pid, "synthetic")] = 1
    return query, refs, anchor


def decide(query, refs):
    _, ranks = rank_candidate_models(query, refs)
    original = assess_identification(ranks)
    result = with_family_hint(query, refs, ranks, original)
    skip = {"summary_zh", "summary_en", "family_hint"}
    assert result.model_dump(exclude=skip) == original.model_dump(exclude=skip)
    return result


def test_hint_is_separate_from_formal_identity():
    query, refs, _ = panel()
    d = decide(query, refs)
    assert d.reason == "incomparable_family" and d.level == d.family == "unknown"
    assert d.model_id is None and d.family_hint == "anthropic"
    assert "辅助家族提示" in d.summary_zh and "unknown" in d.summary_en
    assert decide(query, refs[::-1]) == d


@pytest.mark.parametrize(
    "condition",
    [
        "missing_usage",
        "invented_usage",
        "copied_usage",
        "weak_usage",
        "counterfeit_usage",
        "top_settings",
        "no_settings",
        "missing_rival_settings",
        "no_family",
        "no_id",
        "replay",
        "near_replay",
        "mixed",
        "template",
        "mock",
        "conflicting_label",
        "incomplete",
        "quick",
    ],
)
def test_hint_refuses_unreliable_evidence(condition):
    query, refs, anchor = panel()
    rival = next(p for p in refs if p.family != anchor.family)
    if condition == "missing_usage":
        query.tokenizer = TokenizerProfile()
    elif condition == "invented_usage":
        query.tokenizer.deltas["unrelated"] = 12
    elif condition == "copied_usage":
        rival.tokenizer = query.tokenizer
    elif condition == "weak_usage":
        query.tokenizer.deltas = dict(list(query.tokenizer.deltas.items())[:9])
    elif condition == "counterfeit_usage":
        query.tokenizer = rival.tokenizer
    elif condition == "top_settings":
        query.sampling_settings["supports_temperature"] = True
    elif condition == "no_settings":
        query.sampling_settings.clear()
    elif condition == "missing_rival_settings":
        rival.sampling_settings.clear()
    elif condition == "no_family":
        refs = [p for p in refs if p.family != anchor.family]
    elif condition == "no_id":
        refs.remove(anchor)
    elif condition == "replay":
        query.single_token = anchor.single_token
    elif condition == "near_replay":
        for pid in list(query.single_token)[1:]:
            query.single_token[pid] = anchor.single_token[pid]
    elif condition == "mixed":
        query.protocol_dna.mixed_backend_suspect = True
    elif condition == "template":
        query.protocol_dna.constant_template_suspect = True
    elif condition == "mock":
        rival.provider = "mock"
    elif condition == "conflicting_label":
        rival.model_id = anchor.model_id
    elif condition == "incomplete":
        query.single_token.popitem()
    elif condition == "quick":
        query.depth = "quick"
    assert decide(query, refs).family_hint is None


def test_single_prompt_cannot_make_the_lead():
    query, refs, _ = panel()
    _, ranks = rank_candidate_models(query, refs)
    a, b = ranks[:2]
    a.jsd_by_probe = dict.fromkeys(query.single_token, 0.1)
    b.jsd_by_probe = dict(a.jsd_by_probe)
    keys = list(a.jsd_by_probe)
    b.jsd_by_probe[keys[0]] = 0.9
    assert not stable_lead(a, b)
    b.jsd_by_probe[keys[1]] = 0.2
    assert stable_lead(a, b)
    del b.jsd_by_probe[keys[-1]]
    assert not stable_lead(a, b)


@pytest.mark.parametrize("seed", [42, 216, 787])
def test_coded_and_raw_evidence_have_identical_draws(seed):
    query, raw, opaque = {}, {}, {}
    prompts = decode_release(BUNDLED.read_bytes()).profiles[0].single_token
    for i, pid in enumerate(prompts):
        # Both seen and unseen classes, different insertion order and repeated ties.
        t = {str(i + 1): 4, str(i + 2): 3, str(i + 3): 3}
        r = {str(i + 1): 5, str(i + 4): 2, str(i + 5): 3}
        query[pid] = SingleTokenDistribution(probe_id=pid, counts=t, total_trials=10)
        raw[pid] = SingleTokenDistribution(probe_id=pid, counts=r, total_trials=10)
        codes = {answer_code(pid, w): n for w, n in reversed(list(r.items()))}
        opaque[pid] = CodedRow(probe_id=pid, counts=codes, total_trials=10)

    def metrics(ref):
        results = compare_single_token_profiles(query, ref, seed=seed)
        for probe in results["per_probe"]:
            if ref is opaque:
                assert probe["ref_top"] == "—"
            del probe["ref_top"]
        return (
            results,
            routing_test(query, ref, seed=seed, registry=True, supplemental=True),
            compute_api_tail_audit(query, ref, seed=seed, n_permutations=30),
        )

    assert metrics(raw) == metrics(opaque)

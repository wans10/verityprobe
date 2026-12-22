"""Historical prompt selection must preserve both independence and the call budget."""

from collections import Counter

import pytest

from benchmarks.panel_selection import UNSEEN, draw, trials
from benchmarks.public_fingerprints import FAMILIES
from benchmarks.selection import choose_panel, panel_scores, verification_panel
from verityprobe.models import PROBE_PACK_VERSION, FingerprintProfile, SingleTokenDistribution
from verityprobe.probes.single_token import CONSTRAINED_PROBES, PROBE_BY_ID, get_probes_for_depth


def make_profile(name, family, counts, *, model_id=None):
    return FingerprintProfile(
        model_id=model_id or name,
        family=family,
        profile_id=name,
        provider="openai_compat",
        display_name=name,
        single_token={
            k: SingleTokenDistribution(probe_id=k, counts=row, total_trials=10)
            for k, row in counts.items()
        },
    )


def scores(candidates):
    return panel_scores(
        candidates,
        claimed_id="x",
        family="openai",
        pack=PROBE_PACK_VERSION,
        simulated=False,
        settings={"supports_temperature": True},
        excluded_ids=["alias"],
    )


def test_separation_corrects_variance_and_ignores_ineligible_profiles():
    a = make_profile("a", "qwen", {"p": {"a": 5, "b": 5}, "q": {"a": 10}, "bad": {"a": 7}})
    b = make_profile("b", "kimi", {"p": {"a": 5, "b": 5}, "q": {"b": 10}, "bad": {"b": 10}})
    expected = {"p": pytest.approx(-1 / 9), "q": 2.0}
    assert scores([a, b]) == expected
    extras = [
        make_profile(name, "openai", {"p": {"a": 10}, "q": {"b": 10}}) for name in (" X ", "ALIAS")
    ]
    for changes in (
        {"source": "demo"},
        {"provider": "mock"},
        {"probe_pack_version": "old"},
        {"sampling_settings": {"supports_temperature": False}},
        {"family": "unknown"},
    ):
        extras.append(make_profile("c", "glm", {"p": {"z": 10}}).model_copy(update=changes))
    assert scores([b, *extras, a, a]) == expected
    assert scores([a, *extras]) == {}


def test_panel_preserves_language_slots_and_format_controls():
    default = ["num", "字", "one", "two"]
    langs = {
        "num": "en",
        "字": "zh",
        "one": "en",
        "two": "en",
        "extra": "en",
        "alt": "en",
        "其他": "zh",
    }
    signal = {
        "extra": 1,
        "alt": 0.9,
        "one": 0.8,
        "two": 0.7,
        "num": 0.1,
        "字": 0.4,
        "其他": 1,
        "unknown": 3,
    }
    result = choose_panel(default, signal, langs, {"num", "字"})
    assert set(result) == {"num", "字", "extra", "alt"}
    assert result[0:2] == default[0:2]
    assert [langs[k] for k in result] == [langs[k] for k in default]
    assert choose_panel(default, dict.fromkeys(langs, 1.0), langs) == default
    assert choose_panel(default, {}, langs) == default
    assert choose_panel(default, dict.fromkeys(langs, -1.0), langs) == default


def test_registry_panel_respects_coverage_and_excludes_current_reference():
    base = {k: {"x": 10} for k in PROBE_BY_ID}
    alt = {k: {"y": 10} if k in ("element_en", "idiom_zh") else {"x": 10} for k in PROBE_BY_ID}
    a = make_profile("q", "qwen", base)
    b = make_profile("b", "kimi", alt)
    old = make_profile("x", "openai", base)
    default = [p.probe_id for p in get_probes_for_depth("standard")[0]]

    def select(ref):
        return verification_panel(
            [a, b, ref],
            depth="standard",
            family="openai",
            claimed_id="x",
            relay_id="alias",
            simulated=False,
            settings={},
            reference=ref,
        )

    assert "element_en" in select(old)
    assert select(old) == select(make_profile("x", "openai", alt))
    assert set(select(old)) & CONSTRAINED_PROBES
    assert select(make_profile("x", "openai", {k: base[k] for k in default})) is None


@pytest.mark.parametrize("depth,calls", [("quick", 50), ("standard", 180), ("deep", 480)])
def test_experiment_keeps_same_language_and_call_budget(depth, calls):
    from benchmarks.panel_simulation import enroll
    from verityprobe.providers import MOCK_PERSONAS

    profiles = [enroll(name) for name in MOCK_PERSONAS]
    original, repeats = get_probes_for_depth(depth)
    planned = verification_panel(
        profiles,
        depth=depth,
        family="openai",
        claimed_id="sim-gpt-flagship",
        relay_id="alias",
        simulated=True,
        settings={},
    )
    if depth == "deep":
        assert planned is None
    else:
        assert planned and len(set(planned)) * repeats == calls
        assert Counter(PROBE_BY_ID[k].lang for k in planned) == Counter(p.lang for p in original)
        assert set(planned) & CONSTRAINED_PROBES


def test_public_cohorts_disjoint_and_missing_answers_preserved():
    assert UNSEEN.keys().isdisjoint(FAMILIES)
    assert set(UNSEEN.values()).isdisjoint(FAMILIES.values())
    ref = make_profile(
        "ref", "google", {f"p{i}.{lang}": {"v": 10} for i in range(10) for lang in ["en", "zh"]}
    )
    held = make_profile("test", "google", {k: {"a": 4} for k in ref.single_token}, model_id="ref")
    other = make_profile("other", "mistral", {k: {} for k in ref.single_token})
    assert draw(held, "p0.en", 42).count("") == 6
    results = list(trials([ref], [held, other], [("google", "mistral")], 42, [0, 100]))
    assert len(results) == 2
    assert results[1]["replaced"] == 180
    for row in results:
        assert set(row["verdicts"].values()) == {"INCONCLUSIVE"}

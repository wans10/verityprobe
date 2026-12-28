"""Offline examples for the lexical screen. No transport, credentials or enrollment."""

from __future__ import annotations

from verityprobe.probes.lexical import (
    ALPHA,
    DRAWS,
    MIN_QUESTIONS,
    PAIRS,
    QUESTIONS,
    REVISION,
    screen,
    validate,
)


def plan(*, examples: bool = False, demo: bool = False) -> dict:
    output = {
        "revision": REVISION,
        "offline": True,
        "requests_sent": 0,
        "questions": len(QUESTIONS),
        "draws_per_stage": DRAWS,
        "minimum_questions": MIN_QUESTIONS,
        "screen_prompts": len(QUESTIONS) * DRAWS * (PAIRS + 1),
        "maximum_validation_prompts": len(QUESTIONS) * DRAWS * (PAIRS + 1),
        "planned_contrasts": PAIRS,
        "alpha": ALPHA,
        "unit": "question",
    }
    if examples:
        output["questions_preview"] = [
            {"key": q.key, "kind": q.kind, "language": q.lang, "format": q.form, "prompt": q.text}
            for q in QUESTIONS
        ]
    if demo:
        # Synthetic categories for testing the vote, not text from any model.
        def panel(label):
            return tuple((f"{label}{i}",) * DRAWS for i in range(len(QUESTIONS)))

        left, right = panel("a"), panel("b")
        selected = screen(left, right)
        missing = (tuple([None] * DRAWS), *left[1:])
        output["synthetic_controls"] = {
            "identical": validate(screen(left, left), left, left).status,
            "repeated": validate(selected, panel("a"), panel("b")).status,
            "reverse": validate(selected, panel("b"), panel("a")).status,
            "missing": validate(selected, missing, panel("b")).status,
            "new_words": validate(selected, panel("c"), panel("d")).status,
        }
    return output

"""Separate cross-prompt controls on one public Arena shard. Emit counts only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from . import writing_style as writing
else:
    import writing_style as writing

SHA256 = "7b871a964dc9b238fe0d59f817dbe1a7a56934e23ec4d989f86e6891e5a891cf"
COLUMNS = [
    "category_tag",
    "language",
    "is_code",
    "evaluation_session_id",
    "model_a",
    "model_b",
    "conversation_a",
    "conversation_b",
]


def records(path, *, expected_hash=SHA256):
    # Optional benchmark dependency only. Never install it in a running scan.
    import pyarrow.parquet as pq

    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_hash:
            raise ValueError("Expected the pinned Arena 140k shard")
        source.seek(0)
        for batch in pq.ParquetFile(source).iter_batches(columns=COLUMNS, batch_size=128):
            yield from batch.to_pylist()


def first_turn(turns):
    if len(turns) < 2 or turns[0]["role"] != "user" or turns[1]["role"] != "assistant":
        return "", ""
    texts = []
    for msg in turns[:2]:
        if any(p["type"] != "text" for p in msg["content"]):
            return "", ""
        texts.append("".join(p["text"] or "" for p in msg["content"]).strip())
    return tuple(texts)


def digest(text):
    return hashlib.sha256(" ".join(text.split()).encode()).digest()


def tags_for(r):
    tags = []
    if (r["language"] or "").split("-")[0] == "zh":
        tags.append("zh")
    if r["is_code"]:
        tags.append("code")
    if ((r["category_tag"] or {}).get("math_v0.1") or {}).get("math"):
        tags.append("math")
    return tags


def collect(rows, *, classify=tags_for, sessions=None, seen=None):
    """Optional shared sets reject repeated sessions or text across shards."""
    if sessions is None:
        sessions = set()
    if seen is None:
        seen = set()
    data = defaultdict(list)
    counts = Counter()
    for r in rows:
        counts["rows"] += 1
        tags = classify(r)
        if not tags:
            continue
        counts["tagged"] += 1
        session = r["evaluation_session_id"]
        if not session or session in sessions:
            counts["session"] += 1
            continue
        p1, a = first_turn(r["conversation_a"])
        p2, b = first_turn(r["conversation_b"])
        left, right = r["model_a"], r["model_b"]
        if (
            not p1
            or p1 != p2
            or min(len(a), len(b)) < 200
            or not left
            or not right
            or left == right
        ):
            counts["ineligible"] += 1
            continue
        key = digest(p1)
        keys = {key, digest(a), digest(b)}
        if len(keys) != 3 or keys & seen:
            counts["duplicate"] += 1
            continue
        seen.update(keys)
        sessions.add(session)
        counts["retained"] += 1
        for tag in tags:
            data[tag].append((key, left, a, right, b))
    return counts, data


def split(pairs, seed):
    """Keep both sides of each pair together. Each label needs six replies per half."""
    halves = [defaultdict(list), defaultdict(list)]
    for key, left, a, right, b in pairs:
        order = hashlib.sha256(str(seed).encode() + key).digest()
        group = halves[order[0] % 2]
        group[left].append((order, a))
        group[right].append((order, b))
    labels = sorted(
        k for k in halves[0].keys() & halves[1].keys() if all(len(h[k]) >= 6 for h in halves)
    )
    if len(labels) < 2:
        raise ValueError("Too few models with six answers per half")
    panel = {}
    for name in labels:
        panel[name] = {}
        for slot, half in zip(("1", "3"), halves, strict=True):
            for pid, (_, text) in enumerate(sorted(half[name])[:6]):
                panel[name][pid, slot] = text
    return panel


def multilingual(text):
    """Exploratory punctuation, Chinese particles, formatting and function words."""
    units = Counter(re.findall(r"[a-z]+|[0-9]+|[\u3400-\u9fff]", text.lower()))
    common = writing.WORDS.split() + list("的一是了不在有和这为上个以也就可到对中会而我你们")
    marks = (
        *writing.PUNCTUATION,
        "。",
        "，",
        "：",
        "；",
        "？",
        "！",
        "、",
        "”",
        "（",
        "）",
        "*",
        "#",
        "`",
        "$",
        "\\(",
        "\\[",
        "=",
        ">",
        "<",
        "_",
    )
    values = [units[word] for word in common] + [text.count(ch) for ch in marks]
    return np.sqrt(np.asarray(values) / max(units.total(), 1))


def evaluate(pairs, repeats=5):
    counts = Counter()
    sizes = []
    for seed in range(repeats):
        panel = split(pairs, seed)
        sizes.append(len(panel))
        labels = sorted(panel)
        current = writing.current_distances(panel, labels, range(6), "3", None)
        scores = {"current": current}
        for name, vector in (("english", writing.marker_vector), ("multilingual", multilingual)):
            ref, qry = [
                np.array(
                    [np.mean([vector(panel[k][i, slot]) for i in range(6)], axis=0) for k in labels]
                )
                for slot in ("1", "3")
            ]
            scores[name] = writing.distances(qry, ref)
        for key, d in scores.items():
            nearest = d == d.min(axis=1, keepdims=True)
            unique = nearest.sum(axis=1) == 1
            counts[key] += int((unique & nearest.diagonal()).sum())
            counts[key + "_ties"] += int((~unique).sum())
    return {
        "pairs": len(pairs),
        "candidates": sizes,
        "queries": sum(sizes),
        "correct": dict(counts),
    }


def run(path):
    counts, groups = collect(records(path))
    return {
        "sha256": SHA256,
        "coverage": counts,
        "groups": {tag: evaluate(rows) for tag, rows in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    print(json.dumps(run(parser.parse_args().shard), sort_keys=True, indent=2))

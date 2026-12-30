"""Local administrator summary. Run only in the visitor container."""

import json
import os
from collections import Counter, defaultdict

from samples import DAYFILE, Samples


def overview(root):
    store = Samples(root)
    store.purge()
    groups = defaultdict(Counter)
    for path in sorted(store.root.iterdir()):
        if not DAYFILE.fullmatch(path.name) or path.is_symlink():
            continue
        with path.open(encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                groups[row["domain"], row["model"]][row["verdict"]] += 1
    return [
        {"domain": h, "model": m, "checks": sum(c.values()), "outcomes": dict(c)}
        for (h, m), c in sorted(groups.items())
    ]


if __name__ == "__main__":
    print(json.dumps(overview(os.environ["VP_SAMPLE_DIR"]), ensure_ascii=False, indent=2))

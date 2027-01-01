"""Run with python -m benchmarks.new_api_smoke against two pinned, disposable containers."""

import json
import re
import subprocess as sp
import uuid
from contextlib import contextmanager
from pathlib import Path

from benchmarks.substitution_plan import priority_plan

GATEWAY = (
    "calciumion/new-api@sha256:23e75ce025da34f2cbb9e5f232fb5ee8db511e01d9ccc600771cf9e2e53cec3f"
)
RUNNER = "python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
FIXTURE = Path(__file__).with_name("new_api_fixture.py")


@contextmanager
def gateway(*, offline=False):
    name = "vp-local-" + uuid.uuid4().hex[:12]
    container = sp.check_output(
        [
            "docker",
            "run",
            *(["--pull=never"] if offline else []),
            "--rm",
            "-d",
            "--name",
            name,
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/data:rw,noexec,nosuid,size=100m",
            "--tmpfs",
            "/tmp",
            "-e",
            "SQLITE_PATH=/data/temp.db",
            "-e",
            "MEMORY_CACHE_ENABLED=false",
            "-e",
            "GIN_MODE=release",
            GATEWAY,
        ],
        text=True,
    ).strip()
    try:
        yield container
    finally:
        sp.run(["docker", "stop", "--time", "2", container], stdout=sp.DEVNULL, check=True)


def one(m, models):
    with gateway() as container:
        x = sp.run(
            [
                "docker",
                "run",
                "--rm",
                "-i",
                "--network",
                "container:" + container,
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "-e",
                "VP_DISPOSABLE=yes",
                RUNNER,
                "python",
                "-B",
                "-",
                m,
                *models,
            ],
            capture_output=True,
            text=True,
            input=FIXTURE.read_text(encoding="utf-8"),
            timeout=150,
        )
        if x.returncode:
            # The fixture has temporary credentials. Never surface raw subprocess output.
            if "Requires the isolated New API fixture" in x.stderr:
                raise RuntimeError("Isolated network namespace check failed")
            lines = re.findall(r'File "<stdin>", line (\d+)', x.stderr)
            raise RuntimeError(f"Rehearsal failed for {m}, fixture lines {lines}")
        row = json.loads(x.stdout)
        if row[0] != m or [r["claim"] for r in row[1]] != models:
            raise ValueError("Unexpected result or missing route")
        return row[1]


def passed(row):
    return row["http_ok"] == row["single"] == 13 and all(
        row["summary"][k] == 13 for k in ("prompt", "valid", "meter", "match", "calls")
    )


def main():
    info = priority_plan()
    models = [x["model"] for x in info["models"]]
    if len(set(models)) != len(models) or not all(
        m.startswith(("claude-", "gemini-", "gpt-")) for m in models
    ):
        raise ValueError("Expected unique native API fixtures")
    routes = {m: one(m, models) for m in models}
    completed = sum(passed(row) for batch in routes.values() for row in batch)
    print(
        json.dumps(
            {
                "gateway": GATEWAY,
                "runner": RUNNER,
                "cases": len(models) ** 2,
                "compatible": completed,
                "routes": routes,
            },
            sort_keys=True,
        )
    )
    if completed != len(models) ** 2:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

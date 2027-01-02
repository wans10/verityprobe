"""Keep release metadata and the standalone visitor instructions synchronized."""

import re
import tomllib
from pathlib import Path

from verityprobe import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_release_versions_agree():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    [package] = [p for p in lock["package"] if p["name"] == "verityprobe"]
    assert package["version"] == metadata["project"]["version"] == __version__
    assert (ROOT / "CHANGELOG.md").read_text().splitlines()[0] == f"# VerityProbe {__version__}"
    visitor = ROOT / "deploy" / "visitor"
    compose = (visitor / "compose.yaml").read_text()
    assert re.findall(r"^\s+image: (\S+)$", compose, re.M) == [f"verityprobe-visitor:{__version__}"]
    instructions = (visitor / "README.md").read_text()
    [pattern] = re.findall(r"^grep -E '([^']+)' SHA256SUMS.txt", instructions, re.M)
    for filename in (
        f"visitor-compose-{__version__}.yaml",
        f"verityprobe-visitor-{__version__}.tar",
    ):
        assert filename in instructions
        assert re.fullmatch(pattern, "  " + filename)
    assert f"releases/tag/v{__version__}" in instructions

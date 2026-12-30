"""Test package metadata and Docker context independently of source installs."""

import tomllib
from pathlib import Path

from typer.testing import CliRunner

from verityprobe import __version__
from verityprobe.cli import app
from verityprobe.library import BUNDLED, LEGACY_BUNDLE, decode_release
from verityprobe.updates import CURRENT_BUNDLE

ROOT = Path(__file__).resolve().parents[1]


def test_consistent_versions():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    locked = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    versions = [p["version"] for p in locked if p["name"] == project["name"]]
    assert versions == [__version__] == [project["version"]]
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0 and result.stdout.strip() == f"VerityProbe {__version__}"


def test_all_public_snapshots_are_explicit_docker_inputs():
    patterns = (ROOT / ".dockerignore").read_text().splitlines()
    assert patterns[1] == "**"
    expected = set()
    for file, version, count in ((CURRENT_BUNDLE, 3, 12), (BUNDLED, 2, 6), (LEGACY_BUNDLE, 1, 6)):
        source = ROOT / "src/verityprobe/data" / file.name
        assert source.read_bytes() == file.read_bytes()
        release = decode_release(source.read_bytes())
        assert (release.version, len(release.profiles)) == (version, count)
        expected.add("!" + source.relative_to(ROOT).as_posix())
    assert {p for p in patterns if p.startswith("!src/verityprobe/data/")} == expected
    assert "**/keys.json" in patterns and "**/history.json" in patterns

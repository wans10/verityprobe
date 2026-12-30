"""Fail closed on incomplete, retried or incorrectly routed smoke checks."""

import copy
import json

import pytest

from benchmarks import new_api_fixture, new_api_smoke


def row():
    return {
        "http_ok": 13,
        "single": 13,
        "summary": dict.fromkeys(["valid", "calls", "match", "prompt", "meter"], 13),
    }


@pytest.mark.parametrize(
    "missing", ["http_ok", "single", "valid", "calls", "match", "prompt", "meter"]
)
def test_require_complete_cases(missing):
    data = row()
    assert new_api_smoke.passed(data)
    if missing in data:
        data[missing] = 12
    else:
        data["summary"][missing] = 12
    assert not new_api_smoke.passed(data)


def test_unsupported_gateway_case_is_retained(monkeypatch, capsys):
    def fixture(dest, models):
        rows = [dict(row(), claim=m) for m in models]
        if dest == models[0]:
            rows[-1]["summary"]["valid"] = 0
        return rows

    monkeypatch.setattr(new_api_smoke, "one", fixture)
    with pytest.raises(SystemExit):
        new_api_smoke.main()
    data = json.loads(capsys.readouterr().out)
    assert data["cases"] == 144 and data["compatible"] == 143
    assert sum(len(x) for x in data["routes"].values()) == 144


def test_isolated_fixture_only(monkeypatch):
    monkeypatch.delenv("VP_DISPOSABLE", raising=False)
    with pytest.raises(SystemExit):
        new_api_fixture.ensure_isolation()


def test_cleanup_on_error(monkeypatch):
    calls = []

    def start(cmd, **kwargs):
        assert cmd[cmd.index("--network") + 1] == "none"
        assert "--rm" in cmd and not (set(cmd) & {"-p", "--publish", "-v", "--volume", "--mount"})
        return "fixture"

    def run(cmd, **kwargs):
        calls.append(copy.deepcopy(cmd))
        if cmd[1] == "run":
            assert cmd[cmd.index("--network") + 1] == "container:fixture"
            assert "--read-only" in cmd
            raise TimeoutError

    monkeypatch.setattr(new_api_smoke.sp, "check_output", start)
    monkeypatch.setattr(new_api_smoke.sp, "run", run)
    with pytest.raises(TimeoutError):
        new_api_smoke.one("gpt-6-luna", ["gpt-6-luna"])
    assert calls[-1] == ["docker", "stop", "--time", "2", "fixture"]

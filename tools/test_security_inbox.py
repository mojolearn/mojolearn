# SPDX-License-Identifier: Apache-2.0
"""Security inbox tests with synthetic gh output only."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "ops"))
import security_inbox as inbox  # noqa: E402


def test_only_private_metadata_is_saved(tmp_path, monkeypatch):
    def fake(cmd, **kw):
        assert cmd[cmd.index("--method") + 1] == "GET"
        if cmd[-1] == ".enabled":
            return subprocess.CompletedProcess(cmd, 0, "false")
        assert "--paginate" in cmd
        assert kw["stderr"] == subprocess.DEVNULL
        assert all(s not in cmd[-1] for s in (".secret", ".description", ".title", ".body"))
        args = " ".join(cmd)
        if "security-advisories?" in args:
            rows = [["GHSA-abcd-efgh-1234", "triage", "high"], ["GHSA-1234-abcd-efgh", "published", "low"]]
        elif "dependabot/" in args:
            rows = []
        else:
            rows = [[11, "open", "unknown"], [15, "open", "unknown"]]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, rows)))

    monkeypatch.setattr(inbox.subprocess, "run", fake)
    path = tmp_path / "private" / "inbox.json"
    feeds = inbox.refresh(path)
    assert json.loads(path.read_text())["feeds"] == feeds
    assert feeds["advisories"]["private_reporting"] == "disabled" and inbox.incomplete(feeds)
    assert feeds["dependabot"] == dict(status="ok", alerts=[])
    assert len(feeds["secret-scanning"]["alerts"]) == 2
    assert len(feeds["advisories"]["alerts"]) == 1
    assert feeds["advisories"]["alerts"][0]["url"].endswith("/security/advisories/GHSA-abcd-efgh-1234")
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("result", ['[123,"open","sensitive text"]', '["secret","open","low"]',
                                    "broken response", None])
def test_unreadable_feed_is_never_an_empty_success(result, monkeypatch, capsys):
    def fake(cmd, **kw):
        if result is None:
            raise subprocess.CalledProcessError(1, cmd, output="sensitive text")
        return subprocess.CompletedProcess(cmd, 0, result)

    monkeypatch.setattr(inbox.subprocess, "run", fake)
    assert inbox.read_feed("dependabot") == dict(status="unavailable", alerts=None)
    assert capsys.readouterr() == ("", "")


def test_release_notice_does_not_disclose_metadata_or_hide_a_failure(monkeypatch, capsys):
    feeds = {"advisories": dict(status="ok", private_reporting="enabled",
                                alerts=[dict(id=123456, severity="critical")])}
    monkeypatch.setattr(inbox, "refresh", lambda: feeds)
    inbox.release_notice()
    output = capsys.readouterr().out
    assert "Review" in output and "123456" not in output and "critical" not in output
    feeds["other"] = dict(status="unavailable", alerts=None)
    inbox.release_notice()
    assert "incomplete" in capsys.readouterr().out

    def failed():
        raise PermissionError("private path")

    monkeypatch.setattr(inbox, "refresh", failed)
    inbox.release_notice()
    output = capsys.readouterr().out
    assert "could not be written" in output and "private path" not in output


def test_security_inbox_has_its_own_directory_and_refuses_redirects(tmp_path, monkeypatch):
    assert inbox.INBOX == Path.home() / "mojolearn-security" / "inbox.json"
    evidence = tmp_path / "mojolearn-evidence"
    evidence.mkdir()
    redirect = tmp_path / "mojolearn-security"
    redirect.symlink_to(evidence, target_is_directory=True)
    monkeypatch.setattr(inbox, "reporting_status", lambda: "enabled")
    monkeypatch.setattr(inbox, "read_feed", lambda feed: dict(status="ok", alerts=[]))
    with pytest.raises(PermissionError):
        inbox.refresh(redirect / "inbox.json")
    assert not list(evidence.iterdir())

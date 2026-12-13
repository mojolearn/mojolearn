# SPDX-License-Identifier: Apache-2.0
"""No tool test writes into this checkout.

A board, verify or identity path that retains a run summary (tools/retain_run_summary.py) falls back to the
repository it lives in when MOJOLEARN_SUMMARY_REPO is unset, so a plain `pytest tools/...` rewrote the tracked
docs/measurements/latest/auto/bench-board-*.json (2026-11-30, prebuild r13). tools/run_tool_tests.sh already
points the variable at its own output; this does the same for every pytest run: each test session gets a scratch
checkout of the shape retain_run_summary.repository() accepts. A test that checks the summary sets its own
directory with monkeypatch, which runs after this fixture and wins.
"""
import pytest


@pytest.fixture(scope="session")
def _scratch_summary_repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("run-summary-repo")
    (root / ".git").mkdir()
    (root / "tools").mkdir()
    return root


@pytest.fixture(autouse=True)
def _summaries_never_in_the_checkout(_scratch_summary_repo, monkeypatch):
    monkeypatch.setenv("MOJOLEARN_SUMMARY_REPO", str(_scratch_summary_repo))

# SPDX-License-Identifier: Apache-2.0
"""No tool test writes into this checkout.

A board, verify or identity path that retains a run summary (tools/retain_run_summary.py) falls back to the
repository it lives in when MOJOLEARN_SUMMARY_REPO is unset, so a plain `pytest tools/...` rewrote the tracked
docs/measurements/latest/auto/bench-board-*.json (2026-11-30, prebuild r13). tools/run_tool_tests.sh already
points the variable at its own output; this does the same for every pytest run: each test session gets a scratch
checkout of the shape retain_run_summary.repository() accepts. A test that checks the summary sets its own
directory with monkeypatch, which runs after this fixture and wins.
"""
import importlib.util
import os
import sys

import pytest

# The repository's Triton Inference Server backend lives in triton/ (no __init__.py). `python -m pytest` from the
# repository root puts the root on sys.path, so where no Triton compiler package is installed (macOS: torch ships
# none) `import triton` finds that directory as a namespace package; torch's has_triton_package() then answers yes and
# torch._dynamo dies on `triton.language` (2026-12-12 laptop tool run: test_recurrent_opponent_quality,
# test_smoke_probe_light, test_mamba_gradient_oracle, test_bench_optimizer_reference_reset, and transformers' imports
# behind them). Only when the sole thing `triton` resolves to is that directory, the name is marked absent, as it is
# on this machine, so torch runs without Triton; an installed Triton (the Linux box) is a regular package and is
# untouched.
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.find_spec("triton") if "triton" not in sys.modules else None
if (_spec is not None and _spec.origin in (None, "namespace")
        and [os.path.realpath(p) for p in (_spec.submodule_search_locations or [])]
        == [os.path.realpath(os.path.join(_REPO, "triton"))]):
    sys.modules["triton"] = None    # `import triton` raises ImportError: no Triton compiler here


@pytest.fixture(scope="session")
def _scratch_summary_repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("run-summary-repo")
    (root / ".git").mkdir()
    (root / "tools").mkdir()
    return root


@pytest.fixture(autouse=True)
def _summaries_never_in_the_checkout(_scratch_summary_repo, monkeypatch):
    monkeypatch.setenv("MOJOLEARN_SUMMARY_REPO", str(_scratch_summary_repo))

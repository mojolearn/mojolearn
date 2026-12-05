"""Suite-wide collection rules: environment requirements and the `slow` switch.

Environment markers (registered in bindings/pytest.ini) skip a test at
collection, with the exact reason, when this environment cannot run it. A
skip is reported as a skip; it never passes. Each probe runs at most once per
session and only when a collected test carries its marker.

    needs_fast_tier          a `fast` tier binary set is installed
    needs_identical_process  the process default numeric mode is not `fast` (an
                             identical-mode unit; the fast smoke skips it)
    needs_identity_harness   `mojolearn._identity_break` is present (the wheel build
                             copies tools/identity_break.py into the package)
    needs_numpy_free_python  MOJOLEARN_NUMPY_FREE_PYTHON names an interpreter
    needs_installed_package  `import mojolearn` works in a child with no PYTHONPATH
                             (the package is installed or editable-installed)
    needs_gpu                `mojolearn.vendor()` is a GPU (metal, cuda or hip), not a
                             CPU-only install

`slow` marks a test whose work is long by nature (each mark is listed with its
reason in the lane table). MOJOLEARN_TEST_SLOW=0 deselects them; the default
keeps them in.

The probes live in _suite_env.py.
"""
import os

import pytest

from mojolearn.tests._suite_env import ENVIRONMENT
from mojolearn import _families

# The suite was written against the package that imported every family at
# `import mojolearn`, and its tests read the connection tables of every
# family. Since lane lazy-family-import (2026-11-12) a family loads on first
# touch, so the suite loads the pre-lane set once here (`load_all`, what
# `python -m mojolearn` and the workers do). The lazy path itself is checked in
# fresh interpreters by tests/test_lazy_family_import.py.
_families.load_all()


def pytest_configure(config):
    # Opt-in (MOJOLEARN_TEST_STATE_WATCH=<dir>): name the test that leaves
    # process-wide state behind for the next one in the same worker (lane
    # w3-fix-f; _state_watch.py). Registered as a plugin so its hooks see
    # every collected test, not only this directory's.
    if os.environ.get("MOJOLEARN_TEST_STATE_WATCH", "").strip():
        from mojolearn.tests import _state_watch
        _state_watch.register(config)


def pytest_collection_modifyitems(config, items):
    keep_slow = os.environ.get("MOJOLEARN_TEST_SLOW", "1").strip() != "0"
    kept, dropped = [], []
    for item in items:
        if not keep_slow and item.get_closest_marker("slow") is not None:
            dropped.append(item)
            continue
        kept.append(item)
        for name, probe in ENVIRONMENT.items():
            if item.get_closest_marker(name) is None:
                continue
            reason = probe()
            if reason is not None:
                item.add_marker(pytest.mark.skip(reason=f"{name}: {reason}"))
                break
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


# Per-test durations for the whole run (setup + call + teardown, seconds), one
# JSON file per process, when MOJOLEARN_TEST_DURATIONS_DIR names a directory:
# tools/test_duration_report.py sums them per file and per test so the heavy
# tail is cut from measurements. On by default; costs one dict entry per test.
# Under pytest-xdist the controller receives every worker's reports, so only
# the controller (or a run without xdist) records; workers write nothing.
_DURATIONS = {}


def _durations_dir():
    """Where this run's per-test durations go. ON BY DEFAULT (Andrew, 2026-11-07: timing rides on every run,
    never a separate run): MOJOLEARN_TEST_DURATIONS_DIR names the directory, "0" turns recording off, unset
    means ~/mojolearn-evidence/test-durations/latest (overwritten by each run; the runner archives it)."""
    value = os.environ.get("MOJOLEARN_TEST_DURATIONS_DIR", "").strip()
    if value == "0":
        return ""
    return value or os.path.join(os.path.expanduser("~"), "mojolearn-evidence", "test-durations", "latest")


def _records():
    return bool(_durations_dir()) and not os.environ.get("PYTEST_XDIST_WORKER")


def pytest_runtest_logreport(report):
    if _records():
        entry = _DURATIONS.setdefault(report.nodeid, {"seconds": 0.0, "outcome": "passed"})
        entry["seconds"] += report.duration
        if report.outcome != "passed" and entry["outcome"] == "passed":
            entry["outcome"] = report.outcome if report.when == "call" or report.outcome != "failed" else "error"


def pytest_sessionfinish(session):
    if not _records() or not _DURATIONS:
        return
    import json
    directory = _durations_dir()
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"durations-{os.getpid()}.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"tests": _DURATIONS}, handle)

# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_tiers.py and the verdict reuse of tools/ops/native_testsuite_cache.py (lane w9-test-tiers,
2026-12-12): what the affected tier selects from a diff, which verdicts it reuses, the library units it rebuilds, and
the one fixed place in the repo the latest run of a tier is written to. No compiler, no box: a git tree in tmp."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cache = _load("native_testsuite_cache", "tools/ops/native_testsuite_cache.py")
ncr = _load("native_checks_report", "tools/ops/native_checks_report.py")
tiers = _load("check_tiers", "tools/ops/check_tiers.py")

FLAGS = ["-j", "1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1", "-D", "MOJOLEARN_COLUMN_CPU=1"]
ENV = {"PATH": os.environ.get("PATH", "")}
HEAD = "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True,
                          env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                                   GIT_COMMITTER_EMAIL="t@t")).stdout.strip()


def _tree(root: Path) -> Path:
    """Checks ta (core.only_a and a data file), tb (core.only_b), tl (linked: imports mojo_api), all importing
    core.shared; a compiler stub; committed."""
    files = {
        "src/checks/__init__.mojo": "",
        "src/checks/native_tests/__init__.mojo": "",
        "src/core/__init__.mojo": "",
        "src/core/shared.mojo": "def shared() -> Int:\n    return 1\n",
        "src/core/only_a.mojo": "def a() -> Int:\n    return 2\n",
        "src/core/only_b.mojo": "def b() -> Int:\n    return 3\n",
        "src/mojo_api/__init__.mojo": "def api() -> Int:\n    return 4\n",
        "src/checks/oracle_fixtures/ta_case/values.json": "[1, 2]\n",
        "src/checks/oracle_fixtures/unread.json": "[3]\n",
        "src/checks/native_tests/ta.mojo": HEAD + "from core.shared import shared\nfrom core.only_a import a\n"
                                           'comptime CASE = "checks/oracle_fixtures/ta_case"\n',
        "src/checks/native_tests/tb.mojo": HEAD + "from core.shared import shared\nfrom core.only_b import b\n",
        "tests/native/tl.mojo": HEAD + "from mojo_api import api\n",
        "go/mojolearn/x.go": "package mojolearn\n",
        "tools/ops/adapter_templates/julia_template.py": "# template\n",
        "src/capi/mojolearn_api.json": "{}\n",
        "tools/test_widget.py": "# names widget_tool\n",
        "tools/widget_tool.py": "# a tool\n",
        "docs/note.md": "words\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    mojo = root / ".pixi/envs/default/bin/mojo"
    mojo.parent.mkdir(parents=True)
    mojo.write_text("#!/bin/sh\necho 'Mojo 1.2.0 (test)'\n")
    mojo.chmod(0o755)
    (root / ".gitignore").write_text(".pixi/\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _change(root: Path, edits: dict[str, str]) -> tuple[str, str]:
    base = _git(root, "rev-parse", "HEAD")
    for rel, text in edits.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "change")
    return base, _git(root, "rev-parse", "HEAD")


def _select(root: Path, tmp: Path, edits: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    since, sha = _change(root, edits)
    out = tmp / "sel"
    assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    native = (out / "native.txt").read_text().split()
    adapters = [a for a in (out / "adapters.txt").read_text().strip().split(",") if a]
    tools = (out / "tools.txt").read_text().split()
    return native, adapters, tools


# ---- selection ---------------------------------------------------------------------------------------------------

def test_a_family_file_selects_the_checks_importing_it_and_the_c_runner_only(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/core/only_a.mojo": "def a() -> Int:\n    return 20\n"})
    # tb does not import it; tl is a linked check: the library changed, so it runs against the rebuilt library
    assert native == ["ta", "tl"]
    assert adapters == ["c"]  # a core change is replayed once, through the C runner


def test_a_shared_core_file_selects_every_check_that_imports_it(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/core/shared.mojo": "def shared() -> Int:\n    return 10\n"})
    assert native == ["ta", "tb", "tl"] and adapters == ["c"]


def test_an_adapter_file_selects_that_adapter_and_no_native_check(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"go/mojolearn/x.go": "package mojolearn // edit\n"})
    assert native == [] and adapters == ["go"]


def test_a_template_selects_its_adapter_and_a_shared_input_selects_all_ten(tmp_path):
    root = _tree(tmp_path / "r")
    _, adapters, _ = _select(root, tmp_path, {"tools/ops/adapter_templates/julia_template.py": "# edited\n"})
    assert adapters == ["julia"]
    _, adapters, _ = _select(root, tmp_path, {"src/capi/mojolearn_api.json": '{"x": 1}\n'})
    assert adapters == list(tiers.ADAPTERS)


def test_the_check_machinery_selects_every_native_check(tmp_path):
    root = _tree(tmp_path / "r")
    native, _, _ = _select(root, tmp_path, {"tools/ops/native_testsuite.sh": "# edited\n"})
    assert native == ["ta", "tb", "tl"]


def test_a_data_file_selects_the_check_whose_literal_names_it_and_an_unnamed_one_selects_all(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/checks/oracle_fixtures/ta_case/values.json": "[1, 3]\n"})
    assert native == ["ta"] and adapters == []
    native, _, _ = _select(root, tmp_path, {"src/checks/oracle_fixtures/unread.json": "[4]\n"})
    assert native == ["ta", "tb", "tl"]  # no check names it: every check, never a silent skip


def test_a_doc_change_selects_nothing_and_a_tool_selects_the_tests_naming_it(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, tools = _select(root, tmp_path, {"docs/note.md": "other words\n"})
    assert native == [] and adapters == [] and tools == []
    _, _, tools = _select(root, tmp_path, {"tools/widget_tool.py": "# edited\n"})
    assert tools == ["tools/test_widget.py"]


def test_the_tools_command_is_the_same_tool_selection_alone(tmp_path):
    # .github/workflows/tool-tests.yml's selection (lane w13-ci): select_tools, nothing else parsed
    root = _tree(tmp_path / "r")
    since, sha = _change(root, {"tools/widget_tool.py": "# edited\n", "src/core/shared.mojo": "def shared() -> Int:\n"
                                "    return 11\n"})
    out = tmp_path / "tools.txt"
    assert tiers.main(["--repo", str(root), "tools", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    assert out.read_text() == "tools/test_widget.py\n"
    since, sha = _change(root, {"docs/note.md": "more words\n"})
    assert tiers.main(["--repo", str(root), "tools", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    assert out.read_text() == ""   # none selected: an empty file, the workflow runs nothing
    for extra in (["--all"], []):   # --all, or no --since: every tool test file
        assert tiers.main(["--repo", str(root), "tools", "--sha", sha, "--out", str(out), *extra]) == 0
        assert out.read_text() == "tools/test_widget.py\n"


def test_the_tool_tests_workflow_runs_the_selection(tmp_path):
    import yaml
    text = (ROOT / ".github/workflows/tool-tests.yml").read_text()
    wf = yaml.safe_load(text)
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"} and on["workflow_dispatch"]["inputs"]["all"]["default"] == "false"
    plan = "\n".join(s.get("run", "") for s in wf["jobs"]["plan"]["steps"])
    assert "tools/ops/check_tiers.py tools" in plan and "--all" in plan and "merge-base origin/main" in plan
    shard = "\n".join(s.get("run", "") for s in wf["jobs"]["shard"]["steps"])
    assert "selected.txt" in shard and "ls tools/test_" not in shard   # the selection, never every file
    assert wf["jobs"]["shard"]["if"] == "needs.plan.outputs.count != '0'"
    summary = "\n".join(s.get("run", "") for s in wf["jobs"]["summary"]["steps"])
    assert "} | tee" not in summary   # a piped group loses `bad` (a red shard read green)


def test_release_and_a_box_without_a_record_select_everything(tmp_path):
    root = _tree(tmp_path / "r")
    sha = _git(root, "rev-parse", "HEAD")
    for extra in (["--tier", "release"], []):
        out = tmp_path / ("rel" if extra else "none")
        assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--out", str(out), *extra]) == 0
        assert (out / "native.txt").read_text().split() == ["ta", "tb", "tl"]
        assert (out / "adapters.txt").read_text().strip() == ",".join(tiers.ADAPTERS)


def test_only_the_changed_units_are_rebuilt():
    before = {"a": "1", "b": "2", "c": "3"}
    assert tiers.plan_units(before, {}) == "all"
    assert tiers.plan_units(before, before) == "none"
    assert tiers.plan_units({"a": "1", "b": "9", "c": "3"}, before) == "b"
    assert tiers.plan_units({"a": "8", "b": "9", "c": "7"}, before) == "all"  # the front's closure moved


# ---- verdict reuse -----------------------------------------------------------------------------------------------

def _check_keys(root: Path, names=("ta", "tb", "tl")) -> dict[str, str]:
    return {n: cache.key_of(f) for n, f in cache.check_fields(root.resolve(), "cpu", list(names), FLAGS, "900", ENV)}


def test_a_verdict_key_moves_with_its_own_closure_and_data_only_and_a_linked_check_has_none(tmp_path):
    root = _tree(tmp_path / "r")
    k0 = _check_keys(root)
    assert sorted(k0) == ["ta", "tb"]  # tl links the library: its answers are not in any key, it always runs
    (root / "src/core/only_a.mojo").write_text("def a() -> Int:\n    return 20\n")
    k1 = _check_keys(root)
    assert k1["ta"] != k0["ta"] and k1["tb"] == k0["tb"]
    _change(root, {"src/checks/oracle_fixtures/ta_case/values.json": "[9]\n"})
    k2 = _check_keys(root)
    assert k2["ta"] != k1["ta"] and k2["tb"] == k1["tb"]
    assert _check_keys(root) == k2  # deterministic
    other = {n: cache.key_of(f) for n, f in cache.check_fields(root.resolve(), "cpu", ["ta", "tb"], FLAGS, "60", ENV)}
    assert other["ta"] != k2["ta"]  # the timeout is an input


def _result(results: Path, name: str, rc: int) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{name}.txt").write_text(f"check: {name}\nrc: {rc}\nseconds: 3\ncases: 2\nfailed_cases: {int(rc != 0)}\n"
                                         f"skipped: 0\n--- first error ---\n{'FAIL [ 0.1 ] test_x' if rc else ''}\n")


def test_stored_verdicts_are_reused_pass_or_fail_with_the_sha_they_ran_at(tmp_path):
    root = _tree(tmp_path / "r")
    store = tmp_path / "ts-cache"
    keys = _check_keys(root)
    first = tmp_path / "run1/results"
    _result(first, "ta", 0)
    _result(first, "tb", 1)
    _result(first, "tl", 0)
    assert cache.store(keys, store, first, "a" * 40, tmp_path / "record") == 2
    assert len(list((tmp_path / "record").rglob("*.json"))) == 2
    # tb unchanged, ta's module edited: tb's failing verdict is reused, ta and the linked tl run
    (root / "src/core/only_a.mojo").write_text("def a() -> Int:\n    return 20\n")
    second = tmp_path / "run2/results"
    reused, remaining = cache.reuse(_check_keys(root), store, ["ta", "tb", "tl"], second)
    assert reused == ["tb"] and remaining == ["ta", "tl"]
    r = ncr.parse_result(second / "tb.txt")
    assert r["rc"] == 1 and r["reused"].startswith("a" * 40) and ncr.failed(r)
    text, bad = ncr.summarize(ncr.read_results(second.parent), ["tb"])
    assert "reused: 1" in text.splitlines()[2] and bad == 1 and "reused from " + "a" * 40 in text
    # a reused result is never stored again as a fresh run
    assert cache.store(_check_keys(root), store, second, "b" * 40, None) == 0
    # a damaged entry is a miss, never a verdict
    entry = next(store.rglob("*.json"))
    entry.write_text("{")
    assert cache.verdict_get(store, entry.stem) is None


def test_verdicts_seed_a_new_box_from_fetched_records(tmp_path):
    record = tmp_path / "record"
    rec = cache.verdict_put(None, "c" * 64, "ta", "check: ta\nrc: 0\n", "d" * 40)
    (record / "cc").mkdir(parents=True)
    (record / "cc" / f"{'c' * 64}.json").write_text(json.dumps(rec))
    assert cache.seed(tmp_path / "box", [record]) == 1
    assert cache.verdict_get(tmp_path / "box", "c" * 64)["check"] == "ta"
    assert cache.seed(tmp_path / "box", [record]) == 0


# ---- the ledger and the one fixed place in the repo ----------------------------------------------------------------

def test_the_ledger_names_the_sha_each_skipped_check_last_really_ran_at(tmp_path, capsys):
    results = tmp_path / "native/results"
    _result(results, "ta", 0)
    (results / "tb.txt").write_text("check: tb\nreused: " + "e" * 40 + " t\nrc: 0\n--- first error ---\n")
    ledger = tmp_path / "ran.tsv"
    assert tiers.main(["ran", "--ledger", str(ledger), "--results", str(tmp_path / "native"), "--sha", "f" * 40]) == 0
    assert [ln.split("\t")[0] for ln in ledger.read_text().splitlines()] == ["ta"]  # the reused one did not run
    (tmp_path / "names.txt").write_text("ta\ntb\n")
    capsys.readouterr()
    assert tiers.main(["last", "--ledger", str(ledger), "--names", str(tmp_path / "names.txt")]) == 0
    out = capsys.readouterr().out
    assert "LAST ta: last really ran at ffffffffff" in out and "LAST tb: never really ran on this box" in out


SHA = "abcdef0123" + "4" * 30


def _run(path: Path, tier: str = "release", sha: str = SHA, ta_rc: int = 1, adapters=None, verify=True) -> Path:
    """A fetched box run: SUMMARY.md, ta's result and log (a credential, a box path), a library, the adapters'
    SUMMARY.md (every adapter green with every case unless ADAPTERS says otherwise) and the C runner's strict verify."""
    _result(path / "native/results", "ta", ta_rc)
    _result(path / "native/results", "tb", 0)
    _result(path / "native/results", "tl", 0)
    (path / "native/logs").mkdir(parents=True)
    (path / "native/logs/ta.log").write_text(f"/root/cpu-checks/wt/{path.name}/src/core/a.mojo:3: error: x\n"
                                             "R2_SECRET_ACCESS_KEY=abc\nthe tokenizer table is fine\n")
    (path / "SUMMARY.md").write_text(f"# CPU box checks {sha[:10]} suite all tier {tier}\n\nchecks: 1\nresult: red\n\n"
                                     f"- source {sha}; tools tree x; box y\n")
    (path / "libs").mkdir()
    (path / "libs/libmojolearn_core.so").write_bytes(b"\0ELF")
    lines = (adapters or {}).copy()
    rows = [f"- {a}: {lines.get(a, 'green (3s; cases all)')}" for a in tiers.ADAPTERS]
    (path / "adapters/logs").mkdir(parents=True)
    (path / "adapters/SUMMARY.md").write_text("# adapter tests\n\nadapters: 10 green: 10 red: 0 skipped: 0\n\n"
                                              + "\n".join(rows) + "\n")
    if verify:
        (path / "adapters/logs/c.log").write_text("capi_smoke: verify 9 lanes: 9 matched, 0 differ, 0 owed, 0 refused, "
                                                  "0 not on this column\n")
    return path


def test_latest_writes_the_release_run_whole_drops_credentials_and_box_paths_and_refuses_a_huge_file(tmp_path,
                                                                                                    monkeypatch):
    repo = tmp_path / "repo"
    run = _run(tmp_path / "nvc-cpuchk-1")
    stale = repo / "docs/tests/latest/affected/old-file.txt"   # an older layout's affected copy: gone with the rewrite
    stale.parent.mkdir(parents=True)
    stale.write_text("from an older run\n")
    args = ["--repo", str(repo), "latest", "--run", str(run)]
    assert tiers.main(args) == 0
    dest = repo / "docs/tests/latest/release"
    log = (dest / "native/logs/ta.log").read_text()
    assert "src/core/a.mojo:3: error: x" in log and "/root/cpu-checks" not in log
    assert "R2_SECRET" not in log and "tokenizer table" in log
    assert not stale.exists() and not (dest / "libs").exists()
    table = (dest / "verdicts.tsv").read_text().splitlines()
    assert table[0] == f"# {tiers.VERDICT_FORMAT} tier release sha {SHA} run nvc-cpuchk-1"
    assert table[1] == "kind\tname\tverdict\tran_at\tdetail"
    assert "native\tta\tfailed\tthis run\tFAIL [ 0.1 ] test_x" in table
    assert "adapter\tgo\tpassed\tthis run\t(3s; cases all)" in table
    assert "verify\tcpu\tpassed\tthis run\t9 lanes: 9 matched, 0 differ, 0 owed, 0 refused" in table
    readme = (repo / "docs/tests/latest/README.md").read_text()
    assert SHA in readme and f"tools/cpu_central.sh check {SHA} release" in readme and "ta" in readme
    snapshot = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert tiers.main(args) == 0  # idempotent: the same run gives the same bytes
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == snapshot
    monkeypatch.setattr(tiers, "LATEST_MAX_BYTES", 10)
    assert tiers.main(args) == 1  # a file over the limit: refused in words, nothing written
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == snapshot


def test_an_affected_run_is_never_written_into_the_repository(tmp_path, capsys):
    repo = tmp_path / "repo"
    run = _run(tmp_path / "nvc-cpuchk-2", tier="affected")
    assert tiers.main(["--repo", str(repo), "latest", "--run", str(run)]) == 1
    assert "only the release run is written" in capsys.readouterr().out
    assert not (repo / "docs/tests").exists()


# ---- THE RELEASE GATE --------------------------------------------------------------------------------------------

def _gate_repo(tmp_path: Path, **run_kw) -> Path:
    """A checkout with ta (core-compiled) and tl (a linked suite of tests/native), and the release run written."""
    repo = _tree(tmp_path / "repo")
    assert tiers.write_latest(repo, _run(tmp_path / "nvc-cpuchk-3", **run_kw))[0] == 0
    return repo


def test_the_gate_passes_only_the_exact_sha_with_every_check_adapter_case_and_column(tmp_path):
    repo = _gate_repo(tmp_path, ta_rc=0)
    assert tiers.release_gate(repo, SHA, ("cpu",)) == (True, [])
    ok, problems = tiers.release_gate(repo, "f" * 40, ("cpu",))
    assert not ok and problems[0].startswith("the release run record is of abcdef012344, not ffffffffffff")
    ok, problems = tiers.release_gate(repo, SHA, ("cpu", "cuda"))
    assert problems == ["verify cuda: no verdict in the release run"]
    assert tiers.main(["--repo", str(repo), "gate", "--sha", SHA]) == 0
    assert tiers.main(["--repo", str(repo), "gate", "--sha", SHA, "--columns", "cpu,hip"]) == 1


def test_the_gate_names_a_failed_check_a_scoped_or_red_adapter_and_a_missing_linked_suite(tmp_path):
    repo = _gate_repo(tmp_path, adapters={"go": "green (3s; cases 12 of 90 records: forms X)",
                                          "rust": "red (rc 1, 4s; cases all): FAILED: x"})
    (repo / "tests/native/tm.mojo").write_text(HEAD + "from mojo_api import api\n")   # a suite the run never ran
    ok, problems = tiers.release_gate(repo, SHA, ("cpu",))
    assert not ok
    assert any(p.startswith("native ta: failed (FAIL") for p in problems)
    assert "native tm: no verdict in the release run" in problems
    assert any(p.startswith("adapter go: passed without every conformance case replayed") for p in problems)
    assert any(p.startswith("adapter rust: failed") for p in problems)


def test_the_gate_refuses_without_a_record_or_without_the_strict_verify(tmp_path):
    repo = _tree(tmp_path / "bare")
    ok, problems = tiers.release_gate(repo, SHA)
    assert not ok and problems[0].startswith("no release run record") and "check " + SHA + " release" in problems[0]
    repo = _gate_repo(tmp_path, ta_rc=0, verify=False)
    assert tiers.release_gate(repo, SHA, ("cpu",))[1] == ["verify cpu: no verdict in the release run"]


def test_a_reused_native_verdict_is_not_a_pass(tmp_path):
    # (the NOT RUN native row, `not_run:`, went with .github/workflows/native-checks.yml, its only writer; lane w13-ci)
    repo = _tree(tmp_path / "repo")
    run = _run(tmp_path / "nvc-cpuchk-4", ta_rc=0)
    (run / "native/results/ta.txt").write_text("check: ta\nreused: " + "e" * 40 + " t\nrc: 0\n--- first error ---\n")
    assert tiers.write_latest(repo, run)[0] == 0
    problems = tiers.release_gate(repo, SHA, ("cpu",))[1]
    assert problems == ["native ta: reused (" + "e" * 40 + ")"]


def test_device_column_reports_join_the_table_and_a_bad_column_fails(tmp_path):
    repo = _gate_repo(tmp_path, ta_rc=0)
    good = {"format": "x", "exit": 0, "cells": [{"outcome": "MATCHED"}, {"outcome": "NOT_ON_COLUMN"}]}
    bad = {"format": "x", "exit": 1, "cells": [{"outcome": "MATCHED"}, {"outcome": "DIFFERS"}]}
    reports = {}
    for column, doc in (("metal", good), ("cuda", good), ("ptx", good), ("hip", bad), ("cpu", bad)):
        reports[column] = tmp_path / f"{column}.json"
        reports[column].write_text(json.dumps(doc))
    # the repository copy itself is the run (the release tool's admit when it holds no fetched run)
    assert tiers.write_latest(repo, repo / "docs/tests/latest/release", column_reports=reports)[0] == 0
    ok, problems = tiers.release_gate(repo, SHA, tiers.DEVICE_COLUMNS)
    # the run's own CPU row is kept (a report never replaces it); hip's DIFFERS fails it
    assert problems == ["verify hip: failed (2 lanes, exit 1; outcomes DIFFERS)"]
    assert (repo / "docs/tests/latest/release/native/logs/ta.log").is_file()   # the logs survived the rewrite


# ---- THE CASE SCOPE ----------------------------------------------------------------------------------------------

def _cases_text() -> str:
    import conformance_cases as cc
    recs = [("F", {"shared": {}}),
            ("E", {"name": "KMeans", "construct": []}),
            ("E", {"name": "Ridge"}),
            ("S", {"estimator": "Ridge", "method": "predict"}),
            ("V", {"name": "lane.a", "verify": {"estimator": "KMeans"}}),
            ("X", {"function": "astro.quaternion_multiply", "cases": []}),
            ("X", {"function": "unrouted_fn", "cases": []}),
            ("M", {"lane": "a", "name": "vote", "estimator": None,
                   "construct": [{"param": "estimators", "value": ["Ridge", "KMeans"]}]})]
    lines = ["# capi/tests/conformance.cases: GENERATED", "# schema_hash 1 function_schema_hash 2"]
    lines += [f"# count {k} {sum(1 for kk, _ in recs if kk == k)}" for k in cc.KINDS]
    lines += ["\t".join(cc.tokens(v, [k])) for k, v in recs]
    return "\n".join(lines) + "\n"


CLASSES = {"KMeans": "cluster", "Ridge": "classical", "Mystery": None}
FUNCTIONS = {"astro.quaternion_multiply": "kernel"}


def _kept(text: str, keep) -> list[tuple[str, str]]:
    import conformance_cases as cc
    index = tiers.case_index(text, CLASSES, FUNCTIONS)
    scoped, kept, of = tiers.scoped_text(text, index, keep, "why")
    parsed = cc.read_cases(scoped)   # the scoped copy reads back, its header counts true
    assert "# filter why" in scoped and of == 8 and kept == sum(len(parsed[k]) for k in "ESVXM") + 1
    out = [("E", e["name"]) for e in parsed["E"]] + [("S", s["estimator"]) for s in parsed["S"]]
    out += [("X", x["function"]) for x in parsed["X"]] + [("M", m["name"]) for m in parsed["M"]]
    return out


def test_one_mapping_gives_each_record_its_units():
    index = {line.split("\t")[0] + str(i): (names, units)
             for i, (line, _, names, units) in enumerate(tiers.case_index(_cases_text(), CLASSES, FUNCTIONS))}
    assert index["E1"] == (frozenset({"KMeans"}), frozenset({"cluster"}))
    assert index["X5"] == (frozenset({"astro.quaternion_multiply"}), frozenset({"kernel"}))
    assert index["X6"] == (frozenset(), None)            # a function of no unit: kept wherever a unit changed
    assert index["M7"] == (frozenset({"Ridge", "KMeans"}), frozenset({"classical", "cluster"}))  # nested names too


def test_the_c_runner_replays_the_rebuilt_units_cases_and_the_changed_records():
    text = _cases_text()
    assert tiers.c_keep("all", set()) is None
    assert _kept(text, tiers.c_keep("cluster", set())) == [("E", "KMeans"), ("X", "unrouted_fn"), ("M", "vote")]
    assert _kept(text, tiers.c_keep("kernel", set())) == [("X", "astro.quaternion_multiply"), ("X", "unrouted_fn")]
    ridge = next(ln for ln in text.splitlines() if ln.startswith("E\t") and "Ridge" in ln)
    assert _kept(text, tiers.c_keep("none", {ridge})) == [("E", "Ridge")]   # only a changed record


def test_an_adapter_replays_the_forms_its_changed_files_read():
    text = _cases_text()
    forms = tiers.adapter_forms("go", ["go/mojolearn/functions_generated.go"], CLASSES, FUNCTIONS)
    assert forms[:2] == ({"X"}, set())
    assert _kept(text, tiers.adapter_keep(*forms[:2])) == [
        ("E", "KMeans"), ("E", "Ridge"), ("X", "astro.quaternion_multiply"), ("X", "unrouted_fn")]
    forms = tiers.adapter_forms("matlab", ["matlab/mojolearn/+mojolearn/+astro/quaternion_multiply.m",
                                           "matlab/mojolearn/+mojolearn/Ridge.m", "matlab/README.md"],
                                CLASSES, FUNCTIONS)
    assert forms[:2] == (set(), {"astro.quaternion_multiply", "Ridge"})
    assert _kept(text, tiers.adapter_keep(*forms[:2])) == [
        ("E", "KMeans"), ("E", "Ridge"), ("S", "Ridge"), ("X", "astro.quaternion_multiply"), ("M", "vote")]
    estimators = tiers.adapter_forms("rust", ["rust/mojolearn/src/estimators_generated.rs"], CLASSES, FUNCTIONS)
    assert estimators[:2] == ({"S", "M"}, set())
    # a runner, its template or a shared input: every case
    assert tiers.adapter_forms("go", ["go/mojolearn/conformance_test.go"], CLASSES, FUNCTIONS) is None
    assert tiers.adapter_forms("go", ["tools/ops/adapter_templates/go_template.py"], CLASSES, FUNCTIONS) is None
    assert tiers.adapter_forms("go", ["src/capi/mojolearn_api.json"], CLASSES, FUNCTIONS) is None
    # another adapter's template is not this adapter's
    assert tiers.adapter_forms("go", ["tools/ops/adapter_templates/julia_template.py"], CLASSES, FUNCTIONS)[:2] == (
        set(), set())


def test_cases_writes_a_scoped_copy_per_adapter_and_release_scopes_nothing(tmp_path, monkeypatch):
    root = _tree(tmp_path / "r")
    _change(root, {tiers.CASES_FILE: _cases_text()})
    since, sha = _change(root, {"go/mojolearn/functions_generated.go": "package mojolearn\n"})
    monkeypatch.setattr(tiers, "unit_maps", lambda: (CLASSES, FUNCTIONS))
    out = tmp_path / "cases"
    base = ["--repo", str(root), "cases", "--sha", sha, "--adapters", "c,go,julia", "--out-dir", str(out)]
    assert tiers.main(base + ["--since", since, "--units", "cluster"]) == 0
    scope = dict(ln.split("\t", 1) for ln in (out / "scope.tsv").read_text().splitlines())
    assert scope["go"].startswith("6 of 8 records: forms X") and scope["c"].startswith("5 of 8 records: the cases of "
                                                                                       "units cluster")
    assert scope["julia"].startswith("4 of 8 records")   # selected with nothing it reads changed: F, V and E only
    assert (out / "go.cases").is_file() and (out / "c.cases").is_file()
    assert tiers.main(base + ["--tier", "release", "--since", since]) == 0
    assert (out / "scope.tsv").read_text() == "c\tall\ngo\tall\njulia\tall\n" and not (out / "go.cases").exists()

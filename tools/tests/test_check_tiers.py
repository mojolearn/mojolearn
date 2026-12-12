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


def test_latest_rewrites_the_tier_whole_drops_credentials_and_box_paths_and_refuses_a_huge_file(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    run = tmp_path / "nvc-cpuchk-1"
    _result(run / "native/results", "ta", 1)
    (run / "native/logs").mkdir(parents=True)
    (run / "native/logs/ta.log").write_text("/root/cpu-checks/wt/nvc-cpuchk-1/src/core/a.mojo:3: error: x\n"
                                            "R2_SECRET_ACCESS_KEY=abc\nthe tokenizer table is fine\n")
    (run / "SUMMARY.md").write_text("# CPU box checks abcdef0123 suite all tier affected\n\nchecks: 1\nresult: red\n")
    (run / "libs").mkdir()
    (run / "libs/libmojolearn_core.so").write_bytes(b"\0ELF")
    stale = repo / "docs/tests/latest/affected/old-file.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("from an older run\n")
    args = ["--repo", str(repo), "latest", "--run", str(run), "--tier", "affected"]
    assert tiers.main(args) == 0
    dest = repo / "docs/tests/latest/affected"
    log = (dest / "native/logs/ta.log").read_text()
    assert "src/core/a.mojo:3: error: x" in log and "/root/cpu-checks" not in log
    assert "R2_SECRET" not in log and "tokenizer table" in log
    assert not stale.exists() and not (dest / "libs").exists()
    assert "ta\t1\tthis run\tno" in (dest / "verdicts.tsv").read_text()
    readme = (repo / "docs/tests/latest/README.md").read_text()
    assert "abcdef0123" in readme and "tools/cpu_central.sh check abcdef0123 affected" in readme
    snapshot = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert tiers.main(args) == 0  # idempotent: the same run gives the same bytes
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == snapshot
    monkeypatch.setattr(tiers, "LATEST_MAX_BYTES", 10)
    assert tiers.main(args) == 1  # a file over the limit: refused in words, nothing written
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == snapshot

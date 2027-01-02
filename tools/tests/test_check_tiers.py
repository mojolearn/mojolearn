# SPDX-License-Identifier: Apache-2.0
"""tools/ops/check_tiers.py and the verdict keys of tools/ops/native_testsuite_cache.py (lane w9-test-tiers,
2026-12-12; lane w26-evidence): what the affected tier selects from a diff, what a key holds (the generated sources by
their inputs, the linked package, the library), the library units it rebuilds and the case scope. The evidence table
itself: tools/tests/test_verdict_table.py. No compiler, no box: a git tree in tmp."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]


def _load(name: str, rel: str):
    # the one module every other test file of this process has too: a second copy put in its place split check_tiers from
    # the verdict_table that names it, and tools/test_release.py's stand-ins then replaced the wrong one
    mod = importlib.import_module(name)
    assert Path(mod.__file__).resolve() == ROOT / rel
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


def _select(root: Path, tmp: Path, edits: dict[str, str]) -> tuple[list[str], list[str], str]:
    """native checks, adapters and the selection's text (no tier selects tool tests or forms: lane w131-tools-off-box)"""
    since, sha = _change(root, edits)
    out = tmp / "sel"
    assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    native = (out / "native.txt").read_text().split()
    adapters = [a for a in (out / "adapters.txt").read_text().strip().split(",") if a]
    return native, adapters, (out / "selection.txt").read_text()


# ---- selection ---------------------------------------------------------------------------------------------------

def test_a_family_file_selects_the_checks_importing_it_and_the_c_runner_only(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/core/only_a.mojo": "def a() -> Int:\n    return 20\n"})
    # tb does not import it; tl is a linked check: the library changed, so it runs against the rebuilt library
    assert native == ["ta", "tl"]
    assert adapters == ["c"]  # a core change is replayed once, through the C runner


def test_a_library_change_selects_every_check_that_runs_in_the_built_units(tmp_path):
    # lane w46-plan (THE UNIT FRONT FOR CHECKS): tb reaches a module the split stage replaces with the front's form
    # (here core/only_b.mojo), so it runs part of its answer in the built units and its verdict holds the library key; a
    # change to the front's forms (in no check's own closure) moves that key, so the affected tier selects tb (and the
    # linked tl), never ta
    root = _tree(tmp_path / "r")
    (root / "tools/ops").mkdir(parents=True, exist_ok=True)
    (root / "tools/ops/capi_units.json").write_text(json.dumps(
        {"front": {"overlay": {"core/only_b.mojo": "capi/split/front/core/only_b.mojo"}}, "units": []}))
    (root / "src/capi/split/front/core").mkdir(parents=True)
    (root / "src/capi/split/front/core/only_b.mojo").write_text("def b() -> Int:\n    return 30\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "front")
    native, _, _ = _select(root, tmp_path, {"src/capi/split/front/core/only_b.mojo": "def b() -> Int:\n    return 31\n"})
    assert native == ["tb", "tl"]


def test_a_marked_check_no_tier_discovers_fails_the_gate_tiers_and_is_named_in_affected(tmp_path):
    # lane w46-plan, THE ACCOUNTING OF CHECK FILES: a `# native-check:` file outside native_checks_report.TESTSUITE_DIRS
    # (a family's own checks/ directory) is in no plan; main and release refuse, affected names it
    root = _tree(tmp_path / "r")
    assert tiers.undiscovered(root) == []
    suite = "from std.testing import TestSuite\n\n\ndef test_x() raises:\n    pass\n\n\ndef main() raises:\n    pass\n"
    since, sha = _change(root, {
        "src/fam/checks/lost_check.mojo": HEAD + "from core.shared import shared\n",
        "src/fam/checks/helper.mojo": "def h() -> Int:\n    return 1\n",
        # discovered directories, no marker: an orphan TestSuite file; one another check imports (a helper); a fault
        # driver (tools/identity_lanes/native_faults.checks)
        "src/checks/native_tests/orphan_check.mojo": "# SPDX-License-Identifier: Apache-2.0\n" + suite,
        "src/checks/native_tests/shared_tests.mojo": "# SPDX-License-Identifier: Apache-2.0\n" + suite,
        "src/checks/native_tests/tc.mojo": HEAD + "from checks.native_tests.shared_tests import test_x\n",
        "src/checks/native_tests/fault_driver.mojo": "# SPDX-License-Identifier: Apache-2.0\n" + suite,
        "tools/identity_lanes/native_faults.checks": "# rows\nchecks/native_tests/fault_driver.mojo\tx.patch\n"})
    assert tiers.undiscovered(root) == [
        "src/checks/native_tests/orphan_check.mojo (TestSuite file, no `# native-check:` marker, imported by nothing, "
        "no fault driver)", "src/fam/checks/lost_check.mojo (marked, outside the discovered directories)"]
    for tier in ("main", "release"):
        assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--tier", tier,
                           "--out", str(tmp_path / tier)]) == 2
    out = tmp_path / "aff"
    assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    assert "UNPLANNED: 2 files" in (out / "selection.txt").read_text()


def test_a_shared_core_file_selects_every_check_that_imports_it(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/core/shared.mojo": "def shared() -> Int:\n    return 10\n"})
    assert native == ["ta", "tb", "tl"] and adapters == ["c"]


def test_an_adapter_file_selects_no_box_run_and_no_native_check(tmp_path):
    # (2026-12-14: a language adapter's own file is its forms test's, on the laptop; a box replays the cases through the
    # C program and the Mojo adapter only)
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"go/mojolearn/x.go": "package mojolearn // edit\n"})
    assert native == [] and adapters == []
    assert tiers.ADAPTERS == ("c",) and "go" in tiers.FORMS_ADAPTERS and "mojo" in tiers.FORMS_ADAPTERS


def test_a_template_selects_its_replay_only_and_a_shared_input_selects_both_replays(tmp_path):
    root = _tree(tmp_path / "r")
    _, adapters, _ = _select(root, tmp_path, {"tools/ops/adapter_templates/julia_template.py": "# edited\n"})
    assert adapters == []
    _, adapters, _ = _select(root, tmp_path, {"src/capi/mojolearn_api.json": '{"x": 1}\n'})
    assert adapters == list(tiers.ADAPTERS)


def test_the_core_header_counts_and_its_data_file_alone_does_not():
    # audit w14xa: mojolearn_core.h is generated from mojolearn_core.h.in and the library root's C blocks; the header is
    # the library's and every adapter's input, the template only its generator's; the R glue's generator files select R
    assert tiers.library_changed(["src/capi/mojolearn_core.h.in"]) == []
    assert tiers.library_changed(["src/capi/mojolearn_core.h"]) == ["src/capi/mojolearn_core.h"]
    assert tiers.select_adapters(["src/capi/mojolearn_core.h.in"], []) == {}
    assert sorted(tiers.select_adapters(["src/capi/mojolearn_core.h"], [])) == sorted(tiers.ADAPTERS)
    for p in ("tools/ops/adapter_templates/r_glue.py", "tools/ops/adapter_templates/r_glue.c.in"):
        assert list(tiers.select_adapters([p], [])) == []   # (R's forms test, on the laptop)
    # (2026-12-14: the Mojo adapter's replay is gone: its template is its forms test's, on the laptop)
    assert list(tiers.select_adapters(["tools/ops/adapter_templates/mojo_template.py"], [])) == []


def test_the_toolchain_pin_selects_every_native_check_and_the_machinery_none(tmp_path):
    # lane w26-evidence, item 6, and lane w32-tools-audit (keys depend on check inputs, compiler and flags only; box job
    # cpc1-0101 ran all 884 checks for a tooling change): the toolchain pin may move the compiler, in every key; the
    # build, run, selection, cache and report files are in no key, so they select only the tool tests that name them
    root = _tree(tmp_path / "r")
    native, _, _ = _select(root, tmp_path, {"pixi.lock": "# edited\n"})
    assert native == ["ta", "tb", "tl"]
    for rel in ("tools/ops/native_testsuite.sh", "tools/ops/native_checks_steps.sh",
                "tools/ops/native_testsuite_groups.py", "tools/fixture_packs.py", "tools/ops/cpu_box_checks_job.sh"):
        assert rel in tiers.MACHINERY, rel
    for rel in tiers.MACHINERY:
        native, adapters, _ = _select(root, tmp_path, {rel: "# edited by the test\n"})
        assert native == [] and adapters == [], rel


def test_a_verdict_key_never_moves_with_the_check_machinery_or_a_test_only_lock_change(tmp_path):
    # lane w32-tools-audit: the scripts that schedule, group, compile side by side and run the checks, and a pixi.lock
    # line that is not the compiler, leave every verdict key where it was; the member copy a grouped check is compiled
    # from is keyed (`copy`), a linked check's file is compiled as it is (None)
    root = _tree(tmp_path / "r")
    (root / "pixi.lock").write_text("conda.modular.com/max/linux-64/mojo-1.2.0-0.conda\n")
    _change(root, {})
    root = root.resolve()
    before = dict(cache.check_fields(root, "cpu", ["ta", "tb", "tl"], FLAGS, "900", ENV, library="L"))
    _change(root, {"tools/ops/native_testsuite.sh": "# edited\n", "tools/ops/native_testsuite_groups.py": "# edited\n",
                   "tools/ops/native_checks_steps.sh": "# edited\n", "tools/fixture_packs.py": "# edited\n",
                   "pixi.lock": "conda.modular.com/max/linux-64/mojo-1.2.0-0.conda\npypi: numpy 2.1\n"})
    after = dict(cache.check_fields(root, "cpu", ["ta", "tb", "tl"], FLAGS, "900", ENV, library="L"))
    assert {n: cache.key_of(f) for n, f in before.items()} == {n: cache.key_of(f) for n, f in after.items()}
    assert "runner" not in after["ta"] and "pixi_lock_sha256" not in json.dumps(after["ta"]["toolchain"])
    assert after["tl"]["copy"] is None
    # ta's main() is neither form here (no main at all), so it is compiled as it is: no copy; a discovery main is copied
    disc = HEAD + "def test_x() raises:\n    pass\n\n\ndef main() raises:\n" \
                  "    TestSuite.discover_tests[__functions_in_module()]().run()\n"
    (root / "src/checks/native_tests/td.mojo").write_text(disc)
    import native_testsuite_groups as ntg
    assert cache.member_copy_sha(ntg, root / "src/checks/native_tests/td.mojo") not in (None, "")
    assert cache.member_copy_sha(ntg, root / "src/checks/native_tests/ta.mojo") is None


def test_a_generated_source_is_keyed_by_its_inputs_and_the_linked_package_resolves(tmp_path):
    # lane w26-evidence, item 6: the two import forms the walker could not follow (the first affected run: 880 of 880)
    root = _tree(tmp_path / "r")
    _change(root, {
        "src/core/printable.mojo": "from core.unicode_printable_generated import RANGES\n",
        "src/checks/native_tests/tg.mojo": HEAD + "from core.printable import RANGES\n",
        "tools/tokenizer/gen_unicode_printable.py": "# the generator\n",
        "src/tokenizer/impl/unicode_class.mojo": "# the pin\n",
        "tests/native/helper.mojo": "def h() -> Int:\n    return 5\n",
        "tests/native/tn.mojo": HEAD + "from mojo_api import api\nfrom native.helper import h\n"})
    k0 = {n: f for n, f in cache.check_fields(root.resolve(), "cpu", ["tg", "tn"], FLAGS, "900", ENV, library="L")}
    assert k0["tg"]["unresolved"] == [] and "tree" not in k0["tg"]          # no tree-hash fallback
    assert "tokenizer/impl/unicode_class.mojo" in k0["tg"]["source"]       # the generator's pin is an input
    assert "tools/tokenizer/gen_unicode_printable.py" in k0["tg"]["source"]
    assert k0["tn"]["unresolved"] == [] and "tests/native/helper.mojo" in k0["tn"]["source"]
    # the generated file written (as the testsuite's prepare does) changes no key: its inputs are the key
    (root / "src/core/unicode_printable_generated.mojo").write_text("comptime RANGES = 1\n")
    k1 = {n: cache.key_of(f) for n, f in cache.check_fields(root.resolve(), "cpu", ["tg"], FLAGS, "900", ENV)}
    assert k1["tg"] == cache.key_of(k0["tg"])
    (root / "src/core/unicode_printable_generated.mojo").unlink()   # gitignored in the repository: never committed
    # its generator edited moves exactly the checks that import it, and the selection says why
    native, _, _ = _select(root, tmp_path, {"tools/tokenizer/gen_unicode_printable.py": "# edited\n"})
    assert native == ["tg"]
    since, sha = _change(root, {"src/core/only_b.mojo": "def b() -> Int:\n    return 30\n"})
    out = tmp_path / "sel2"
    assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--since", since, "--out", str(out)]) == 0
    assert "tree-hash fallbacks: 0" in (out / "selection.txt").read_text()


def test_every_gitignored_generated_source_has_its_inputs():
    # a new generated .mojo under src/ that the walker cannot key by its inputs would fall back to the tree hash
    ignored = [ln.strip().lstrip("/") for ln in (ROOT / ".gitignore").read_text().splitlines()
               if ln.strip().startswith(("src/", "/src/")) and ln.strip().endswith(".mojo")]
    assert ignored and set(ignored) <= set(cache.generated_inputs()), set(ignored) - set(cache.generated_inputs())
    for rel, inputs in cache.generated_inputs().items():
        assert all((ROOT / i).exists() for i in inputs), (rel, inputs)


def test_a_data_file_selects_the_check_whose_literal_names_it_and_an_unnamed_one_selects_all(tmp_path):
    root = _tree(tmp_path / "r")
    native, adapters, _ = _select(root, tmp_path, {"src/checks/oracle_fixtures/ta_case/values.json": "[1, 3]\n"})
    assert native == ["ta"] and adapters == []
    native, _, _ = _select(root, tmp_path, {"src/checks/oracle_fixtures/unread.json": "[4]\n"})
    assert native == ["ta", "tb", "tl"]  # no check names it: every check, never a silent skip


def test_a_doc_or_tool_change_selects_nothing_on_the_box(tmp_path):
    # AGENTS.md part 5 (Andrew, 2026-12-14): our own tooling's tests do not run on a rented box; they run on the laptop
    # before every push (lane w131-tools-off-box). A tier writes no tool test list and no forms list, and says so.
    root = _tree(tmp_path / "r")
    native, adapters, text = _select(root, tmp_path, {"docs/note.md": "other words\n"})
    assert native == [] and adapters == []
    native, adapters, text = _select(root, tmp_path, {"tools/widget_tool.py": "# edited\n"})
    assert native == [] and adapters == []
    assert tiers.TOOLS_OFF_BOX in text.splitlines() and "not run on a rented box (AGENTS.md part 5)" in tiers.TOOLS_OFF_BOX
    assert not (tmp_path / "sel" / "tools.txt").exists() and not (tmp_path / "sel" / "forms.txt").exists()
    assert "SELECT tools/" not in text
    # the release and main tiers too
    since, sha = _change(root, {"docs/note.md": "more words\n"})
    for tier in ("main", "release"):
        out = tmp_path / f"sel-{tier}"
        assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--since", since, "--tier", tier,
                           "--out", str(out)]) == 0
        assert not (out / "tools.txt").exists() and not (out / "forms.txt").exists()
        assert tiers.TOOLS_OFF_BOX in (out / "selection.txt").read_text().splitlines()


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
    for extra in (["--tier", "release"], ["--tier", "main"], []):
        out = tmp_path / (extra[1] if extra else "none")
        assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--out", str(out), *extra]) == 0
        assert (out / "native.txt").read_text().split() == ["ta", "tb", "tl"]
        assert (out / "adapters.txt").read_text().strip() == ",".join(tiers.ADAPTERS)
    # lane w99-verify-release-only: the merge gate considers the verify smoke, the release every unit's verify lanes
    assert "every adapter, every verify unit considered" in (tmp_path / "release/selection.txt").read_text()
    main = (tmp_path / "main/selection.txt").read_text()
    assert "the verify smoke (the per-unit verify is the release's) considered" in main
    assert "every verify unit" not in main


def test_a_release_check_runs_at_the_release_only_and_is_named_by_the_other_tiers(tmp_path):
    # 2026-12-15: a check marked `release` (native_checks_report.RELEASE_WORD) is planned by the release tier only; the
    # affected and main tiers leave it out, name it in selection.txt and never list it as skipped
    root = _tree(tmp_path / "r")
    since, sha = _change(root, {"tests/native/th.mojo": "# SPDX-License-Identifier: Apache-2.0\n"
                                                         "# native-check: cpu gpu release\nfrom mojo_api import api\n",
                                "src/core/shared.mojo": "def shared() -> Int:\n    return 11\n"})
    for tier, extra in (("release", []), ("main", []), ("affected", ["--since", since])):
        out = tmp_path / tier
        assert tiers.main(["--repo", str(root), "select", "--sha", sha, "--tier", tier, "--out", str(out),
                           *extra]) == 0
        native = (out / "native.txt").read_text().split()
        text = (out / "selection.txt").read_text()
        if tier == "release":
            assert native == ["ta", "tb", "th", "tl"] and "release tier only" not in text
        else:
            assert native == ["ta", "tb", "tl"]
            assert "release tier only: 1 checks not run by the %s tier (th)" % tier in text
            assert "th" not in (out / "native-skipped.txt").read_text().split()


def test_only_the_changed_units_are_rebuilt():
    before = {"a": "1", "b": "2", "c": "3"}
    assert tiers.plan_units(before, {}) == "all"
    assert tiers.plan_units(before, before) == "none"
    assert tiers.plan_units({"a": "1", "b": "9", "c": "3"}, before) == "b"
    assert tiers.plan_units({"a": "8", "b": "9", "c": "7"}, before) == "all"  # the front's closure moved


def test_the_library_is_rebuilt_by_its_build_keys_the_front_alone_when_only_it_moved():
    # lane w53-core-reach: by the build keys a front-only edit rebuilds the front, a narrow file its holders only
    before = {"front": "f", "a": "1", "b": "2", "c": "3"}
    assert tiers.plan_build(before, {}) == "all"
    assert tiers.plan_build(before, before) == "none"
    assert tiers.plan_build(dict(before, front="F"), before) == "front"
    assert tiers.plan_build(dict(before, front="F", b="9"), before) == "front,b"
    assert tiers.plan_build(dict(before, c="9", a="8"), before) == "a,c"
    assert tiers.plan_build({"front": "F", "a": "8", "b": "9", "c": "7"}, before) == "all"
    # what follows the build: every verify lane when the front was rebuilt, else the rebuilt units'
    assert tiers.changed_scope("front,b") == "all" and tiers.changed_scope("a,c") == "a,c"
    assert tiers.changed_scope("none") == "none" and tiers.changed_scope("all") == "all"


# THE SEAM REACH (lane w80-verify-stack-keys; audit w60a-verify-units): a family unit `a` calls the stack unit `s`
# through a split form in its closure, `s` calls the stack unit `t`, `b`'s table names a class of `a`; `prep` and
# `prepsel` share a prefix (the word is whole)
SEAM_MAP = {"front": {"overlay": {f"x/{n}.mojo": f"split/front/x/{n}.mojo"
                                  for n in ("seam_s", "seam_t", "seam_ps", "seam_fam", "plain")}},
            "units": [{"unit": "a", "member_rows": ["a/rows.mojo"], "function_rows": [], "families": [1]},
                      {"unit": "b", "member_rows": ["b/rows.mojo"], "function_rows": [], "families": [2]},
                      {"unit": "prepsel", "member_rows": [], "function_rows": ["p/fn_rows.mojo"], "families": []},
                      {"unit": "s", "member_rows": [], "function_rows": [], "families": []},
                      {"unit": "t", "member_rows": [], "function_rows": [], "families": []},
                      {"unit": "prep", "member_rows": [], "function_rows": [], "families": []}]}
SEAM_TEXT = {"split/front/x/seam_s.mojo": ("from core.split_unit_names import SPLIT_UNIT_S\n"
                                           "_ = split_unit_seam(SPLIT_UNIT_S, 1)\n"),
             "split/front/x/seam_t.mojo": "_ = split_unit_seam(SPLIT_UNIT_T, 2)\n",
             "split/front/x/seam_ps.mojo": "_ = split_unit_seam(SPLIT_UNIT_PREPSEL, 3)  # SPLIT_UNIT_COUNT\n",
             # audit w80a-tools: a call by a NAMED family reaches the family's unit; a family given by a variable
             # (the member's own class: the class reach) and a family of no unit add none
             "split/front/x/seam_fam.mojo": ("_ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_BEE), 4)\n"
                                             "_ = split_unit_seam(split_unit_of_family(family), 5)\n"
                                             "_ = split_unit_seam(split_unit_of_family(MEMBER_FAMILY_NOUNIT), 6)\n"),
             "split/front/x/plain.mojo": "def f() -> Int:\n    return 1\n"}
SEAM_UNITS = ("a", "b", "prepsel", "s", "t", "prep")


def test_a_stack_units_edit_reaches_the_units_whose_code_calls_it_through_a_seam():
    callees = tiers.seam_callees(SEAM_MAP, read=lambda rel: SEAM_TEXT.get(rel, ""), families={"BEE": 2})
    assert callees == {"x/seam_s.mojo": {"s"}, "x/seam_t.mojo": {"t"}, "x/seam_ps.mojo": {"prepsel"},
                       "x/seam_fam.mojo": {"b"}}
    # the stack units (s, t, prep) and the function-only unit (prepsel) hold no class
    assert tiers.classless_units(SEAM_MAP) == {"prepsel", "s", "t", "prep"}
    closures = {"front": {"x/plain.mojo"}, "a": {"a/rows.mojo", "x/seam_s.mojo"}, "b": {"b/rows.mojo"},
                "prepsel": {"x/seam_ps.mojo"}, "s": {"x/seam_t.mojo"}, "t": set(), "prep": set()}
    reach = tiers.unit_reach(SEAM_MAP, SEAM_UNITS, closures, {"b": ["a"]}, callees)
    # a calls s, s calls t (transitive); b's lanes run a's code (class reach), so a's seams too; a unit never itself
    assert reach == {"a": ["s", "t"], "b": ["a", "s", "t"], "prepsel": [], "s": ["t"], "t": [], "prep": []}
    # a stack unit the FRONT calls: every unit (no lane names it, so any lane may pass through it)
    front = dict(closures, front={"x/plain.mojo", "x/seam_t.mojo"})
    assert tiers.unit_reach(SEAM_MAP, SEAM_UNITS, front, {}, callees) == {
        "a": ["s", "t"], "b": ["t"], "prepsel": ["t"], "s": ["t"], "t": [], "prep": ["t"]}
    # audit w80a-tools: a FUNCTION-ONLY unit the front calls (metricsfn through the member door's score) is classless
    # too: every unit; a unit WITH a family the front calls (its class dispatch) is not added to every unit
    generic = dict(closures, front={"x/plain.mojo", "x/seam_ps.mojo", "x/seam_fam.mojo"})
    assert tiers.unit_reach(SEAM_MAP, SEAM_UNITS, generic, {}, callees) == {
        "a": ["prepsel", "s", "t"], "b": ["prepsel"], "prepsel": [], "s": ["prepsel", "t"], "t": ["prepsel"],
        "prep": ["prepsel"]}
    # a unit's split form calling a NAMED family reaches that family's unit (t -> b), and so do t's callers
    named = tiers.unit_reach(SEAM_MAP, SEAM_UNITS, dict(closures, t={"x/seam_fam.mojo"}), {}, callees)
    assert named["t"] == ["b"] and named["a"] == ["b", "s", "t"] and named["b"] == []
    # no closures (the staging failed) or a unit with no closure (its root not written): every unit (its seams may
    # call any unit; the lane took the stack units only)
    blind = tiers.unit_reach(SEAM_MAP, SEAM_UNITS, None, {}, callees)
    assert blind["a"] == ["b", "prep", "prepsel", "s", "t"] and blind["s"] == ["a", "b", "prep", "prepsel", "t"]
    assert tiers.unit_reach(SEAM_MAP, SEAM_UNITS, {k: v for k, v in closures.items() if k != "b"}, {},
                            callees)["b"] == ["a", "prep", "prepsel", "s", "t"]
    # the affected tier: a rebuilt stack unit's scope is its callers (it holds no lane of its own); every unit: all
    assert tiers.changed_scope("t", reach) == "a,b,s,t"
    assert tiers.changed_scope("s", reach) == "a,b,s" and tiers.changed_scope("b", reach) == "b"
    assert tiers.changed_scope("t", {u: ["t"] for u in ("a", "b")} | {"t": []}) == "all"
    assert tiers.changed_scope("front,s", reach) == "all" and tiers.changed_scope("none", reach) == "none"


def test_an_opt_in_units_seam_is_no_reach_of_the_library_that_holds_it():
    """lane w955 (tools/ops/opt_in_units.py): the unit t is entered through x/seam_t.mojo only by a state built with one
    parameter value, whose tests lie in t's own table: no other unit reaches t through that seam, so t's edit re-runs
    t's tests alone; everything else of the reach stays."""
    callees = {"x/seam_s.mojo": {"s"}, "x/seam_t.mojo": {"t"}, "x/seam_ps.mojo": {"t", "prepsel"}}
    m = json.loads(json.dumps(SEAM_MAP))
    unit_t = next(u for u in m["units"] if u["unit"] == "t")
    closures = {"front": {"x/plain.mojo"}, "a": {"x/seam_t.mojo", "x/seam_s.mojo"}, "b": set(), "prepsel": set(),
                "s": {"x/seam_t.mojo"}, "t": set(), "prep": set()}
    # b's table names a class of a; t's own table (its opt-in tests make an estimator of a) names one too
    classes = {"b": ["a"], "t": ["a"]}
    before = tiers.unit_reach(m, SEAM_UNITS, closures, classes, callees)
    assert before["a"] == ["s", "t"] and before["b"] == ["a", "s", "t"] and before["s"] == ["t"]
    unit_t["opt_in"] = {"seam": "x/seam_t.mojo", "param": "fmt", "value": "small"}
    reach = tiers.unit_reach(m, SEAM_UNITS, closures, classes, callees)
    assert reach == {"a": ["s"], "b": ["a", "s"], "prepsel": [], "s": [], "t": ["a", "s"], "prep": []}
    assert tiers.changed_scope("t", reach) == "t"                 # its edit: its own tests
    assert tiers.changed_scope("a", reach) == "a,b,t"             # its caller's edit: its tests run again too
    # the front holding the seam makes it no generic reach either
    front = tiers.unit_reach(m, SEAM_UNITS, dict(closures, front={"x/seam_t.mojo"}), classes, callees)
    assert front == reach
    # another seam that calls t is an edge, and so is another unit the opt-in seam's neighbour calls
    other = tiers.unit_reach(m, SEAM_UNITS, dict(closures, b={"x/seam_ps.mojo"}), {}, callees)
    assert other["b"] == ["prepsel", "t"]
    also = tiers.unit_reach(m, SEAM_UNITS, closures, {}, dict(callees, **{"x/seam_t.mojo": {"t", "prep"}}))
    assert also["a"] == ["prep", "s"]
    # t's tests enter it through the libraries that hold the seam, named by its table or not: an edit of one reruns them
    unnamed = tiers.unit_reach(m, SEAM_UNITS, closures, {}, callees)
    assert unnamed["t"] == ["a", "s"] and unnamed["b"] == [] and tiers.changed_scope("s", unnamed) == "a,s,t"
    # a library whose files are not known reaches every unit, the opt-in one included
    blind = tiers.unit_reach(m, SEAM_UNITS, {k: v for k, v in closures.items() if k != "b"}, {}, callees)
    assert "t" in blind["b"] and "t" in tiers.unit_reach(m, SEAM_UNITS, None, {}, callees)["a"]


def test_an_edit_of_the_packed_formats_leaves_the_language_models_tests_and_theirs_runs_the_packed_ones():
    """lane w969: unit lmunpack unpacks a language model's packed tensors (training/seam_mx_unpack.mojo) and holds the tests
    that load some, and no other (audit w969a: in unit operands an edit of the language model recorded that unit's function
    tests again, which run none of it). The three edits of audit w955a: of the opt-in unit, its own tests alone; of a library that holds the seam,
    its tests and the packed ones; of the seam's split form, a file of those libraries, the same."""
    import capi_split
    m = capi_split.load_map()
    seam = "training/seam_mx_unpack.mojo"
    closures = {u["unit"]: set() for u in m["units"]}
    closures.update(front=set(), lmbyte={seam, "autograd/seam_nnrt_entries.mojo"}, nntrain={seam})
    units = sorted(set(closures) - {"front"})
    # lmunpack's table names the language model's class (its tests make one)
    reach = tiers.unit_reach(m, units, closures, {"lmunpack": ["lmbyte"]})
    assert not [u for u, others in reach.items() if "lmunpack" in others]
    # an edit of the formats' files rebuilds both libraries that hold them: their own tests alone
    assert tiers.changed_scope("lmunpack,operands", reach) == "lmunpack,operands"
    assert {"lmbyte", "nntrain"} <= set(reach["lmunpack"])
    for holder in ("lmbyte", "nntrain"):  # its own code, or the seam's split form in it, which moves the same key
        scope = tiers.changed_scope(holder, reach).split(",")
        assert "lmunpack" in scope and "operands" not in scope
    # the packed tests run again through both libraries whether or not the table names a class
    assert {"lmbyte", "nntrain"} <= set(tiers.unit_reach(m, units, closures, {})["lmunpack"])
    # without the entry every language-model test was stale by an edit of the formats
    bare = json.loads(json.dumps(m))
    del next(u for u in bare["units"] if u["unit"] == "lmunpack")["opt_in"]
    assert "lmbyte" in tiers.changed_scope("lmunpack", tiers.unit_reach(bare, units, closures, {})).split(",")


def test_the_real_reduced_format_model_unit_is_reached_by_no_other_units_seam():
    import capi_split
    m = capi_split.load_map()
    seam = "sequence/seam_operand_model.mojo"
    closures = {u["unit"]: set() for u in m["units"]}
    closures.update(front=set(), nnmodels={seam, "sequence/seam_nn_sequential.mojo"})
    reach = tiers.unit_reach(m, sorted(set(closures) - {"front"}), closures, {"operandsnn": ["nnmodels"]})
    assert not [u for u, others in reach.items() if "operandsnn" in others]
    assert reach["nnmodels"], "the member's other seams stay edges"
    assert set(reach["operandsnn"]) == {"nnmodels", *reach["nnmodels"]}
    # lane w972: the binary64 model unit is entered through the same seam module, by operand_format='float64' alone
    assert not [u for u, others in reach.items() if "doublesnn" in others]
    # the seam itself is still a call of the split form (the compile shapes and the seam table read it)
    assert tiers.seam_callees(m)[seam] == {"operandsnn", "doublesnn"}


def test_the_real_maps_stack_units_are_called_through_their_split_forms():
    """The checkout's map: the stack units, the function-only units and the index unit hold no class (formats holds SingleCellData since lane w630), and the
    linalg stack's split form calls linalg (audit w60a); the neural entries' split form calls the four neural stack
    units (nnrt cut into nnrt, nnseq, nnkern and nntrain, 2026-12-15), and the byte-LM schedule's calls nntrain; the
    estimator directory's split form calls the index unit (lane w622-untangle-hubs, audit w622a)."""
    import capi_split
    m = capi_split.load_map()
    assert tiers.classless_units(m) == {"linalg", "nnrt", "nnseq", "nnkern", "nntrain", "prep", "nbr",
                                        "metricsfn", "statfn", "statfit", "dists", "distsmore", "distslast", "tails",
                                        "tailsmore", "tailslast", "laws", "recipe", "evidence", "index",
                                        "filters", "special", "specialmore", "speciallast", "optimize", "optsearch",
                                        "integrate", "kalman", "kalmanwide", "kalmanfit", "stagebase", "stagemap",
                                        "stagecells", "stagetests", "stagefits", "stagesums", "stagelast",
                                        "doubles", "operands", "operandsnn", "doublesnn", "lmunpack",
                                        "launchbase", "launchrows", "launchrowsmore", "launchlaws", "launchlawsmore",
                                        "launchlawslast", "launchfits", "launchsums", "launchcensored",
                                        "stagefunctions", "launchfunctions", "launchcensoredmaps", "launchcensoredlast",
                                        # lane w981 (2026-12-28): the seven slow units cut by their entries
                                        "linalgfn", "interpolate", "graphfn", "prepfn", "mselcv", "nnfits", "nnops",
                                        "nnimport", "nnscvirun", "lmhub",
                                        # audit w981a: the session member's parts, the block layers' tables
                                        "nnprogram", "nnprogfit", "nnowned", "nnblocks",
                                        # lane w1000: scipy.sparse's constructors, scipy.spatial.transform
                                        "sparsemake", "rotations",
                                        # lane w1188: sparse.linalg's linear operators
                                        "operators",
                                        # lane w1189: the stochastic differential equations
                                        "sde",
                                        # lane w1202: the differential-algebraic equations
                                        "dae",
                                        # lane w1203: the delay differential equations
                                        "dde",
                                        # lane w1204: sparse.linalg's algebraic multigrid
                                        "multigrid",
                                        # lane w1211: the catalog of the operations
                                        "catalog",
                                        # lane w1239: the orthogonal distance regression
                                        "odr",
                                        # lane w1296: control
                                        "control",
                                        # lane w1240: scipy.differentiate
                                        "differentiate",
                                        # lane w1235: scipy.optimize.elementwise
                                        "elementwise",
                                        # lane w1242: the polynomials as values
                                        "orthopoly",
                                        # lane w1237: stats.sampling
                                        "sampling",
                                        # lane w1236: scipy.linalg.interpolative
                                        "interpolative",
                                        # lane w1238: scipy.sparse's matrix types
                                        "sparsearrays",
                                        # lane w1234: the finite elements
                                        "fem",
                                        # lane w1299: the controlled differential equations
                                        "cde",
                                        # lane S6: Hamiltonian and Lagrangian mechanics
                                        "mechanics",
                                        # lane w1243: scipy.constants' functions, scipy.io's files, the pictures' coordinates
                                        "constants", "fileio", "plots",
                                        # lane w1292: the identification of dynamics
                                        "sindy",
                                        # lane w1294: global sensitivity analysis
                                        "sensitivity",
                                        # lane w1295: the convex layers
                                        "cvxlayers",
                                        # lane w1290: Bayesian optimization
                                        "bayesopt",
                                        "dmd",
                                        # lane w1297: polynomial chaos expansions
                                        "pce",
                                        # lane w1365: reinforcement learning
                                        "rl",
                                        "vi",
                                        "manifoldopt",
                                        # lane w1364: bandits and off-policy evaluation
                                        "bandits",
                                        # lane w1360: multi-objective optimization
                                        "moo",
                                        # lane w1291: optimal transport
                                        "ot",
                                        # lane w1362: tensor decompositions
                                        "tensordec",
                                        # lane w1361: machine learning on time series
                                        "tsml",
                                        # lane w1363: instruments, panels, synthetic controls, causal forests
                                        "causalx",
                                        "recsys",
                                        # lane S3: the ensemble Kalman methods
                                        "assimilation",
                                        # lane S18: integrate's continuation
                                        "continuation",
                                        # lane S13: integrate's equation systems
                                        "equations",
                                        "streaming",
                                        # lane w1434: linprog's and milp's float64 methods
                                        "linprog",
                                        # lane S9: the method of lines
                                        "mol",
                                        # lane S16: coupled problems
                                        "coupling",
                                        # lane S11: solve_ivp's sparse and matrix-free integrations
                                        "stiff",
                                        # lane S15: pde's flows
                                        "flow",
                                        # lane w1474: the one evaluator of a stored program
                                        "composed"}
    callees = tiers.seam_callees(m)
    assert callees["core/member_schema_directory_source.mojo"] == {"index"}
    assert callees["x_decomp/seam_linalg.mojo"] == {"linalg"}
    assert callees["autograd/seam_nnrt_entries.mojo"] == {"nnrt", "nnseq", "nnkern", "nntrain", "nnfits", "nnops",
                                                          # (lane w981: three more by what they hold; its audit: four)
                                                          "nnimport", "nnprogram", "nnprogfit", "nnowned", "nnblocks"}
    assert callees["training/seam_byte_schedule.mojo"] == {"nntrain"}
    assert callees["sequence/seam_operand_model.mojo"] == {"operandsnn", "doublesnn"}  # (lane w972: two opt-in units)
    assert callees["training/seam_mx_unpack.mojo"] == {"lmunpack"}  # a language model's packed tensors, unpacked there
    assert callees["autograd/seam_nnrt_scvi.mojo"] == {"nnscvirun"} and callees["autograd/seam_nnrt_source.mojo"] == {"nnrt"}
    # audit w80a-tools: the calls by a named family (split_unit_of_family(MEMBER_FAMILY_<NAME>)) are edges too
    # (lane w981: the Neighbors family is unit neighbors')
    assert callees["core/seam_door_family.mojo"] == {"neighbors", "prepsel", "nnlayer"}
    # lane w981: the seams whose answer moved with its code, and the two new ones
    assert callees["decomposition/seam_matrix_fn.mojo"] == callees["decomposition/seam_sparse_product.mojo"] == {"linalgfn"}
    assert callees["decomposition/seam_umap_ops.mojo"] == callees["decomposition/seam_pca_ops.mojo"] == {"decomposition"}
    assert callees["spectral/seam_umap_spectral.mojo"] == callees["spectral/seam_sparse_linalg.mojo"] == {"spectral"}
    assert callees["multigrid/seam_laplacian_cycle.mojo"] == {"multigrid"}  # lane w1204a: eigen_solver='amg', once a fit
    assert callees["xtrees/seam_trees_glue.mojo"] == {"explain"} and callees["xtrees/seam_ada_fit.mojo"] == {"trees"}
    # and the front's score calls a function-only unit, classless: every unit's lanes may run it
    assert callees["core/seam_metrics.mojo"] == {"metricsfn"} and "metricsfn" in tiers.classless_units(m)
    # lane w822: the summaries' quantiles and draws run the tail table's loops, the objects' summary steps the summaries'
    assert callees["core/seam_tails.mojo"] == {"tails", "tailsmore", "tailslast"}
    assert callees["core/seam_dists.mojo"] == {"dists", "distsmore", "distslast"}
    assert callees["core/seam_law_objects.mojo"] == {"laws"}
    # lane w860: the units cut out of series and stats call one another, and the others call them, by their own names
    assert callees["core/seam_special_groups.mojo"] == {"specialmore", "speciallast"}
    assert callees["image/seam_ndi.mojo"] == {"image"}
    assert callees["optimize/seam_transport.mojo"] == callees["optimize/seam_inner.mojo"] == {"optimize"}
    assert callees["optimize/seam_program_points.mojo"] == {"integrate"}
    # lane w1434: the optimize table's float64 linear programs; the GPU column's split form asks through the CPU column's
    assert callees["optimize/host/seam_lp64.mojo"] == {"linprog"}
    # lane S11: the large stiff integrations, and the sparse factorizations they ask for
    assert callees["stiff/seam_stiff.mojo"] == {"stiff"}
    assert callees["decomposition/seam_iteration_factor.mojo"] == {"linalgfn"}
    # lane w1474: a composed function's call, and the entry of a caller's program at many points
    assert callees["composed/seam_composed.mojo"] == callees["composed/seam_points.mojo"] == {"composed"}
    # lane S12: the Krylov solves of fem.solve, whose product is fem's own C function
    assert callees["spectral/seam_called_solve.mojo"] == {"spectral"}
    assert callees["statespace/seam_host_run.mojo"] == {"kalman", "kalmanwide", "kalmanfit"}
    assert callees["x_prep/host/seam_stages.mojo"] == {"stagebase", "stagemap", "stagecells", "stagetests", "stagefits",
                                                       "stagesums", "stagelast", "stagefunctions"}
    # lane w962: the KS tests' tail is asked through those two tables; its split forms name no unit themselves
    assert "x_prep/seam_ks_tail.mojo" not in callees and "x_prep/host/seam_ks_tail.mojo" not in callees
    # lane w956: the device runner's stage kernels, by range of op words
    assert callees["x_prep/seam_launch.mojo"] == {"launchbase", "launchrows", "launchrowsmore", "launchlaws",
                                                  "launchlawsmore", "launchlawslast", "launchfits", "launchsums",
                                                  "launchcensored", "launchfunctions", "launchcensoredmaps",
                                                  "launchcensoredlast"}
    # lane w961a: goodness_of_fit's fit of its data is the distributions' own
    assert callees["x_prep/seam_law_fit.mojo"] == {"statfit"}
    assert callees["pkpd/seam_pkpd.mojo"] == callees["core/seam_state.mojo"] == {"pharma"}
    assert callees["spatial/seam_condensed.mojo"] == {"stats"}
    assert callees["spatial/seam_pairwise.mojo"] == {"stats"}
    for stack in ("linalg", "nnrt", "nnseq", "nnkern", "nntrain", "prep", "nbr", "specialmore", "speciallast", "kalman",
                  "kalmanwide", "kalmanfit", "stagebase", "stagelast", "launchbase", "launchcensored", "stagefunctions",
                  "launchfunctions", "linprog", "stiff", "composed"):
        assert any(stack in units for units in callees.values()), stack


def test_lib_reads_the_reach_verdict_table_wrote(tmp_path):
    path = tmp_path / "unit-reach.json"
    assert tiers.read_reach(str(path)) is None and tiers.read_reach("") is None
    path.write_text(json.dumps({"a": ["s"], "s": []}))
    assert tiers.read_reach(str(path)) == {"a": ["s"], "s": []}
    path.write_text("not json")
    assert tiers.read_reach(str(path)) is None


def test_the_library_build_claims_its_units_memory_while_it_runs(tmp_path, capsys, monkeypatch):
    # lane w38-tools (cpc1-0102: the checks' compiles held 195.7 GiB while lib-cpu ran 3 units): the library's build
    # claims its units' measured peaks on the box while it runs (native_testsuite_groups.py LIBRARY FIRST)
    gib = 1048576
    store = tmp_path / "store"
    store.mkdir()
    (store / "peaks.tsv").write_text("unit\tseconds\tpeak_gib\test_gib\trc\nfront\t300\t6.00\t6.0\t0\n"
                                     "unit_a\t100\t2.50\t3.0\t0\n")
    now = {"unit_a": "k1", "unit_b": "k2"}
    import compile_sched
    monkeypatch.delenv(compile_sched.HISTORY_ENV, raising=False)
    monkeypatch.delenv(compile_sched.SHAPES_ENV, raising=False)
    default = int(compile_sched.UNMEASURED_PEAK_GIB * gib)
    # (lane w976) never measured: the median of the measured ones, 6.0 and 2.5; none measured: the stated default
    assert tiers.library_need_kb(store, "all", now) == {"front": 6 * gib, "unit_a": int(2.5 * gib),
                                                        "unit_b": int(4.25 * gib)}
    assert tiers.library_need_kb(store, "unit_b", now) == {"unit_b": int(4.25 * gib)}
    assert tiers.library_need_kb(tmp_path / "none", "unit_a", now) == {"unit_a": default}
    # lane w873: a new box (an empty store) claims by the carried history, never every unit at a fallback (round r41:
    # 61 x 12 GiB against 202.7); a planted figure of another cut of a unit is not claimed, the default is
    history = tmp_path / "compile_history.tsv"
    history.write_text(compile_sched.history_text([
        {"target": "host", "mode": "identical", "unit": u, "toolchain": "t", "compiler_s": 100.0, "peak_gib": peak,
         "when": 1.0, "shape": shape} for u, peak, shape in (("front", 2.0, "s1"), ("unit_a", 56.0, "before"))]))
    shapes = tmp_path / "unit-shapes.json"
    shapes.write_text(json.dumps({"front": "s1", "unit_a": "after", "unit_b": "s3"}))
    monkeypatch.setenv(compile_sched.HISTORY_ENV, str(history))
    monkeypatch.setenv(compile_sched.SHAPES_ENV, str(shapes))
    assert tiers.library_need_kb(tmp_path / "new-box", "all", now) == {
        "front": int(2.0 * 1.05 * gib), "unit_a": int(2.0 * 1.05 * gib), "unit_b": int(2.0 * 1.05 * gib)}
    home = tmp_path / "sched"
    (home / "ledger").mkdir(parents=True)
    entry = home / "ledger" / "job-lib-cpu"
    child = ("import sys; print('claim', open(sys.argv[1]).read().split()[1], flush=True); "
             "print('capi_split: unit_a         rc=0     1s peak=2.50 GiB (est 3.0)', flush=True)")
    rc = tiers.run_claiming([sys.executable, "-c", child, str(home / "claim" / "job-lib-cpu")], tmp_path,
                            dict(os.environ, SCHED_LEDGER_ENTRY=str(entry)), {"unit_a": 3 * gib, "unit_b": 2 * gib})
    out = capsys.readouterr().out
    assert rc == 0 and f"claim {5 * gib}" in out and "capi_split: unit_a" in out   # passed through, claim held
    assert not (home / "claim" / "job-lib-cpu").exists()                          # removed at the end
    # not a box job's unit: no claim, the build's own exit status
    assert tiers.run_claiming([sys.executable, "-c", "raise SystemExit(3)"], tmp_path,
                              {"PATH": os.environ.get("PATH", "")}, {}) == 3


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


def test_a_linked_check_is_keyed_with_the_library_and_moves_with_it(tmp_path):
    # lane w26-evidence: the evidence table keys a linked check by its own closure AND the library key
    root = _tree(tmp_path / "r")
    one = {n: cache.key_of(f) for n, f in cache.check_fields(root.resolve(), "cpu", ["ta", "tl"], FLAGS, "900", ENV,
                                                             library="L1")}
    two = {n: cache.key_of(f) for n, f in cache.check_fields(root.resolve(), "cpu", ["ta", "tl"], FLAGS, "900", ENV,
                                                             library="L2")}
    assert sorted(one) == ["ta", "tl"] and one["tl"] != two["tl"] and one["ta"] == two["ta"]


# (the stored-verdict tests of native_testsuite_cache's NC_TS_CACHE store, the ledger, `latest` and `gate` moved with
# the store to THE EVIDENCE TABLE: tools/tests/test_verdict_table.py, lane w26-evidence)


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
    lines = ["# capi/tests/conformance.d: GENERATED", "# schema_hash 1 function_schema_hash 2"]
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


def test_a_case_that_gives_an_opt_in_units_parameter_its_value_is_that_units_too():
    # lane w955: no reach leads from the estimator's unit to the opt-in one, so the record itself says it
    import conformance_cases as cc
    small, large = ({"param": "fmt", "kind": "str", "value": v} for v in ("small", "large"))
    recs = [{"name": "asks", "estimator": "Ridge", "construct": [small]},
            {"name": "mentions", "estimator": "Ridge", "fixture": "as fmt='small'", "construct": [large]},
            {"name": "unknown", "estimator": "Nobody", "construct": [small]},
            {"name": "unresolved", "estimator": "Mystery", "construct": [small]}]
    text = "\n".join("\t".join(cc.tokens(r, ["M"])) for r in recs) + "\n"
    opt_in = [("tiny", "x/seam_t.mojo", "fmt", "small")]
    index = tiers.case_index(text, CLASSES, FUNCTIONS, opt_in)
    assert [units for _line, _kind, _names, units in index] == [
        frozenset({"classical", "tiny"}), frozenset({"classical"}), None, None]

    def kept(rebuilt):
        keep = tiers.c_keep(rebuilt, set())
        return [r["name"] for r, (line, kind, names, units) in zip(recs, index) if keep(kind, names, units, line)]
    assert kept("tiny") == ["asks", "unknown", "unresolved"]      # a case of no known unit: kept whatever changed
    assert kept("classical") == [r["name"] for r in recs]
    # the checkout's map by default: operand_format='fp8' is operandsnn's
    fp8 = "\t".join(cc.tokens({"estimator": "Ridge", "construct": [
        {"param": "operand_format", "kind": "str", "value": "fp8"}]}, ["M"]))
    assert tiers.case_index(fp8, CLASSES, FUNCTIONS)[0][3] == frozenset({"classical", "operandsnn"})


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


def test_the_split_of_the_case_file_changes_no_record_and_an_edited_part_changes_its_own(tmp_path, monkeypatch):
    # lane w1285: <since> holds the one file, <sha> the same records in parts; then one part is edited
    import conformance_cases as cc
    root = _tree(tmp_path / "r")
    text = _cases_text()
    parts = ["shared_fixtures", "cluster", "classical", "classical", "cluster", "kernel", "front", "front"]
    _change(root, {cc.OLD_REL: text})
    (root / cc.OLD_REL).unlink()
    since, sha = _change(root, {cc.PARTS_REL + n: t for n, t in cc.split_text(text, parts).items()})
    monkeypatch.setattr(tiers, "unit_maps", lambda: (CLASSES, FUNCTIONS))
    out = tmp_path / "cases"

    def scope(since, sha):
        assert tiers.main(["--repo", str(root), "cases", "--sha", sha, "--since", since, "--adapters", "c", "--units", "none",
                           "--out-dir", str(out)]) == 0
        return (out / "scope.tsv").read_text()
    assert scope(since, sha) == "c\t2 of 8 records: the cases of units none\n"   # F and V, always kept
    edited = text.replace("E\to1\tkname\tsRidge", "E\to1\tkname\tsMystery")
    since, sha = _change(root, {cc.PARTS_REL + n: t for n, t in cc.split_text(edited, parts).items()})
    changed = tiers.changed_files(root, since, sha)
    assert changed == [cc.INDEX_REL, cc.PARTS_REL + "classical.cases"]
    assert scope(since, sha) == "c\t3 of 8 records: the cases of units none and 1 changed records\n"
    assert "c" in tiers.select_adapters(changed, [], root)


# ---- A RED BUILD KEEPS WHAT BUILT and THE KEYS ONCE PER CHECK (check_tiers.py cmd_lib, 2026-12-15)

def test_a_missing_library_file_is_planned_and_the_record_names_only_what_it_may():
    names = ["front", "a", "b", "c"]
    assert tiers.with_missing("none", [], names) == "none"
    assert tiers.with_missing("none", ["b"], names) == "b"
    assert tiers.with_missing("a", ["front"], names) == "front,a"
    assert tiers.with_missing("a,c", ["front", "b"], names) == "all"
    assert tiers.with_missing("all", ["b"], names) == "all"
    doc = {"target": "host", "mode": "identical", "units": {"a": "va", "b": "vb", "c": "vc"},
           "build": {"front": "kf", "a": "ka", "b": "kb", "c": "kc"}}
    assert tiers.record_of(doc, {"a", "front"}, {"a", "front"}) == {
        "target": "host", "mode": "identical", "units": {"a": "va"}, "build": {"front": "kf", "a": "ka"}}
    # no build keys to keep: no "build" (the next plan is the verify keys', which rebuilds every unit not named)
    assert tiers.record_of(doc, {"a"}, set()) == {"target": "host", "mode": "identical", "units": {"a": "va"}}
    assert tiers.plan_units({"a": "va", "b": "vb", "c": "vc"}, {"a": "va"}) == "b,c"


def _lib_args(tmp_path, store):
    (tmp_path / "unit-keys.json").write_text(json.dumps({"alpha": "va", "beta": "vb"}))
    (tmp_path / "unit-reach.json").write_text(json.dumps({"alpha": [], "beta": []}))
    import argparse
    return argparse.Namespace(repo=str(ROOT), store=str(store), out_dir=str(store), target="host", mode="identical",
                              all=False, unit_keys=str(tmp_path / "unit-keys.json"),
                              unit_reach=str(tmp_path / "unit-reach.json"))


def test_a_red_build_keeps_the_record_of_what_built_and_the_next_build_rebuilds_only_the_rest(tmp_path, monkeypatch):
    import hashlib
    import unit_store as us
    monkeypatch.setenv("MOJOLEARN_COMPILE_JOBS", "1")
    store = tmp_path / "store"
    build = {"front": "f" * 64, "alpha": "a" * 64, "beta": "b" * 64}
    system = {"os": {}, "apple": {}, "build_env": {}, "stage_env": {}}
    walks = []
    seams = {"alpha": "sa", "beta": "sb"}

    def keys_of(target, mode, workers=None, m=None):
        walks.append(target)
        return us.Keys(target, mode, build, seams, [], system,
                       closures={"front": set(), "alpha": set(), "beta": set()})
    monkeypatch.setattr(us, "checkout_keys", keys_of)
    monkeypatch.setattr(tiers.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0))
    calls = []

    def assemble(target, mode, out_dir, *, fail=(), **kw):
        # capi_split.py build as unit_store.assemble runs it: the planned files removed, each library that passed
        # written with its row (a unit) or its sha256 beside its seams (the front); a failing one left without either
        record_then = json.loads((Path(out_dir) / "build-keys.json").read_text())
        calls.append((kw.get("wanted"), kw.get("keys") is not None, kw.get("generated"), record_then))
        keys = kw["keys"]
        names = keys.names if kw.get("wanted") is None else kw["wanted"]
        us.drop_libraries(out_dir, target, mode, names)
        rows, fronts = us.read_units(Path(out_dir))
        front = us.front_file(target, mode)
        for n in names:
            p = Path(out_dir) / us.library_file(n, target, mode)
            p.write_bytes(b"built " + n.encode())
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if n in failing:  # (the same bytes as a passing build left: only the record tells them apart)
                rows = [r for r in rows if r.get("unit") != n]
                if n == "front" and front in fronts:
                    fronts[front].pop("sha256", None)
                continue
            if n == "front":
                fronts[front] = {"seams": dict(keys.seams), "sha256": sha}
            else:
                rows = [r for r in rows if r.get("unit") != n] + [
                    {"unit": n, "file": p.name, "front": front, "sha256": sha, "seam": keys.seams[n]}]
        us.write_units(Path(out_dir), rows, fronts)
        return 1 if any(n in failing for n in names) else 0
    monkeypatch.setattr(us, "assemble", assemble)
    record = store / "build-keys.json"
    # 1. an empty store: every library planned; beta fails, the front and alpha pass
    failing = {"beta"}
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 1
    assert calls[0][:3] == (None, True, True)  # the keys handed over, the generators not run again
    assert calls[0][3] == {"target": "host", "mode": "identical", "units": {}}  # before the build: nothing planned
    assert json.loads(record.read_text()) == {"target": "host", "mode": "identical", "units": {"alpha": "va"},
                                              "build": {"front": build["front"], "alpha": build["alpha"]}}
    # 2. the same commit again: only beta is built (was: no record after a red build, so all 26 again)
    failing = set()
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 0
    assert calls[1][0] == ["beta"]
    assert json.loads(record.read_text()) == {"target": "host", "mode": "identical",
                                              "units": {"alpha": "va", "beta": "vb"}, "build": build}
    assert (store / "changed-units.txt").read_text().strip() == "beta"
    # the keys were computed once per check (one staging and walk each)
    assert walks == ["host", "host"]
    # 3. a red build that loses its front: only the front is built next (its file is gone), not every unit
    build["front"] = "e" * 64
    failing = {"front"}
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 1
    assert calls[2][0] == ["front"]
    assert json.loads(record.read_text())["build"] == {"alpha": build["alpha"], "beta": build["beta"]}
    failing = set()
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 0 and calls[3][0] == ["front"]
    # 4. units.json lost between jobs, then a red build: the kept units it no longer records leave the record as well
    #    (was: kept by their keys alone, so every later build planned the same refused build again)
    (store / "units.json").unlink()
    build["front"] = "d" * 64
    failing = {"front"}
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 1 and calls[4][0] == ["front"]
    assert json.loads(record.read_text()) == {"target": "host", "mode": "identical", "units": {}}
    failing = set()
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 0 and calls[5][0] is None  # every library again
    # 5. a unit whose seam with the front moved while the front's key held (its closure reaches one more module of the
    #    front's): the front is built with it, never the unit alone beside a front whose record names the old seam
    build["beta"] = "9" * 64
    seams["beta"] = "sb2"
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 0 and calls[6][0] == ["front", "beta"]
    # and a unit whose seam held is built alone
    build["alpha"] = "8" * 64
    assert tiers.cmd_lib(_lib_args(tmp_path, store)) == 0 and calls[7][0] == ["alpha"]


# ---- THE LIBRARY'S CLAIM FROM ITS FIRST SECOND and ONE STAGING OF THE LIBRARY PER JOB (2026-12-15) ----------------

def test_the_library_claims_from_its_first_second_and_reads_the_keys_steps_facts(tmp_path, monkeypatch):
    # box job cpc1c-0004: the check compiles took 191.5 of 202.7 GiB before the library's claim existed, and lib staged
    # and walked the library a second time (194 s before its build)
    import capi_split
    import unit_store as us
    gib = 1048576
    monkeypatch.setenv("MOJOLEARN_COMPILE_JOBS", "1")
    store = tmp_path / "store"
    store.mkdir()
    (store / "peaks.tsv").write_text("unit\tseconds\tpeak_gib\test_gib\trc\nfront\t300\t2.00\t2.0\t0\n"
                                     "alpha\t100\t3.00\t3.0\t0\nbeta\t100\t4.00\t4.0\t0\n")
    args = _lib_args(tmp_path, store)
    # 1. not a box job's unit: no claim; one: every library the store measured, by its peak, at once
    monkeypatch.delenv("SCHED_LEDGER_ENTRY", raising=False)
    assert tiers.early_claim(store, Path(args.unit_keys)) is None
    home = tmp_path / "sched"
    (home / "ledger").mkdir(parents=True)
    monkeypatch.setenv("SCHED_LEDGER_ENTRY", str(home / "ledger" / "job-lib-cpu"))
    claim_file = home / "claim" / "job-lib-cpu"
    early = tiers.early_claim(store, Path(args.unit_keys))
    assert claim_file.read_text().split()[1] == str(9 * gib)
    early.close()
    assert not claim_file.exists()
    # 2. the keys step's facts, read back only for the same column, key environment, C compiler and tree
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (test) 1.0")
    build = {"front": "f" * 64, "alpha": "a" * 64, "beta": "b" * 64}
    seams = {"alpha": "sa", "beta": "sb"}
    facts = tmp_path / "lib-facts.json"
    tiers.write_lib_facts(facts, "host", "identical", build, seams, ROOT)
    assert tiers.read_lib_facts(str(facts), "host", "identical", ROOT) == (build, seams)
    assert tiers.read_lib_facts(str(facts), "metal", "identical", ROOT) is None
    monkeypatch.setenv("MOJOLEARN_PTX_RN_PIN", "0")
    assert tiers.read_lib_facts(str(facts), "host", "identical", ROOT) is None
    monkeypatch.delenv("MOJOLEARN_PTX_RN_PIN")
    assert tiers.read_lib_facts("", "host", "identical", ROOT) is None
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (test) 2.0")      # another C compiler
    assert tiers.read_lib_facts(str(facts), "host", "identical", ROOT) is None
    monkeypatch.setattr(capi_split, "_cc_identity", lambda: "cc (test) 1.0")
    # THE TREE (check_tiers.py LIB_FACTS): another checkout, another commit, another build-written source's bytes, or a
    # commit git cannot name: never used, the full path instead
    doc = json.loads(facts.read_text())
    assert doc["tree"]["commit"] and doc["tree"]["generated"]
    assert tiers.read_lib_facts(str(facts), "host", "identical", tmp_path) is None
    for field, value in (("commit", "0" * 40), ("repo", str(tmp_path)),
                         ("generated", {k: "0" * 64 for k in doc["tree"]["generated"]})):
        other = tmp_path / f"facts-{field}.json"
        other.write_text(json.dumps(dict(doc, tree=dict(doc["tree"], **{field: value}))))
        assert tiers.read_lib_facts(str(other), "host", "identical", ROOT) is None, field
    not_git = tmp_path / "not-a-checkout"
    not_git.mkdir()
    tiers.write_lib_facts(tmp_path / "facts-no-commit.json", "host", "identical", build, seams, not_git)
    assert tiers.read_lib_facts(str(tmp_path / "facts-no-commit.json"), "host", "identical", not_git) is None
    # 3. lib with them: no build-written sources and no staging again; the claim held from the start, narrowed to the
    #    plan while the build runs, gone at the end
    walks, runs, seen = [], [], []
    monkeypatch.setattr(us, "checkout_keys", lambda *a, **k: walks.append(1))
    monkeypatch.setattr(us, "system_fields", lambda environ=None: {"os": {}, "apple": {}, "build_env": {},
                                                                   "stage_env": {}})
    monkeypatch.setattr(capi_split, "target_flags", lambda target, mode: [])
    monkeypatch.setattr(tiers.subprocess, "run", lambda cmd, **kw: runs.append(cmd) or subprocess.CompletedProcess(cmd, 0))

    def assemble(target, mode, out_dir, **kw):
        seen.append((kw.get("wanted"), dict(kw["keys"].build), claim_file.read_text().split()[1]))
        for n in kw["keys"].names if kw.get("wanted") is None else kw["wanted"]:
            (Path(out_dir) / us.library_file(n, target, mode)).write_bytes(b"built " + n.encode())
        return 0
    monkeypatch.setattr(us, "assemble", assemble)
    args.lib_facts = str(facts)
    assert tiers.cmd_lib(args) == 0
    assert seen[0] == (None, build, str(9 * gib)) and walks == [] and runs == []
    assert not claim_file.exists()
    # beta moved (its seam too): the front and beta are built, the claim narrowed to their peaks
    build["beta"], seams["beta"] = "9" * 64, "sb2"
    tiers.write_lib_facts(facts, "host", "identical", build, seams, ROOT)
    assert tiers.cmd_lib(args) == 0
    assert seen[1][0] == ["front", "beta"] and seen[1][2] == str(6 * gib) and walks == [] and runs == []
    # nothing moved: nothing built, no claim left
    assert tiers.cmd_lib(args) == 0 and len(seen) == 2 and not claim_file.exists()
    # no facts (or none for this environment): the sources and one staging, as before
    args.lib_facts = str(tmp_path / "absent.json")
    monkeypatch.setattr(us, "checkout_keys", lambda *a, **k: walks.append(1) or us.Keys("host", "identical", build,
                                                                                        seams, []))
    assert tiers.cmd_lib(args) == 0 and walks == [1] and len(runs) == 1


def test_the_box_job_hands_the_keys_steps_library_facts_to_lib():
    # one file, written by the keys step and read by unit lib-cpu (tools/ops/cpu_box_checks_job.sh)
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert '--lib-facts-out "$EV/lib-facts.json"' in job and '--lib-facts "$EV/lib-facts.json"' in job
    vt = (ROOT / "tools/ops/verdict_table.py").read_text()
    assert '"--lib-facts-out"' in vt and "CT.write_lib_facts(" in vt and "seams_out=seams" in vt


def test_units_since_names_the_units_whose_staged_closure_holds_a_changed_file():
    # lane w590 (tools/ops/capi_split.py header, THE LAPTOP'S PART): the orchestrator compiles exactly these locally
    closures = {"front": {"capi/mojolearn_core_capi.mojo", "core/seam.mojo"},
                "linear": {"x_linear/ops.mojo", "core/seam.mojo"}, "trees": {"methods/doc_parallel_boosting.mojo"}}
    units, why = tiers.changed_units(["src/x_linear/ops.mojo", "docs/x.md", "src/checks/native_tests/a.mojo"], closures)
    assert units == ["linear"] and "reach 1 of 3 units" in why
    # a front overlay file is staged under its original path; a module both reach: both
    units, _ = tiers.changed_units(["src/capi/split/front/core/seam.mojo"], closures)
    assert units == ["front", "linear"]
    # a build step: every unit
    units, why = tiers.changed_units(["tools/ops/capi_build.sh"], closures)
    assert units == ["front", "linear", "trees"] and "every unit" in why
    # nothing of the library
    assert tiers.changed_units(["README.md"], closures)[0] == []
    # audit w590a: a build-written source reaches the units whose closure holds it when one of its inputs changed (a
    # file or a directory of them); a schema JSON and a keyed build step outside LIBRARY_BUILD reach every unit
    closures["trees"].add("core/unicode_printable_generated.mojo")
    generated = {"src/core/unicode_printable_generated.mojo": ("tools/tokenizer", "15.1.0"),
                 "src/formats/framework_tables_data.mojo": ("src/core/schema/adapters/anndata.json",)}
    units, _ = tiers.changed_units(["tools/tokenizer/gen_unicode_printable.py"], closures, generated)
    assert units == ["trees"]
    assert tiers.changed_units(["tools/tokenizerx/a.py"], closures, generated)[0] == []
    units, why = tiers.changed_units(["src/capi/mojolearn_api.json"], closures, generated)
    assert units == ["front", "linear", "trees"] and "every unit" in why
    units, why = tiers.changed_units(["tools/ops/portable_math/portable_math.c"], closures, generated,
                                     ("tools/ops/portable_math/portable_math.c",))
    assert units == ["front", "linear", "trees"] and "every unit" in why
    src = (ROOT / "tools/ops/check_tiers.py").read_text()
    assert '"units": cmd_units' in src
    body = src[src.index("def cmd_units("):src.index("def cmd_since(")]
    # one walk: the library build keys' own (library_facts), never a staging of its own; a step read as its key reads it
    assert "library_facts(m, " in body and "capi_split.stage(" not in body and "capi_split.key_file_bytes(" in body
    split = (ROOT / "tools/ops/capi_split.py").read_text()
    head = split[split.index('"""', 200):split.index("\nimport argparse")]
    # documented as comments (the file is keyed by its code: a docstring edit would rebuild every unit)
    assert "# THE LAPTOP'S PART" in head and "check_tiers.py units --since" in head and "--slot --workers 1" in head

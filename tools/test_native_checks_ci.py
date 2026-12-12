"""Tooling test for tools/ops/native_checks_report.py (list, summary, report) and tools/ops/native_checks_steps.sh.

(The sharding, plan matrix, NOT RUN row and workflow-shape tests went with .github/workflows/native-checks.yml, lane
w13-ci 2026-12-12: the box tiers run the checks.)"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("native_checks_report", ROOT / "tools/ops/native_checks_report.py")
ncr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ncr)


def _write(d: Path, task: str, rc: int, error: str = "", rss: int | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    head = f"task: {task}\nrc: {rc}\nseconds: 10\n" + (f"maxrss_kb: {rss}\n" if rss else "")
    (d / f"{task}.txt").write_text(head + "--- first error ---\n" + error)


def _suites(root: Path, checks: dict[str, tuple[bool, bool]]) -> None:
    nt = root / "src/checks/native_tests"  # the Mojo import root (2026-12-09)
    nt.mkdir(parents=True, exist_ok=True)
    for n, (cpu, gpu) in checks.items():
        cols = " ".join(c for c, on in (("cpu", cpu), ("gpu", gpu)) if on)
        (nt / f"{n}.mojo").write_text(f"# SPDX-License-Identifier: Apache-2.0\n# native-check: {cols}\n")


def test_select_and_list(tmp_path, capsys):
    _suites(tmp_path, {"a_both": (True, True), "b_host": (True, False), "c_device": (False, True)})
    checks = ncr.load_checks(tmp_path)
    assert checks == {"a_both": (True, True), "b_host": (True, False), "c_device": (False, True)}
    assert ncr.column_names(checks, "cpu") == ["a_both", "b_host"]
    assert ncr.column_names(checks, "gpu") == ["a_both", "c_device"]
    assert ncr.select(ncr.column_names(checks, "gpu"), "c_%,zzz") == ["c_device"]
    assert ncr.main(["list", "--root", str(tmp_path), "--column", "cpu", "--filter", "b_*"]) == 0
    assert capsys.readouterr().out.split() == ["b_host"]


def test_repo_checks_are_testsuite_files():
    # lane ts-build (2026-11-22): every check is a TestSuite file; the registry, its runner and the two mains are gone
    checks = ncr.load_checks(ROOT)
    assert len(ncr.column_names(checks, "cpu")) > 0
    assert len(ncr.column_names(checks, "gpu")) > 0
    assert checks == ncr.testsuite_checks(ROOT)
    nt = ROOT / "src/checks/native_tests"
    for gone in ("registry", "runner", "run_cpu", "run_gpu", "testsuite_serial"):
        assert not (nt / f"{gone}.mojo").exists(), f"{gone}.mojo"
    with_register = [p.name for d in (nt, ROOT / "src/checks") for p in d.glob("*.mojo")
                     if "def register() -> Check:" in p.read_text()]
    assert with_register == []


def test_the_c_layers_own_checks_are_cpu_checks_in_the_release_set():
    # lane w13-ci: core9_check lost the pure string cases of capi_error_classed when it was linked (only src/capi may
    # import capi); they are a check of src/capi/tests, listed like every check, so the release tier runs it
    paths = ncr.testsuite_paths(ROOT)
    assert paths["capi_error_check"] == ("src/capi/tests/capi_error_check.mojo", (True, False))
    assert "capi_error_check" in ncr.column_names(ncr.load_checks(ROOT), "cpu")
    text = (ROOT / "src/capi/tests/capi_error_check.mojo").read_text()
    for case in ('String("")', '"ValueError:no space"', '"CausalLM: state arithmetic profile differs"'):
        assert case in text, case
    assert "from capi.capi_error import" in text and "mojo_api" not in text   # core-compiled, never linked


def test_pixi_has_two_column_tasks_and_no_per_check_tasks():
    import tomllib

    tasks = tomllib.loads((ROOT / "pixi.toml").read_text())["tasks"]
    assert tasks["check-native-cpu"] == "bash tools/ops/native_testsuite.sh one cpu"
    assert tasks["check-native-gpu"] == "bash tools/ops/native_testsuite.sh one gpu"
    names = ncr.load_checks(ROOT)
    per_check = [t for t in tasks if t.startswith("check-native-") and t.endswith(("-cpu", "-gpu"))
                 and t.removeprefix("check-native-")[:-4].replace("-", "_") in names]
    assert per_check == []


def test_list_by_column_filter_file_and_nothing_when_none_match(tmp_path, capsys):
    # the steps script's plan writes planned.txt from `list`; the box job tests it with `-s`, so no match is an empty
    # file, never one blank line
    _suites(tmp_path, {f"t{i}": (True, i % 2 == 0) for i in range(6)})
    assert ncr.main(["list", "--root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.split() == [f"t{i}" for i in range(6)]
    assert ncr.main(["list", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert capsys.readouterr().out.split() == ["t0", "t2", "t4"]
    sel = tmp_path / "sel.txt"
    sel.write_text("t1\nt4\nzz\n")
    assert ncr.main(["list", "--root", str(tmp_path), "--filter-file", str(sel)]) == 0
    assert capsys.readouterr().out.split() == ["t1", "t4"]
    assert ncr.main(["list", "--root", str(tmp_path), "--filter", "zz*"]) == 0
    assert capsys.readouterr().out == ""
    assert not hasattr(ncr, "shard") and not hasattr(ncr, "matrix")


def test_testsuite_files_are_checks_by_their_marker(tmp_path, capsys):
    nt = tmp_path / "src/checks/native_tests"
    nt.mkdir(parents=True)
    (nt / "ts_both.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu gpu\ndef main(): pass\n")
    (nt / "ts_host.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n")
    (nt / "helper.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check is not on this line\n")
    (nt / "late.mojo").write_text("# SPDX\n\n# native-check: cpu\n")  # only the second line marks a check
    checks = ncr.load_checks(tmp_path)
    assert checks == {"ts_both": (True, True), "ts_host": (True, False)}
    assert ncr.main(["testsuite", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert capsys.readouterr().out.split() == ["ts_both", "src/checks/native_tests/ts_both.mojo"]


def test_testsuite_files_at_the_top_of_checks(tmp_path, capsys):
    # lane ts-b9 (2026-11-22): the standalone checks at the top of checks/ are TestSuite files in place
    (tmp_path / "src/checks/native_tests").mkdir(parents=True)
    (tmp_path / "src/checks/top_gpu.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: gpu\n")
    assert ncr.load_checks(tmp_path) == {"top_gpu": (False, True)}
    assert ncr.main(["testsuite", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert capsys.readouterr().out.split() == ["top_gpu", "src/checks/top_gpu.mojo"]
    (tmp_path / "src/checks/native_tests/top_gpu.mojo").write_text("# SPDX\n# native-check: cpu\n")
    try:
        ncr.load_checks(tmp_path)
        raise AssertionError("one name as a TestSuite file in two directories was accepted")
    except ValueError as e:
        assert "both" in str(e)


def test_result_writer_reads_the_testsuite_summary_and_a_crash(tmp_path):
    log = tmp_path / "t.log"
    log.write_text("Running 3 tests for x.mojo\n    PASS [ 0.001 ] test_a\n    FAIL [ 0.010 ] test_b\n"
                   "      At x.mojo:13:17: AssertionError: `left == right` comparison failed:\n"
                   "--------\nSummary [ 0.010 ] 3 tests run: 1 passed , 1 failed , 1 skipped \n")
    out = tmp_path / "results"
    assert ncr.main(["result", "ts", "--log", str(log), "--rc", "1", "--seconds", "2", "--out-dir", str(out)]) == 0
    r = ncr.parse_result(out / "ts.txt")
    assert (r["cases"], r["failed_cases"], r["skipped"]) == (3, 1, 1)
    assert r["first_error"].startswith("FAIL [ 0.010 ] test_b")
    clog = tmp_path / "c.log"
    clog.write_text("Stack dump without symbol names\n--- crash localisation ---\nalone test_a rc=0: PASS\n"
                    "CRASHED test_segv rc=139 (alone, no summary)\n")
    assert ncr.main(["result", "tc", "--log", str(clog), "--rc", "139", "--seconds", "2", "--out-dir", str(out)]) == 0
    c = ncr.parse_result(out / "tc.txt")
    assert c["cases"] is None and c["rc"] == 139 and c["first_error"].startswith("CRASHED test_segv")


def test_result_writer_reads_a_compile_error(tmp_path):
    out = tmp_path / "results"
    blog = tmp_path / "b.log"
    blog.write_text("x\ncheck.mojo:4:5: error: 'case' cannot be used as a function name\n")
    assert ncr.main(["result", "build-cpu", "--log", str(blog), "--rc", "1", "--seconds", "9", "--out-dir", str(out),
                     "--maxrss-kb", "2048"]) == 0
    b = ncr.parse_result(out / "build-cpu.txt")
    assert b["cases"] is None and b["maxrss_kb"] == 2048 and "error: 'case'" in b["first_error"]


def test_summary_counts_failures_and_missing(tmp_path):
    res = tmp_path / "results"
    _write(res, "check-native-ok-cpu", 0)
    _write(res, "check-native-bad-cpu", 1, "x.mojo:3:5: error: use of unknown declaration 'foo'\n")
    _write(res, "check-native-slow-cpu", 124, "")
    planned = ["check-native-ok-cpu", "check-native-bad-cpu", "check-native-slow-cpu", "check-native-gone-cpu"]
    text, n_bad = ncr.summarize(ncr.read_results(tmp_path), planned, ["host: test"])
    assert n_bad == 3
    assert "checks: 4  passed: 1  failed: 2  missing: 1" in text
    assert "| check-native-gone-cpu | MISSING |" in text
    assert "error: use of unknown declaration 'foo'" in text
    assert "TIMEOUT" in text and "- host: test" in text
    # failures come first in the table
    rows = [ln for ln in text.splitlines() if ln.startswith("| check-native-")]
    assert rows[-2].startswith("| check-native-ok-cpu") and rows[-1].startswith("| check-native-gone-cpu")


def test_a_linked_check_without_a_library_is_red(tmp_path):
    """Every runner of the checks has or builds the column's library, so a linked check with none to link is a red
    row (native_testsuite.sh no_library_row), never a NOT RUN row (that kind went with the GitHub workflow)."""
    res = tmp_path / "results"
    _write(res, "ok", 0)
    log = tmp_path / "l.log"
    log.write_text("testsuite link: no libmojolearn_core in build/capi\n")
    assert ncr.main(["result", "linked", "--log", str(log), "--rc", "2", "--seconds", "0", "--out-dir", str(res)]) == 0
    assert ncr.failed(ncr.parse_result(res / "linked.txt"))
    text, n_bad = ncr.summarize(ncr.read_results(tmp_path), ["ok", "linked"])
    assert n_bad == 1 and "checks: 2  passed: 1  failed: 1  missing: 0  reused: 0" in text
    ts = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "NC_LINK_NO_LIBRARY:-" not in ts and "--not-run" not in ts


def test_summary_command_exit_status(tmp_path):
    res = tmp_path / "results"
    _write(res, "a", 0, rss=2048)
    out = tmp_path / "SUMMARY.md"
    assert ncr.main(["summary", str(res), "--out", str(out)]) == 0
    _write(res, "b", 1, "error: boom\n")
    assert ncr.main(["summary", str(res), "--out", str(out)]) == 1
    assert ncr.parse_result(res / "a.txt")["maxrss_kb"] == 2048


def test_report_groups_by_normalized_first_error(tmp_path):
    res = tmp_path / "results"
    _write(res, "t1", 1, "ctx\na/x.mojo:10:3: error: no matching function in call to 'f'\nmore\n")
    _write(res, "t2", 1, "b/y.mojo:99:1: error: no matching function in call to 'f'\n")
    _write(res, "t3", 1, "z.mojo:1:1: error: cannot implicitly convert 'Int' value\n")
    _write(res, "t4", 0)
    text = ncr.report(ncr.read_results(tmp_path))
    assert text.startswith("3 of 4 checks failed, 2 distinct first errors")
    first_group = text.split("## ")[1]
    assert first_group.startswith("2 x <loc>: error: no matching function in call to 'f'")
    assert "t1" in first_group and "t2" in first_group and "t3" not in first_group
    assert ncr.report(ncr.read_results(tmp_path / "missing")) == "all 0 checks passed\n"


def test_steps_script_shape():
    # the step bodies the CPU box runs (tools/ops/cpu_box_checks_job.sh; lane fx-cpu-box-checks, 2026-11-19); the GitHub
    # workflow that also ran them is gone, and so is what existed only for it (lane w13-ci, 2026-12-12)
    assert not (ROOT / ".github/workflows/native-checks.yml").exists()
    steps_sh = (ROOT / "tools/ops/native_checks_steps.sh").read_text()
    body = lambda name: steps_sh[steps_sh.index(f"step_{name}() {{"):].split("\n}\n", 1)[0]
    for gone in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "plan.json", "matrix=", ".wf/"):
        assert gone not in body("plan") + body("summary") + body("shard"), gone
    plan = body("plan")
    assert "native_checks_report.py list" in plan and "> planned.txt" in plan and "merged_bindings" not in plan
    assert "step_parse_group" not in steps_sh and "step_verdict" not in steps_sh
    build = body("build")
    # the column's TestSuite group programs (lane ts-build): their defines and target come from native_testsuite.sh
    assert 'native_testsuite.sh build "$IN_COLUMN"' in build and "native_checks_report.py result" in build
    ts = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "MOJOLEARN_COLUMN_CPU=1" in ts and "--target-cpu x86-64-v3" in ts and "fixture_packs.py unpack" in ts
    run = body("shard")
    assert "set +e" in run and 'native_testsuite.sh run "$IN_COLUMN"' in run
    assert "mojo build" not in run and "mojo run" not in run  # the shards never compile


def test_gpu_job_uses_every_core_unless_memory_says_fewer(tmp_path):
    # lane fx-pod-job (2026-11-18): K was cores/4 with no memory reason (3.6 of 14 cores busy), and the summary's
    # "K memory alone allows" divided by the build's 43 GB peak RSS (results/build-gpu.txt), not a check's 1.64 GB
    import re
    import subprocess
    text = (ROOT / "tools/ops/native_checks_gpu_job.sh").read_text()
    assert "cores / 4" not in text
    m = re.search(r"^check_kb=.*\n^bymem=.*\n^K=.*\n", text, re.M)
    assert m, "the K block"
    for mem_kb, cores, want in ((179 * 1048576, 14, 14), (8 * 1048576, 14, 3), (1048576, 14, 1)):
        script = f"mem_kb={mem_kb}; cores={cores}\n{m.group(0)}[ \"$K\" -lt 1 ] && K=1\necho K=$K\n"
        got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
        assert got.stdout.strip() == f"K={want}", (mem_kb, cores, got.stdout, got.stderr)
    peak = text[text.index("checkfiles=()"):text.index("busy=$(busy_of")]
    res = tmp_path / "res"
    _write(res / "results", "build-gpu", 0, rss=44141068)
    _write(res / "results", "hist2_check", 0, rss=1600000)
    _write(res / "results", "gbdt_resident_ns_predict", 0, rss=1719664)
    got = subprocess.run(["bash", "-c", f"RES={res}\n{peak}\necho $peak_kb"], capture_output=True, text=True, timeout=30)
    assert got.stdout.strip() == "1719664", got.stdout + got.stderr     # the largest check, never the build
    assert 'busy_sampler "$RES/busy_cores_build.txt"' in text and "BUSY build:" in text


def test_gpu_job_keeps_results_not_binaries():
    # 2026-11-21: the nvc-measure job persisted a 144 MB bin/run_gpu to R2. The binaries are built outside the results
    # dir (box_persist_run.sh tars only $RES); since lane ts-build they are the TestSuite group programs
    text = (ROOT / "tools/ops/native_checks_gpu_job.sh").read_text()
    assert "$RES/bin" not in text
    assert 'BIN_DIR=${NC_BIN_DIR:-$RES.work/bin}' in text and "run_gpu.mojo" not in text
    assert 'native_testsuite.sh build gpu "$BIN_DIR" "$RES"' in text
    assert '--one {} "$RES" "$BIN_DIR"' in text and 'native_testsuite.sh run gpu "$BIN_DIR" "$RES" "$name"' in text
    row = text.index('native_checks_report.py result build-gpu --log "$RES/logs/build-gpu.log"')
    assert text.index('native_testsuite.sh build gpu') < row

# TOMBSTONE (lane build-reuse-1, 2026-11-26): the two tests of tools/prebuild_check.py's host-parse job reading
# (parse_group_jobs, host_parse_jobs) went with that part; the build's legs compile every group it parsed.


def _groups_module():
    spec = importlib.util.spec_from_file_location("native_testsuite_groups", ROOT / "tools/ops/native_testsuite_groups.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def test_grouped_build_copy_lists_tests_by_name_and_keeps_listed_mains():
    # lane ts-build, 2026-11-22: discovery from an imported module's main() saw 0 tests, so a member copy lists them
    g = _groups_module()
    src = ("# x\nfrom std.testing import TestSuite\nfrom m.h import helper, test_shared\n\ndef test_b() raises:\n"
           "    pass\n\ndef _x():\n    pass\n\ndef test_a() raises:\n    pass\n\ndef main() raises:\n"
           "    TestSuite.discover_tests[__functions_in_module()]().run()\n")
    out, why = g.copy_source(src)
    assert why == "" and "__functions_in_module" not in out
    assert out.index("suite.test[test_shared]()") < out.index("suite.test[test_b]()") < out.index("suite.test[test_a]()")
    listed = "def test_a() raises:\n    pass\n\ndef main() raises:\n    var suite = TestSuite()\n    suite.test[test_a]()\n    suite^.run()\n"
    assert g.copy_source(listed) == (listed, "")
    assert g.copy_source("def test_a() raises:\n    pass\n")[0] is None


def test_unit_groups_are_one_per_unit_named_after_it_and_deterministic():
    # lane w9-test-tiers (Andrew 2026-12-12): the check groups line up exactly with the library units
    g = _groups_module()
    unit_of = {"km_a": "cluster", "km_b": "cluster", "lin_a": "linear", "core_x": "shared"}
    a = g.unit_groups(list(unit_of), unit_of)
    assert a == {"cluster": ["km_a", "km_b"], "linear": ["lin_a"], "shared": ["core_x"]}
    assert a == g.unit_groups(list(reversed(list(unit_of))), unit_of)
    assert g.unit_groups(["orphan"], {}) == {"shared": ["orphan"]}


_DISCOVER_MAIN = ("from std.testing import TestSuite\n{imports}\ndef test_a() raises:\n    pass\n\ndef main() raises:\n"
                  "    TestSuite.discover_tests[__functions_in_module()]().run()\n")


def _unit_repo(root: Path) -> Path:
    """A tree with two library units (alpha owned by unit `a`, beta by unit `b`) and checks importing them."""
    (root / "tools/ops").mkdir(parents=True)
    (root / "tools/ops/capi_units.json").write_text(json.dumps({"units": [
        {"unit": "a", "root": "capi/split/unit_a.mojo", "member_rows": ["alpha/rows.mojo"], "function_rows": []},
        {"unit": "b", "root": "capi/split/unit_b.mojo", "member_rows": ["beta/rows.mojo"], "function_rows": []}]}))
    for d in ("alpha", "beta", "capi/split", "checks/native_tests"):
        (root / "src" / d).mkdir(parents=True, exist_ok=True)
    for d in ("alpha", "beta", "checks", "checks/native_tests"):
        (root / "src" / d / "__init__.mojo").write_text("")
    (root / "src/alpha/rows.mojo").write_text("def fa() -> Int:\n    return 1\n")
    (root / "src/beta/rows.mojo").write_text("def fb() -> Int:\n    return 2\n")
    (root / "src/capi/split/unit_a.mojo").write_text("from alpha.rows import fa\n")
    (root / "src/capi/split/unit_b.mojo").write_text("from beta.rows import fb\n")
    lines = []
    for name, imp in (("alpha_one", "from alpha.rows import fa"), ("alpha_two", "from alpha.rows import fa"),
                      ("beta_one", "from beta.rows import fb"), ("plain_one", "")):
        rel = f"src/checks/native_tests/{name}.mojo"
        (root / rel).write_text("# x\n# native-check: cpu\n" + _DISCOVER_MAIN.format(imports=imp))
        lines.append(f"{name} {rel}\n")
    (root / "all.txt").write_text("".join(lines))
    return root


def _plan(repo: Path, gen: Path, select: str = "", env=None) -> list[str]:
    args = [sys.executable, str(ROOT / "tools/ops/native_testsuite_groups.py"), "plan", "--column", "cpu",
            "--list", str(repo / "all.txt"), "--repo", str(repo), "--gen", str(gen)]
    if select:
        args += ["--select", select]
    subprocess.run(args, check=True, capture_output=True, env=env)
    return (gen / "plan.txt").read_text().splitlines()


def test_group_plan_follows_the_units_and_not_the_machine(tmp_path, monkeypatch):
    repo = _unit_repo(tmp_path / "repo")
    plans = []
    for cores in ("4", "32"):
        env = dict(os.environ, MOJOLEARN_ALLOC_CORES=cores, NC_TS_JOBS=cores)
        plans.append(_plan(repo, tmp_path / f"gen{cores}", env=env))
    assert plans[0] == plans[1]
    groups = {ln.split()[1]: ln.split()[2:] for ln in plans[0] if ln.startswith("group ")}
    assert groups == {"a": ["alpha_one", "alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}
    assert all(any(ln.startswith(f"why {g} ") and "core-compiled" in ln for ln in plans[0]) for g in groups)


def test_group_plan_builds_only_groups_with_a_selected_member_and_keeps_their_members(tmp_path):
    repo = _unit_repo(tmp_path / "repo")
    full = _plan(repo, tmp_path / "full")
    (tmp_path / "sel.txt").write_text("beta_one src/checks/native_tests/beta_one.mojo\n")
    part = _plan(repo, tmp_path / "part", select=str(tmp_path / "sel.txt"))
    assert [ln for ln in part if ln.startswith("group ")] == ["group b beta_one"]
    assert sorted(ln.split()[1] for ln in part if ln.startswith("idle ")) == ["a", "shared"]
    # the built group's driver is byte for byte the one a full plan writes: its program key does not move
    assert (tmp_path / "part/ts_group_b.mojo").read_bytes() == (tmp_path / "full/ts_group_b.mojo").read_bytes()
    assert not (tmp_path / "part/ts_group_a.mojo").exists()
    assert "group b beta_one" in full

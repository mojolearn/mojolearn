"""Tooling test for tools/ops/native_checks_report.py (list, summary, report) and tools/ops/native_checks_steps.sh.

(The sharding, plan matrix, NOT RUN row and workflow-shape tests went with .github/workflows/native-checks.yml, lane
w13-ci 2026-12-12: the box tiers run the checks.)"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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
    assert checks == {"a_both": (True, True, False), "b_host": (True, False, False), "c_device": (False, True, False)}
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
    assert paths["capi_error_check"] == ("src/capi/tests/capi_error_check.mojo", (True, False, False))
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
    assert checks == {"ts_both": (True, True, False), "ts_host": (True, False, False)}
    assert ncr.main(["testsuite", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert capsys.readouterr().out.split() == ["ts_both", "src/checks/native_tests/ts_both.mojo"]


def test_an_apple_only_check_is_listed_not_run_on_the_cpu_and_gpu_columns(tmp_path, capsys):
    # lane w48-finish: `# native-check: apple` is a check no runner plans; it is in neither column's list and is named by
    # `elsewhere` and as a NOT RUN ON THIS COLUMN row of the summary (never failed, never passed, never invisible)
    _suites(tmp_path, {"a_both": (True, True)})
    (tmp_path / "src/checks/native_tests/m_apple.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n"
                                                                   "# native-check: apple\n")
    checks = ncr.load_checks(tmp_path)
    assert checks["m_apple"] == (False, False, True)
    assert ncr.column_names(checks, "cpu") == ncr.column_names(checks, "gpu") == ["a_both"]
    assert ncr.other_columns(checks, "cpu") == ncr.other_columns(checks, "gpu") == {"m_apple": "apple"}
    assert ncr.main(["elsewhere", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert "1 checks not run on this column" in capsys.readouterr().out
    res = tmp_path / "results"
    _write(res, "a_both", 0)
    out = tmp_path / "SUMMARY.md"
    assert ncr.main(["summary", str(res), "--root", str(tmp_path), "--column", "cpu", "--out", str(out)]) == 0
    text = out.read_text()
    assert "not run on this column: 1" in text and "| m_apple | NOT RUN ON THIS COLUMN |" in text
    assert "checks: 1  passed: 1  failed: 0  missing: 0" in text
    # the repository's one Apple-only gate is such a check, and its family file is no longer a main()
    repo = ncr.load_checks(ROOT)
    assert repo["gemm_int8_apple_chunk"] == (False, False, True)
    assert "def main(" not in (ROOT / "src/gemm/checks/gemm_int8_apple_chunk_check.mojo").read_text()


def test_the_release_word_marks_a_release_check_and_is_no_column(tmp_path, capsys):
    # 2026-12-15: `release` beside the columns marks a check that only the release tier runs (check_tiers.py select);
    # it changes no column flag, so both column lists still hold it (the device job runs only at the release)
    nt = tmp_path / "src/checks/native_tests"
    nt.mkdir(parents=True)
    (nt / "plain.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu gpu\n")
    (nt / "heavy.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu gpu release\n")
    checks = ncr.load_checks(tmp_path)
    assert checks == {"plain": (True, True, False), "heavy": (True, True, False)}
    assert ncr.release_only(tmp_path) == {"heavy"}
    assert ncr.main(["list", "--root", str(tmp_path), "--column", "gpu"]) == 0
    assert capsys.readouterr().out.split() == ["heavy", "plain"]
    # the repository's release checks carry it (lane w507: the multi-GPU check is no release check; its one-GPU part is
    # the core verify's multi-driver check, its two-vendor part the one-time test tools/ops/cross_vendor_once.sh)
    assert {"release_tree_import_check", "release_byte_lm_check",
            "release_pretrained_check", "release_hf_tokenizers_check"} <= ncr.release_only(ROOT)
    assert "release_multi_gpu_check" not in ncr.release_only(ROOT)


def test_testsuite_files_at_the_top_of_checks(tmp_path, capsys):
    # lane ts-b9 (2026-11-22): the standalone checks at the top of checks/ are TestSuite files in place
    (tmp_path / "src/checks/native_tests").mkdir(parents=True)
    (tmp_path / "src/checks/top_gpu.mojo").write_text("# SPDX-License-Identifier: Apache-2.0\n# native-check: gpu\n")
    assert ncr.load_checks(tmp_path) == {"top_gpu": (False, True, False)}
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
    # the failing test's first message line, not the bare FAIL line (lane w503: native_checks_report.fail_line)
    assert r["first_error"] == "FAIL test_b: At x.mojo:13:17: AssertionError: `left == right` comparison failed:"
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


def test_an_assertion_the_build_cannot_make_is_named_on_a_passing_row(tmp_path):
    """Audit w72a-w25: a check that prints `NOT ASSERTED on this build` keeps that line in its result and SUMMARY.md
    names it on its row and in a note: a pass never reads as the whole proof. A check that printed nothing so carries
    no such note. (w25_pipeline, which printed it for its hand-off counters in the unit front, asserts them in every
    form since lane w80-handoff-count and prints no such line.)"""
    w25 = (ROOT / "src/checks/native_tests/w25_pipeline.mojo").read_text()
    assert ncr.NOT_ASSERTED not in w25
    out = tmp_path / "results"
    log = tmp_path / "w.log"
    log.write_text("w25 pipeline: NO-DOWNLOAD ASSERTION NOT ASSERTED on this build: the fits ran in built units\n"
                   "Summary [ 0.010 ] 2 tests run: 2 passed , 0 failed , 0 skipped \n")
    assert ncr.main(["result", "w25", "--log", str(log), "--rc", "0", "--seconds", "2", "--out-dir", str(out)]) == 0
    plain = tmp_path / "p.log"
    plain.write_text("Summary [ 0.010 ] 1 tests run: 1 passed , 0 failed , 0 skipped \n")
    assert ncr.main(["result", "plain", "--log", str(plain), "--rc", "0", "--seconds", "1", "--out-dir", str(out)]) == 0
    rows = {r["task"]: r for r in ncr.read_results(tmp_path)}
    assert rows["w25"]["not_asserted"].startswith("w25 pipeline: NO-DOWNLOAD ASSERTION NOT ASSERTED on this build")
    assert rows["plain"]["not_asserted"] == "" and not ncr.failed(rows["w25"])
    text, n_bad = ncr.summarize(list(rows.values()), ["w25", "plain"])
    assert n_bad == 0 and "checks: 2  passed: 2  failed: 0" in text
    assert "- NOT ASSERTED: 1 checks skipped an assertion this build cannot make (named on their rows): w25" in text
    row = next(ln for ln in text.splitlines() if ln.startswith("| w25 |"))
    assert "NOT ASSERTED on this build" in row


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


def test_a_full_disk_is_a_named_not_run_row_never_a_check_failure(tmp_path):
    """Job cpc1-0101: ten checks stopped on the box's full disk (the compiler's filesystem cache). Such a row is DISK:
    counted not run (with the missing), named in a note, never failed, and never written to the evidence table, so the
    next job runs it again; the summary stays non-zero (it is not green)."""
    res = tmp_path / "results"
    _write(res, "ok", 0)
    _write(res, "full", 1, "/x/.pixi/envs/default/bin/mojo: error: cannot write to file to filesystem cache since "
                           "available space(271814656) is not enough to write 464238908 bytes\n")
    _write(res, "bad", 1, "x.mojo:3:5: error: use of unknown declaration 'foo'\n")
    rows = {r["task"]: r for r in ncr.read_results(tmp_path)}
    assert ncr.disk_full(rows["full"]) and not ncr.failed(rows["full"])
    assert ncr.failed(rows["bad"]) and not ncr.disk_full(rows["bad"]) and not ncr.disk_full(rows["ok"])
    text, n_bad = ncr.summarize(list(rows.values()), ["ok", "full", "bad"])
    assert n_bad == 2 and "checks: 3  passed: 1  failed: 1  missing: 1  reused: 0" in text
    assert "- DISK: 1 checks stopped on the machine's full disk" in text and "| full | 1 |" in text
    assert "DISK FULL (not run)" in text
    report = ncr.report(list(rows.values()))
    assert report.startswith("DISK: 1 checks") and "1 of 3 checks failed" in report
    vt = (ROOT / "tools/ops/verdict_table.py").read_text()
    assert "if ncr.machine_stopped(r):" in vt
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert "share/max/cache" in job and "grep -m 1 '^- DISK: '" in job


def test_a_compile_killed_for_memory_twice_is_a_named_not_run_row_never_a_check_failure(tmp_path):
    # audit of the per-member peaks (2026-12-15): a member's reservation is the smallest of its programs' peaks, so a
    # compile can outgrow it; the out-of-memory killer's SIGKILL says nothing about the check. compile_unit writes the
    # line (tools/ops/native_testsuite.sh); such a row is OUT OF MEMORY like a DISK row: not run, named, never failed,
    # never in the evidence table (verdict_table.py machine_stopped), and the summary stays non-zero
    res = tmp_path / "results"
    _write(res, "ok", 0)
    _write(res, "oom", 137, "OUT OF MEMORY: error: the compile was killed (rc 137, SIGKILL: the out-of-memory killer; "
                            "single oom, its second attempt)\n")
    _write(res, "bad", 1, "x.mojo:3:5: error: use of unknown declaration 'foo'\n")
    rows = {r["task"]: r for r in ncr.read_results(tmp_path)}
    assert ncr.out_of_memory(rows["oom"]) and ncr.machine_stopped(rows["oom"]) and not ncr.failed(rows["oom"])
    assert ncr.failed(rows["bad"]) and not ncr.machine_stopped(rows["bad"]) and not ncr.machine_stopped(rows["ok"])
    text, n_bad = ncr.summarize(list(rows.values()), ["ok", "oom", "bad"])
    assert n_bad == 2 and "checks: 3  passed: 1  failed: 1  missing: 1  reused: 0" in text
    assert "- OUT OF MEMORY: 1 checks whose compile" in text and "OUT OF MEMORY (not run)" in text
    report = ncr.report(list(rows.values()))
    assert report.startswith("OUT OF MEMORY: 1 checks") and "1 of 3 checks failed" in report
    # the line compile_unit appends is the one the report reads, and a single's first kill writes no row
    unit = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    unit = unit[unit.index("compile_unit() {"):unit.index("export -f compile_unit")]
    assert 'echo "OUT OF MEMORY: error: the compile was killed' in unit and "killed for memory" in unit
    assert '[ "$kind" = single ] && { [ -z "$killed" ] || [ -n "$last" ]; }' in unit
    assert "grep -m 1 '^- OUT OF MEMORY: '" in (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()


def test_a_single_killed_for_memory_is_compiled_once_more_at_twice_its_reservation(tmp_path):
    # tools/ops/native_testsuite_groups.py compile: the first kill of a single is queued again at OOM_RETRY_FACTOR x its
    # reservation with `last` (compile_unit then writes its row whatever happens); a second kill is not retried again;
    # a check that failed to compile for its own reasons is never retried
    g = _groups_module()
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "plan.txt").write_text("single s x\nsingle t x\nsingle u x\nest s 100 1000\nest t 90 1000\nest u 80 1000\n")
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    stub = ('compile_unit() { echo "unit $1 $2 [$3]" >> "$SEEN"; '
            'case "$2" in s) [ -n "$3" ] && rc=0 || rc=137 ;; t) rc=137 ;; *) rc=1 ;; esac; '
            'k=""; [ $rc -eq 137 ] && k=" killed for memory"; echo "testsuite build $1 $2 rc=$rc 1s$k"; }; '
            'export -f compile_unit; ')
    run = f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 1 --workers 1 --report-seconds 60'
    out = subprocess.run(["bash", "-c", stub + run], check=True, capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "SEEN": str(tmp_path / "seen.txt")}).stdout
    seen = (tmp_path / "seen.txt").read_text().splitlines()
    # one worker, longest first: the retry keeps its estimate, so it is the next unit taken
    assert seen == ["unit single s []", "unit single s [last]", "unit single t []", "unit single t [last]",
                    "unit single u []"], seen
    assert out.count("was killed for memory at 0.0 GiB reserved; compiled once more at 0.0 GiB") == 2
    assert g.OOM_RETRY_FACTOR > 1 and 0 < g.CHECK_COMPILE_OOM_SCORE_ADJ <= 1000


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


def test_a_failing_tests_first_message_line_is_its_first_error_and_its_report_group(tmp_path):
    # 0.9.1's fast gate (gate-nvidia at 26f7ee572c): the rows read `FAIL [ 100.213 ] test_spectral_components` in the
    # report; the bound and the measured value were only in the result file
    res = tmp_path / "results"
    _write(res, "umap", 1, "    PASS [ 18.972 ] test_optimizer_controls\n    FAIL [ 100.213 ] test_spectral_components\n"
                           "      spectral components: residual 0.00026 above the bound 0.00021\n--------\n"
                           "Summary [ 9812.290 ] 4 tests run: 3 passed , 1 failed , 0 skipped \n")
    _write(res, "ctr", 1, "Unhandled exception caught during execution: \nRunning 1 tests for x.mojo \n"
                          "    FAIL [ 4599.770 ] test_run_checks\n      trees differ: device 'tree 4 depth 3', host 'tree 4 depth 4'\n"
                          "--------\n")
    _write(res, "bare", 1, "    FAIL [ 0.1 ] test_x\n--------\nSummary [ 0.1 ] 1 tests run: 0 passed , 1 failed , 0 skipped \n")
    got = {r["task"]: r["first_error"] for r in ncr.read_results(tmp_path)}
    assert got == {"umap": "FAIL test_spectral_components: spectral components: residual 0.00026 above the bound 0.00021",
                   "ctr": "FAIL test_run_checks: trees differ: device 'tree 4 depth 3', host 'tree 4 depth 4'",
                   "bare": "FAIL [ 0.1 ] test_x"}
    text = ncr.report(ncr.read_results(tmp_path))
    assert "## 1 x FAIL test_spectral_components: spectral components: residual N.N above the bound N.N" in text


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
    # the column flags are the library build's own (capi_build.sh --print-flags: one source), never a copy in this script
    build = (ROOT / "tools/ops/capi_build.sh").read_text()
    assert "capi_build.sh" in ts and "--print-flags" in ts and "MOJOLEARN_COLUMN_CPU=1" in build
    assert "fixture_packs.py unpack" in ts
    assert "--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3}" in build  # the host pin, in the one place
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
    # the host's share of K: the two memory lines and the min with the cores (the device's share of K, lane w492,
    # sits between them in the script and is not exercised here: this test has no GPU)
    parts = [re.search(pat, text, re.M) for pat in (r"^check_kb=.*\n^bymem=.*\n", r"^K=\$\(\( bymem < cores .*\n")]
    assert all(parts), "the K block"

    class m:  # noqa: N801  (the old name, read below)
        group = staticmethod(lambda _n: "".join(x.group(0) for x in parts))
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


def test_gpu_job_runs_its_own_tree_and_refuses_a_missing_given_library(tmp_path):
    """Lane w507 (two first-run failures of 2026-12-19): the device job defaulted to /root/mojolearn-measure (another
    lane's tree), and its linked checks found no library in the tree's build/capi (each a red row). Now the tree is the
    script's own unless NC_TREE names one, and a job that names the candidate's library (NC_TS_LIB_COMMIT) without its
    directory, or builds none (NC_LINK_BUILD_LIB=0) where none is, stops at setup with words (exit 2)."""
    import subprocess
    text = (ROOT / "tools/ops/native_checks_gpu_job.sh").read_text()
    assert "/root/mojolearn-measure" not in text.split("TREE=${NC_TREE", 1)[1].split("\n", 1)[0]
    assert 'TREE=${NC_TREE:-$(cd "$(dirname "$SELF")/../.." && pwd)}' in text
    block = text[text.index("# A GIVEN LIBRARY IS THERE"):text.index('[ "${NC_MODE:-identical}" != fast ] || COLUMN=')]
    lib = tmp_path / "lib"
    lib.mkdir()

    def run(env):
        script = "say() { echo \"$*\"; }\n" + block + "echo setup-ok\n"
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30,
                              env=dict({"PATH": "/usr/bin:/bin"}, **env))
    r = run({"NC_TS_LIB_COMMIT": "a" * 40, "NC_LINK_BUILD_LIB": "0", "LIBDIR": str(lib), "LIBFRONT": "libx.so"})
    assert r.returncode == 2 and "MOJOLEARN_LIB_DIR names no directory" in r.stdout
    r = run({"MOJOLEARN_LIB_DIR": str(lib), "NC_LINK_BUILD_LIB": "0", "LIBDIR": str(lib), "LIBFRONT": "libx.so"})
    assert r.returncode == 2 and "NC_LINK_BUILD_LIB=0 builds none" in r.stdout
    (lib / "libx.so").write_text("")
    r = run({"MOJOLEARN_LIB_DIR": str(lib), "NC_TS_LIB_COMMIT": "a" * 40, "NC_LINK_BUILD_LIB": "0",
             "LIBDIR": str(lib), "LIBFRONT": "libx.so"})
    assert r.returncode == 0 and "setup-ok" in r.stdout
    r = run({"NC_LINK_BUILD_LIB": "1", "LIBDIR": str(lib / "absent"), "LIBFRONT": "libx.so"})
    assert r.returncode == 0 and "setup-ok" in r.stdout          # builds it: nothing to refuse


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


def _plan(repo: Path, gen: Path, select: str = "", env=None, extra=()) -> list[str]:
    # a fixed memory (1 TiB: no check memory-bound) unless the test gives one: never this machine's or a box job's
    args = [sys.executable, str(ROOT / "tools/ops/native_testsuite_groups.py"), "plan", "--column", "cpu",
            "--list", str(repo / "all.txt"), "--repo", str(repo), "--gen", str(gen), "--budget-gib", "1024", *extra]
    if select:
        args += ["--select", select]
    subprocess.run(args, check=True, capture_output=True, env=env)
    return (gen / "plan.txt").read_text().splitlines()


def _groups(plan: list[str]) -> dict[str, list[str]]:
    return {ln.split()[1]: ln.split()[2:] for ln in plan if ln.startswith("group ")}


def test_group_plan_splits_units_until_there_are_as_many_programs_as_cores(tmp_path):
    # lane w30-groups (cpc1-0098: one program per unit, build-cpu at 1 busy core of 32): programs follow the units and
    # are never fewer than the cores while there are that many checks
    repo = _unit_repo(tmp_path / "repo")
    one = _plan(repo, tmp_path / "gen1", extra=("--cores", "1"))
    assert _groups(one) == {"a": ["alpha_one", "alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}
    assert all(any(ln.startswith(f"why {g} ") and "core-compiled" in ln for ln in one) for g in _groups(one))
    # 4 cores, 4 checks: unit a (the longest programs) is split; every program is one check
    four = _groups(_plan(repo, tmp_path / "gen4", extra=("--cores", "4")))
    assert four == {"a_0": ["alpha_one"], "a_1": ["alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}
    # more cores than checks: still one program a check, never an empty one
    assert _groups(_plan(repo, tmp_path / "gen32", extra=("--cores", "32"))) == four


def test_group_plan_holds_only_the_selected_checks(tmp_path):
    # lane w30-groups item 3: a selected check never drags the unselected checks of its unit into its program
    repo = _unit_repo(tmp_path / "repo")
    (tmp_path / "sel.txt").write_text("alpha_two src/checks/native_tests/alpha_two.mojo\n")
    part = _plan(repo, tmp_path / "part", select=str(tmp_path / "sel.txt"), extra=("--cores", "32"))
    assert _groups(part) == {"a": ["alpha_two"]}
    assert not any(ln.startswith("idle ") for ln in part)
    assert not (tmp_path / "part/ts_alpha_one.mojo").exists() and (tmp_path / "part/ts_alpha_two.mojo").exists()
    assert "alpha_one" not in (tmp_path / "part/ts_group_a.mojo").read_text()


def test_group_plan_sizes_programs_from_the_box_record_and_names_slow_checks(tmp_path):
    # lane w30-groups item 1: the estimates are the box's record of compiles (newest program holding the check, its
    # seconds and peak over its members); a unit over the target is split; a check over it alone is named
    repo = _unit_repo(tmp_path / "repo")
    costs = tmp_path / "compile-costs.tsv"
    costs.write_text("cpu\tgroup\ta\t9000\t8000000\talpha_one,alpha_two\n"        # superseded below for alpha_two
                     "cpu\tsingle\talpha_two\t200\t900000\talpha_two\n"
                     "gpu\tsingle\tbeta_one\t5000\t1\tbeta_one\n")              # another column: not read
    plan = _plan(repo, tmp_path / "gen", extra=("--cores", "1", "--costs", str(costs)))
    assert _groups(plan) == {"a_0": ["alpha_one"], "a_1": ["alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}
    assert "slow alpha_one 4500 share" in plan and not any(ln.startswith("slow alpha_two") for ln in plan)
    # admitted with the margin (w38-tools): a_0 from alpha_one's light share; a_1 is a program measured before with
    # exactly these members, so its own run decides (no floor); b the defaults, 90 s and 1200 MB
    assert "cost a_0 4500 4200000 1/1" in plan and "cost a_1 200 945000 1/1" in plan
    assert "cost b 90 1290240 0/1" in plan and "est alpha_two 200 945000" in plan
    # nothing memory-bound here; one core: the four programs one after the other, 4,500 + 200 + 90 + 90 s
    assert f"memory {1024 * 1048576} {1024 * 1048576} 0 0 4880" in plan


def test_memory_bound_checks_share_a_program_when_memory_is_short(tmp_path):
    # w38-tools (cpc1-0102: one 21 GB check per program, 10 at once in 202.7 GiB, four waves): in 11 GiB only one of
    # alpha's 10 GiB checks fits at a time, so they share one program (1,000 s + 0.35 x 1,000) and b and shared follow
    # it (1,440 s); split, they would run one after the other (2,090 s). With 1 TiB nothing is memory-bound and alpha's
    # two 1,000 s checks are split by the target as before.
    repo = _unit_repo(tmp_path / "repo")
    gib = 1048576
    costs = tmp_path / "compile-costs.tsv"
    costs.write_text(f"cpu\tsingle\talpha_one\t1000\t{10 * gib}\talpha_one\n"
                     f"cpu\tsingle\talpha_two\t1000\t{10 * gib}\talpha_two\n")
    short = _plan(repo, tmp_path / "short", extra=("--cores", "32", "--costs", str(costs), "--budget-gib", "11"))
    assert _groups(short) == {"a": ["alpha_one", "alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}
    assert f"memory {11 * gib} {11 * gib // 32} 4 3 1440" in short
    assert f"cost a 1350 {round(10 * gib * 1.05)} 2/2" in short
    roomy = _plan(repo, tmp_path / "roomy", extra=("--cores", "32", "--costs", str(costs)))
    assert _groups(roomy) == {"a_0": ["alpha_one"], "a_1": ["alpha_two"], "b": ["beta_one"], "shared": ["plain_one"]}


def _front_tree(repo: Path, tree: Path) -> Path:
    """A check tree for _unit_repo (tools/ops/check_overlay.py stage's layout): src/ copied, then a front resolver that
    reaches the split runtime (in the checkout it imports every family's rows: here both units')."""
    (repo / "src/core").mkdir(exist_ok=True)
    (repo / "src/core/__init__.mojo").write_text("")
    (repo / "src/core/member_route_resolve.mojo").write_text("from alpha.rows import fa\nfrom beta.rows import fb\n")
    (repo / "src/checks/native_tests/route_one.mojo").write_text(
        "# x\n# native-check: cpu\n" + _DISCOVER_MAIN.format(imports="from core.member_route_resolve import fa\n"
                                                                    "from alpha.rows import fa"))
    (repo / "src/checks/native_tests/resident_one.mojo").write_text(
        "# x\n# native-check: gpu\n" + _DISCOVER_MAIN.format(imports="from alpha.rows import fa\n"
                                                                    "# resident_upload_copies(RUC_KDE)"))
    with open(repo / "all.txt", "a") as fh:
        fh.write("route_one src/checks/native_tests/route_one.mojo\n")
    # the GPU column's list: the same checks and the counter reader
    (repo / "gpu.txt").write_text((repo / "all.txt").read_text()
                                  + "resident_one src/checks/native_tests/resident_one.mojo\n")
    shutil.copytree(repo / "src", tree)
    (tree / "core/split_unit.mojo").write_text("def split_unit_entry(unit: Int) -> Int:\n    return unit\n")
    (tree / "core/member_route_resolve.mojo").write_text("from core.split_unit import split_unit_entry\n")
    return tree


def test_the_unit_front_plans_one_program_per_library_unit(tmp_path):
    # lane w44-unit-checks (THE UNIT FRONT FOR CHECKS): against the check tree a check holds its own imports and the
    # front's resolver (which reaches the split runtime, never every family); one program per unit whatever the cores,
    # `units` for a program that opens the built units, the GPU column's counter readers whole-core
    repo = _unit_repo(tmp_path / "repo")
    tree = _front_tree(repo, tmp_path / "tree")
    gib = 1048576
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("unit\tseconds\tpeak_gib\test_gib\trc\na\t1000\t4.00\t4.0\t0\nb\t400\t2.00\t2.0\t0\n"
                     "front\t900\t6.00\t6.0\t0\n")
    plan = _plan(repo, tmp_path / "gen", extra=("--cores", "32", "--tree", str(tree), "--lib-peaks", str(peaks)))
    assert f"tree {tree.resolve()}" in plan
    # route_one reaches alpha only in the tree (its src/ closure reached both units' rows through the resolver)
    assert _groups(plan) == {"a": ["alpha_one", "alpha_two", "route_one"], "b": ["beta_one"],
                             "shared": ["plain_one"]}
    assert {"form a front", "form b front", "form shared front", "units a"} <= set(plan)
    assert not any(ln in plan for ln in ("units b", "units shared"))
    assert all(any(ln.startswith(f"why {g} ") and "unit-front" in ln for ln in plan) for g in _groups(plan))
    # never measured here: the unit's library compile plus 25 s a member, at the unit library's peak (margin included)
    assert f"cost a 1075 {round(4 * gib * 1.05)} 0/3" in plan and f"cost b 425 {round(2 * gib * 1.05)} 0/1" in plan
    # checks of no unit: light checks split for wall time (90 s each until measured), the light peak unless a member
    # reaches the front's code (then the front library's)
    assert f"cost shared 90 {round(1200 * 1024 * 1.05)} 0/1" in plan
    # a counter reader on the CPU column runs against the units like the rest (the define is the GPU column's)
    reader = (repo / "src/checks/native_tests/resident_one.mojo").read_text()
    g = _groups_module()
    assert g.whole_core_reason("cpu", "resident_one", reader) == "" and g.whole_core_reason("gpu", "resident_one", reader)
    # a reader of the device hand-off's counts only (kept in every build, the units included: lane w80-handoff-count)
    # is planned in the front on the GPU column too; the real w25_pipeline reads no define-only counter
    handoff = "from core.resident_upload_count import handoff_crossings, handoff_slots\n"
    assert g.whole_core_reason("gpu", "resident_one", handoff) == ""
    w25 = (ROOT / "src/checks/native_tests/w25_pipeline.mojo").read_text()
    assert "handoff_crossings" in w25 and g.whole_core_reason("gpu", "w25_pipeline", w25) == ""
    g.WHOLE_CORE["resident_one"] = "named"
    try:   # a WHOLE_CORE name stays whole-core whatever it reads
        assert g.whole_core_reason("gpu", "resident_one", handoff) == "named"
    finally:
        del g.WHOLE_CORE["resident_one"]
    gpu = subprocess.run([sys.executable, str(ROOT / "tools/ops/native_testsuite_groups.py"), "plan", "--column", "gpu",
                          "--list", str(repo / "gpu.txt"), "--repo", str(repo), "--gen", str(tmp_path / "gpu"),
                          "--budget-gib", "1024", "--tree", str(tree), "--lib-peaks", str(peaks)],
                         check=True, capture_output=True, text=True).stdout.splitlines()
    assert any(ln.startswith("single resident_one whole-core:reads_the_resident_upload_counters") for ln in gpu)
    assert "form resident_one core" in gpu and "resident_one" not in " ".join(_groups(gpu).get("a", []))


def test_a_unit_program_is_split_at_twice_its_library_compile(tmp_path):
    # THE UNIT FRONT FOR CHECKS: unit a's program measured at 5,000 s against a library compile of 1,000 s is split at
    # twice that (each check's own part 4,000 / 3 s: even alone 2,333 s, so one program a check); unit b, never
    # measured, within twice its base (1,888 + 25 s), stays one program at any core count
    repo = _unit_repo(tmp_path / "repo")
    tree = _front_tree(repo, tmp_path / "tree")
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("unit\tseconds\tpeak_gib\test_gib\trc\na\t1000\t4.00\t4.0\t0\n")
    costs = tmp_path / "compile-costs.tsv"
    costs.write_text("cpu/front\tgroup\ta\t5000\t5000000\talpha_one,alpha_two,route_one\n"
                     "cpu\tgroup\tb\t9000\t22000000\tbeta_one\n")   # a whole-core row: not the front's record
    plan = _plan(repo, tmp_path / "gen", extra=("--cores", "1", "--tree", str(tree), "--lib-peaks", str(peaks),
                                                "--costs", str(costs)))
    groups = _groups(plan)
    assert sorted(groups) == ["a_0", "a_1", "a_2", "b", "shared"]
    assert sorted(m for g in ("a_0", "a_1", "a_2") for m in groups[g]) == ["alpha_one", "alpha_two", "route_one"]
    # b from the defaults (no library row for it: the most any unit took), never from the whole-core row
    assert any(ln.startswith("cost b 1913 ") for ln in plan)
    g = _groups_module()
    rec = g.FrontRecord(g.read_costs(str(costs), "cpu/front"))
    assert rec.estimate(["alpha_one", "alpha_two", "route_one"], (1000.0, 1.0)) == (5000.0, 5000000.0)
    # lane w46-plan: a member's own part is its program's seconds beyond the unit's base, over its members; a smaller
    # program compiles the base again (was 5,000 / 3 + 25, the base counted by a third)
    assert rec.estimate(["alpha_one", "beta_one"], (1000.0, 1.0)) == (1000.0 + (4000.0 / 3 + 25.0), 5000000.0)
    # every member measured: their programs' peak, no longer the library's (the reservation is the library's until
    # measured)
    assert rec.estimate(["alpha_one", "alpha_two"], (1000.0, 9e9)) == (1000.0 + 8000.0 / 3, 5000000.0)


def test_a_large_unit_is_split_from_its_first_run(tmp_path):
    # lane w46-plan: never measured, trees' 158 checks were one program of 1,021 + 158 x 25 = 4,971 s, over twice its
    # library compile (2,042 s); from the first run they are the fewest programs within it, each check in exactly one
    g = _groups_module()
    members = [f"trees_{i:03d}" for i in range(158)]
    rec = g.FrontRecord([])
    bins = g.front_bins(members, rec, (1021.0, 6.0 * 1048576), 300)
    assert len(bins) == 4 and sorted(m for b in bins for m in b) == members
    assert all(rec.estimate(b, (1021.0, 6.0 * 1048576))[0] <= 2042.0 for b in bins)
    # a small unit stays one program; a unit whose checks alone are over the limit is one program a check
    assert g.front_bins(members[:5], rec, (1021.0, 1.0), 300) == [members[:5]]
    slow = g.FrontRecord([((m,), 9000.0, 1.0) for m in members[:3]])
    assert g.front_bins(members[:3], slow, (1000.0, 1.0), 300) == [[m] for m in members[:3]]


def test_a_members_peak_is_the_smallest_of_its_recent_programs():
    # box job cpc1c-0004: decomposition_0..3 admitted at 13.6 GiB each, measured 2.3 to 11.9 GiB: one heavy member had
    # lent its program's peak to every mate. Each program a member was in bounds it from above: the smallest is taken.
    g = _groups_module()
    rec = g.FrontRecord([(("heavy", "light_a", "light_b"), 600.0, 12_000_000.0),   # the heavy one's program
                         (("light_a", "light_c"), 400.0, 2_000_000.0),
                         (("light_b", "light_d"), 400.0, 2_500_000.0)])
    base = (300.0, 9_000_000.0)
    assert rec.estimate(["light_a", "light_b"], base)[1] == 2_500_000.0           # was 12,000,000 (the largest)
    assert rec.estimate(["heavy", "light_c"], base)[1] == 12_000_000.0            # a heavy member keeps its own
    # a member never measured: the unit library's peak still counts until every member is
    assert rec.estimate(["light_a", "never"], base)[1] == 9_000_000.0
    # a program measured with exactly these members: its own runs, as before
    assert rec.estimate(["heavy", "light_a", "light_b"], base) == (600.0, 12_000_000.0)


def test_a_program_measured_again_is_reserved_at_the_new_measurement():
    # lane w873, round r41's record: trees_0 (18 checks) at 58.4 GiB in round r40, at 4.7 after prep's host stages were
    # cut out; the largest of the last three runs would have reserved 61.3 GiB for it again in the next round
    g = _groups_module()
    members = ("iterimp_meta_check", "trees_meta_runs")
    rec = g.FrontRecord([(members, 756.0, 61_193_144.0), (members, 661.0, 4_928_512.0)])
    assert rec.estimate(members, (700.0, 3_300_000.0)) == (661.0, 4_928_512.0)
    assert rec.estimate(members[:1], (0.0, 1.0)) == (661.0 / 2, 4_928_512.0)


def test_a_record_of_another_cut_is_known_by_its_size_and_an_unmeasured_unit_takes_the_median(tmp_path):
    # lane w976, round r50: a program of before prep's stages were cut out (57.4 GiB, its unit's library 4.19) had no
    # shape kept to compare, and lent its peak to every program its 22 checks were dealt into: 60.2 GiB each, three of
    # them the whole box
    g = _groups_module()
    gib = 1048576
    lib = {"decomposition": (629.0, 4.19 * gib), "front": (380.0, 2.69 * gib), "stats": (284.0, 1.96 * gib)}
    unit_of = {"d1": "decomposition", "d2": "decomposition", "s1": "shared", "n1": "nnew"}
    old = (("d1", "d2", "gone"), 1770.0, 60_136_780.0)
    rows = [old, (("d1", "d2"), 300.0, 15.0 * gib), (("s1",), 90.0, 16.0 * gib), (("s1",), 90.0, 17.0 * gib),
            (("n1", "d1"), 90.0, 58.0 * gib), (("gone",), 90.0, 58.0 * gib)]
    kept, out = g.drop_other_cuts(rows, unit_of, lib)
    # 15 of 4.19 is within six times, 17 of the front's 2.69 is not; an unmeasured unit's row and one of no planned check
    # are taken (nothing measured says they are another cut's)
    assert out == [old, rows[3]] and kept == [rows[1], rows[2], rows[4], rows[5]]
    assert g.drop_other_cuts(rows, unit_of, {}) == (rows, [])
    # the program is then planned from its unit's library compile
    rec = g.FrontRecord(g.drop_other_cuts([old], unit_of, lib)[0])
    assert rec.estimate(["d1", "d2"], g.unit_base(lib, "decomposition")) == (629.0 + 50.0, 4.19 * gib)
    # never measured: the longest known seconds (it starts early), the median memory; nothing measured: the default
    assert g.unit_base(lib, "nnew") == (g.FRONT_DEFAULT[0], 2.69 * gib) and g.unit_base({}, "x") == g.FRONT_DEFAULT
    import compile_sched
    assert g.FRONT_DEFAULT[1] == compile_sched.UNMEASURED_PEAK_GIB * gib      # one stated default
    # a plan's reservation of a unit never measured (0 seconds) is no measurement of it
    (tmp_path / "peaks.tsv").write_text("unit\tseconds\tpeak_gib\test_gib\trc\na\t0\t10.000\t10.000\t0\nb\t9\t1.0\t1.0\t0\n")
    assert g.library_costs(str(tmp_path / "peaks.tsv")) == {"b": (9.0, 1.0 * gib)}


def test_a_check_whose_code_moved_behind_a_seam_is_planned_as_never_measured(tmp_path):
    """The fault injection of round r41's tail (24 programs reserved at 56 to 62 GiB): a record of before the cut is
    planted. The plan at the shape it was measured at takes it; the plan after the cut leaves it out, says so and takes
    the unit library's peak; the rows are gone from the record, another column's and another check's are not."""
    repo = _unit_repo(tmp_path / "repo")
    tree = _front_tree(repo, tmp_path / "tree")
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("unit\tseconds\tpeak_gib\test_gib\trc\na\t1000\t4.00\t4.0\t0\nb\t400\t2.00\t2.0\t0\n")
    costs = tmp_path / "compile-costs.tsv"
    big = 20_971_520   # (20 GiB, 5 times unit a's library compile: a size alone, FRONT_STALE_FACTOR, does not tell it)
    keep = f"cpu/front\tsingle\tbeta_one\t300\t900000\tbeta_one\ngpu/front\tgroup\ta\t500\t{big}\talpha_one\n"
    costs.write_text(f"cpu/front\tgroup\ta\t900\t{big}\talpha_one,alpha_two,route_one\n" + keep)
    units = repo / "tools/ops/capi_units.json"
    doc = json.loads(units.read_text())
    doc["front"] = dict(doc.get("front") or {}, overlay={"core/member_route_resolve.mojo": "x.mojo"})
    units.write_text(json.dumps(doc))
    extra = ("--cores", "1", "--tree", str(tree), "--lib-peaks", str(peaks), "--costs", str(costs))
    before = _plan(repo, tmp_path / "gen1", extra=extra)
    assert f"cost a 900 {round(big * 1.05)} 3/3" in before
    kept = json.loads((tmp_path / "compile-costs.tsv.shapes").read_text())["cpu/front"]
    assert {"alpha_one", "alpha_two", "route_one", "beta_one"} <= set(kept)
    # the cut: unit a's rows now import a seam module of the front overlay
    (tree / "alpha/seam_stages.mojo").write_text("def stage() -> Int:\n    return 1\n")
    rows = tree / "alpha/rows.mojo"
    rows.write_text("from alpha.seam_stages import stage\n" + rows.read_text())
    doc["front"]["overlay"]["alpha/seam_stages.mojo"] = "y.mojo"
    units.write_text(json.dumps(doc))
    run = subprocess.run([sys.executable, str(ROOT / "tools/ops/native_testsuite_groups.py"), "plan", "--column", "cpu",
                          "--list", str(repo / "all.txt"), "--repo", str(repo), "--gen", str(tmp_path / "gen2"),
                          "--budget-gib", "1024", *extra], check=True, capture_output=True, text=True)
    after = run.stdout.splitlines()
    assert f"cost a 1075 {round(4 * 1048576 * 1.05)} 0/3" in after
    assert "3 checks compile another cut of the library than the record measured: planned as never measured" in run.stderr
    assert "alpha_one" in run.stderr and costs.read_text() == keep
    # measured again at the new shape: taken
    with open(costs, "a") as fh:
        fh.write("cpu/front\tgroup\ta\t700\t4900000\talpha_one,alpha_two,route_one\n")
    assert f"cost a 700 {round(4900000 * 1.05)} 3/3" in _plan(repo, tmp_path / "gen3", extra=extra)


def test_the_dealing_holds_while_the_selection_does():
    # box jobs cpc1c-0002 and 0003 planned the same 416 checks; 0003 dealt them anew (32 programs, then 39; 9 member
    # lists the same) and 29 cache misses read `generated.driver`. A recorded program is kept as dealt.
    g = _groups_module()
    members = [f"c{i:02d}" for i in range(12)]
    base = (500.0, 1.0)
    # this box's record: last run's programs (newest last in the file), of other sizes than a fresh dealing gives
    rows = [(tuple(members[0:5]), 900.0, 1.0), (tuple(members[5:9]), 800.0, 1.0), (tuple(members[9:12]), 700.0, 1.0)]
    rec = g.FrontRecord(rows)
    assert g.front_bins(members, rec, base, 300) == [members[9:12], members[5:9], members[0:5]]   # newest first
    assert g.front_bins(list(reversed(members)), rec, base, 300) == g.front_bins(members, rec, base, 300)
    # a check added: the kept programs stay, the new one is dealt alone
    more = members + ["c99"]
    got = g.front_bins(more, rec, base, 300)
    assert got[:3] == [members[9:12], members[5:9], members[0:5]] and got[3:] == [["c99"]]
    # a check left out: the program holding it is dealt anew with the rest, the others kept
    fewer = [m for m in members if m != "c06"]
    got = g.front_bins(fewer, rec, base, 300)
    assert members[9:12] in got and members[0:5] in got and sorted(m for b in got for m in b) == fewer
    # a recorded program measured over REUSE_SLACK x the limit (1,000 s here) is dealt anew
    slow = g.FrontRecord(rows[:2] + [(tuple(members[9:12]), 1600.0, 1.0)])
    got = g.front_bins(members, slow, base, 300)
    assert members[9:12] not in got and members[5:9] in got and sorted(m for b in got for m in b) == members
    # a newer run's programs win over an older run's of the same checks; a single's record is never a dealing
    newer = g.FrontRecord(rows + [(tuple(members[0:6]), 900.0, 1.0), (("c07",), 50.0, 1.0)])
    assert members[0:6] in g.front_bins(members, newer, base, 300)
    assert ["c07"] not in g.front_bins(members, newer, base, 300)
    # keeping never makes more than REUSE_PROGRAM_FACTOR times a fresh dealing's programs: five kept pairs and one for
    # the two checks only singles held make six, a fresh dealing two (the members' own parts 700 s over a 500 s base,
    # within the 1,000 s limit in two): dealt fresh
    split = g.FrontRecord([((m,), 600.0, 1.0) for m in members[:2]] + [(tuple(members[i:i + 2]), 600.0, 1.0)
                                                                      for i in range(2, 12, 2)])
    got = g.front_bins(members, split, base, 300)
    assert len(got) == 2 and sorted(m for b in got for m in b) == members


def test_a_plan_that_loses_or_doubles_a_check_is_refused(tmp_path):
    # lane w46-plan, THE ACCOUNTING: every planned check in exactly one program (a group member or a single)
    g = _groups_module()
    plan = ["group a x y", "single z why", "why a a -", "est x 1 1"]
    assert g.unaccounted(plan, ["x", "y", "z"]) == []
    assert g.unaccounted(plan, ["x", "y", "z", "w"]) == ["w: in no program"]
    assert g.unaccounted(plan + ["group b y"], ["x", "y", "z"]) == ["y: in 2 programs"]
    assert g.unaccounted(plan, ["x", "z", "x"]) == ["x: listed 2 times", "y: in a program but not a planned check"]
    gen = tmp_path / "gen"
    gen.mkdir()
    assert g.finish_plan(gen, plan, ["x", "y", "z", "w"]) == 3 and not (gen / "plan.txt").exists()
    assert g.finish_plan(gen, plan, ["x", "y", "z"]) == 0 and (gen / "plan.txt").read_text().startswith("group a x y\n")


def test_split_programs_is_lpt_deterministic_and_bounded():
    g = _groups_module()
    secs = {"p": 250, "q": 200, "r": 120, "s": 60, "t": 30}
    a = g.split_programs({"u": list(secs)}, secs.get, cores=1, target=300)
    # ceil(660 / 300) = 3 programs; longest first into the least loaded: p, q, r alone, then s and t onto r's
    assert a == {"u_0": ["p"], "u_1": ["q"], "u_2": ["r", "s", "t"]}
    assert a == g.split_programs({"u": list(reversed(list(secs)))}, secs.get, cores=1, target=300)
    # the cores raise the count, one more program each time for the unit whose programs are longest
    b = g.split_programs({"u": ["p", "q"], "v": ["s", "t"]}, secs.get, cores=3, target=1000)
    assert b == {"u_0": ["p"], "u_1": ["q"], "v": ["s", "t"]}
    assert g.split_programs({"u": ["p"]}, secs.get, cores=64, target=1) == {"u": ["p"]}


def test_costs_record_keeps_the_last_runs_of_each_check_and_is_compacted(tmp_path, monkeypatch):
    g = _groups_module()
    rec = tmp_path / "c.tsv"
    rec.write_text("cpu\tgroup\tx\t300\t3000\tc,b,a\nbad row\ncpu\tsingle\ta\t50\t700\ta\ngpu\tsingle\ta\t9\t9\ta\n")
    rows = g.read_costs(str(rec), "cpu")
    assert rows == [(("a", "b", "c"), 300.0, 3000.0), (("a",), 50.0, 700.0)]
    assert g.read_costs("", "cpu") == [] and g.read_costs(str(tmp_path / "none"), "cpu") == []
    light = g.Estimates(rows, 1228800.0)                      # no memory bound: a light program's shares add up
    assert light.check("a") == (50.0, 700.0) and light.check("b") == (100.0, 1000.0)
    bound = g.Estimates(rows, 1228800.0, 2000.0)              # 3000 kB is memory-bound: each member its whole peak
    assert bound.check("b") == pytest.approx((300.0 / (1 + 2 * g.BIG_SHARE), 3000.0))
    monkeypatch.setattr(g, "COSTS_COMPACT_BYTES", 10)
    rec.write_text("".join(f"cpu\tsingle\ta\t{i}\t{i}\ta\n" for i in range(1, 6)))
    assert g.Estimates(g.read_costs(str(rec), "cpu"), 1.0).check("a") == (5.0, 5.0)
    assert rec.read_text() == "".join(f"cpu\tsingle\ta\t{i}\t{i}\ta\n" for i in (3, 4, 5))  # the last RECENT_RUNS


def test_estimates_take_the_newest_run_and_model_programs():
    # a check measured alone takes its newest run (lane w873; was the largest of three); a memory-bound program's members
    # each its whole peak and a shared part of its seconds; a program measured before with exactly these members its
    # own runs; any other from its members (memory-bound: the largest peak, the longest plus BIG_SHARE of the rest)
    g = _groups_module()
    big = 22_000_000.0
    rows = [(("big1", "big2", "lite"), 4785.0, big)] + [(("solo",), s, p) for s, p in
                                                        ((100.0, 300_000.0), (120.0, 250_000.0), (90.0, 280_000.0),
                                                         (80.0, 200_000.0))]
    est = g.Estimates(rows, 1228800.0, 6_000_000.0)
    assert est.check("solo") == (80.0, 200_000.0)
    assert est.check("big1") == pytest.approx((4785.0 / 1.7, big)) and est.bound("big1") and not est.bound("solo")
    assert est.check("never") == (float(g.DEFAULT_CHECK_SECONDS), 1228800.0) and not est.measured("never")
    assert est.program_estimate(["lite", "big2", "big1"]) == (4785.0, big)  # measured with exactly these members
    assert est.program_estimate(["big1", "solo"]) == pytest.approx((4785.0 / 1.7 + g.BIG_SHARE * 80.0, big))
    assert est.program_estimate(["solo", "never"]) == (170.0, 200_000.0 + 1228800.0)   # light: the sums
    assert g.with_margin((1.0, 1000.0)) == pytest.approx((1.0, 1000.0 * (1 + g.PEAK_MARGIN)))


def test_simulate_takes_the_first_waiting_program_that_fits():
    g = _groups_module()
    progs = [(100.0, 6.0), (100.0, 6.0), (10.0, 1.0)]
    assert g.simulate(progs, 2, 10.0) == 200.0   # the second 6 waits for memory; the small one passes it at once
    assert g.simulate(progs, 2, 0.0) == 110.0    # no budget: the cores alone
    assert g.simulate(progs, 1, 10.0) == 210.0
    assert g.simulate([], 4, 10.0) == 0.0
    assert g.simulate([(5.0, 50.0)], 4, 10.0) == 5.0  # one alone always starts


def test_memory_bound_checks_fill_the_memory_in_one_wave():
    # w38-tools: twelve 1,000 s checks at 10 GiB, 43 GiB: four fit at once (10.5 GiB each with the margin). One a
    # program is three waves (3,000 s); four programs of three are one wave of 1,700 s
    g = _groups_module()
    gib = 1048576.0
    names = [f"c{i:02d}" for i in range(12)]
    est = g.Estimates([((n,), 1000.0, 10 * gib) for n in names], 1228800.0, 43 * gib / 32)
    bins, wall = g.memory_programs({"u": names}, est, [], 32, 43 * gib)
    assert [len(b) for b in bins["u"]] == [3, 3, 3, 3] and wall == pytest.approx(1700.0)
    assert sorted(m for b in bins["u"] for m in b) == names
    # a change reaching three of them: one program each, one wave
    bins, wall = g.memory_programs({"u": names[:3]}, est, [], 32, 43 * gib)
    assert bins["u"] == [[n] for n in names[:3]] and wall == 1000.0
    # no memory bound and enough cores: one each; four cores: four programs of three (one wave against three)
    assert g.memory_programs({"u": names}, est, [], 32, 0.0)[0]["u"] == [[n] for n in names]
    assert [len(b) for b in g.memory_programs({"u": names}, est, [], 4, 0.0)[0]["u"]] == [3, 3, 3, 3]
    assert g.memory_programs({"u": []}, est, [(7.0, 1.0)], 4, 0.0) == ({}, 7.0)


def test_compile_runs_every_unit_longest_first_and_reports_busy_cores(tmp_path):
    # lane w30-groups item 2: the units compile side by side through the shared memory gate; one worker keeps the
    # order observable (longest estimate first; a unit without an estimate last)
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "plan.txt").write_text("group a_0 x y\ngroup b z\nsingle w no_main\ncost a_0 100 1000 2/2\n"
                                  "cost b 400 1000 1/1\nest x 50 500\nest y 50 500\nest z 400 1000\n")
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    script = ('compile_unit() { echo "unit $1 $2"; }; export -f compile_unit; '
              f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 4 --workers 1 --report-seconds 0.05')
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout
    units = [ln for ln in out.splitlines() if ln.startswith("unit ")]
    assert units == ["unit group b", "unit group a_0", "unit single w"]
    assert "testsuite compile: 3 units, up to 1 at once (4 cores)" in out
    # a failed group's files alone: their `est` lines are their estimates
    (tmp_path / "regroup.txt").write_text("single x\nsingle z\n")
    script2 = script.replace("--workers 1", f'--workers 1 --units "{tmp_path / "regroup.txt"}"')
    out2 = subprocess.run(["bash", "-c", script2], check=True, capture_output=True, text=True).stdout
    assert [ln for ln in out2.splitlines() if ln.startswith("unit ")] == ["unit single z", "unit single x"]


def test_a_failed_groups_files_compile_alone_in_the_same_pass(tmp_path):
    # w34-tools (job cpc1-0101: the second pass after the whole first one held the box at 25 falling to 1 busy core of
    # 32 for an hour): group a_0 fails, so x and y are queued at once as singles, longest first, in the same pass
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "plan.txt").write_text("group a_0 x y\ngroup b z\ncost a_0 900 1000 2/2\ncost b 100 1000 1/1\n"
                                  "est x 50 500\nest y 70 500\nest z 100 1000\n")
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    stub = ('compile_unit() { echo "unit $1 $2"; [ "$2" = a_0 ] && rc=1 || rc=0; '
            'echo "testsuite build $1 $2 rc=$rc 1s"; }; export -f compile_unit; ')
    state = tmp_path / "state.txt"
    run = f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 4 --workers 1 --report-seconds 60 --state "{state}"'
    out = subprocess.run(["bash", "-c", stub + run], check=True, capture_output=True, text=True).stdout
    assert [ln for ln in out.splitlines() if ln.startswith("unit ")] == [
        "unit group a_0", "unit group b", "unit single y", "unit single x"]
    assert "testsuite: group a_0 did not compile (logs/build-ts-group-a_0.log); its 2 files one at a time" in out
    assert state.read_text() == "running 0 done 4 of 4\n"
    off = subprocess.run(["bash", "-c", stub + run + " --no-regroup"], check=True, capture_output=True, text=True).stdout
    assert [ln for ln in off.splitlines() if ln.startswith("unit ")] == ["unit group a_0", "unit group b"]


def test_a_red_library_takes_the_programs_that_cannot_run_off_the_queue(tmp_path):
    # lane w590 (job cpc1-0001: 61 groups compiled for 25 minutes after the library had failed, 737 of their checks
    # opening the built units, most of the rest stopping on the library's own error): with the library-red file there,
    # a program that opens the built units (`units a_0`) and one whose key's closure holds a failed module (group b:
    # src/core/bad.mojo) are not compiled; their members go to --skipped; the clean single still compiles
    gen = tmp_path / "gen"
    (gen / "keys").mkdir(parents=True)
    (gen / "plan.txt").write_text("group a_0 x y\ngroup b z\nsingle w\nunits a_0\ncost a_0 900 1000 2/2\n"
                                  "cost b 100 1000 1/1\nest x 50 500\nest y 70 500\nest z 100 1000\nest w 10 100\n")
    (gen / "keys.txt").write_text("group a_0 KA\ngroup b KB\nsingle w KW\n")
    (gen / "keys" / "KB.json").write_text(json.dumps({"source": {"src/core/bad.mojo": "h1", "src/core/ok.mojo": "h2"}}))
    (gen / "keys" / "KW.json").write_text(json.dumps({"source": {"src/core/ok.mojo": "h2"}}))
    red = tmp_path / "lib-red"
    red.write_text("library units front did not compile (logs/lib-cpu.log)\ncore/bad.mojo\n")
    skipped = tmp_path / "skipped.txt"
    state = tmp_path / "state.txt"
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    stub = 'compile_unit() { echo "unit $1 $2"; echo "testsuite build $1 $2 rc=0 1s"; }; export -f compile_unit; '
    run = (f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 4 --workers 1 --report-seconds 60 '
           f'--state "{state}" --lib-red "{red}" --skipped "{skipped}"')
    out = subprocess.run(["bash", "-c", stub + run], check=True, capture_output=True, text=True).stdout
    assert [ln for ln in out.splitlines() if ln.startswith("unit ")] == ["unit single w"], out
    assert sorted(skipped.read_text().split()) == ["x", "y", "z"]
    assert "testsuite build group a_0 not compiled: library red" in out and "opens the built unit libraries" in out
    assert "its import closure holds core/bad.mojo" in out
    assert state.read_text() == "running 0 done 3 of 3\n"
    # no library-red file (a green library, or none in this job): everything compiles as before
    red.unlink()
    skipped.write_text("")
    out = subprocess.run(["bash", "-c", stub + run], check=True, capture_output=True, text=True).stdout
    assert len([ln for ln in out.splitlines() if ln.startswith("unit ")]) == 3 and skipped.read_text() == ""


def test_the_build_records_compiles_and_runs_them_through_the_runner():
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    unit = text[text.index("compile_unit() {"):text.index("export -f compile_unit")]
    # a successful compile appends column, kind, id, seconds, peak kB and members to the box's record
    assert '[ $rc -eq 0 ] && [ -n "${TS_COSTS:-}" ]' in unit and '>> "$TS_COSTS"' in unit
    assert "TS_COSTS=${NC_TS_COSTS-${NC_TS_CACHE:+$NC_TS_CACHE/compile-costs.tsv}}" in text
    build = "\n".join(ln for ln in text[text.index("\nbuild)"):text.index("\nlink)")].splitlines()
                      if not ln.lstrip().startswith("#"))  # the code, not the notes naming what was removed
    # one pass: a failed group's files compile alone inside it (cmd_compile), never in a second pass after it
    assert build.count("native_testsuite_groups.py compile") == 1 and "xargs" not in build
    assert '--costs "$TS_COSTS" --cores "$cores"' in build and "--select" not in build
    for gone in ("compile_slots", "NC_TS_GROUP_PEAK_MB", "NC_TS_PEAK_MB:-", "testsuite-all-", "'^idle '"):
        assert gone not in build, gone


def test_the_forms_tier_runs_python_and_mojo_through_pixi_on_a_box():
    # lane w30-groups item 5: cpc1 read python "skipped: no Python with numpy and pytest" and mojo "unable to locate
    # module 'std'" (a bare mojo without the pixi environment's activation)
    text = (ROOT / "tools/ops/adapter_forms.sh").read_text()
    py = text[text.index("        python)"):text.index("        go)")]
    assert "pixi run --locked -e test python -m pytest" in py
    mojo = text[text.index("        mojo)"):text.index("        *) echo \"SKIP unknown")]
    assert mojo.index("pixi run mojo build -j 1 -I src") < mojo.index("elif have mojo")
    assert 'LD_LIBRARY_PATH=\\"\\$CONDA_PREFIX/lib:\\$0\\"' in mojo  # the real runtime before the stub's stand-ins


def test_the_python_forms_test_runs_with_every_package_it_imports():
    # lane w483: on the free runner nine lines of test_stub_forms.py failed at `import pyarrow / torch / sklearn /
    # pandas / polars` (the forms venv had pytest and numpy only). The job installs the pinned file; the script takes a
    # Python only when every package imports (else the pixi `test` environment, else a python3 that runs red)
    import re
    req = (ROOT / "tools/ops/adapter_forms_requirements.txt").read_text()
    pins = dict(re.findall(r"^([A-Za-z0-9_-]+)==(\S+)$", req, re.M))
    assert set(pins) == {"pytest", "numpy", "pandas", "pyarrow", "polars", "scikit-learn", "torch"}, pins
    assert pins["torch"].endswith("+cpu") and "--extra-index-url https://download.pytorch.org/whl/cpu" in req
    job = (ROOT / ".github/workflows/light-checks.yml").read_text()
    forms = job[job.index("\n  forms:"):]
    assert "pip install --quiet -r tools/ops/adapter_forms_requirements.txt" in forms
    assert "cache-dependency-path: tools/ops/adapter_forms_requirements.txt" in forms
    text = (ROOT / "tools/ops/adapter_forms.sh").read_text()
    imports = re.search(r'^FORMS_PY_IMPORTS="([^"]+)"', text, re.M).group(1)
    assert {m.strip() for m in imports.split(",")} == {"numpy", "pytest", "pandas", "pyarrow", "polars", "torch",
                                                     "sklearn"}
    py = text[text.index("        python)"):text.index("        go)")]
    # audit w483a: no Python with all seven and no pixi (or a MOJOLEARN_TEST_PY without them) FAILS naming what is
    # missing: never a skip (ADAPTER_FORMS_SKIP_RED=0 makes a skip only named), never a partial run
    assert py.index("MOJOLEARN_TEST_PY") < py.index("pixi run --locked -e test") < py.index("FAILED python forms")
    assert "echo \"SKIP" not in py and "python3 -m pytest" not in py and "exit 1" in py
    assert "forms_py_missing" in py and "\nforms_py_missing() {" in text


def test_the_mojo_forms_unit_precompiles_the_whole_package_first():
    # 2026-12-15 (AGENTS.md part 6): `mojo build` of a program type-checks only what it uses, so the generated Mojo
    # adapter held functions that did not compile until the release's `mojo precompile` of src/mojo_api; the forms unit
    # now runs that one command (tools/ops/native_archive.py mojo) before its program builds, in both of its branches
    text = (ROOT / "tools/ops/adapter_forms.sh").read_text()
    mojo = text[text.index("        mojo)"):text.index("        *) echo \"SKIP unknown")]
    code = "\n".join(line for line in mojo.splitlines() if not line.lstrip().startswith("#"))
    pixi, bare = code.split("elif have mojo", 1)
    archive = "bash tools/compile_slot.sh python3 -B tools/ops/native_archive.py mojo --out"
    assert pixi.index(archive) < pixi.index("pixi run mojo build -j 1")
    assert bare.index(archive) < bare.index("mojo build -j 1")
    assert "--mojo mojo" in bare and "--mojo" not in pixi
    # every Mojo compile of the unit holds a compile slot (the laptop's rule for every Mojo compile)
    for branch in (pixi, bare):
        assert branch.count("mojo build -j 1") == branch.count("bash tools/compile_slot.sh") - 1 == 2


def test_the_julia_forms_run_in_a_fresh_environment_of_their_own():
    # 2026-12-15: the julia unit went red in a worktree whose julia/Mojolearn.jl held an old ignored Manifest.toml (the
    # unit ran with --project=julia/Mojolearn.jl and instantiated there). It now develops the package into a project
    # environment under the run's work directory, made new each run, and runs both forms files in it: nothing is
    # written into the package directory, so a leftover Manifest there cannot decide the result
    text = (ROOT / "tools/ops/adapter_forms.sh").read_text()
    julia = text[text.index("        julia)"):text.index("        r)")]
    code = "\n".join(line for line in julia.splitlines() if not line.lstrip().startswith("#"))
    assert "--project=julia/Mojolearn.jl" not in code and "--project=" in code
    assert "rm -rf '$W/julia_env' && mkdir -p '$W/julia_env'" in code
    assert "Pkg.develop(path = ARGS[1])" in code and "'$TREE/julia/Mojolearn.jl'" in code
    for f in ("test/stub_forms.jl", "test/stub_forms_typed.jl"):
        assert "julia --project='$W/julia_env' -O0 julia/Mojolearn.jl/" + f in code, f
    assert "JULIA_DEPOT_PATH" not in code  # the user's depot and its caches are kept


def test_a_check_reaching_mojo_api_through_the_native_package_is_linked():
    # cpc1-0098: 14 suites of tests/native import mojo_api only through native.parity_b_common; read as core-compiled,
    # grouped, they failed at link ("undefined reference to `mojolearn_estimator_class'"). Both detectors (the build's
    # shell is_linked, the verdict key's native_testsuite_cache.is_linked) say linked, with one pattern.
    import re
    spec = importlib.util.spec_from_file_location("ntc_linked", ROOT / "tools/ops/native_testsuite_cache.py")
    ntc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ntc)
    sh = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "(from|import)[[:space:]]+(mojo_api|native)([.[:space:]]|$)" in sh and "(mojo_api|native)" in ntc._LINKED.pattern
    imports = re.compile(r"^[ \t]*(?:from|import)[ \t]+(native\.\w+|mojo_api)", re.M)
    reach_cache: dict[str, bool] = {}

    def reaches(path: Path) -> bool:  # this file or a native.* module it imports, transitively, imports mojo_api
        key = str(path)
        if key not in reach_cache:
            reach_cache[key] = False
            for mod in imports.findall(path.read_text(errors="replace")):
                dep = ROOT / "tests" / (mod.replace(".", "/") + ".mojo")
                if mod == "mojo_api" or (dep.is_file() and reaches(dep)):
                    reach_cache[key] = True
                    break
        return reach_cache[key]
    checks = [p for p in (ROOT / "tests/native").glob("*.mojo") if "# native-check:" in p.read_text(errors="replace")[:400]]
    assert checks
    missed = [p.name for p in checks if reaches(p) and not ntc.is_linked(p)]
    assert missed == []
    assert ntc.is_linked(ROOT / "tests/native/parity_b_misc_check.mojo")


def test_every_header_function_is_exported_by_the_core_source():
    # the coordinator's ask after cpc1-0098: every C function of the header is an @export of the core's Mojo source, so
    # the front (which capi_split.py build checks against the same header list at every build) can carry it
    import re
    header = (ROOT / "src/capi/mojolearn_core.h").read_text()
    declared = set(re.findall(r"^int64_t[ \t]*(mojolearn_[a-z_0-9]*)[ \t]*\(", header, re.M))
    exported: set[str] = set()
    for p in (ROOT / "src").rglob("*.mojo"):
        if "checks" in p.relative_to(ROOT / "src").parts[:1]:
            continue
        exported |= set(re.findall(r"^@export[^\n]*\n(?:@[^\n]*\n)*def (mojolearn_\w+)\(", p.read_text(errors="replace"), re.M))
    assert len(declared) > 100
    assert sorted(declared - exported) == []


# ---- lane w32-tools-audit (box job cpc1-0101: 11 busy cores of 32 at the end of build-cpu, 260 MB of disk free) -----

def _shell_functions(rel: str, *names: str) -> str:
    """The bodies of the named top-level shell functions of a script (from `name() {` to the next line `}`)."""
    text = (ROOT / rel).read_text()
    out = []
    for name in names:
        start = text.index(f"\n{name}() {{") + 1
        out.append(text[start:text.index("\n}\n", start) + 3])
    return "\n".join(out)


def test_a_large_programs_members_are_never_taken_at_a_small_share():
    # w32-tools-audit's case (cpc1-0101: shares of cpc1-0090's 32-check programs planned at about 2 GB compiled at 10 to
    # 12 GB), now without SHARE_TRUST_MEMBERS (w38-tools): a memory-bound program gives each member its whole peak
    g = _groups_module()
    est = g.Estimates([(tuple(f"m{i:02d}" for i in range(32)), 5000.0, 21_000_000.0)], 1228800.0, 6_000_000.0)
    assert est.check("m05")[1] == 21_000_000.0 and est.bound("m05")
    assert not hasattr(g, "SHARE_TRUST_MEMBERS") and not hasattr(g, "estimators")


def test_compile_passes_a_unit_that_does_not_fit_with_one_that_does(tmp_path):
    # w38-tools (cpc1-0102: 22 of 32 threads each waited for a 21 GB unit's memory, so no light unit started; 13 busy
    # cores of 32): big2 cannot fit beside big1, so the small unit behind it starts while big1 runs
    gen = tmp_path / "gen"
    gen.mkdir()
    # 0 kB fits whatever this machine's memory reads (even unreadable, 0 GiB); 10^12 kB never fits beside another unit
    (gen / "plan.txt").write_text("group big1 a\ngroup big2 b\ngroup small c\ncost big1 900 0 1/1\n"
                                  "cost big2 800 1000000000000 1/1\ncost small 10 0 1/1\n")
    log, mark = tmp_path / "log.txt", tmp_path / "small.done"
    stub = ('compile_unit() { echo "start $1 $2" >> "$LOG"; if [ "$2" = big1 ]; then for i in $(seq 100); do '
            '[ -f "$MARK" ] && break; sleep 0.1; done; fi; echo "end $2" >> "$LOG"; if [ "$2" = small ]; then touch "$MARK"; fi; }; '
            'export -f compile_unit; ')
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    run = f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 2 --workers 2 --reserve-gib 0 --report-seconds 60'
    subprocess.run(["bash", "-c", stub + run], check=True, capture_output=True, text=True,
                   env={"PATH": "/usr/bin:/bin", "LOG": str(log), "MARK": str(mark)})
    lines = log.read_text().splitlines()
    assert sorted(lines) == sorted(["start group big1", "start group small", "end small", "end big1",
                                    "start group big2", "end big2"])
    # before: small waited behind big2, which waited for big1 to end (big1 then gave up waiting after 10 s)
    assert lines.index("end small") < lines.index("end big1") < lines.index("start group big2")


def test_check_compiles_leave_the_memory_a_library_build_still_claims(tmp_path):
    # w38-tools (cpc1-0102: the checks' compiles held 195.7 GiB while lib-cpu ran 3 units): the library's claim, less its
    # own ledger entry, is out of the room the check compiles see; it falls as each unit's line is read
    g = _groups_module()
    import capi_split as cs  # tools/ops is on the path once the module is loaded
    gib = 1048576
    home = tmp_path / "sched"
    (home / "ledger").mkdir(parents=True)
    lib, me = home / "ledger" / "job-lib-cpu", home / "ledger" / "job-build-cpu"
    lib.write_text(f"{os.getpid()} {4 * gib}\n")
    me.write_text(f"{os.getpid()} {1 * gib}\n")
    claim = g.LibraryClaim(str(lib), {"front": 6 * gib, "unit_a": 3 * gib})
    assert (home / "claim" / "job-lib-cpu").read_text() == f"{os.getpid()} {9 * gib} {lib}\n"
    assert g.claimed_gib(home) == 5.0                                   # 9 claimed, 4 already in its entry
    view = g.LibraryFirst(cs.BoxLedger.from_env({"SCHED_LEDGER_ENTRY": str(me), "SCHED_BUDGET_KB": str(100 * gib)}))
    assert view.room_gib() == 100 - 4 - 5
    claim.line("capi_split: REFUSING: front rc=9 is not a unit line\n")
    claim.line("capi_split: front          rc=0   312s peak=5.90 GiB (est 6.0)\n")
    assert (home / "claim" / "job-lib-cpu").read_text().split()[1] == str(3 * gib)
    assert g.claimed_gib(home) == 0.0 and view.room_gib() == 96          # 3 claimed, 4 in its entry: nothing beyond
    claim.close()
    assert not (home / "claim" / "job-lib-cpu").exists() and g.claimed_gib(home) == 0.0
    # through the gate the compiles use, a second unit beside the first (2026-12-16, cpc1-0003: the view had no
    # `core_free` and no count in `publish`, every worker stopped there and the step ended green with nothing compiled)
    gate = cs.MemoryGate(0.0, read=lambda: 90.0, ledger=view)
    assert gate.admit(2.0) and gate.admit(2.0) and gate.n == 2
    gate.finish(2.0)
    assert gate.n == 1 and not (home / "compiles").exists()


def test_compile_publishes_its_running_count_for_the_box_job(tmp_path):
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "plan.txt").write_text("group a x y\nsingle w no_main\ncost a 100 1000 2/2\n")
    state = tmp_path / "state.txt"
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    script = ('compile_unit() { cat "$STATE" >> "$SEEN"; echo; }; export -f compile_unit; '
              f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 2 --workers 1 --report-seconds 5 --state "{state}"')
    subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True,
                   env={"PATH": "/usr/bin:/bin", "STATE": str(state), "SEEN": str(tmp_path / "seen.txt")})
    assert (tmp_path / "seen.txt").read_text().splitlines() == ["running 1 done 0 of 2", "running 1 done 1 of 2"]
    assert state.read_text() == "running 0 done 2 of 2\n"


def test_check_compiles_yield_the_cpu_to_the_library_build(tmp_path):
    # box job cpc1c-0004: 29 library units beside 32 check compiles on 32 vCPUs; the library is the job's longest path.
    # Every check compile runs CHECK_COMPILE_NICE above the runner's own priority (the stub reports its niceness).
    g = _groups_module()
    assert [g.nice_step(own) for own in (0, 9, 10, 15, 19, 20)] == [10, 10, 9, 4, 0, 0]     # never past 19
    gen = tmp_path / "gen"
    gen.mkdir()
    (gen / "plan.txt").write_text("group a x\ncost a 100 0 1/1\n")
    tool = ROOT / "tools/ops/native_testsuite_groups.py"
    script = ('compile_unit() { ps -o nice= -p $$ >> "$SEEN"; }; export -f compile_unit; '
              f'"{sys.executable}" "{tool}" compile --gen "{gen}" --cores 1 --workers 1 --report-seconds 5')
    subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True,
                   env={"PATH": "/usr/bin:/bin", "SEEN": str(tmp_path / "seen.txt")})
    assert int((tmp_path / "seen.txt").read_text().split()[0]) == min(19, os.nice(0) + g.CHECK_COMPILE_NICE)


def test_a_built_program_is_runnable_at_once(tmp_path):
    # tools/ops/native_testsuite.sh unit_ready: the members' wrappers now, and the names appended to TS_READY
    gen, bindir = tmp_path / "gen", tmp_path / "bin"
    gen.mkdir()
    (bindir / "ts").mkdir(parents=True)
    (gen / "plan.txt").write_text("group u_0 c1 c2\ngroup u_1 c3\nsingle s1 no_main\n")
    body = _shell_functions("tools/ops/native_testsuite.sh", "unit_loads", "write_wrapper", "unit_ready")
    env = {"PATH": "/usr/bin:/bin", "TS_GEN": str(gen), "TS_BIN": str(bindir), "TS_READY": str(tmp_path / "ready")}
    subprocess.run(["bash", "-c", body + "\nunit_ready group u_0; unit_ready single s1"], check=True, env=env)
    assert (tmp_path / "ready").read_text().split("\n") == ["c1 c2 ", "s1", ""]
    wrapper = (bindir / "ts/c2").read_text()
    assert "MOJOLEARN_TS_FILE=c2" in wrapper and "tsg/group_u_0" in wrapper and not (bindir / "ts/c3").exists()
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    unit = text[text.index("compile_unit() {"):text.index("export -f compile_unit")]
    assert unit.count('unit_ready "$kind" "$id"') == 2          # a reused program and a compiled one
    assert "write_wrapper" not in text[text.index("\nbuild)"):]   # no wrapper loop after the last compile


def test_a_front_program_that_opens_the_units_runs_from_its_run_directory(tmp_path):
    # lane w44-unit-checks (THE UNIT FRONT FOR CHECKS): core/split_unit.mojo names the units from its own image's file
    # (dladdr), so a program that reaches the split runtime runs as the column's front library, beside the units' names
    gen, bindir, lib = tmp_path / "gen", tmp_path / "bin", tmp_path / "lib"
    gen.mkdir()
    lib.mkdir()
    (bindir / "ts").mkdir(parents=True)
    (bindir / "tsg").mkdir()
    (bindir / "tsg/group_trees").write_bytes(b"\x7fELF program")
    (bindir / "tsg/group_shared").write_bytes(b"\x7fELF other")
    (gen / "plan.txt").write_text(f"tree {tmp_path}/tree\ngroup trees c1 c2\nform trees front\nunits trees\n"
                                  "group shared c3\nform shared front\n")
    body = _shell_functions("tools/ops/native_testsuite.sh", "unit_loads", "write_wrapper", "unit_ready")
    env = {"PATH": os.environ["PATH"], "TS_GEN": str(gen), "TS_BIN": str(bindir), "TS_TREE": str(tmp_path / "tree"),
           "TS_READY": str(tmp_path / "ready"), "TS_READY_LIB": str(tmp_path / "ready-lib"), "TS_PY": sys.executable,
           "TS_LIB_DIR": str(lib), "TS_LIB_FRONT": "libmojolearn_core.so"}
    subprocess.run(["bash", "-c", body + "\nunit_ready group trees; unit_ready group shared"], check=True, env=env,
                   cwd=ROOT)
    assert (tmp_path / "ready-lib").read_text() == "c1 c2 \n" and (tmp_path / "ready").read_text() == "c3 \n"
    run = bindir / "tsu/group_trees"   # named as its program (a check named `trees` would get tsu/single_trees)
    assert (run / "libmojolearn_core.so").read_bytes() == b"\x7fELF program"
    assert os.stat(run / "libmojolearn_core.so").st_ino == os.stat(bindir / "tsg/group_trees").st_ino  # a hard link
    units = json.loads((ROOT / "tools/ops/capi_units.json").read_text())["units"]
    for u in units:
        link = run / f"libmojolearn_unit_{u['unit']}.so"
        assert link.is_symlink() and Path(os.readlink(link)) == lib.resolve() / link.name
    wrapper = (bindir / "ts/c2").read_text()
    assert "MOJOLEARN_TS_FILE=c2" in wrapper and "tsu/group_trees/libmojolearn_core.so" in wrapper
    assert "tsg/group_shared" in (bindir / "ts/c3").read_text() and not (bindir / "tsu/group_shared").exists()
    # audit w46-build: a member of a failed group compiled alone (`single c1`, no `units c1` line) still runs from a
    # run directory; a check of a group that opens no unit does not
    (bindir / "tsg/single_c1").write_bytes(b"\x7fELF alone")
    subprocess.run(["bash", "-c", body + "\nunit_ready single c1"], check=True, env=env, cwd=ROOT, capture_output=True)
    assert (bindir / "tsu/single_c1/libmojolearn_core.so").read_bytes() == b"\x7fELF alone"
    assert "tsu/single_c1/libmojolearn_core.so" in (bindir / "ts/c1").read_text()
    out = subprocess.run(["bash", "-c", body + "\nunit_loads c3 && echo LOADS-c3; unit_loads c1 && echo LOADS-c1; true"],
                         check=True, env=env, capture_output=True, text=True).stdout
    assert "LOADS-c1" in out and "LOADS-c3" not in out
    # the runner resolves the wrapper to that program for its RPATH check (the same file)
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "grep -oE 'ts[gu]/[A-Za-z0-9_./-]*'" in text


def test_the_run_says_which_built_libraries_the_loader_opened(tmp_path):
    # lane w976a (verdict_table.py CARRIED BY WHAT IT OPENED): glibc's LD_DEBUG=files output, one file per process
    body = _shell_functions("tools/ops/opened_lib.sh", "opened_libraries")
    for script in ("native_testsuite.sh", "capi_smoke.sh"):                  # one reading for a check and a verify unit
        text = (ROOT / "tools/ops" / script).read_text()
        assert "opened_lib.sh" in text and "\nopened_libraries() {" not in text
    prefix = tmp_path / "c1.log.opened"

    def opened(program="group_trees_0", own=""):
        res = subprocess.run(["bash", "-uc", body + '\nopened_libraries "$1" "$2" "$3"', "_", str(prefix), program, own],
                             capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        return res.stdout.strip()
    assert opened() == ""                                               # no trace: nothing is known
    (tmp_path / "c1.log.opened.41").write_text("  41:\ttransferring control: /bin/sh\n")
    assert opened() == ""                                               # the wrapper's shell alone
    main = "  42:\ttransferring control: /w/bin/tsg/group_trees_0\n"
    (tmp_path / "c1.log.opened.42").write_text("  42:\tfile=libm.so.6 [0];  needed by /w/x [0]\n" + main)
    assert opened() == "none"
    unit = "  42:\tfile=/w/lib/libmojolearn_unit_%s.so [0];  dynamically loaded by /w/bin/tsg/group_trees_0 [0]\n"
    (tmp_path / "c1.log.opened.42").write_text(
        "  42:\tfile=libmojolearn_core.so [0];  needed by /w/bin/ts/c1 [0]\n" + main + unit % "trees" + unit % "nbr"
        + "  42:\tcalling init: /w/lib/libmojolearn_unit_nbr.so\n")
    assert opened() == "front,nbr,trees" and opened("group_trees") == "front,nbr,trees" and opened("other") == ""
    # A DEVICE COLUMN (lane w984): its own library, the CPU column's beside it (device='cpu') and, on a fast column, the
    # target's identical one, each by the name the job's keys give it (verdict_table.py device_libraries)
    (tmp_path / "c1.log.opened.42").write_text(main + "".join(
        "  42:\tfile=/w/lib/libmojolearn_%s.so [0];  dynamically loaded by /w/x [0]\n" % n for n in (
            "core_sm_80_fast", "unit_trees_sm_80_fast", "core", "unit_nbr", "core_sm_80_identical",
            "unit_nbr_sm_80_identical")))
    assert opened(own="_sm_80_fast") == "cpu:front,cpu:nbr,front,identical:front,identical:nbr,trees"
    # on the identical column a fast library is none it has a key for: a name no key holds, so the row goes by its key
    assert opened(own="_sm_80_identical") == "cpu:core_sm_80_fast,cpu:front,cpu:nbr,cpu:trees_sm_80_fast,front,nbr"
    # macOS: dyld's lines, every process in one file; the program itself must be among them
    (tmp_path / "c1.log.opened.42").unlink()
    (tmp_path / "c1.log.opened.41").unlink()
    image = "dyld[42]: <9C2B8B6E-0F5E-3A0C-8F0B-1D2E3F405162> %s\n"
    lib = image % "/w/lib/libmojolearn_unit_nbr_metal_identical.dylib" + image % "/w/lib/libmojolearn_core.dylib"
    (tmp_path / "c1.log.opened.0").write_text(image % "/usr/lib/libSystem.B.dylib" + lib)
    assert opened(own="_metal_identical") == ""
    (tmp_path / "c1.log.opened.0").write_text(image % "/w/bin/tsg/group_trees_0" + lib)
    assert opened(own="_metal_identical") == "cpu:front,nbr"
    (tmp_path / "c1.log.opened.0").write_text(image % "/w/bin/tsg/group_trees_0")
    assert opened(own="_metal_identical") == "none"


def test_every_column_records_what_a_check_opened(tmp_path):
    """lane w984: `run` traces on Linux (glibc) and macOS (dyld), whatever the column; macOS only where dyld was seen to
    name what a program opens as it runs, a child's lines beside its parent's; the wrapper asks for dyld's trace again
    (macOS takes DYLD_ variables from /bin/sh)."""
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    run = text[text.index("\nrun)"):]
    assert '"$column" = cpu ] && [ "$(uname -s)" = Linux' not in run
    assert 'trace=(env LD_DEBUG=files "LD_DEBUG_OUTPUT=$tracelog")' in run
    assert '= Darwin ] && dyld_names_opens "$out"; then' in run
    assert run.count('pixi run ${trace[@]+"${trace[@]}"} "$bin"') == 2 and '${opened:+--opened "$opened"}' in run
    assert 'opened_libraries "$tracelog" "${prog##*/}" "${LNK_NAME#mojolearn_core}"' in run
    # the probe's answer: a stand-in `pixi` writes what dyld would have
    body = _shell_functions("tools/ops/native_testsuite.sh", "dyld_names_opens")
    tools = tmp_path / "bin"
    tools.mkdir()
    for i, (lines, word) in enumerate((("/e/_ctypes.so /e/_json.so", "yes"), ("/e/_ctypes.so", "no"),
                                       ("/e/_json.so", "no"), ("", "no"))):
        (tools / "pixi").write_text('#!/bin/sh\nfor a in "$@"; do case "$a" in DYLD_PRINT_TO_FILE=*) '
                                    f'printf "%s\\n" {lines or "x"} > "${{a#*=}}" ;; esac; done\n')
        (tools / "pixi").chmod(0o755)
        out = tmp_path / f"out{i}"
        (out / "logs").mkdir(parents=True)
        res = subprocess.run(["bash", "-uc", body + '\ndyld_names_opens "$1" && echo yes || echo no', "_", str(out)],
                             capture_output=True, text=True, env=dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}"))
        assert res.stdout.strip() == word, (lines, res.stderr)
        assert [p.name for p in (out / "logs").iterdir()] == [".dyld-names-opens"]
    # the wrapper: asked, the program sees dyld's two variables; not asked, neither
    body = _shell_functions("tools/ops/native_testsuite.sh", "write_wrapper")
    (tmp_path / "w/ts").mkdir(parents=True)
    (tmp_path / "w/tsg").mkdir()
    prog = tmp_path / "w/tsg/group_0"
    prog.write_text('#!/bin/sh\necho "$MOJOLEARN_TS_FILE $1"\n')
    prog.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "NC_TS_DYLD_TRACE"}
    subprocess.run(["bash", "-c", body + "\nwrite_wrapper c1 tsg/group_0 0"], check=True,
                   env=dict(env, TS_BIN=str(tmp_path / "w")))
    wrapper = tmp_path / "w/ts/c1"
    lines = wrapper.read_text().splitlines()
    assert lines[3] == ('[ -z "${NC_TS_DYLD_TRACE:-}" ] || export DYLD_PRINT_LIBRARIES=1 '
                        'DYLD_PRINT_TO_FILE="$NC_TS_DYLD_TRACE"') and lines[4].startswith("exec ")
    for more in ({}, {"NC_TS_DYLD_TRACE": str(tmp_path / "trace.0")}):
        got = subprocess.run([str(wrapper), "--only"], capture_output=True, text=True, env=dict(env, **more))
        assert (got.returncode, got.stdout.strip()) == (0, "c1 --only"), got.stderr


def test_a_front_program_without_its_built_units_is_not_run_never_red(tmp_path):
    # audit w46-build: native_testsuite.sh run leaves a program whose unit links dangle NOT RUN (no result row: MISSING)
    bindir, out, lib = tmp_path / "bin", tmp_path / "out", tmp_path / "lib"
    run = bindir / "tsu/group_trees"
    run.mkdir(parents=True)
    (bindir / "ts").mkdir()
    lib.mkdir()
    (run / "libmojolearn_core.so").write_text("#!/bin/sh\necho RAN\n")
    (run / "libmojolearn_core.so").chmod(0o755)
    (run / "libmojolearn_unit_trees.so").symlink_to(lib / "libmojolearn_unit_trees.so")   # not built
    wrapper = bindir / "ts/c1"
    wrapper.write_text('#!/bin/sh\nexport MOJOLEARN_TS_FILE=c1\nexec "$(cd "$(dirname "$0")/.." && pwd)/'
                       'tsu/group_trees/libmojolearn_core.so" "$@"\n')
    wrapper.chmod(0o755)
    env = dict(os.environ, MOJOLEARN_LIB_DIR=str(lib))
    res = subprocess.run(["bash", "tools/ops/native_testsuite.sh", "run", "cpu", str(bindir), str(out), "c1"], cwd=ROOT,
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0 and "c1 not run" in res.stdout
    assert not (out / "results/c1.txt").exists()                     # MISSING, so counted NOT RUN by the summary
    assert "NOT RUN" in (out / "logs/c1.log").read_text() and "libmojolearn_unit_trees.so" in (out / "logs/c1.log").read_text()


def test_the_box_job_leaves_front_programs_not_run_when_its_library_failed(tmp_path):
    # audit w46-build item 4: lib-cpu failed, so link-cpu is ended rc 2 and the build's end deals the rest; the front
    # program that opens the units is held (NOT RUN, its reason in notrun/front-units), the other checks are dealt
    body = _shell_functions("tools/ops/cpu_box_checks_job.sh", "lib_ready", "deal_slices", "sched_on_done")
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan/run.txt").write_text("c1\nc2\nfront1\nfront2\nskip1\n")
    (tmp_path / "skipped").write_text("skip1\n")   # lane w590: not compiled, the library red (SKIPPED_LIB)
    script = f"""
set -u
RES={tmp_path}; DEALT={tmp_path}/plan/dealt.txt; : > "$DEALT"; READY_LIB={tmp_path}/ready-lib; SKIPPED_LIB={tmp_path}/skipped
mkdir -p "$RES/rc" "$RES/notrun"; echo "front1 front2 " > "$READY_LIB"
echo 0 > "$RES/rc/build-cpu"; echo 1 > "$RES/rc/lib-cpu"; echo 2 > "$RES/rc/link-cpu"
LIB_QUEUED=1; LINK_UNIT=link-cpu; LINK_LIB_DIR={tmp_path}/lib; NEED_BUILD=1; ADAPTERS_SEL=""; TIER=affected
SHARD_N=0; CORES=4; GIB=1048576; DISK_RED=""; QUEUE=()
say() {{ echo "SAY $*"; }}; peak_of() {{ echo "$2"; }}; sched_front() {{ QUEUE=("$@" ${{QUEUE[@]+"${{QUEUE[@]}}"}}); }}
{body}
sched_on_done build-cpu 0
"""
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout
    assert (tmp_path / "plan/dealt.txt").read_text().split() == ["c1", "c2"]
    assert "3 native checks not run: library red" in (tmp_path / "notrun/front-units").read_text()
    assert "not run" in out


def test_a_failed_host_unit_marks_the_library_red_and_stops_the_fast_units(tmp_path):
    # audit w590a: the fast units start beside the host library; the first failed host unit writes the library-red
    # file (its error's module, src-relative) and stops every fast unit: a running one with every process under it
    # (reaped, NOT RUN with the reason), a queued one dropped; other units stay queued. A red end with no failed unit
    # is red too; a green scan writes nothing
    body = _shell_functions("tools/ops/cpu_box_checks_job.sh", "stop_fast_units", "lib_red_scan")
    res, store = tmp_path / "res", tmp_path / "store"
    (store / "logs").mkdir(parents=True)
    (store / "logs" / "trees.log").write_text(
        "/tmp/mojolearn-capi-split/host_identical/core/bad.mojo:3:4: error: no such name\n")
    head = f"""
set -u
RES={res}; LIB_STORE={store}; mkdir -p "$RES/rc" "$RES/notrun" "$RES/logs"
LIB_QUEUED=1; LIB_RED_FILE="$RES/lib-red"; LIB_RED_SEEN=""; FAST_STOPPED=""
declare -A SCHED_PID=()
say() {{ echo "SAY $*"; }}
{body}
"""
    script = head + """
( bash -c 'sleep 317 & sleep 317; wait' ) > /dev/null 2>&1 < /dev/null &
SCHED_PID[fastlib-sm_80]=$!
# (the unit's tree never holds this script's output pipe: a process the function failed to stop must fail the test,
# never block it to its timeout; and whatever is left is ended at the script's exit. audit w590a)
trap 'pkill -KILL -f "^sleep 317$" 2> /dev/null; kill -KILL "${SCHED_PID[fastlib-sm_80]}" 2> /dev/null' EXIT
QUEUE=($'fastlib-gfx942\\tfastlib\\t100\\tlock' $'shard-1\\tcheck\\t1\\t')
printf 'capi_split: front          rc=0    10s\\n' > "$RES/logs/lib-cpu.log"
lib_red_scan
[ ! -f "$LIB_RED_FILE" ] && echo "GREEN NOTHING"
sleep 1
printf 'capi_split: trees          rc=1    40s\\n' >> "$RES/logs/lib-cpu.log"
lib_red_scan
echo "QUEUE ${QUEUE[*]}"
kill -0 "${SCHED_PID[fastlib-sm_80]}" 2> /dev/null && echo ALIVE || echo GONE
echo "SLEEPS $(ps -e -o args= | grep -c '^sleep 317')"
"""
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True, timeout=60).stdout
    assert "GREEN NOTHING" in out and "GONE" in out and "SLEEPS 0" in out, out
    assert [ln for ln in out.splitlines() if ln.startswith("QUEUE ")] == ["QUEUE shard-1\tcheck\t1\t"], out
    red = (res / "lib-red").read_text().splitlines()
    assert red[0].startswith("library units trees did not compile") and red[1:] == ["core/bad.mojo"]
    for u in ("fastlib-sm_80", "fastlib-gfx942"):
        assert "not run: the host library is red (units trees did not compile" in (res / "notrun" / u).read_text()
    assert not (res / "rc" / "fastlib-sm_80").exists()   # no rc: the summary counts it NOT RUN, never failed
    # a red end before any unit failed (the build-written sources): the reason alone, the fast units stopped
    (res / "lib-red").unlink()
    script = head + """
QUEUE=($'fastchecks-sm_80\\tfastchecks\\t100\\tlock')
: > "$RES/logs/lib-cpu.log"
lib_red_scan end 1
echo "QUEUE ${QUEUE[*]:-none}"
"""
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True, timeout=60).stdout
    assert (res / "lib-red").read_text().splitlines() == [
        "the library (unit lib-cpu) did not build (rc 1) before any unit failed (logs/lib-cpu.log)"]
    assert "QUEUE none" in out and "host library is red (lib-cpu rc 1" in (res / "notrun" / "fastchecks-sm_80").read_text()


def _link_prepare_script(tmp_path, body: str, fail: str = "") -> str:
    """link_prepare and its helpers with the library build stubbed (`python3 tools/ops/unit_store.py build --target T
    ...`, lane w101-unit-store; before it `bash tools/ops/capi_build.sh --target T ...`): the stub records each build's
    target and writes its front (a build of target `fail` writes its front and fails, as a split build whose unit failed
    would)."""
    funcs = _shell_functions("tools/ops/native_testsuite.sh", "lib_target", "link_env", "host_lib_file", "link_build",
                             "host_beside_why", "link_prepare")
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    (tmp_path / "out/logs").mkdir(parents=True, exist_ok=True)
    return f"""
set -u
export MOJOLEARN_LIB_DIR={lib} NC_LIB_TARGET=sm_89 NC_LINK_BUILD_LIB=1 TS_OUT={tmp_path}/out
unset MOJOLEARN_LIB_NAME
TS_TARGET=""; CALLS={tmp_path}/calls; : > "$CALLS"
python3() {{
    echo "$4" >> "$CALLS"
    if [ "$4" = host ]; then : > "$MOJOLEARN_LIB_DIR/libmojolearn_core.so"
    else : > "$MOJOLEARN_LIB_DIR/libmojolearn_core_$4_identical.so"; fi
    [ "$4" != "{fail}" ]
}}
{funcs}
{body}
"""


def test_a_device_column_builds_the_cpu_columns_library_beside_its_own(tmp_path):
    # lane w73-cpu-beside (GPU job nvc1-0003: 12 checks failed "device='cpu' runs in the CPU column's library
    # libmojolearn_core.so, which this cuda identical library loads from its own directory ... could not be loaded"):
    # NC_LINK_BUILD_LIB=1 on a device column builds its own library, then the CPU column's, into the one directory,
    # each only when absent, one after another; the CPU column builds only its own
    script = _link_prepare_script(tmp_path, 'link_prepare gpu "$TS_OUT/bin" && echo OK1\n'
                                            'link_prepare gpu "$TS_OUT/bin" && echo OK2\n')
    res = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert "OK1" in res.stdout and "OK2" in res.stdout, res.stdout + res.stderr
    assert (tmp_path / "calls").read_text().split() == ["sm_89", "host"]
    assert (tmp_path / "lib/libmojolearn_core.so").is_file()
    (tmp_path / "calls").write_text("")
    shutil.rmtree(tmp_path / "lib")
    script = _link_prepare_script(tmp_path, 'link_prepare cpu "$TS_OUT/bin" && echo OK\n')
    res = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert "OK" in res.stdout and (tmp_path / "calls").read_text().split() == ["host"], res.stdout + res.stderr
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    build = text[text.index("\nlink_build() {"):text.index("\n}\n", text.index("\nlink_build() {"))]
    # the guard computes keys in the job's own environment (GPU job nvc1-0002): no KEY_ENV variable on the build
    assert "MOJOLEARN_COMPILE_JOBS=" not in build.replace("# NO `env MOJOLEARN_COMPILE_JOBS=1` HERE", "")
    assert ('python3 tools/ops/unit_store.py build --target "$target" --mode "$mode" --out-dir "$LNK_DIR"' in build
            and "link-library-$column-$target.log" in build)


def test_a_failed_cpu_library_build_is_said_once_and_leaves_no_front(tmp_path):
    # the device library stays; the CPU front its failed build left is removed (device='cpu' then fails with the
    # library's own words), and the build is not tried again by the next link_prepare of the same run
    script = _link_prepare_script(tmp_path, 'link_prepare gpu "$TS_OUT/bin" && echo OK1\n'
                                            'link_prepare gpu "$TS_OUT/bin" && echo OK2\n', fail="host")
    res = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert "OK1" in res.stdout and "OK2" in res.stdout, res.stdout + res.stderr
    assert (tmp_path / "calls").read_text().split() == ["sm_89", "host"]
    assert res.stdout.count("the libmojolearn_core build failed") == 1
    assert not (tmp_path / "lib/libmojolearn_core.so").exists()
    assert (tmp_path / "lib/libmojolearn_core_sm_89_identical.so").is_file()


def test_no_cpu_library_build_beside_a_device_library_that_did_not_build(tmp_path):
    # audit w73a-cpu-beside: a device build that leaves no front fails every check of the column; the CPU build would
    # only add its wall to a red job, so it is not started
    body = ('python3() { echo "$4" >> "$CALLS"; return 1; }\n'
            'link_prepare gpu "$TS_OUT/bin" || echo NOLIB\n')
    res = subprocess.run(["bash", "-c", _link_prepare_script(tmp_path, body)], cwd=ROOT, capture_output=True, text=True)
    assert "NOLIB" in res.stdout, res.stdout + res.stderr
    assert (tmp_path / "calls").read_text().split() == ["sm_89"]
    # and the build step asks link_prepare also when the device library is there (the CPU one may be absent)
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert 'if [ "${NC_LINK_BUILD_LIB:-0}" = 1 ]; then link_prepare "$column" "$bindir"; link_env "$column"; fi' in text


def test_a_device_front_run_directory_links_the_cpu_library_and_its_units(tmp_path):
    # audit w73a-cpu-beside: a device front program opens libmojolearn_core for device='cpu' from its own (run)
    # directory, and that CPU front its units from there: run_dir links both into the library directory; the runner's
    # missing-unit check counts only the device front's own units (the CPU links may dangle)
    sys.path.insert(0, str(ROOT / "tools/ops"))
    import check_overlay
    prog, lib = tmp_path / "prog", tmp_path / "lib"
    prog.write_bytes(b"\x7fELF program")
    lib.mkdir()
    run = check_overlay.run_dir(prog, tmp_path / "tsu/g", lib, "libmojolearn_core_sm_89_identical.so", ["trees", "svm"])
    d = run.parent
    for name in ("libmojolearn_core.so", "libmojolearn_unit_trees.so", "libmojolearn_unit_svm.so",
                 "libmojolearn_unit_trees_sm_89_identical.so", "libmojolearn_unit_svm_sm_89_identical.so"):
        assert (d / name).is_symlink() and Path(os.readlink(d / name)) == lib.resolve() / name
    cpu = check_overlay.run_dir(prog, tmp_path / "tsu/c", lib, "libmojolearn_core.so", ["trees"])
    assert sorted(p.name for p in cpu.parent.iterdir() if p.name.startswith("libmojolearn_")) == [
        "libmojolearn_core.so", "libmojolearn_unit_trees.so"]
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    tsu = text[text.index("        */tsu/*)"):text.index("A LINKED CHECK (lane w50-tools")]
    assert '"$(dirname "$prog")"/libmojolearn_unit_*"$fsuffix"' in tsu and "host_beside_why" in tsu


def test_the_cpu_library_beside_a_device_library_is_key_checked(tmp_path):
    # a stale libmojolearn_core beside the device library would answer device='cpu' from other sources: the run's
    # linked-check guard asks check_overlay.py libkeys about it too (target host, its own answer file)
    body = ('link_env gpu\n'
            'pystale() { echo "stale: $*"; return 3; }\n'
            'PY=pystale\n'
            'host_beside_why gpu "$TS_OUT/c.json" && echo ABSENT_OK\n'
            ': > "$MOJOLEARN_LIB_DIR/libmojolearn_core.so"\n'
            'why=$(host_beside_why gpu "$TS_OUT/c.json") || echo "REFUSED $why"\n'
            'link_env cpu\n'
            'host_beside_why cpu "$TS_OUT/c.json" && echo CPU_OK\n')
    res = subprocess.run(["bash", "-c", _link_prepare_script(tmp_path, body)], cwd=ROOT, capture_output=True, text=True)
    assert "ABSENT_OK" in res.stdout and "CPU_OK" in res.stdout, res.stdout + res.stderr
    refused = [line for line in res.stdout.splitlines() if line.startswith("REFUSED")]
    assert refused and "--front libmojolearn_core.so --target host" in refused[0]
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    run = text[text.index("\nrun)"):]
    linked = run[run.index("A LINKED CHECK"):run.index("timeout -k 30")]
    assert linked.index('--front "${LNK_LIB##*/}"') < linked.index("host_beside_why") and ".libkeys-host.json" in linked
    one = text[text.index("\none)"):text.index("\nrun)")]
    assert one.index("host_beside_why") < one.index('pixi run "$work/$name"')


def test_the_unit_front_runs_whole_core_when_no_library_comes(tmp_path):
    # audit w46-build item 6: with no built library and none to come, `build` plans every program whole-core and `one`
    # compiles the check whole-core (the old form), never skipping it; the CPU box job names the library that comes later
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    build = text[text.index("\nbuild)"):text.index("\nlink)")]
    assert '[ "${NC_TS_LIB_LATER:-0}" != 1 ]' in build and "form=core" in build and 'if [ "$form" != core ]; then' in build
    one = text[text.index("\none)"):text.index("\nrun)")]
    assert one.index('! link_prepare "$column" "$wabs"') < one.index("pixi run mojo build")
    assert "inc=src; tsrc=$src; loads=0" in one and '--dir "$wabs/tsu/single_$name"' in one
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert "NC_TS_LIB_LATER=" in job[job.index("        build-cpu)"):job.index("        link-cpu)")]


def _build_form_block() -> str:
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    start = text.index('    TS_TREE=""\n    front_lib "$column"')
    end = text.index("\n", text.index('    echo "testsuite: form $form', start)) + 1
    return text[start:end]


def test_the_build_never_takes_another_form_than_the_job_exported():
    # lane w48-finish (wave46-cross item 1): the keys and the build read one NC_TS_FORM. With none exported, no library
    # and none coming, the build falls back to whole-core AND exports it; an exported form is used as is, and an exported
    # front form with no library there or coming is refused (rc 2), never changed under the keys
    block = _build_form_block()

    def run(env_lines: str):
        script = ("set -u\nfront_lib() { :; }\nLNK_LIB=''; LNK_NAME=mojolearn_core; LNK_DIR=/nowhere; column=cpu\n"
                  + env_lines + "\nf() {\n" + block + '    echo "FORM=$NC_TS_FORM"\n}\nf\n')
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)

    res = run("unset NC_TS_FORM NC_LINK_BUILD_LIB NC_TS_LIB_LATER")
    assert res.returncode == 0 and "FORM=core" in res.stdout and "every program whole-core" in res.stdout
    res = run("export NC_TS_FORM=front; unset NC_LINK_BUILD_LIB NC_TS_LIB_LATER")
    # (the refusal text itself names NC_TS_FORM=front: the function's own FORM= line must not have been reached)
    assert res.returncode == 2 and "REFUSED" in res.stdout
    assert not any(line.startswith("FORM=") for line in res.stdout.splitlines())
    res = run("export NC_TS_FORM=front NC_TS_LIB_LATER=1")
    assert res.returncode == 0 and "FORM=front" in res.stdout and "testsuite: form front" in res.stdout
    res = run("export NC_TS_FORM=core; unset NC_TS_LIB_LATER")
    assert res.returncode == 0 and "FORM=core" in res.stdout and "REFUSED" not in res.stdout


def test_the_box_job_decides_the_form_before_the_keys_and_the_plan_failure_shows_its_names():
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    decided = job.index("export NC_TS_FORM=${NC_TS_FORM:-front}")
    assert decided < job.index("python3 tools/ops/verdict_table.py keys") < job.index("        build-cpu)")
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    build = text[text.index("\nbuild)"):text.index("\nlink)")]
    assert '2> "$out/logs/testsuite-plan-$column.err"' in build
    assert "sed 's/^/testsuite: group plan failed: /'" in build


def test_the_box_job_deals_built_checks_on_the_cores_the_compiles_leave(tmp_path):
    body = _shell_functions("tools/ops/cpu_box_checks_job.sh", "lib_ready", "deal_slices", "active_slices",
                            "sched_on_tick")
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan/run.txt").write_text("c1\nc2\nc3\nc4\nc5\nc6\nlinked1\n")
    (tmp_path / "ready").write_text("c1 c2 \nc3\nc4 c5 c6 \n")
    (tmp_path / "state").write_text("running 29 done 3 of 40\n")
    script = f"""
set -u
declare -A SCHED_PID=([build-cpu]=1 [shard-9]=2)
QUEUE=()
RES={tmp_path}; READY={tmp_path}/ready; CSTATE={tmp_path}/state; DEALT={tmp_path}/plan/dealt.txt; : > "$DEALT"
READY_LIB={tmp_path}/ready-lib; READY_LIB_SEEN=0; LIB_QUEUED=1; LINK_UNIT=link-cpu; LINK_LIB_DIR={tmp_path}/lib
mkdir -p "$RES/rc"; echo "front1" > "$READY_LIB"
SHARD_N=0; READY_SEEN=0; CORES=32; GIB=1048576; DISK_RED=""
say() {{ echo "SAY $*"; }}; peak_of() {{ echo "$2"; }}; disk_tick() {{ :; }}
replan_programs() {{ :; }}; keep_records() {{ :; }}; RECORDS_AT=$(date +%s)
sched_front() {{ QUEUE=("$@" ${{QUEUE[@]+"${{QUEUE[@]}}"}}); }}
{body}
sched_on_tick
echo "QUEUED ${{#QUEUE[@]}} SEEN $READY_SEEN"
sched_on_tick
echo "AGAIN ${{#QUEUE[@]}}"
echo 0 > "$RES/rc/lib-cpu"; echo "running 0 done 40 of 40" > "$CSTATE"
sched_on_tick
echo "BUILT ${{#QUEUE[@]}} SEEN $READY_LIB_SEEN"
: > "$RES/plan/lib-planned"
sched_on_tick
echo "LIB ${{#QUEUE[@]}} SEEN $READY_LIB_SEEN"
"""
    (tmp_path / "plan/run.txt").write_text("c1\nc2\nc3\nc4\nc5\nc6\nlinked1\nfront1\n")
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout
    # 32 cores - 29 compiles - 1 slice running = 2 slices for the 6 built checks; nothing new on the second turn; the
    # front program that opens the built units (THE UNIT FRONT FOR CHECKS) waits for the library AND for the job's
    # second evidence plan, by the built library's bytes (plan/lib-planned, written by sched_on_done after it: a check
    # that plan carries must not be dealt before it), then is dealt
    assert "QUEUED 2 SEEN 3" in out and "AGAIN 2" in out and "BUILT 2 SEEN 0" in out and "LIB 3 SEEN 1" in out
    assert (tmp_path / "plan/shard-2.tasks").read_text().split() == ["front1"]
    assert (tmp_path / "plan/shard-0.tasks").read_text().split() == ["c1", "c3", "c5"]
    assert (tmp_path / "plan/shard-1.tasks").read_text().split() == ["c2", "c4", "c6"]
    assert (tmp_path / "plan/dealt.txt").read_text().split() == ["c1", "c2", "c3", "c4", "c5", "c6", "front1"]
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    done = job[job.index("sched_on_done() {"):job.index("\n}\n", job.index("sched_on_done() {"))]
    assert 'grep -v -x -F -f "$DEALT" "$RES/plan/run.txt"' in done   # the build's end deals only what is left
    sched = (ROOT / "tools/ops/box_mem_sched.sh").read_text()
    assert "declare -F sched_on_tick > /dev/null; then sched_on_tick; fi" in sched


def test_the_box_job_prunes_finished_jobs_and_stops_under_the_disk_floor(tmp_path):
    body = _shell_functions("tools/ops/cpu_box_checks_job.sh", "disk_prune", "disk_guard", "disk_tick")
    base, proot = tmp_path / "base", tmp_path / "persist"
    for d in ("wt/old", "wt/live", "wt/me", "forms/old", "forms/rust-target", "lib/host-identical", "lib/sm_80-identical"):
        (base / d).mkdir(parents=True)
    (proot / "active").mkdir(parents=True)
    (proot / "active/live.env").write_text("PID=1\n")
    script = f"""
set -u
BASE={base}; PROOT={proot}; TAG=me; SRC={tmp_path}/nosrc; RES={tmp_path}/res; START=$(date +%s)
mkdir -p "$RES/notrun"; DISK_RED=""; DISK_LAST=0; DISK_FLOOR_GIB=20; DISK_PRUNE_GIB=60
QUEUE=($'shard-1\\tcheck\\t1' $'tools\\ttool-test-file\\t1')
say() {{ echo "SAY $*"; }}
{body}
disk_free_gib() {{ cat {tmp_path}/free; }}
echo 100 > {tmp_path}/free; disk_guard start && echo "OK1"
echo 30 > {tmp_path}/free; disk_guard start && echo "OK2"
echo 5 > {tmp_path}/free; disk_tick; echo "QUEUE ${{#QUEUE[@]}} RED $DISK_RED"
"""
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout
    assert "OK1" in out and "OK2" in out
    # 30 GiB is under the prune mark: the finished job's trees went, the live job's, this job's and the caches stayed
    assert not (base / "wt/old").exists() and not (base / "forms/old").exists()
    assert (base / "wt/live").is_dir() and (base / "wt/me").is_dir() and (base / "forms/rust-target").is_dir()
    assert (base / "lib/host-identical").is_dir()
    if shutil.which("flock"):   # the store prune takes the box build lock with flock (Linux); without it stores stay
        assert not (base / "lib/sm_80-identical").exists()
    # under the floor: every queued unit ends NOT RUN naming the free space, and the job counts the red row
    assert "QUEUE 0 RED disk: 5 GiB free" in out and "under the floor of 20 GiB" in out
    assert (tmp_path / "res/notrun/shard-1").read_text().startswith("disk: 5 GiB free")
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert 'if [ -n "$DISK_RED" ]; then TOTAL=$(( TOTAL + 1 )); FAILED=$(( FAILED + 1 ))' in job
    assert "disk_guard start" in job and job.index("disk_guard start") < job.index("pixi install --locked -e default")


def test_the_memory_gates_count_page_cache_as_free(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools/ops"))
    import allocation
    import capi_fanout_check as fanout
    gib = 1 << 30
    (tmp_path / "memory.max").write_text(str(3 * gib))
    (tmp_path / "memory.current").write_text(str(int(2.5 * gib)))
    (tmp_path / "memory.stat").write_text(f"anon {gib}\ninactive_file {int(1.5 * gib)}\n")
    monkeypatch.setattr(allocation.os, "sysconf", lambda k: 4096 if k == "SC_PAGE_SIZE" else 1 << 30)
    assert allocation.mem_available_bytes(str(tmp_path)) == 2 * gib     # 3 GiB less the working set of 1 GiB
    (tmp_path / "memory.stat").write_text("anon 1\n")
    assert allocation.mem_available_bytes(str(tmp_path)) == int(0.5 * gib)
    # one reader: the gates' fanout.mem_available_gib is allocation's
    monkeypatch.setattr(allocation, "mem_available_bytes", lambda root=None: 7 * gib)
    assert fanout.mem_available_gib() == 7.0


def test_the_adapters_toolchains_are_one_copy_and_the_forms_tier_has_the_pinned_rust():
    # box job cpc1-0101: forms rc=1 on the box (rustup with no default toolchain; Go, Julia, Lean "skipped")
    lib = (ROOT / "tools/ops/adapter_toolchains.sh").read_text()
    assert 'export RUSTUP_TOOLCHAIN="$RUST_VERSION"' in lib and "RUST_VERSION=${AT_RUST_VERSION:-1.83.0}" in lib
    assert 'flock 5' in lib   # one install at a time on the box (apt's lock)
    # 2026-12-13: Go and Julia are downloaded on Linux only; on macOS the ones on PATH are used (the Linux x86_64
    # downloads stood first on PATH on the laptop and could not run)
    assert "go$GO_VERSION.$AT_GO_PLAT.tar.gz" in lib and "julia-$JULIA_VERSION-$AT_JULIA_PLAT.tar.gz" in lib
    assert "linux-amd64.tar.gz" not in lib and "Darwin" not in lib and "Linux-x86_64)" in lib
    for rel in ("tools/ops/adapter_tests_job.sh", "tools/ops/adapter_forms.sh"):
        text = (ROOT / rel).read_text()
        assert "adapter_toolchains.sh" in text and "at_toolchains_env" in text, rel
        assert "rustup.rs" not in text and "go.dev/dl" not in text and "apt-get install" not in text, rel
    forms = (ROOT / "tools/ops/adapter_forms.sh").read_text()
    assert 'at_toolchains_install "$ADAPTERS"' in forms
    # (adapter-tests.yml, the runners' end-to-end suites, went 2026-12-14: the forms test is each adapter's test)
    assert not (ROOT / ".github/workflows/adapter-tests.yml").exists()


def test_a_skipped_forms_adapter_is_red_on_a_box(tmp_path):
    out = tmp_path / "forms"
    # (2026-12-14: a skip is red by default, on the laptop too; ADAPTER_FORMS_SKIP_RED=0 only names it)
    env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "ADAPTER_FORMS_DIR": str(out),
           "ADAPTER_FORMS_TOOLCHAINS": str(tmp_path / "no-toolchains"), "HOME": str(tmp_path)}
    r = subprocess.run(["bash", str(ROOT / "tools/ops/adapter_forms.sh"), "nosuch"], capture_output=True, text=True,
                       env=env, cwd=ROOT)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "nosuch: red: skipped" in r.stdout and "unknown adapter nosuch" in r.stdout
    env["ADAPTER_FORMS_SKIP_RED"] = "0"
    r = subprocess.run(["bash", str(ROOT / "tools/ops/adapter_forms.sh"), "nosuch"], capture_output=True, text=True,
                       env=env, cwd=ROOT)
    assert r.returncode == 0 and "nosuch: skipped: SKIP" not in r.stdout and "nosuch: skipped:" in r.stdout


def test_the_box_job_installs_the_test_environment_once_and_sets_its_cap_from_the_plan():
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    code = "\n".join(ln for ln in job.splitlines() if not ln.lstrip().startswith("#"))
    # one installer, the one unit that uses it, beside the compiles (audit w984a: installed before every unit it kept 32
    # cores idle for four minutes of round r51); a failed install ends that unit NOT RUN
    assert code.count("pixi install --locked -e test") == 1
    tools = code[code.index("\n        tools)\n"):code.index('*) echo "unknown unit $name"')]
    assert "pixi install --locked -e test" in tools and '> "$2/notrun/tools"' in tools
    # no step before the first unit waits on what the keys do not need: the fast selection runs beside them
    assert (code.index("    fast_select & ") < code.index("python3 tools/ops/verdict_table.py keys")
            < code.index('wait "$FAST_SELECT_PID"') < code.index("sched_loop\n"))
    assert code.count("check_tiers.py fast --out") == 1
    # main and release write their own cap from the plan's EVIDENCE seconds into the queue's job dir
    assert 'echo "$need" > "$GQ_JOB_DIR/cap_min"' in code and "EVIDENCE seconds" in code
    q = (ROOT / "tools/gpu_queue_box.sh").read_text()
    assert "PLAN_MAX_CAP_MIN=$(cfg plan_max_cap 720)" in q and "export GQ_JOB_DIR=$d" in q


def test_the_tiers_run_no_tool_tests_and_no_forms_on_the_box():
    # AGENTS.md part 5 (Andrew, 2026-12-14): "Our own tooling's tests do not run on a rented box. They run on the laptop
    # before every push." (lane w131-tools-off-box). The tiers (affected, main, release) queue neither the tool tests nor
    # the adapter forms over the stub library; only the suites tools and all, asked for by name, run the tool tests.
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    code = "\n".join(ln for ln in job.splitlines() if not ln.lstrip().startswith("#"))
    assert 'TOOLS_OFF_BOX="not run on a rented box (AGENTS.md part 5); run on the laptop before the push"' in code
    assert '[ "$TIER" = suite ] || { DO_TOOLS=0; say "tools: $TOOLS_OFF_BOX"; }' in code
    # DO_TOOLS is decided before the queue reads it, and the suite still runs the tool tests
    assert code.index('[ "$TIER" = suite ] || { DO_TOOLS=0;') < code.index('if [ "$DO_TOOLS" = 1 ]; then')
    assert "tools) DO_TOOLS=1 ;; all) DO_NATIVE=1; DO_TOOLS=1 ;;" in code and "bash tools/run_tool_tests.sh" in code
    # the forms unit, its selection and its verdict counts are gone; the summary's two lines say where they run
    for gone in ("FORMS_SEL", "adapter_forms.sh \"$", "run-forms.txt", "tiers/forms.txt", "tiers/tools.txt",
                 "TOOLS_LIST", "ADAPTER_FORMS_SKIP_RED"):
        assert gone not in code, gone
    assert 'if [ "$TIER" = suite ]; then echo "verdict tools: $(part_verdict "$TT" "$TF" "$TN")"' in code
    assert 'else echo "verdict tools: $TOOLS_OFF_BOX"; fi' in code
    assert 'echo "verdict forms: $TOOLS_OFF_BOX (tools/ops/adapter_forms.sh)"' in code


# lane w50-tools: the adapter summary's reason line and counts, against lines of job 0104's real logs. 2026-12-14: the
# job's one unit is the C program's replay (c); the other runners' cases (go, julia, python, r, rust) went with their
# end-to-end suites (each adapter's test is its forms test, tools/ops/adapter_forms.sh, test_adapter_forms*.py). Two
# more C logs keep what those cases proved beside the first: with no failing case the program's own FAIL line is
# quoted, and a log with no CONFORMANCE line is named as owing it (never read as passed).
_ADAPTER_LOGS = {
    "c": ["capi_smoke: refused as expected (an unrouted family): NotImplementedError: mojolearn core: no route",
          "capi_smoke: FAIL member case csmoke_c.p3svm_tanimoto_case_width call 1 (attribute): its output[0] = 32, expected 4",
          "function_smoke: replayed 1257 generated cases",
          "CONFORMANCE replayed 1257 failed 0",
          "capi_smoke: member cases: 38 replayed, 23 of another column skipped",
          "CONFORMANCE replayed 38 failed 1",
          "capi_smoke: the estimator smoke exited 1 (function_smoke exited 0)"],
    "c-function-fail": ["capi_smoke: refused as expected (an unrouted family): NotImplementedError: mojolearn core: no route",
                        "function_smoke: FAIL function_smoke.c:812: roc_auc_score: its output[0] = 0.5, expected 0.75",
                        "function_smoke: replayed 1257 generated cases",
                        "CONFORMANCE replayed 1257 failed 1",
                        "capi_smoke: member cases: 38 replayed, 23 of another column skipped",
                        "CONFORMANCE replayed 38 failed 0",
                        "capi_smoke: the estimator smoke exited 0 (function_smoke exited 1)"],
    "c-no-count": ["capi_smoke: refused as expected (an unrouted family): NotImplementedError: mojolearn core: no route",
                   "function_smoke: FAIL: the function cases could not be loaded",
                   "capi_smoke: the estimator smoke exited 0 (function_smoke exited 1)"],
}
_ADAPTER_WANT = {
    "c": ("capi_smoke: FAIL member case csmoke_c", "replayed 1295 failed 1",
          "function_smoke: replayed 1257 generated cases;capi_smoke: member cases: 38 replayed"),
    "c-function-fail": ("function_smoke: FAIL function_smoke.c:812: roc_auc_score", "replayed 1295 failed 1",
                        "function_smoke: replayed 1257 generated cases;capi_smoke: member cases: 38 replayed"),
    "c-no-count": ("function_smoke: FAIL: the function cases could not be loaded",
                   "replayed ? (no CONFORMANCE line: the runner owes it)", ""),
}


@pytest.mark.parametrize("case", sorted(_ADAPTER_LOGS))
def test_the_adapter_summary_quotes_the_failing_case_and_counts_the_shared_unit(tmp_path, case):
    import re
    text = (ROOT / "tools/ops/adapter_tests_job.sh").read_text()
    funcs = text[text.index("replay_of() {"):text.index("\nGREEN=0;")]
    # the red line's reason: its greps in their order, each with its flags (the first the failing case)
    red = text[text.index("*) RED=$(( RED + 1 )); LINES+=(\"- $a: red (rc $rc"):]
    red = red[:red.index("| cut -c1-200)")]
    greps = re.findall(r"grep -m 1 -a( -i)? -E '([^']+)'", red)
    assert [q for _, q in greps][:2] == ["FAIL member case ", "^(capi_smoke|function_smoke): FAIL|smoke exited [1-9]"]
    log = tmp_path / f"{case}.log"
    log.write_text("\n".join(_ADAPTER_LOGS[case]) + "\n")
    script = (funcs + f'\necho "R=$(replay_of "{log}")"; echo "F=$(framework_of c "{log}")"\n'
              + 'echo "Q=$(' + "".join(f"grep -m 1 -a{i} -E '{q}' \"{log}\" || " for i, q in greps) + 'echo none)"\n')
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.splitlines()
    quote, replay, framework = _ADAPTER_WANT[case]
    assert out[0].startswith("R=" + replay), out
    assert out[1] == "F=" + framework, out
    assert out[2].startswith("Q=") and quote in out[2], out
    # the refusal the C smoke expected (its "Error" word) is never the reason quoted
    assert "refused as expected" not in out[2], out


def test_the_build_written_sources_exist_before_the_box_job_keys_the_closure():
    # job cpc1-0001 (2026-12-13, a new box, 1b16fb26e7): `verdict_table.py keys` staged the closure before any build had
    # written core/unicode_printable_generated.mojo: no keys, no library unit. One copy of the generation, run first.
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert 0 < job.index("bash tools/ops/write_build_sources.sh") < job.index("python3 tools/ops/verdict_table.py keys")
    build = (ROOT / "tools/ops/capi_build.sh").read_text()
    assert "bash tools/ops/write_build_sources.sh capi_build" in build and "gen_unicode_table.sh" not in build
    one = (ROOT / "tools/ops/write_build_sources.sh").read_text()
    for gen in ("tools/tokenizer/gen_unicode_table.sh", "tools/ops/embed_model_catalog.py",
                "tools/ops/embed_framework_tables.py", "tools/gen_archive_unicode.py"):
        assert gen in one, gen


def test_a_library_copied_from_the_store_names_this_checkouts_runtime():
    # box job cpc1-0007 (2026-12-14): the first job to carry libmojolearn_core.so from the store; its DT_RUNPATH named
    # the runtime directory of the job that built it, deleted with that job's worktree: the C, C++, Go and R adapters
    # could not link or load. The job's copy is repointed right after the copy; the store's bytes are not touched.
    import check_tiers
    src = (ROOT / "tools/ops/check_tiers.py").read_text()
    copy = src.index("shutil.copytree(store, out, symlinks=True)")
    assert 0 < copy < src.index("repoint_runtime(out, repo)", copy) < src.index('(out / "changed-units.txt")', copy)
    assert '"/.pixi/envs/default/lib"' in check_tiers._REPOINT and "binary.write(path)" in check_tiers._REPOINT
    compile(check_tiers._REPOINT, "repoint", "exec")   # the script the LIEF Python runs is valid Python


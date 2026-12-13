# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/compile_sched.py (lane w57-board, 2026-12-13): the timing wrapper and its reading, the
start order by measured duration, the admission turn, the simulation and the build's log lines. The two real logs are
tools/tests/data/compile_board/: the library stage of box job cpc1-0105 (26 workers) and the laptop's Apple build of
ea51e7676f (one worker), their capi_split lines as the builds printed them. Nothing is staged or compiled."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_split as cs  # noqa: E402
import compile_sched as sched  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "compile_board"
JOB_0105 = (DATA / "job-0105-lib-cpu.log").read_text()
APPLE = (DATA / "apple-ea51e7676f-build-host.log").read_text()


def _units(build):
    return {u["unit"]: (float(u["seconds"]), u["peak_gib"]) for u in build["units"]}


def test_the_wrapper_is_gnu_time_with_the_seconds_or_bsd_time_or_nothing():
    assert sched.time_prefix("linux", True) == ["/usr/bin/time", "-f", "MOJOLEARN_PEAK_KB %M\\nMOJOLEARN_TIME %e %U %S"]
    assert sched.time_prefix("darwin", True) == ["/usr/bin/time", "-l"]
    assert sched.time_prefix("linux", False) == []


def test_usage_reads_the_gnu_report_with_and_without_the_seconds():
    got = sched.usage("error: x\nMOJOLEARN_PEAK_KB 10695475\nMOJOLEARN_TIME 1552.31 1490.02 41.90\n")
    assert round(got["peak_gib"], 1) == 10.2
    assert (got["real_s"], got["user_s"], got["sys_s"]) == (1552.31, 1490.02, 41.90)
    old = sched.usage("MOJOLEARN_PEAK_KB 1048576\n")  # a log written before the seconds were captured
    assert old == {"peak_gib": 1.0, "real_s": -1.0, "user_s": -1.0, "sys_s": -1.0}
    assert sched.usage("no report at all")["peak_gib"] == -1.0


def test_usage_reads_the_bsd_report_of_the_apple_build():
    got = sched.usage("compiler output\n" + (DATA / "apple-ea51e7676f-nnrt-time.txt").read_text())
    assert (got["real_s"], got["user_s"], got["sys_s"]) == (704.17, 665.39, 31.56)
    assert round(got["peak_gib"], 2) == 4.81


def test_durations_take_only_good_compiles(tmp_path):
    table = tmp_path / "peaks.tsv"
    table.write_text("unit\tseconds\tpeak_gib\test_gib\trc\nfront\t300\t6.00\t6.0\t0\ntrees\t12\t2.00\t6.0\t1\n"
                     "not a row\nlm\t40\t1.00\t1.0\t0\n")
    assert sched.history(str(table)) == {"front": (300.0, 6.0, 0), "trees": (12.0, 2.0, 1), "lm": (40.0, 1.0, 0)}
    assert sched.durations(str(table)) == {"front": 300.0, "lm": 40.0}   # trees stopped at an error: never measured
    assert sched.durations(str(tmp_path / "none.tsv")) == {} and sched.durations("") == {}


def test_the_order_is_duration_then_memory_and_an_unmeasured_unit_goes_first():
    need = {"a": 2.0, "b": 9.0, "c": 4.0, "d": 4.0}
    assert sched.order(["a", "b", "c", "d"], need, {}) == ["b", "c", "d", "a"]          # no measurement: memory
    took = {"a": 900.0, "b": 100.0, "c": 500.0}
    assert sched.order(["d", "c", "b", "a"], need, took) == ["d", "a", "c", "b"]        # d never measured: first
    assert sched.order(["b", "a"], need, {"a": 50.0, "b": 50.0}) == ["b", "a"]           # a tie: the larger memory


def test_a_turn_starts_the_head_and_lets_a_smaller_unit_pass_only_a_larger_one_that_does_not_fit():
    need = {"long": 10.0, "mid": 10.0, "small": 2.0}
    turn = sched.Turn(["long", "mid", "small"])
    assert turn.may_start("long", need, lambda gib: False)         # the head: its own admission is the gate's
    assert not turn.may_start("mid", need, lambda gib: False)      # long needs no more than mid: never passed
    assert turn.may_start("small", need, lambda gib: False)        # both larger units ahead do not fit now
    assert not turn.may_start("small", need, lambda gib: True)     # a larger unit ahead fits: it goes first
    asked = []
    turn.started("long")
    assert turn.may_start("small", need, lambda gib: asked.append(gib) or False) and asked == [10.0]
    assert turn.waiting == ["mid", "small"]
    assert not sched.Turn(["a"]).may_start("gone", {"a": 1.0, "gone": 1.0}, lambda gib: False)


def test_simulate_by_hand():
    units = {"A": (100.0, 10.0), "B": (60.0, 10.0), "C": (50.0, 2.0), "D": (10.0, 2.0)}
    longest = sched.simulate(units, ["A", "B", "C", "D"], 2, 100.0)
    assert (longest["wall_s"], longest["tail_s"], longest["idle_worker_s"]) == (110.0, 0.0, 0.0)
    assert longest["start"] == {"A": 0.0, "B": 0.0, "C": 60.0, "D": 100.0} and longest["peak_running"] == 2
    shortest = sched.simulate(units, ["D", "C", "B", "A"], 2, 100.0)
    assert (shortest["wall_s"], shortest["tail_s"], shortest["idle_worker_s"], shortest["last"]) == (150.0, 80.0, 80.0, "A")
    # memory: 12 GiB holds A and C, never A and B; C passes B, which needs more and does not fit
    tight = sched.simulate({k: units[k] for k in "ABC"}, ["A", "B", "C"], 3, 12.0)
    assert tight["start"] == {"A": 0.0, "C": 0.0, "B": 100.0}
    assert (tight["wall_s"], tight["tail_s"], tight["peak_running"], tight["peak_gib"]) == (160.0, 60.0, 2, 12.0)
    # a unit larger than the whole budget still starts alone (MemoryGate: a unit alone always starts)
    alone = sched.simulate({"big": (5.0, 50.0), "x": (1.0, 1.0)}, ["big", "x"], 4, 8.0)
    assert alone["start"] == {"big": 0.0, "x": 5.0} and alone["wall_s"] == 6.0
    assert sched.running_series(longest["start"], longest["end"], 50.0) == [2, 2, 2]
    assert sched.simulate({}, [], 4, 8.0)["wall_s"] == 0.0


def test_the_log_of_job_0105_reads_as_one_build_of_26_libraries():
    builds = sched.parse_log(JOB_0105)
    assert len(builds) == 1
    b = builds[0]
    assert (b["target"], b["mode"], b["libraries"], b["workers"], b["cores"], b["gib"], b["peaks"]) == (
        "host", "identical", 26, 26, 32, 229, "measured")
    assert len(b["units"]) == 26 and b["status"] == "PASS" and b["wall"] == {} and b["order"] == []
    assert sum(u["seconds"] for u in b["units"]) == 16661
    last = b["units"][-1]
    assert (last["unit"], last["rc"], last["seconds"], last["peak_gib"], last["est_gib"]) == ("nnrt", 0, 1552, 10.2, 9.8)
    assert (last["user_s"], last["wait_s"], last["bytes"]) == (-1.0, -1.0, -1.0)   # a log before these fields


def test_job_0105_had_a_worker_per_library_so_no_order_changes_its_wall_or_its_tail():
    units = _units(sched.parse_log(JOB_0105)[0])
    need = {n: units[n][1] for n in units}
    by_duration = sched.order(list(units), need, {n: units[n][0] for n in units})
    assert by_duration[:3] == ["nnrt", "series", "stats"]
    for sequence in (by_duration, sched.order(list(units), need, {}), sorted(units, key=lambda n: units[n][0])):
        sim = sched.simulate(units, sequence, 26, 229.0)
        assert (sim["wall_s"], sim["last"], sim["tail_s"], sim["peak_running"]) == (1552.0, "nnrt", 305.0, 26)
    # with fewer workers than libraries the order decides: longest first ends with the longest library, shortest
    # first starts it late
    eight = sched.simulate(units, by_duration, 8, 229.0)
    late = sched.simulate(units, sorted(units, key=lambda n: units[n][0]), 8, 229.0)
    assert 16661 / 8.0 <= eight["wall_s"] < late["wall_s"]


def test_the_apple_build_was_one_worker_and_compiled_in_no_order():
    b = sched.parse_log(APPLE)[0]
    assert (b["workers"], b["cores"], b["gib"], b["peaks"], b["status"]) == (1, 10, -2, "estimated", "PASS")
    assert [u["unit"] for u in b["units"]][:3] == ["nnrt", "lmbyte", "metricsfn"]   # the largest, then a 21 s unit
    assert sum(u["seconds"] for u in b["units"]) == 5954
    units = _units(b)
    need = {n: units[n][1] for n in units}
    one = sched.simulate(units, sched.order(list(units), need, {}), 1, float("inf"))
    assert one["wall_s"] == 5954.0 and one["peak_running"] == 1
    two = sched.simulate(units, sched.order(list(units), need, {n: units[n][0] for n in units}), 2, float("inf"))
    worst = sched.simulate(units, sorted(units, key=lambda n: units[n][0]), 2, float("inf"))
    assert 2977.0 <= two["wall_s"] <= worst["wall_s"]


def test_a_unit_line_and_the_wall_line_are_read_back_as_written():
    used = {"peak_gib": 4.4, "real_s": 697.6, "user_s": 665.39, "sys_s": 31.56}
    tail = sched.unit_text(used, 12.4, 123456)
    assert tail == " user=665s sys=32s real=698s wait=12s bytes=123456"
    assert sched.unit_text({"peak_gib": 1.0, "real_s": -1.0, "user_s": -1.0, "sys_s": -1.0}, 0.0, -1) == " wait=0s"
    assert sched.unit_text(None, None, None) == ""
    log = "\n".join([
        "capi_split: metal identical, 2 libraries, up to 2 at once (10 cores allowed, 9 GiB for compiles, peaks: measured) -> /x",
        "capi_split: order (measured seconds, longest first): nnrt front",
        "capi_split: REFUSING: front rc=9 is not a unit line",
        "capi_split: front          rc=0   308s peak=4.3 GiB (est 2.2) user=290s sys=9s real=300s wait=0s bytes=2000",
        "capi_split: %-14s rc=%d %5ds peak=%s GiB (est %.1f)%s" % ("nnrt", 0, 710, "4.4", 6.7, tail),
        sched.wall_text(760, 30, 722, 8, 2, 1018, 996),
        "capi_split: PASS (/x/units.json); /x/peaks.tsv"])
    b = sched.parse_log(log)[0]
    assert (b["target"], b["order_by"], b["order"], b["status"]) == (
        "metal", "measured seconds, longest first", ["nnrt", "front"], "PASS")
    nnrt = b["units"][1]
    assert (nnrt["user_s"], nnrt["sys_s"], nnrt["real_s"], nnrt["wait_s"], nnrt["bytes"]) == (665.0, 32.0, 698.0, 12.0, 123456.0)
    assert b["wall"] == {"wall": 760.0, "prepare": 30.0, "compile": 722.0, "finish": 8.0, "units": 2.0,
                         "unit_sum": 1018.0, "cpu": 996.0}
    # the library's claim on the box still reads the line (tools/ops/native_testsuite_groups.py LibraryClaim._DONE)
    import re
    assert re.match(r"^capi_split: (\S+)\s+rc=-?\d", log.splitlines()[4]).group(1) == "nnrt"


def test_two_builds_in_one_log_and_a_log_cut_before_its_header():
    two = sched.parse_log(APPLE + APPLE.replace("host identical", "metal identical"))
    assert [(b["target"], len(b["units"])) for b in two] == [("host", 26), ("metal", 26)]
    cut = sched.parse_log("capi_split: front          rc=1    12s peak=? GiB (est 2.2)\n")
    assert (cut[0]["target"], cut[0]["units"][0]["rc"], cut[0]["units"][0]["peak_gib"], cut[0]["status"]) == ("?", 1, -1.0, "")


def test_the_order_and_the_timing_are_outside_the_build_key_and_the_command_line_is_inside():
    # the order of the compiles never changes a compiled byte: its module is in no key, so a change of the order
    # rebuilds nothing; the command line stays in capi_split.py, which the key hashes
    assert "tools/ops/capi_split.py" in cs.KEY_BUILD
    assert not [rel for rel in cs.KEY_BUILD if rel.endswith("compile_sched.py")]
    assert cs.compile_sched is sched
    body = (ROOT / "tools" / "ops" / "compile_sched.py").read_text()
    for word in ('"mojo"', "--emit", "MOJOLEARN_COMPILE_JOBS", "target_flags"):
        assert word not in body, word   # nothing here names the compiler, its flags or its threads

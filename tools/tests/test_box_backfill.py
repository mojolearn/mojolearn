# SPDX-License-Identifier: Apache-2.0
"""THE CORES OF A UNIT, ONE TOTAL and BACKFILL of the rented box's scheduler (tools/ops/box_mem_sched.sh, lane w670 and
its audit w670a, 2026-12-23), the box's compile cores they share (tools/ops/compile_sched.py ONE TOTAL OF COMPILERS AND
TESTS ON THE BOX, THE CHECK PROGRAMS IN THE PLAN, THE BOXES, lib-peaks) and the box job's use of them.

Round 6 (main tier, one 32-vCPU box in a 256 GB cgroup, budget 202.7 GiB) sat at 8 to 20 busy cores of 32 for two
hours and was cut at its 178-minute cap with build-cpu 1 of 39 programs done: every check program was reserved at
12.6 GiB (no library peaks on a new box), link-cpu held 93.8 GiB (32 x 3000 MB), and the check-program sets ran their
own compile workers beside the library's. These tests plant those numbers.

WHERE THEY RUN (audit w670a): the laptop is macOS (bash 3.2, no flock), where the orchestrator runs the tool tests, so
every decision is tested without bash 4: the admission (tools/ops/box_sched_decide.sh) under /bin/sh, the scheduler's
small readers (the free cores, the posted want, the summary line) as extracted functions under the system bash, and
the compile cores, the plan and the library peaks in Python. Only the whole loop with fake units and the job's
associative-array reader need bash 4 and flock (the box's and the Linux runners'); they are marked. No build, no
network.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHED = ROOT / "tools/ops/box_mem_sched.sh"
DECIDE = ROOT / "tools/ops/box_sched_decide.sh"
JOB = ROOT / "tools/ops/cpu_box_checks_job.sh"
COMPILE_SCHED = ROOT / "tools/ops/compile_sched.py"
GIB = 1048576
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import compile_sched as sched  # noqa: E402


def _bash4() -> bool:
    if not shutil.which("bash"):
        return False
    return subprocess.run(["bash", "-c", "declare -A x=([a]=1)"], capture_output=True).returncode == 0


needs_bash4 = pytest.mark.skipif(not _bash4(), reason="the whole loop is bash 4 (the box's); macOS /bin/bash is 3.2")
needs_flock = pytest.mark.skipif(not shutil.which("flock"), reason="flock (util-linux) is on the box and the Linux runners")

# round 6, as the job computes it: TOTAL_KB = the 256 GB cgroup (250,000,000 kB), BUDGET_KB = 85 percent of it
TOTAL_KB = 250_000_000
BUDGET_KB = TOTAL_KB * 85 // 100                      # 212,500,000 kB: "202.7 GiB"
RUNNING_KB = 119_957_094                               # "114.4 GiB reserved by running units"
LINK_PEAK_KB = 3000 * 1024                             # NC_TS_LINK_PEAK_MB's default, no link-cpu row in peaks.tsv
LINK_OLD_KB = 32 * LINK_PEAK_KB                        # the old link-cpu line: LINK_JOBS x LINK_PEAK = "93.8 GiB"
SLICE_KB = 2 * GIB                                     # a check slice: peak_of check 2 GiB


def decide(**kw) -> dict:
    """One sched_decide with the given inputs (SCHED_D_<KEY>), and its reason in words (sched_why_text), under /bin/sh."""
    values = dict(KIND="fixed", N=1, EST=SLICE_KB, RESERVED=0, HELD=0, HMIN=0, BUDGET=BUDGET_KB, CORES=32,
                  CORES_USED=0, SECS="", TFREE="")
    values.update(kw)
    who = values.pop("WHO", "")
    assigns = "\n".join(f"SCHED_D_{k}={shlex.quote(str(v))}" for k, v in values.items())
    script = (f'set -u\n. "$1"\n{assigns}\nsched_decide\n'
              'echo "OK=$SCHED_D_OK N=$SCHED_D_JOBS_N RES=$SCHED_D_RES HOW=$SCHED_D_HOW WAIT=$SCHED_D_WAIT '
              'CODE=$SCHED_D_CODE WANT=$SCHED_D_WANT"\n'
              f'sched_why_text {shlex.quote(who)}\necho "WHY=$SCHED_WHY_TEXT"\n')
    got = subprocess.run(["/bin/sh", "-c", script, "x", str(DECIDE)], capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    first, why = got.stdout.splitlines()[-2:]
    out = dict(f.split("=", 1) for f in first.split(" "))
    out["WHY"] = why[len("WHY="):]
    return out


def test_round_6_the_old_rule_waits_and_backfill_starts_the_slice():
    held = dict(RESERVED=RUNNING_KB, HELD=LINK_OLD_KB, HMIN=LINK_OLD_KB, CORES_USED=10, WHO="cpc1-0123-link-cpu")
    # the rule before (no recorded seconds): 114.4 + 93.8 + 2.0 > 202.7, the 2.0 GiB slice waits and says exactly why
    old = decide(**held)
    assert (old["OK"], old["WAIT"], old["CODE"]) == ("0", "memory", "nosecs")
    assert old["WHY"] == ("memory: needs 2.0 GiB: 114.4 GiB reserved by running units + 93.8 GiB held for waiting units "
                          "(cpc1-0123-link-cpu) + 2.0 > budget 202.7 GiB; no backfill: its recorded seconds are unknown "
                          "(only the memory beyond the holds)")
    # BACKFILL: 114.4 + 2.0 fits, 114.4 + 93.8 does not (the held unit cannot start now), 300 s ends before 1800 s
    new = decide(**held, SECS=300, TFREE=1800)
    assert (new["OK"], new["HOW"], new["N"], new["RES"]) == ("1", "backfill", "1", str(SLICE_KB))
    late = decide(**held, SECS=3600, TFREE=1800)
    assert (late["OK"], late["CODE"]) == ("0", "late")
    assert late["WHY"].endswith("no backfill: it runs 3600 s (recorded), past the earliest end of a running unit in 1800 s")
    assert decide(**held, SECS=300, TFREE="")["CODE"] == "noend"
    # a held unit that can start NOW goes first (100 GiB + 93.8 fits): no backfill into the memory it would use
    fits = decide(RESERVED=100 * GIB, HELD=LINK_OLD_KB, HMIN=LINK_OLD_KB, EST=20 * GIB, SECS=1, TFREE=1800)
    assert (fits["OK"], fits["CODE"]) == ("0", "heldfits")
    # and nothing backfills past the memory free of running reservations (114.4 + 90 > 202.7)
    big = decide(**held, EST=90 * GIB, SECS=1, TFREE=1800)
    assert (big["OK"], big["CODE"]) == ("0", "short")


def test_round_6_link_cpu_is_dealt_jobs_not_one_93_8_gib_estimate():
    # the old line: one fixed estimate of 32 linked compiles, which could not start beside 114.4 GiB
    old = decide(EST=LINK_OLD_KB, RESERVED=RUNNING_KB)
    assert (old["OK"], old["CODE"]) == ("0", "short")
    assert old["WHY"].endswith("only 88.3 GiB are free of running reservations")
    # each=32 over ONE compile's peak, 10 of 32 cores held or dealt: 22 free (at least the quarter, 8), 30 compiles'
    # memory would fit (92,542,906 kB // 3,072,000): it starts with 22, reserving 22 peaks
    new = decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=RUNNING_KB, CORES_USED=10)
    assert (new["OK"], new["HOW"], new["N"], new["RES"]) == ("1", "fit", "22", str(22 * LINK_PEAK_KB))
    assert decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=RUNNING_KB)["N"] == "30"
    # it waits only while not ONE compile fits (5 kB short of one here), and then for one job, never for all 32
    one = decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=BUDGET_KB - LINK_PEAK_KB + 5)
    assert (one["OK"], one["N"], one["WAIT"], one["CODE"]) == ("0", "0", "memory", "onejob")
    assert decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=BUDGET_KB - LINK_PEAK_KB)["N"] == "1"
    # a missing link-cpu row: the default per job (3000 MB) times the jobs it is dealt, never 32 x: 8 dealt, 8 peaks
    eight = decide(KIND="each", N=32, EST=LINK_PEAK_KB, CORES_USED=24)
    assert (eight["OK"], eight["N"], eight["RES"]) == ("1", "8", str(8 * LINK_PEAK_KB))


def test_the_cores_of_a_unit_in_one_total():
    # an each= unit waits for a quarter of its jobs' cores (it is dealt once, at its start) and posts that need
    q = decide(KIND="each", N=32, CORES_USED=26)
    assert (q["OK"], q["WAIT"], q["CODE"], q["WANT"]) == ("0", "cores", "cores", "8")
    assert q["WHY"] == ("cores: 26 of 32 cores held or dealt (0 compiles holding the box's compile cores), it needs 8")
    # nothing held or dealt: one core is enough to start
    assert decide(KIND="each", N=32, CORES=4, CORES_USED=0)["N"] == "4"
    # a unit whose compiles each hold a compile core (jobs=0: a library, build-cpu, fastchecks-<t>) never waits here
    assert decide(KIND="fixed", N=0, CORES_USED=32)["OK"] == "1"
    # a one-core unit waits when every core is held or dealt, and posts 1
    full = decide(CORES_USED=32)
    assert (full["OK"], full["WAIT"], full["WANT"]) == ("0", "cores", "1")
    # a fixed unit larger than the cores runs when nothing is held or dealt
    assert decide(N=40)["OK"] == "1" and decide(N=40, CORES_USED=1)["OK"] == "0"


def _function(path: Path, name: str) -> str:
    text = path.read_text()
    start = text.index(f"\n{name}() {{") + 1
    return text[start:text.index("\n}\n", start) + 3]


def test_the_free_cores_count_every_compile_core_held_and_every_unit_dealt(tmp_path):
    """sched_cores_scan under the system bash (3.2 on macOS): the slot holders (libraries and check programs alike) and
    every live unit's dealt cores, one total."""
    home, slots = tmp_path / "box", tmp_path / "slots"
    (home / "jobs").mkdir(parents=True)
    (slots / "run").mkdir(parents=True)
    live = [subprocess.Popen(["sleep", "60"]) for _ in range(3)]
    try:
        (slots / "run" / str(live[0].pid)).write_text("trees\thost\tidentical\t-\t0\t0\n")   # a library compile
        (slots / "run" / str(live[1].pid)).write_text("check\tcheck\t-\t-\t1\t0\n")           # a check program
        (slots / "run" / "999999999").write_text("dead\n")    # a dead holder's entry: not counted
        (home / "jobs" / "A-link-cpu").write_text(f"{live[2].pid} 5\n")
        (home / "jobs" / "B-shard-0").write_text(f"{live[2].pid} 7 normal\n")   # (a third field of before: read past)
        (home / "jobs" / "C-gone").write_text("999999999 4\n")
        script = (f'set -u\n{_function(SCHED, "sched_cores_scan")}\n'
                  f'SCHED_HOME={shlex.quote(str(home))}; SCHED_SLOTS_DIR={shlex.quote(str(slots))}\n'
                  'sched_cores_scan\necho "$SCHED_SLOT_COMPILES $SCHED_CORES_USED"\n')
        got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
        assert got.stdout.split() == ["2", "14"], got.stdout + got.stderr
        assert not (home / "jobs" / "C-gone").exists()        # a dead unit's entry is dropped
    finally:
        for p in live:
            p.kill()
            p.wait()


def test_a_unit_waiting_for_cores_posts_its_need_for_the_compile_cores(tmp_path):
    slots = tmp_path / "slots"
    script = (f'set -u\n{_function(SCHED, "sched_want")}\n'
              f'SCHED_SLOTS_DIR={shlex.quote(str(slots))}; SCHED_TAG=cpc1-0007\n'
              'sched_want 3; cat "$SCHED_SLOTS_DIR/want/cpc1-0007"; echo "pid $$"\n'
              'sched_want 0; [ -e "$SCHED_SLOTS_DIR/want/cpc1-0007" ] && echo still || echo removed\n')
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    lines = got.stdout.splitlines()
    assert len(lines) == 3 and lines[0] == f"{lines[1].split()[1]} 3" and lines[2] == "removed", got.stdout + got.stderr


def test_the_compile_cores_count_the_dealt_and_the_wanted_cores(tmp_path):
    jobs, slots = tmp_path / "jobs", tmp_path / "slots"
    jobs.mkdir()
    (slots / "want").mkdir(parents=True)
    me = os.getpid()
    (jobs / "A-link-cpu").write_text(f"{me} 5\n")
    (jobs / "A-shard-3").write_text(f"{me} 7 normal\n")
    (jobs / "A-gone").write_text("999999999 4\n")       # a dead unit: not counted
    (jobs / "A-junk").write_text("x\n")
    (slots / "want" / "A").write_text(f"{me} 2\n")
    (slots / "want" / "B").write_text("999999999 9\n")
    assert sched.dealt_cores(str(jobs)) == 12 and sched.wanted_cores(str(slots)) == 2
    env = {sched.BOX_JOBS_ENV: str(jobs)}
    # THE ORDER OF WORK: the host library (0) leaves no core for a waiting unit; every later priority leaves its want
    assert sched.box_others(0, str(slots), env)() == 12
    assert sched.box_others(1, str(slots), env)() == 14 and sched.box_others(3, str(slots), env)() == 14
    # no jobs directory (another caller): the running foreign compiles, as before (none in this test's /proc view)
    assert sched.box_others(1, str(slots), {}, proc=str(tmp_path / "noproc"))() == 0


def test_a_waiter_takes_a_core_only_when_the_dealt_cores_leave_one(tmp_path):
    slots = tmp_path / "slots"
    (slots / "wait").mkdir(parents=True)
    me = os.getpid()
    fd, index = sched.take_slot(slots, 2, me, sched.slot_rank(1, None, 1), poll=0.0, clock=lambda _s: None,
                                others=lambda: 1)
    assert index in (0, 1)
    calls = []

    def clock(_s):
        calls.append(1)
        if len(calls) >= 3:
            raise TimeoutError
    # one slot held, one core dealt to a unit: 2 cores, none free
    with pytest.raises(TimeoutError):
        sched.take_slot(slots, 2, me + 1, sched.slot_rank(1, None, 2), poll=0.0, clock=clock, others=lambda: 1)
    os.close(fd)
    fd2, _ = sched.take_slot(slots, 2, me + 1, sched.slot_rank(1, None, 2), poll=0.0, clock=lambda _s: None,
                             others=lambda: 1)
    os.close(fd2)


def _holder(slots, jobs, priority, cores=1):
    env = dict(os.environ, MOJOLEARN_COMPILE_SLOTS_DIR=str(slots), MOJOLEARN_COMPILE_SLOTS=str(cores),
               MOJOLEARN_COMPILE_PRIORITY=str(priority), MOJOLEARN_BOX_JOBS_DIR=str(jobs))
    return subprocess.Popen([sys.executable, "-B", str(COMPILE_SCHED), "hold", "--name", "check", "--took", "60"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)


def _held_within(p, seconds):
    import select
    ready, _, _ = select.select([p.stdout], [], [], seconds)
    return p.stdout.readline().strip() if ready else ""


def test_hold_keeps_one_box_core_per_check_compile_until_its_caller_closes_it(tmp_path):
    """compile_sched.py hold (native_testsuite_groups.py compile runs one per program): one core of a one-core box;
    a second compile waits until the first closes its stdin; a waiting test slice's posted want keeps a priority-3 (the
    GPU-target fast programs) waiter off the core while the host library (0) still takes it."""
    slots, jobs = tmp_path / "slots", tmp_path / "jobs"
    jobs.mkdir()
    first = _holder(slots, jobs, 1)
    second = None
    try:
        assert _held_within(first, 20) == "held 0"
        assert [p.name for p in (slots / "run").iterdir()] == [str(first.pid)]
        second = _holder(slots, jobs, 1)
        assert _held_within(second, 3) == ""                    # the one core is held
        first.stdin.close()
        first.wait(timeout=20)
        assert _held_within(second, 20) == "held 0"
        second.stdin.close()
        second.wait(timeout=20)
        # a test slice waits for a core (its job posts 1): a fast program waits, the host library does not
        (slots / "want").mkdir(exist_ok=True)
        (slots / "want" / "A").write_text(f"{os.getpid()} 1\n")
        fast = _holder(slots, jobs, 3)
        assert _held_within(fast, 3) == ""
        host = _holder(slots, jobs, 0)
        assert _held_within(host, 20) == "held 0"
        for p in (fast, host):
            p.stdin.close()
            p.kill()
            p.wait(timeout=20)
    finally:
        for p in (first, second):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()


PROGRAM_PLAN = """tree /t
group stats a b
form stats front
cost stats 455 510000 2/2
group shared_0 c
cost shared_0 90 13212058 0/1
single resident why
est resident 90 2472960
est c 90 1
"""


def test_the_plan_counts_the_check_programs_and_compares_the_boxes(tmp_path, capsys):
    plan = tmp_path / "testsuite-plan-cpu.txt"
    plan.write_text(PROGRAM_PLAN)
    got = sched.read_program_plan(plan)
    assert got == {"stats": (455.0, True), "shared_0": (90.0, False), "resident": (90.0, False)}
    # an unmeasured program counts at the longest measured one (round 6: estimated 90 s, compiled 3,810 s)
    assert sched.program_seconds(got) == {"stats": (455.0, True), "shared_0": (455.0, False), "resident": (455.0, False)}
    assert sched.program_seconds({"x": (90.0, False)}) == {"x": (sched.UNMEASURED_PROGRAM_S, False)}
    assert sched.main(["plan", "--cores", "2", "--only", "--staging-s", "0", "--margin", "1",
                       "--programs", f"host:{plan}"]) == 0
    out = capsys.readouterr().out
    # three programs of 455 s on 2 cores: 910 s; the cap ceil(910 / 60) + 20
    assert ("PLAN checks host (priority 1): 3 check programs, 1365 compiler seconds recorded; 2 never measured, counted "
            "at 455 s each: resident,shared_0, longest stats 455 s; done at about 15 min") in out
    assert "PLAN boxes: one box (no GPU-target library to put on another box)" in out and out.rstrip().endswith("CAP 36")
    # the same set for sm_80 too (priority 3): it runs in the tier on the host library's box (no tier compiles the fast
    # programs without it), so it never moves to a second box: 6 programs of 455 s on 2 cores, 1365 s
    assert sched.main(["plan", "--cores", "2", "--only", "--staging-s", "0", "--margin", "1",
                       "--programs", f"host:{plan}", "--programs", f"sm_80:{plan}"]) == 0
    out = capsys.readouterr().out
    assert "PLAN checks sm_80 (priority 3): 3 check programs" in out
    assert "PLAN boxes: one box (no GPU-target library to put on another box)" in out and "CAP 43" in out
    # THE BOXES by hand, one core a box: the host library 100 s and its programs 100 s on cpc1, the sm_80 library's
    # two units of 100 s on cpc2: one box 400 s, two 200 s, three 200 s; 400 is past 1.25 x 200: two boxes
    builds = [("host identical", 0, {"a": (100.0, True)}), ("checks host", 1, {"p": (100.0, True)}),
              ("sm_80 fast", 2, {"x": (100.0, True), "y": (100.0, True)})]
    lines, pick = sched.plan_boxes(builds, ["host", "host", "sm_80"], 1)
    assert pick == 2 and lines[0].startswith("PLAN boxes: one box 7 min of compiles; two boxes 3 min (cpc1: ")
    assert lines[0].endswith("three boxes 3 min (cpc2, cpc3: one GPU-target library each); recommended: 2 (the fewest "
                             "within 1.25x of the shortest)")
    # a second box that saves less than a fifth is not rented: the host's work 400 s, sm_80's 50 s: one box 450 s,
    # two 400 s, and 450 <= 1.25 x 400
    _lines, pick = sched.plan_boxes([("host identical", 0, {"a": (400.0, True)}), ("sm_80 fast", 2, {"x": (50.0, True)})],
                                    ["host", "sm_80"], 1)
    assert pick == 1
    # the box's record when a set has no plan yet: each program's newest row, the GPU column's for each fast target
    record = tmp_path / "compile-costs.tsv"
    record.write_text("cpu/front\tgroup\tstats\t400\t510000\ta,b\ncpu/front\tgroup\tstats\t455\t510000\ta,b\n"
                      "gpu/front\tgroup\tcluster\t5240\t3587072\tx\ncpu\tsingle\tz\t60\t1\tz\njunk\n")
    assert sched.recorded_programs(record, "cpu")[0] == {"stats": (455.0, True), "z": (60.0, True)}
    assert sched.recorded_programs(record, "gpu")[0] == {"cluster": (5240.0, True)}
    # a planned set and no record, and a build with no program information: said, never counted as 0 s
    assert sched.main(["plan", "--cores", "2", "--only", "--build", "gfx942:fast:2", "--record",
                       str(tmp_path / "none.tsv")]) == 0
    assert "PLAN check programs of gfx942: no plan and no record" in capsys.readouterr().out
    assert sched.PRIORITY_CHECK_PROGRAMS < sched.PRIORITY_FAST_LIBRARIES < sched.PRIORITY_FAST_PROGRAMS


def test_the_check_programs_compiles_are_counted_once_and_by_the_record(tmp_path, capsys):
    """Lane w976. Round r50's cap held the check programs' compiles twice: 90 s a check inside the evidence plan's
    seconds, and the programs of the compile plan. One owner, by hand on 2 cores."""
    record = tmp_path / "compile-costs.tsv"
    gib = 1048576
    record.write_text(f"cpu/front\tgroup\ts_0\t900\t{2 * gib}\ta,b,c\n"       # an old dealing: a and b dealt anew since
                      f"cpu/front\tgroup\ts_1\t700\t{57 * gib}\td\n"          # a measurement of another cut
                      f"cpu/front\tgroup\ts_0\t300\t{1 * gib}\ta,b\n"
                      f"cpu/front\tsingle\told\t800\t{1 * gib}\tgone\n")
    secs, peaks, left = sched.recorded_programs(record, "cpu", {"a", "b", "e"})
    assert secs == {"s_0": (300.0, True)} and peaks == {"s_0": 1.05} and left == {"e"}
    # c is only in the old program of the same id: both count, d's is left out by its size
    secs, peaks, left = sched.recorded_programs(record, "cpu", {"a", "b", "c", "d"}, most_gib=12.0)
    assert sorted(s for s, _m in secs.values()) == [300.0, 900.0] and left == {"d"}
    assert len(sched.recorded_programs(record, "cpu")[0]) == 4 and sched.recorded_programs("", "cpu", {"a"})[2] == {"a"}
    run = tmp_path / "run.txt"
    run.write_text("a\nb\ne\n")
    base = ["plan", "--cores", "2", "--only", "--staging-s", "0", "--margin", "1", "--tests-s", "60", "--record", str(record)]
    assert sched.main(base + ["--run-native", str(run)]) == 0
    out = capsys.readouterr().out
    # the program of a and b (300 s), e at the default (90 s over 2 cores), the runs (60 s): 405 s, 7 minutes and 20
    assert "PLAN checks host (priority 1): 1 check programs, 300 compiler seconds recorded" in out
    assert "PLAN 1 native checks are in no planned and no recorded program: 90 s of compile each, 45 s over 2 cores" in out
    assert "PLAN cap: (staging 0 s + compiles 300 s + compiles never recorded 45 s + tests' runs 60 s) x 1.0 + 20 min " \
           "upload = 27 min" in out and out.rstrip().endswith("CAP 27") and out.count("PLAN cap:") == 1
    # once the set's own plan is written it holds every check: no default beside it
    plan = tmp_path / "testsuite-plan-cpu.txt"
    plan.write_text(PROGRAM_PLAN)
    assert sched.main(base + ["--run-native", str(run), "--programs", f"host:{plan}"]) == 0
    out = capsys.readouterr().out
    assert "no recorded program" not in out and "PLAN checks host (priority 1): 3 check programs" in out
    # no check runs: no program is counted, whatever the record holds
    run.write_text("")
    assert sched.main(base + ["--run-native", str(run)]) == 0
    out = capsys.readouterr().out
    assert "PLAN checks host: none (no native check runs)" in out and out.rstrip().endswith("CAP 21")
    # the callers: the evidence plan gives runs alone, the job names its run list in both plans
    text = JOB.read_text()
    assert '|| PLAN_RECORD+=(--run-native "$RES/plan/run.txt")' in text and text.count('${PLAN_RECORD[@]+"${PLAN_RECORD[@]}"}') == 2
    assert "DEFAULT_CHECK_SECONDS" not in (ROOT / "tools/ops/verdict_table.py").read_text()


def test_lib_peaks_gives_the_check_programs_their_units_measured_peaks(tmp_path, capsys):
    import native_testsuite_groups as ntg
    rows = [{"target": "host", "mode": "identical", "unit": "trees", "toolchain": "t", "compiler_s": 700.0,
             "basis": "cpu", "seconds": 700.0, "real_s": 700.0, "user_s": 690.0, "sys_s": 5.0, "wait_s": 0.0,
             "threads": 1.0, "peak_gib": 3.5, "host": "h", "when": 1.0},
            {"target": "host", "mode": "identical", "unit": "nopeak", "toolchain": "t", "compiler_s": 10.0,
             "basis": "cpu", "seconds": 10.0, "real_s": 10.0, "user_s": 9.0, "sys_s": 1.0, "wait_s": 0.0,
             "threads": 1.0, "peak_gib": -1.0, "host": "h", "when": 1.0},
            {"target": "sm_80", "mode": "fast", "unit": "trees", "toolchain": "t", "compiler_s": 900.0,
             "basis": "cpu", "seconds": 900.0, "real_s": 900.0, "user_s": 890.0, "sys_s": 5.0, "wait_s": 0.0,
             "threads": 1.0, "peak_gib": 4.0, "host": "h", "when": 1.0}]
    hist = tmp_path / "compile_history.tsv"
    hist.write_text(sched.history_text(rows))
    out = tmp_path / "plan" / "lib-peaks-host-identical.tsv"
    assert sched.main(["lib-peaks", "--history", str(hist), "--target", "host", "--mode", "identical",
                       "--out", str(out)]) == 0
    # the table native_testsuite_groups.library_costs reads (the program's base: seconds and peak kB); a row with no
    # measured peak is left out, another target's never taken
    assert ntg.library_costs(str(out)) == {"trees": (700.0, 3.5 * 1048576)}
    assert sched.main(["lib-peaks", "--history", str(hist), "--target", "gfx942", "--mode", "fast",
                       "--out", str(tmp_path / "x.tsv")]) == 1
    assert "no row of gfx942 fast with a measured peak" in capsys.readouterr().out


def test_the_summary_line_mean_min_and_the_longest_stretch_below_80_percent(tmp_path):
    samples = tmp_path / "busy_cores.txt"
    samples.write_text("30\n10\n5\n4\n31\n")
    log = tmp_path / "busy_reasons.tsv"
    log.write_text("1000\t30\t-\t\n1060\t10\tmemory\td1\n1120\t5\tmemory\td2\n1180\t4\tcores\td3\n1240\t31\t-\t\n")
    script = f'set -u\n{_function(SCHED, "sched_busy_report")}\nsched_busy_report {shlex.quote(str(samples))} {shlex.quote(str(log))} 32\n'
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    line = got.stdout.strip()
    # mean (30+10+5+4+31)/5 = 16.0, min 4; the stretch 1060..1180 below 25.6, three reports of 60 s each, its most
    # given cause memory (two of three), with the last detail that cause gave
    assert line.startswith("busy cores mean 16.0, min 4.0 of 32 (5 samples); longest stretch below 80% (25.6 of 32): "
                           "3 min, "), line + got.stderr
    assert line.endswith(" UTC, lowest 4, cause: memory (d2)"), line
    log.write_text("1000\t30\t-\t\n")
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    assert got.stdout.strip().endswith("no stretch below 80% (25.6 of 32) in the minute reports"), got.stdout


def test_the_idle_core_minutes_are_summed_by_cause(tmp_path):
    # by hand on 32 cores, reports of 60 s: 30 busy (2 idle, at 80 percent or more), 6 and 7 (memory: 26 + 25), 3
    # (compile-memory: 29); 120 s before the first unit: 64. Idle 146 of 4 x 32 + 64 = 192; the unsampled report is out
    log = tmp_path / "busy_reasons.tsv"
    log.write_text("1000\t30\t-\t\n1060\t6\tmemory\td1\n1120\t7\tmemory\td2\n1180\t3\tcompile-memory\td3\n1240\t?\t-\t\n")
    script = f'set -u\n{_function(SCHED, "sched_idle_report")}\nsched_idle_report {shlex.quote(str(log))} 32 120\n'
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    assert got.stdout.strip() == ("idle core minutes by cause: 146 of 192: before the first unit (at most) 64, memory 51, "
                                  "compile-memory 29, at 80% busy or more 2"), got.stdout + got.stderr


def test_check_programs_waiting_for_memory_are_never_reported_as_nothing_left(tmp_path):
    # round r41: "nothing-left: build-cpu compiles running 3 done 96 of 113" for 25 minutes, 14 programs waiting
    state = tmp_path / "state.txt"
    script = (f'set -u\nRES={shlex.quote(str(tmp_path))}; CSTATE={shlex.quote(str(state))}\n'
              f'{_function(JOB, "sched_pending_cause")}\necho "[$(sched_pending_cause)]"\n')

    def cause(text):
        state.write_text(text)
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60).stdout.strip()
    assert cause("running 3 done 96 of 113\n") == "[compile-memory]"
    assert cause("running 3 done 110 of 113\n") == "[]"
    assert cause("junk\n") == "[]"
    fast = tmp_path / "fast-checks" / "sm_80" / "logs"
    fast.mkdir(parents=True)
    (fast / "testsuite-compile-state-gpu.txt").write_text("running 1 done 2 of 9\n")
    assert cause("running 0 done 113 of 113\n") == "[compile-memory]"
    sched_text = SCHED.read_text()
    assert "cause=$(sched_pending_cause); cause=${cause:-nothing-left}" in sched_text
    job = JOB.read_text()
    assert 'echo "- $IDLE_REPORT"' in job and "sched_idle_report" in job


def test_a_planted_stale_start_reservation_is_capped_and_a_missing_one_takes_the_default(tmp_path):
    """Round r41: lib-cpu, build-cpu and each fastlib started at 56 to 58 GiB (the class's largest of three jobs) and
    held it to their end, because a unit's entry never falls below what it started with."""
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("fastlib\t60802580\t2844\t1\t0\nfastlib\t60798672\t2380\t1\t0\nbuild-cpu\t5289360\t6019\t1\t0\n")
    text = JOB.read_text()
    one_line = [ln for ln in text.splitlines() if ln.startswith(("START_CAP_KB=", "start_est() {"))]
    assert len(one_line) == 2
    script = (f'set -u\nBASE={shlex.quote(str(tmp_path))}; GIB={GIB}\n{_function(JOB, "peak_of")}\n'
              + "\n".join(one_line) + "\nfor c in fastlib build-cpu lib-cpu; do start_est $c; done\n")
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    assert got.stdout.split() == [str(2 * GIB)] * 3, got.stdout + got.stderr
    assert 2 == sched.UNMEASURED_PEAK_GIB                       # the one stated default
    assert text.count("$(start_est lib-cpu)") == 3 and "peak_of lib-cpu" not in text and "peak_of fastlib" not in text
    # the shapes: written by the keys step, named to the plan, the builds, the claim and the check programs' plan
    assert '--unit-shapes-out "$EV/unit-shapes.json"' in text
    assert text.index("export MOJOLEARN_UNIT_SHAPES=") < text.index("compile_sched.py plan --cores")
    assert '--budget-gib "$(( BUDGET_KB / GIB ))"' in text and text.count('"${PLAN_MEMORY[@]}"') == 2


def test_the_carried_tables_reach_a_new_box():
    """Written into the results (keep_records: every ten minutes, at the end, on TERM), kept whole in R2, and shipped by
    `up` before any job: the library history, the check programs' record and the shapes beside it."""
    job, central = JOB.read_text(), (ROOT / "tools/cpu_central.sh").read_text()
    for name in ("compile_history.tsv", "compile-costs.tsv", "compile-costs.tsv.shapes"):
        assert f'"$RES/{name}"' in job and f"'{name}'" in job, name
    ship = central[central.index("restore_ship() {"):]
    ship = ship[:ship.index("\n}\n")]
    assert "$CPC_HOME_BOX/compile_history.tsv" in ship and '"$p.shapes"' in ship
    assert "$CPC_HOME_BOX/ts-cache/compile-costs.tsv.shapes" in ship
    assert central.index("restore_ship || say") > central.index('"$DEVPOD" up "$CPC_KEY"')
    release = (ROOT / "tools/ops/capi_release_build_job.sh").read_text()
    assert 'export MOJOLEARN_COMPILE_HISTORY="$BASE/compile_history.tsv"' in release and "'compile_history.tsv'" in release


DRIVER = r"""
set -u
. "$1"
SCHED_HOME=$2; SCHED_TAG=$3; RES=$4; BUDGET_KB=$5; TOTAL_KB=$6; CORES=$7; BUSY_FILE=$SCHED_HOME/busy
SCHED_TICK=0.1; SCHED_REPORT_S=1; SCHED_RESERVE_S=0
say() { echo "$(date +%s.%N) [$SCHED_TAG] $*"; }
run_unit() {  # the unit sleeps its seconds (the name's last field), records the cores it was dealt, and passes
    local name=$1 secs=${1##*_}
    echo "$SCHED_UNIT_JOBS" > "$RES/got-$name"
    ( sleep "$secs"; echo 0 > "$RES/rc/$name" ) > /dev/null 2>&1 < /dev/null 7>&- 8>&- 9>&- &
    UNIT_PID=$!
}
if [ "${HOOK:-0}" = 1 ]; then
    sched_unit_seconds() { SCHED_SECS=${1##*_}; SCHED_SECS_MIN=$SCHED_SECS; }   # recorded: what the unit sleeps
fi
QUEUE=()
shift 7
for u in "$@"; do QUEUE+=("$u"); done
sched_loop
echo "LOOP-END $SCHED_TAG"
"""

_START = re.compile(r"^(\d+\.\d+) \[\w+\] start (\S+) \((.*)\)$")
_DONE = re.compile(r"^(\d+\.\d+) \[\w+\] done (\S+) rc=")


def _loop(tmp_path, tag, cores, budget, total, units, hook):
    home = tmp_path / f"box-{tag}"
    home.mkdir()
    (home / "busy").write_text("1.0\n")       # below 80 percent: the reason lines are printed
    res = tmp_path / tag
    (res / "rc").mkdir(parents=True)
    driver = tmp_path / "driver.sh"
    driver.write_text(DRIVER)
    env = dict(os.environ, HOOK="1" if hook else "0")
    got = subprocess.run(["bash", str(driver), str(SCHED), str(home), tag, str(res), str(budget), str(total),
                          str(cores), *units], capture_output=True, text=True, timeout=120, env=env)
    out = got.stdout
    assert f"LOOP-END {tag}" in out and "unbound" not in out + got.stderr, out + got.stderr
    starts = {m.group(2): (float(m.group(1)), m.group(3)) for m in map(_START.match, out.splitlines()) if m}
    dones = {m.group(2): float(m.group(1)) for m in map(_DONE.match, out.splitlines()) if m}
    return out, starts, dones, res


@needs_bash4
@needs_flock
def test_round_6_in_the_loop_the_slices_backfill_and_the_held_unit_starts_when_it_would_have(tmp_path):
    """The planted schedule: r1 runs 4 s holding 6 of 10 GiB; big (7 GiB) waits and holds its 7 GiB; four 1 GiB slices
    of 1 s each. The rule before: the slices wait for r1's end. BACKFILL: they start at once, end before r1, and big
    starts when it starts with no slices queued at all (the same schedule without them): never delayed."""
    budget, total = 10 * GIB, 12 * GIB
    run = [f"r1_4\tx\t{6 * GIB}", f"big_2\tx\t{7 * GIB}"]
    slices = [f"s{i}_1\tx\t{GIB}" for i in range(1, 5)]
    _out_b, base, _done_b, _ = _loop(tmp_path, "B", 8, budget, total, run, hook=True)
    out_o, old, done_o, _ = _loop(tmp_path, "O", 8, budget, total, run + slices, hook=False)
    _out_n, new, done_n, res_n = _loop(tmp_path, "N", 8, budget, total, run + slices, hook=True)
    names = [f"s{i}_1" for i in range(1, 5)]
    assert all(old[s][0] >= done_o["r1_4"] for s in names), (old, done_o)
    assert ("BELOW 80%: s1_1 waits: memory: needs 1.0 GiB: 6.0 GiB reserved by running units + 7.0 GiB held for waiting "
            "units (O-big_2) + 1.0 > budget 10.0 GiB; no backfill: its recorded seconds are unknown (only the memory "
            "beyond the holds)") in out_o, out_o
    assert all(new[s][0] < done_n["r1_4"] and done_n[s] <= done_n["r1_4"] for s in names), (new, done_n)
    assert all("BACKFILL: it runs 1 s (recorded) and the earliest running unit ends in " in new[s][1] for s in names)
    assert "the 7.0 GiB held (N-big_2) cannot be used" in new["s1_1"][1]
    assert all((res_n / "rc" / s).read_text().strip() == "0" for s in names + ["r1_4", "big_2"])
    rel_base = base["big_2"][0] - base["r1_4"][0]
    rel_new = new["big_2"][0] - new["r1_4"][0]
    assert rel_base >= 3.5 and abs(rel_new - rel_base) <= 1.0, (rel_base, rel_new)
    assert new["big_2"][0] >= done_n["r1_4"]


@needs_bash4
@needs_flock
def test_the_cores_held_or_dealt_never_exceed_the_cores(tmp_path):
    """A compile unit (jobs=0: its compiles hold compile cores, none here), a link-cpu-like unit (each=8) and six one-core
    slices on 8 cores: every start line's own count of the cores held or dealt on the box stays within the cores."""
    units = [f"bld_3\tx\t{GIB}\tjobs=0", f"lnk_2\tx\t{GIB // 2}\teach=8"]
    units += [f"sh{i}_1\tx\t{GIB // 4}" for i in range(1, 7)]
    out, starts, dones, res = _loop(tmp_path, "C", 8, 100 * GIB, 120 * GIB, units, hook=False)
    assert len(starts) == 8, out
    total = re.compile(r"(\d+) core\(s\) dealt \((fixed|each) (\d+)\); cores held or dealt on the box now: (\d+) of 8")
    for name, (_t, text) in starts.items():
        m = total.search(text)
        assert m, text
        assert int(m.group(1)) == int((res / f"got-{name}").read_text())   # what run_unit was handed
        assert int(m.group(4)) <= 8, text
    assert (res / "got-bld_3").read_text().strip() == "0" and (res / "got-lnk_2").read_text().strip() == "8"
    assert all(starts[f"sh{i}_1"][0] >= dones["lnk_2"] for i in range(1, 7)), (starts, dones)
    assert "BELOW 80%: sh1_1 waits: cores: 8 of 8 cores held or dealt" in out


@needs_bash4
def test_the_job_reads_its_recorded_seconds_per_task_from_peaks_tsv(tmp_path):
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("check\t5000\n"                          # a row of before (two columns): no seconds
                     "check\t1000\t30\t3\t1\n"                # 10 s a check: the fourth from last, dropped
                     "check\t1000\t40\t2\t1\n"                # 20
                     "check\t1000\t12\t4\t1\n"                # 3
                     "check\t1000\t90\t1\t1\n"                # 90
                     "link-cpu\t3072000\t-\t1\t8\n"           # no seconds
                     "build-cpu\t20000000\t1800\t1\t32\n")
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan" / "shard-7.tasks").write_text("a b c \n")
    body = _function(JOB, "load_unit_seconds") + _function(JOB, "sched_unit_seconds")
    script = f"""set -u
RES={shlex.quote(str(tmp_path))}
declare -A UNIT_SECS_MAX=() UNIT_SECS_MIN=()
{body}
load_unit_seconds {shlex.quote(str(peaks))}
for u in "shard-7 check" "build-cpu build-cpu" "link-cpu link-cpu" "shard-8 check"; do
    set -- $u; sched_unit_seconds "$1" "$2"; echo "$1 [$SCHED_SECS] [$SCHED_SECS_MIN]"
done
"""
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    assert got.stdout.splitlines() == ["shard-7 [270] [9]", "build-cpu [1800] [1800]", "link-cpu [] []",
                                       "shard-8 [] []"], got.stdout + got.stderr


def test_the_job_puts_every_compile_on_the_box_cores_in_the_order_of_work():
    job = JOB.read_text()
    # the QUEUE lines (THE CORES OF A UNIT, ONE TOTAL)
    assert 'QUEUE+=("build-cpu	build-cpu	$(start_est build-cpu)	lock	jobs=0")' in job
    assert 'QUEUE+=("fastchecks-$t	fastchecks	$(start_est fastchecks)	lock	jobs=0")' in job
    assert 'LINK_LINE="link-cpu	link-cpu	$LINK_PEAK	each=$LINK_JOBS"' in job
    assert "$(( LINK_JOBS * LINK_PEAK ))" not in job          # never one estimate of every linked compile again
    assert job.count('lock	jobs=0")') == 6                  # lib-cpu (three places), fastlib, build-cpu, fastchecks
    assert "upto=" not in job and "	low" not in job and "sched_unit_live" not in job
    # THE ORDER OF WORK: 0 the host library, 1 the CPU check programs, 2 the GPU-target libraries, 3 their programs
    for unit, prio in (("lib-cpu|libcore-cpu", 0), ("build-cpu", 1), ("fastlib-*", 2), ("fastchecks-*", 3)):
        assert re.search(re.escape(unit) + r'\) cmd=\((?:nice -n 10 )?env "\$\{LIB_SLOTS_ENV\[@\]\}" '
                         rf'MOJOLEARN_COMPILE_PRIORITY={prio} ', job), unit
    assert 'MOJOLEARN_BOX_JOBS_DIR="$BASE/jobs"' in job and "SCHED_HOME=$BASE;" in job
    assert job.count('NC_TS_JOBS="$CORES"') == 2               # the workers; the compile cores bound them
    assert 'NC_LINK_JOBS="${SCHED_UNIT_JOBS:-$LINK_JOBS}"' in job
    # the programs' memory from THE HISTORY, the records kept on TERM, the peaks rows as each unit ends
    assert 'NC_TS_LIB_PEAKS="$(lib_peaks_for host identical "$LIB_STORE/peaks.tsv")"' in job
    assert "keep_records\n    say \"STOPPED by TERM" in job and 'peaks_row "$name"' in job
    assert "replan_programs" in job and '--record "$TSC/compile-costs.tsv"' in job
    # the check programs hold a box core BEFORE their memory admission, outside compile_unit's timed span
    groups = (ROOT / "tools/ops/native_testsuite_groups.py").read_text()
    body = groups[groups.index("    def compile_waiting():"):]
    assert body.index("core = hold_core(took)") < body.index("unit = take()") < body.index('compile_unit "$0"')
    assert '"hold", "--name", "check"' in groups and "free_core(core)" in body


def test_no_library_program_or_verdict_key_moves():
    """The files of this lane and its audit are in no library, unit-store, verdict-table or check-program key; the one
    keyed file the audit edited, native_testsuite_groups.py, is a FAST_BUILD_INPUTS file (the fast program SET key:
    a set is taken whole only when it matches; round 6 stored none) and in no other key: the programs themselves are
    keyed by their own inputs (native_testsuite_cache), so each is still reused by its key. The variables that carry
    the cores and the compile cores are in no build environment key."""
    sys.path.insert(0, str(ROOT / "tools"))
    import bincache
    import capi_split
    import check_tiers
    import native_testsuite_cache
    import verdict_table
    touched = ("tools/ops/box_mem_sched.sh", "tools/ops/box_sched_decide.sh", "tools/ops/cpu_box_checks_job.sh",
               "tools/ops/compile_sched.py", "tools/cpu_central.sh")
    for path in touched + ("tools/ops/native_testsuite_groups.py",):
        assert path not in capi_split.KEY_BUILD and path not in check_tiers.LIBRARY_BUILD, path
        assert path not in verdict_table.FAST_TOOLS, path
        assert not check_tiers._under(path, check_tiers.ALL_ADAPTERS), path
        assert not check_tiers._under(path, check_tiers.RUN_MACHINERY), path
    for path in touched:
        assert path not in check_tiers.FAST_BUILD_INPUTS, path
    assert "tools/ops/native_testsuite_groups.py" in check_tiers.FAST_BUILD_INPUTS
    for var in ("NC_TS_JOBS", "NC_LINK_JOBS", "SCHED_UNIT_JOBS", "NC_TS_LIB_PEAKS"):
        assert not var.startswith(bincache.KEY_ENV_PREFIXES), var
        assert not var.startswith(native_testsuite_cache.TS_KEYED_ENV_PREFIXES), var
    for var in ("MOJOLEARN_COMPILE_SLOTS_DIR", "MOJOLEARN_COMPILE_SLOTS", "MOJOLEARN_COMPILE_PRIORITY",
                sched.BOX_JOBS_ENV):
        assert var not in capi_split.KEY_ENV, var
        assert not var.startswith(native_testsuite_cache.TS_KEYED_ENV_PREFIXES), var
    # the grouping (native_testsuite_groups.py plan, the programs' member lists: their cache keys) is given the
    # allocation's cores, never the cores a unit is dealt (NC_TS_JOBS reaches `compile --workers` only)
    ts = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    plan_call = ts[ts.index("native_testsuite_groups.py plan --column"):]
    plan_call = plan_call[:plan_call.index('> "$out/logs/testsuite-plan-')]
    assert '--cores "$cores"' in plan_call and "jobs" not in plan_call
    assert "jobs=${NC_TS_JOBS:-$cores}" in ts and "cores=$(alloc_cores)" in ts

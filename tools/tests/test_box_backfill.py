# SPDX-License-Identifier: Apache-2.0
"""THE CORES OF A UNIT and BACKFILL of the rented box's scheduler (tools/ops/box_mem_sched.sh, lane w670, 2026-12-23).

Round 6 (main tier, one 32-vCPU box in a 256 GB cgroup, budget 202.7 GiB) sat at 9.5 busy cores of 32 for an hour:
`reserved 114.4 of 202.7 GiB` with `93.8 GiB held for waiting units` (link-cpu's one estimate, 32 x 3000 MB), and four
2.0 GiB check slices waited. These tests plant that situation: the scheduler's own decision (sched_decide) with the
round's numbers, the real loop with fake units that sleep (the scheduler tests of tools/test_cpu_central.py), and the
job's readers of its records. No build, no network; bash 4 (the box's) and flock where the loop runs.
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
JOB = ROOT / "tools/ops/cpu_box_checks_job.sh"
GIB = 1048576


def _bash4() -> bool:
    if not shutil.which("bash"):
        return False
    return subprocess.run(["bash", "-c", "declare -A x=([a]=1)"], capture_output=True).returncode == 0


needs_bash4 = pytest.mark.skipif(not _bash4(), reason="the scheduler is bash 4 (the box's); macOS /bin/bash is 3.2")
needs_flock = pytest.mark.skipif(not shutil.which("flock"), reason="flock (util-linux) is on the box and the Linux runners")

# round 6, as the job computes it: TOTAL_KB = the 256 GB cgroup (250,000,000 kB), BUDGET_KB = 85 percent of it
TOTAL_KB = 250_000_000
BUDGET_KB = TOTAL_KB * 85 // 100                      # 212,500,000 kB: "202.7 GiB"
RUNNING_KB = 119_957_094                               # "114.4 GiB reserved by running units"
LINK_PEAK_KB = 3000 * 1024                             # NC_TS_LINK_PEAK_MB's default, no link-cpu row in peaks.tsv
LINK_OLD_KB = 32 * LINK_PEAK_KB                        # the old link-cpu line: LINK_JOBS x LINK_PEAK = "93.8 GiB"
SLICE_KB = 2 * GIB                                     # a check slice: peak_of check 2 GiB


def decide(**kw) -> dict:
    """One sched_decide with the given inputs (SCHED_D_<KEY>), and its reason in words (sched_why_text)."""
    values = dict(KIND="fixed", N=1, EST=SLICE_KB, RESERVED=0, HELD=0, HMIN=0, BUDGET=BUDGET_KB, CORES=32,
                  CORES_USED=0, SECS="", TFREE="")
    values.update(kw)
    who = values.pop("WHO", "")
    assigns = "\n".join(f"SCHED_D_{k}={shlex.quote(str(v))}" for k, v in values.items())
    script = (f'set -u\n. "$1"\n{assigns}\nsched_decide\n'
              'echo "OK=$SCHED_D_OK N=$SCHED_D_JOBS_N RES=$SCHED_D_RES HOW=$SCHED_D_HOW WAIT=$SCHED_D_WAIT CODE=$SCHED_D_CODE"\n'
              f'sched_why_text {shlex.quote(who)}\necho "WHY=$SCHED_WHY_TEXT"\n')
    got = subprocess.run(["bash", "-c", script, "x", str(SCHED)], capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    first, why = got.stdout.splitlines()[-2:]
    out = dict(f.split("=", 1) for f in first.split(" "))
    out["WHY"] = why[len("WHY="):]
    return out


@needs_bash4
def test_round_6_the_old_rule_waits_and_backfill_starts_the_slice():
    held = dict(RESERVED=RUNNING_KB, HELD=LINK_OLD_KB, HMIN=LINK_OLD_KB, CORES_USED=10, WHO="cpc1-0123-link-cpu")
    # the rule before (no recorded seconds): the 2.0 GiB slice waits behind the 93.8 GiB hold, and says exactly why
    old = decide(**held)
    assert (old["OK"], old["WAIT"], old["CODE"]) == ("0", "memory", "nosecs")
    assert old["WHY"] == ("memory: needs 2.0 GiB: 114.4 GiB reserved by running units + 93.8 GiB held for waiting units "
                          "(cpc1-0123-link-cpu) + 2.0 > budget 202.7 GiB; no backfill: its recorded seconds are unknown "
                          "(only the memory beyond the holds)")
    # BACKFILL: it fits the memory free of running reservations, the held unit cannot start now, and it ends (300 s)
    # before the earliest running unit (1800 s)
    new = decide(**held, SECS=300, TFREE=1800)
    assert (new["OK"], new["HOW"], new["N"], new["RES"]) == ("1", "backfill", "1", str(SLICE_KB))
    # it would end after a running unit: it waits (the held unit could start then)
    late = decide(**held, SECS=3600, TFREE=1800)
    assert (late["OK"], late["CODE"]) == ("0", "late")
    assert late["WHY"].endswith("no backfill: it runs 3600 s (recorded), past the earliest end of a running unit in 1800 s")
    # the running units' ends unknown (one has no record, or another job's unit runs): the rule before
    assert decide(**held, SECS=300, TFREE="")["CODE"] == "noend"
    # a held unit that can start NOW goes first: no backfill into the memory it would use
    fits = decide(RESERVED=100 * GIB, HELD=LINK_OLD_KB, HMIN=LINK_OLD_KB, EST=20 * GIB, SECS=1, TFREE=1800)
    assert (fits["OK"], fits["CODE"]) == ("0", "heldfits")
    # and nothing backfills past the memory free of running reservations
    big = decide(**held, EST=90 * GIB, SECS=1, TFREE=1800)
    assert (big["OK"], big["CODE"]) == ("0", "short")


@needs_bash4
def test_round_6_link_cpu_is_dealt_jobs_not_one_93_8_gib_estimate():
    # the old line: one fixed estimate of 32 linked compiles, which could not start beside 114.4 GiB
    old = decide(EST=LINK_OLD_KB, RESERVED=RUNNING_KB)
    assert (old["OK"], old["CODE"]) == ("0", "short")
    assert old["WHY"].endswith("only 88.3 GiB are free of running reservations")
    # each=32 over ONE compile's peak: with 10 of 32 cores dealt it starts at once with the 22 free cores (30 compiles'
    # memory would fit), reserving 22 peaks
    new = decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=RUNNING_KB, CORES_USED=10)
    assert (new["OK"], new["HOW"], new["N"], new["RES"]) == ("1", "fit", "22", str(22 * LINK_PEAK_KB))
    # memory, not cores, bounds it when the cores are free: floor((212,500,000 - 119,957,094) / 3,072,000) = 30
    assert decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=RUNNING_KB)["N"] == "30"
    # it waits only while not ONE compile fits (5 kB short of one here), and then for one job, never for all 32
    one = decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=BUDGET_KB - LINK_PEAK_KB + 5)
    assert (one["OK"], one["N"], one["WAIT"], one["CODE"]) == ("0", "0", "memory", "onejob")
    assert decide(KIND="each", N=32, EST=LINK_PEAK_KB, RESERVED=BUDGET_KB - LINK_PEAK_KB)["N"] == "1"


@needs_bash4
def test_the_cores_of_a_unit():
    # upto=N waits for a quarter of N, then takes every free core up to N
    assert decide(KIND="upto", N=32, CORES_USED=28)["CODE"] == "cores"
    got = decide(KIND="upto", N=32, CORES_USED=24)
    assert (got["OK"], got["N"]) == ("1", "8")
    assert decide(KIND="upto", N=32)["N"] == "32"
    # a library build (jobs=0) never waits for cores: its compiles wait for the compile slots
    assert decide(KIND="fixed", N=0, CORES_USED=32)["OK"] == "1"
    # a one-core unit waits when every core is dealt, and says so
    full = decide(CORES_USED=32)
    assert (full["OK"], full["WAIT"]) == ("0", "cores")
    assert full["WHY"].startswith("cores: 32 of 32 cores dealt to its tier (0 library compiles in them), it needs 1")
    # a fixed unit larger than the cores runs when its tier holds none
    assert decide(N=40)["OK"] == "1" and decide(N=40, CORES_USED=1)["OK"] == "0"


@needs_bash4
def test_the_free_cores_count_the_library_slots_and_every_jobs_entry(tmp_path):
    home, slots = tmp_path / "box", tmp_path / "slots"
    (home / "jobs").mkdir(parents=True)
    (slots / "run").mkdir(parents=True)
    live = [subprocess.Popen(["sleep", "60"]) for _ in range(3)]
    try:
        for p in live[:2]:                                    # two library compiles hold a slot
            (slots / "run" / str(p.pid)).write_text("trees\thost\tidentical\t-\t0\t0\n")
        (slots / "run" / "999999999").write_text("dead\n")    # a dead wrapper's entry: not counted
        (home / "jobs" / "A-link-cpu").write_text(f"{live[2].pid} 5 normal\n")
        (home / "jobs" / "B-build-cpu").write_text(f"{live[2].pid} 7 low\n")
        (home / "jobs" / "C-gone").write_text("999999999 4 normal\n")
        script = (f'set -u\n. "$1"\nSCHED_HOME={shlex.quote(str(home))}; SCHED_SLOTS_DIR={shlex.quote(str(slots))}\n'
                  'sched_cores_scan\necho "$SCHED_LIB_COMPILES $SCHED_CORES_NORMAL $SCHED_CORES_ALL"\n')
        got = subprocess.run(["bash", "-c", script, "x", str(SCHED)], capture_output=True, text=True, timeout=60)
        assert got.stdout.split() == ["2", "7", "14"], got.stdout + got.stderr
        assert not (home / "jobs" / "C-gone").exists()        # a dead unit's entry is dropped
    finally:
        for p in live:
            p.kill(); p.wait()


@needs_bash4
def test_an_upto_unit_counts_the_compiles_it_runs_now_never_more_than_dealt(tmp_path):
    home = tmp_path / "box"; (home / "jobs").mkdir(parents=True)
    unit = subprocess.Popen(["sleep", "60"])
    try:
        script = f'''set -u
. "$1"
SCHED_HOME={shlex.quote(str(home))}; SCHED_TAG=A
SCHED_PID[build-cpu]={unit.pid}; SCHED_JOBS[build-cpu]=32; SCHED_UPTO[build-cpu]=1; SCHED_TIER[build-cpu]=low
LIVE=''
sched_unit_live() {{ SCHED_LIVE=$LIVE; }}
LIVE=40; sched_jobs_live; cat "$SCHED_HOME/jobs/A-build-cpu"
LIVE=9; sched_jobs_live; cat "$SCHED_HOME/jobs/A-build-cpu"
LIVE=''; sched_jobs_live; cat "$SCHED_HOME/jobs/A-build-cpu"
'''
        got = subprocess.run(["bash", "-c", script, "x", str(SCHED)], capture_output=True, text=True, timeout=60)
        assert got.stdout.splitlines() == [f"{unit.pid} 32 low", f"{unit.pid} 9 low", f"{unit.pid} 32 low"], \
            got.stdout + got.stderr
    finally:
        unit.kill(); unit.wait()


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
    home = tmp_path / f"box-{tag}"; home.mkdir()
    (home / "busy").write_text("1.0\n")       # below 80 percent: the reason lines are printed
    res = tmp_path / tag; (res / "rc").mkdir(parents=True)
    driver = tmp_path / "driver.sh"; driver.write_text(DRIVER)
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
    starts when it starts with no slices queued at all (the same schedule without them)."""
    budget, total = 10 * GIB, 12 * GIB
    run = [f"r1_4\tx\t{6 * GIB}", f"big_2\tx\t{7 * GIB}"]
    slices = [f"s{i}_1\tx\t{GIB}" for i in range(1, 5)]
    _out_b, base, done_b, _ = _loop(tmp_path, "B", 8, budget, total, run, hook=True)
    out_o, old, done_o, _ = _loop(tmp_path, "O", 8, budget, total, run + slices, hook=False)
    out_n, new, done_n, res_n = _loop(tmp_path, "N", 8, budget, total, run + slices, hook=True)
    names = [f"s{i}_1" for i in range(1, 5)]
    # the rule before: every slice waits for r1 to end, and the minute report says why, with its own numbers
    assert all(old[s][0] >= done_o["r1_4"] for s in names), (old, done_o)
    assert ("BELOW 80%: s1_1 waits: memory: needs 1.0 GiB: 6.0 GiB reserved by running units + 7.0 GiB held for waiting "
            "units (O-big_2) + 1.0 > budget 10.0 GiB; no backfill: its recorded seconds are unknown (only the memory "
            "beyond the holds)") in out_o, out_o
    # BACKFILL: every slice starts and ends while r1 runs, each start line says why it was allowed
    assert all(new[s][0] < done_n["r1_4"] and done_n[s] <= done_n["r1_4"] for s in names), (new, done_n)
    assert all("BACKFILL: it runs 1 s (recorded) and the earliest running unit ends in " in new[s][1] for s in names)
    assert "the 7.0 GiB held (N-big_2) cannot be used" in new["s1_1"][1]
    assert all((res_n / "rc" / s).read_text().strip() == "0" for s in names + ["r1_4", "big_2"])
    # the held unit is never delayed: from r1's start, big starts when it does with no slices at all (one tick, and
    # the reaping of r1, of slack)
    rel_base = base["big_2"][0] - base["r1_4"][0]
    rel_new = new["big_2"][0] - new["r1_4"][0]
    assert rel_base >= 3.5 and abs(rel_new - rel_base) <= 1.0, (rel_base, rel_new)
    assert new["big_2"][0] >= done_n["r1_4"]


@needs_bash4
@needs_flock
def test_the_dealt_cores_never_exceed_the_cores_of_their_tier(tmp_path):
    """build-cpu-like and fastchecks-like units (upto=8 low), a link-cpu-like unit (each=8) and six one-core slices on
    8 cores: every start line's own count of the cores dealt on the box stays within the cores, the normal tier
    (the library's compiles, the checks, the linked compiles) counted alone and the low tier with everything."""
    units = [f"bld_3\tx\t{GIB}\tupto=8\tlow", f"fc1_2\tx\t{GIB}\tupto=8\tlow", f"lnk_2\tx\t{GIB // 2}\teach=8"]
    units += [f"sh{i}_1\tx\t{GIB // 4}" for i in range(1, 7)]
    out, starts, dones, res = _loop(tmp_path, "C", 8, 100 * GIB, 120 * GIB, units, hook=False)
    assert len(starts) == 9, out
    tiers = re.compile(r"(\d+) core\(s\) dealt \((fixed|upto|each) (\d+), (normal|low)\); cores dealt on the box now: "
                       r"normal (\d+) \(library compiles 0\), all (\d+), of 8")
    for name, (_t, text) in starts.items():
        m = tiers.search(text)
        assert m, text
        dealt, tier, normal, every = int(m.group(1)), m.group(4), int(m.group(5)), int(m.group(6))
        assert dealt == int((res / f"got-{name}").read_text())   # what run_unit was handed (SCHED_UNIT_JOBS)
        assert normal <= 8
        if tier == "low":
            assert every <= 8, text
    # build-cpu's like took every core; the second low unit waited for a quarter of them; the linked unit took its
    # 8 compiles beside the low tier and reserved 8 compiles' memory; the slices waited for the linked compiles' cores
    assert (res / "got-bld_3").read_text().strip() == "8" and (res / "got-lnk_2").read_text().strip() == "8"
    assert 2 <= int((res / "got-fc1_2").read_text()) <= 8
    assert "start lnk_2 (estimate 4.0 GiB" in out
    assert all(starts[f"sh{i}_1"][0] >= dones["lnk_2"] for i in range(1, 7)), (starts, dones)
    assert "BELOW 80%: waiting for cores: " in out and "BELOW 80%: sh1_1 waits: cores: 8 of 8 cores dealt" in out


@needs_bash4
def test_the_summary_line_mean_min_and_the_longest_stretch_below_80_percent(tmp_path):
    samples = tmp_path / "busy_cores.txt"; samples.write_text("30\n10\n5\n4\n31\n")
    log = tmp_path / "busy_reasons.tsv"
    log.write_text("1000\t30\t-\t\n1060\t10\tmemory\td1\n1120\t5\tmemory\td2\n1180\t4\tcores\td3\n1240\t31\t-\t\n")
    script = f'set -u\n. "$1"\nsched_busy_report {shlex.quote(str(samples))} {shlex.quote(str(log))} 32\n'
    got = subprocess.run(["bash", "-c", script, "x", str(SCHED)], capture_output=True, text=True, timeout=60)
    line = got.stdout.strip()
    assert line.startswith("busy cores mean 16.0, min 4.0 of 32 (5 samples); longest stretch below 80% (25.6 of 32): "
                           "3 min, "), line + got.stderr
    assert line.endswith(" UTC, lowest 4, cause: memory (d2)"), line
    log.write_text("1000\t30\t-\t\n")
    got = subprocess.run(["bash", "-c", script, "x", str(SCHED)], capture_output=True, text=True, timeout=60)
    assert got.stdout.strip().endswith("no stretch below 80% (25.6 of 32) in the minute reports"), got.stdout


def _function(path: Path, name: str) -> str:
    text = path.read_text()
    start = text.index(f"\n{name}() {{") + 1
    return text[start:text.index("\n}\n", start) + 3]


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


def test_the_job_deals_its_units_cores_through_the_variables_the_tools_already_read():
    job = JOB.read_text()
    # the QUEUE lines (THE CORES OF A UNIT)
    assert 'QUEUE+=("build-cpu	build-cpu	$(peak_of build-cpu $(( 40 * GIB )))	lock	upto=$CORES	low")' in job
    assert 'QUEUE+=("fastchecks-$t	fastchecks	$(peak_of fastchecks $(( 24 * GIB )))	lock	upto=$CORES	low")' in job
    assert 'LINK_LINE="link-cpu	link-cpu	$LINK_PEAK	each=$LINK_JOBS"' in job
    assert "$(( LINK_JOBS * LINK_PEAK ))" not in job          # never one estimate of every linked compile again
    assert job.count('lock	jobs=0")') == 4                  # lib-cpu (three places) and fastlib: the compile slots
    assert 'QUEUE+=("tools	tool-test-file	$TT_PEAK	each=$CORES")' in job
    # the cores reach the units through NC_TS_JOBS / NC_LINK_JOBS, which native_testsuite.sh already reads
    assert job.count('NC_TS_JOBS="${SCHED_UNIT_JOBS:-$CORES}"') == 2
    assert 'NC_LINK_JOBS="${SCHED_UNIT_JOBS:-$LINK_JOBS}"' in job
    ts = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "jobs=${NC_TS_JOBS:-$cores}" in ts and "jobs=${NC_LINK_JOBS:-" in ts
    assert "SCHED_SLOTS_DIR=$SLOTS_DIR" in job and "sched_busy_report" in job


def test_no_build_key_moves():
    """Every file this lane touched is in no library, unit-store, verdict-table or fast-check program-set key, and the
    variables that carry the cores (NC_TS_JOBS, NC_LINK_JOBS) are in no build environment key."""
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    sys.path.insert(0, str(ROOT / "tools"))
    import bincache
    import capi_split
    import check_tiers
    import native_testsuite_cache
    import verdict_table
    touched = ("tools/ops/box_mem_sched.sh", "tools/ops/cpu_box_checks_job.sh", "tools/ops/compile_sched.py",
               "tools/cpu_central.sh")
    for path in touched:
        assert path not in capi_split.KEY_BUILD and path not in check_tiers.LIBRARY_BUILD
        assert path not in check_tiers.FAST_BUILD_INPUTS and path not in verdict_table.FAST_TOOLS
        assert not check_tiers._under(path, check_tiers.ALL_ADAPTERS)
        assert not check_tiers._under(path, check_tiers.RUN_MACHINERY)
    for var in ("NC_TS_JOBS", "NC_LINK_JOBS", "SCHED_UNIT_JOBS"):
        assert not var.startswith(bincache.KEY_ENV_PREFIXES)
        assert not var.startswith(native_testsuite_cache.TS_KEYED_ENV_PREFIXES)
        assert var not in capi_split.KEY_ENV

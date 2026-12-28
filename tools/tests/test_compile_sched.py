# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/compile_sched.py (lane w57-board, 2026-12-13): the timing wrapper and its reading, the
start order by measured duration, the admission turn, the simulation and the build's log lines. The two real logs are
tools/tests/data/compile_board/: the library stage of box job cpc1-0105 (26 workers) and the laptop's Apple build of
ea51e7676f (one worker), their capi_split lines as the builds printed them. Lane w58-sched (same day): a compile is
ranked by the compiler's own seconds, and the history that ranks a build is keyed by target, mode and unit with the
toolchain; the logs of the Apple build of 684438c419 (host whole, metal while it still compiled) seed it. Nothing is
staged or compiled."""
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


def test_a_compile_is_ranked_by_the_compilers_seconds_never_by_the_calls():
    rank = sched.compiler_seconds
    # one compiler thread, CPU under real: the compiler did not have its core all the time; CPU is the unit's own
    seconds, basis = rank(704, 704.17, 665.39, 31.56, 1)
    assert (round(seconds, 2), basis) == (696.95, "cpu")
    # a compile slot's wait is in the call's 900 s and in neither of the compiler's figures
    assert rank(900, 700.0, 650.0, 20.0, 1) == (670.0, "cpu")
    # CPU above real (a phase on more threads): the wall the next build will see
    assert rank(300, 295.0, 600.0, 30.0, 1) == (295.0, "real")
    # more than one compiler thread: CPU over the threads would assume every phase is parallel
    assert rank(704, 704.17, 665.39, 31.56, 4) == (704.17, "real")
    assert rank(10, 9.5, -1.0, -1.0, 1) == (9.5, "real")       # only the real seconds were read
    assert rank(564) == (564.0, "elapsed")                      # a row without the compiler's own: as it is, marked


def _repo(tmp_path, name, pin):
    repo = tmp_path / name
    repo.mkdir()
    (repo / "pixi.toml").write_text('[workspace]\nname = "mojolearn"\n\n[dependencies]\nmojo = "%s"\nmax = "==26.7.0"\n' % pin)
    return repo


def test_the_toolchain_label_is_the_pin_read_without_a_process(tmp_path):
    assert sched.toolchain(_repo(tmp_path, "a", "==1.2.0")) == "mojo-1.2.0"
    assert sched.toolchain(_repo(tmp_path, "b", ">=1.3.0.dev2026121305,<2")) == "mojo-1.3.0.dev2026121305"
    assert sched.toolchain(tmp_path / "no-checkout") == "?"
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "pixi.toml").write_text("[dependencies]\nmax = \"==26.7.0\"\n")
    assert sched.toolchain(tmp_path / "c") == "?"
    assert sched.toolchain(ROOT).startswith("mojo-")            # this checkout's own pin reads


NEED = {"front": 2.2, "nnrt": 3.9, "trees": 2.5, "lmbyte": 0.7}
HOST_BUILD = {"nnrt": {"rc": 0, "seconds": 564, "peak_gib": 3.9, "real_s": 560.0, "user_s": 500.0, "sys_s": 20.0, "wait_s": 0.0},
              "front": {"rc": 0, "seconds": 107, "peak_gib": 2.2},                       # its seconds were not read
              "trees": {"rc": 1, "seconds": 12, "peak_gib": 1.0, "real_s": 11.0, "user_s": 10.0, "sys_s": 1.0}}
METAL_BUILD = {"nnrt": {"rc": 0, "seconds": 736, "peak_gib": 3.6, "real_s": 736.31, "user_s": 621.0, "sys_s": 64.43, "wait_s": 107.0}}


def test_a_metal_build_is_never_ranked_by_a_host_builds_seconds(tmp_path):
    # the Apple build: host, then metal, into ONE directory (one peaks.tsv, which the metal build used to rank by)
    repo, libs = _repo(tmp_path, "repo", "==1.2.0"), tmp_path / "libs"
    assert sched.record(libs, "host", "identical", repo, 1, HOST_BUILD, env={}, now=1000.0) == [
        str((libs / sched.HISTORY_NAME).resolve())]
    rows = {r["unit"]: r for r in sched.read_history(libs / sched.HISTORY_NAME)}
    assert sorted(rows) == ["front", "nnrt"]                               # trees stopped at an error: no row
    assert (rows["nnrt"]["compiler_s"], rows["nnrt"]["basis"], rows["nnrt"]["toolchain"]) == (520.0, "cpu", "mojo-1.2.0")
    assert (rows["front"]["compiler_s"], rows["front"]["basis"], rows["front"]["real_s"]) == (107.0, "elapsed", -1.0)
    assert (rows["nnrt"]["target"], rows["nnrt"]["mode"], rows["nnrt"]["threads"], rows["nnrt"]["when"]) == (
        "host", "identical", 1.0, 1000.0)
    names = ["front", "nnrt", "trees", "lmbyte"]
    sequence, how = sched.plan_order(names, NEED, "host", "identical", libs, repo, env={})
    assert sequence == ["trees", "lmbyte", "nnrt", "front"]                # never measured first, then the longest
    assert how == ("compiler seconds of host identical mojo-1.2.0, longest first; 2 never measured first: trees lmbyte; "
                   "1 by elapsed seconds of rows without the compiler's own: front")
    # the metal build of the same directory: the host rows are not its history; the memory order, said so
    sequence, how = sched.plan_order(names, NEED, "metal", "identical", libs, repo, env={})
    assert sequence == ["nnrt", "trees", "front", "lmbyte"]
    assert how == "no compiler seconds recorded for metal: largest memory first"
    # it writes its own rows beside the host's, and neither replaces the other
    sched.record(libs, "metal", "identical", repo, 1, METAL_BUILD, env={}, now=2000.0)
    rows = sched.read_history(libs / sched.HISTORY_NAME)
    assert [(r["target"], r["unit"], round(r["compiler_s"], 2), r["basis"]) for r in rows] == [
        ("host", "front", 107.0, "elapsed"), ("host", "nnrt", 520.0, "cpu"), ("metal", "nnrt", 685.43, "cpu")]
    sequence, how = sched.plan_order(names, NEED, "metal", "identical", libs, repo, env={})
    assert sequence == ["trees", "front", "lmbyte", "nnrt"]
    assert how == "compiler seconds of metal identical mojo-1.2.0, longest first; 3 never measured first: trees front lmbyte"
    assert sched.plan_order(names, NEED, "host", "identical", libs, repo, env={})[0] == ["trees", "lmbyte", "nnrt", "front"]
    # the order line a build prints from it reads back whole (no parenthesis inside the words)
    b = sched.parse_log("capi_split: metal identical, 4 libraries, up to 1 at once (10 cores allowed, 9 GiB for compiles, "
                        "peaks: measured) -> /x\ncapi_split: order (%s): %s\n" % (how, " ".join(sequence)))[0]
    assert (b["order_by"], b["order"]) == (how, sequence)


def test_the_history_prefers_its_toolchain_then_its_target_and_mode_then_its_target(tmp_path):
    repo, libs = _repo(tmp_path, "repo", "==1.2.0"), tmp_path / "libs"
    sched.record(libs, "host", "identical", repo, 1, HOST_BUILD, env={}, now=1000.0)
    names = ["front", "nnrt", "trees", "lmbyte"]
    # the pin moved: the same target's rows of the old toolchain still rank, and the line says which
    bumped = _repo(tmp_path, "bumped", "==1.3.0")
    sequence, how = sched.plan_order(names, NEED, "host", "identical", libs, bumped, env={})
    assert sequence == ["trees", "lmbyte", "nnrt", "front"]
    assert how == ("compiler seconds of host identical mojo-1.3.0, longest first; 2 never measured first: trees lmbyte; "
                   "2 from another toolchain: nnrt front; 1 by elapsed seconds of rows without the compiler's own: front")
    # another mode of the same target: last
    assert sched.plan_order(names, NEED, "host", "fast", libs, repo, env={})[1] == (
        "compiler seconds of host fast mojo-1.2.0, longest first; 2 never measured first: trees lmbyte; "
        "2 from another mode: nnrt front; 1 by elapsed seconds of rows without the compiler's own: front")

    # the memory plan takes a unit's peak from its own target and mode only (another toolchain's still; another
    # mode's and another target's never), with the stated margin, and the order can be given the rows already read
    with_margin = {"front": 2.2 * (1 + sched.PEAK_MARGIN), "nnrt": 3.9 * (1 + sched.PEAK_MARGIN)}
    assert sched.target_peaks(sched.history_for("host", "identical", libs, repo, env={})) == with_margin
    assert sched.target_peaks(sched.history_for("host", "identical", libs, bumped, env={})) == with_margin
    assert sched.target_peaks(sched.history_for("host", "fast", libs, repo, env={})) == {}
    assert sched.history_for("metal", "identical", libs, repo, env={}) == {}
    read = sched.history_for("host", "identical", libs, repo, env={})
    assert sched.plan_order(names, NEED, "host", "identical", tmp_path / "elsewhere", repo, env={}, got=read)[0] == sequence

    def row(target, mode, unit, tool, seconds, when):
        return {"target": target, "mode": mode, "unit": unit, "toolchain": tool, "compiler_s": seconds, "when": when}

    rows = [row("host", "identical", "a", "mojo-1.2.0", 10.0, 1.0), row("host", "identical", "a", "mojo-1.1.0", 99.0, 9.0),
            row("host", "identical", "a", "mojo-1.2.0", 12.0, 2.0), row("metal", "identical", "a", "mojo-1.2.0", 500.0, 99.0),
            row("host", "fast", "b", "mojo-1.2.0", 7.0, 5.0), row("host", "identical", "c", "?", 3.0, 5.0),
            row("host", "identical", "d", "mojo-1.2.0", 0.0, 5.0)]
    got = sched.match(rows, "host", "identical", "mojo-1.2.0")
    assert {u: (r["compiler_s"], r["tier"]) for u, r in got.items()} == {"a": (12.0, 0), "b": (7.0, 2), "c": (3.0, 1)}
    # an unknown toolchain is the same as none: the newest row of the target and mode
    assert sched.match(rows, "host", "identical", "?")["a"]["compiler_s"] == 99.0
    assert {u: r["compiler_s"] for u, r in sched.match(rows, "metal", "identical", "mojo-1.2.0").items()} == {"a": 500.0}
    assert sched.match(rows, "sm_89", "identical", "mojo-1.2.0") == {}
    assert sched.TIERS == ("this toolchain", "another toolchain", "another mode")


def test_a_failed_compile_keeps_the_last_good_row_and_a_good_one_replaces_it(tmp_path):
    repo, libs = _repo(tmp_path, "repo", "==1.2.0"), tmp_path / "libs"
    sched.record(libs, "host", "identical", repo, 1, HOST_BUILD, env={}, now=1000.0)
    failed = {"nnrt": {"rc": 1, "seconds": 9, "peak_gib": 1.0, "real_s": 8.0, "user_s": 7.0, "sys_s": 1.0}}
    assert sched.record(libs, "host", "identical", repo, 1, failed, env={}, now=1500.0) == []
    assert {r["unit"]: r["compiler_s"] for r in sched.read_history(libs / sched.HISTORY_NAME)} == {"front": 107.0, "nnrt": 520.0}
    again = {"nnrt": {"rc": 0, "seconds": 600, "peak_gib": 4.0, "real_s": 590.0, "user_s": 580.0, "sys_s": 5.0, "wait_s": 3.0}}
    sched.record(libs, "host", "identical", repo, 1, again, env={}, now=2000.0)
    rows = {r["unit"]: r for r in sched.read_history(libs / sched.HISTORY_NAME)}
    assert len(rows) == 2 and (rows["nnrt"]["compiler_s"], rows["nnrt"]["when"], rows["front"]["when"]) == (585.0, 2000.0, 1000.0)
    text = (libs / sched.HISTORY_NAME).read_text().splitlines()
    assert text[4].split("\t") == list(sched.HISTORY_COLUMNS) and all(line.startswith("#") for line in text[:4])
    assert text[6].split("\t")[:8] == ["host", "identical", "nnrt", "mojo-1.2.0", "585.00", "cpu", "600", "590.00"]
    assert [p.name for p in libs.iterdir()] == [sched.HISTORY_NAME]         # no lock file and no scratch file is left


def test_the_variable_carries_the_history_to_a_new_directory_and_a_file_that_cannot_be_written_fails_soft(tmp_path, capsys):
    repo = _repo(tmp_path, "repo", "==1.2.0")
    shared = tmp_path / "evidence" / "compile-history.tsv"
    env = {sched.HISTORY_ENV: str(shared)}
    first = tmp_path / "apple-aaa" / "libs"
    assert sched.record(first, "host", "identical", repo, 1, HOST_BUILD, env=env, now=1000.0) == [
        str((first / sched.HISTORY_NAME).resolve()), str(shared.resolve())]
    # the next commit's build goes into a new, empty directory: the variable's file ranks it
    second = tmp_path / "apple-bbb" / "libs"
    names = ["front", "nnrt", "trees", "lmbyte"]
    assert sched.plan_order(names, NEED, "host", "identical", second, repo, env=env)[0] == ["trees", "lmbyte", "nnrt", "front"]
    assert sched.plan_order(names, NEED, "host", "identical", second, repo, env={})[0] == ["nnrt", "trees", "front", "lmbyte"]
    # the files a build reads, each once: its own, the variable's, the one beside --peaks, the checkout's build/
    kept = repo / "build" / "capi_split" / "host_identical"
    kept.mkdir(parents=True)
    (kept / sched.HISTORY_NAME).write_text((first / sched.HISTORY_NAME).read_text())
    files = sched.history_files(first, repo, str(first / "peaks.tsv"), env)
    assert files == [first / sched.HISTORY_NAME, shared, kept / sched.HISTORY_NAME]
    assert sched.history_files(second, tmp_path / "no-checkout", "", {}) == []
    # a history that cannot be written is said and the build goes on
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    capsys.readouterr()
    assert sched.record(blocker / "libs", "host", "identical", repo, 1, HOST_BUILD, env={}, now=1.0) == []
    assert "the compile history was not written to" in capsys.readouterr().out
    # a file that is not a history, and a history with a column of a later version, both read
    (tmp_path / "other.tsv").write_text("unit\tseconds\tpeak_gib\test_gib\trc\nfront\t300\t6.00\t6.0\t0\n")
    assert sched.read_history(tmp_path / "other.tsv") == [] and sched.read_history("") == []
    later = tmp_path / "later.tsv"
    later.write_text("target\tmode\tunit\tcompiler_s\tnew_column\nhost\tidentical\tfront\t12.5\tx\nhost\tidentical\tbad\tn/a\tx\n")
    assert sched.read_history(later) == [{"target": "host", "mode": "identical", "unit": "front", "compiler_s": 12.5,
                                          "new_column": "x"}]
    sched.merge_history(later, sched.history_rows("host", "identical", "mojo-1.2.0", 1, METAL_BUILD, 5.0, "here"))
    assert [(r["unit"], r.get("new_column")) for r in sched.read_history(later)] == [("front", "x"), ("nnrt", "")]


def test_the_real_apple_logs_seed_a_history_per_target(tmp_path, capsys):
    # the laptop's build of 684438c419: the host column whole (26 libraries, 2,885 s; nnrt 564 s), the metal column as
    # its log stood while it still compiled (20 libraries). Lines of the form before the compiler's seconds existed
    host, metal = DATA / "apple-684438c419-build-host.log", DATA / "apple-684438c419-build-metal-running.log"
    b = sched.parse_log(host.read_text())[0]
    assert (b["target"], b["mode"], b["workers"], b["gib"], b["peaks"], b["status"], len(b["units"])) == (
        "host", "identical", 1, -2, "estimated", "PASS", 26)
    assert sum(u["seconds"] for u in b["units"]) == 2885 and max(b["units"], key=lambda u: u["seconds"])["unit"] == "nnrt"
    running = sched.parse_log(metal.read_text())[0]
    assert (running["target"], running["peaks"], running["status"], len(running["units"])) == ("metal", "measured", "", 20)
    out = tmp_path / "history.tsv"
    assert sched.main(["seed", "--log", str(host), "--log", str(metal), "--out", str(out), "--toolchain", "mojo-1.2.0"]) == 0
    said = capsys.readouterr().out
    assert "apple-684438c419-build-host.log: host identical, 26 libraries, 2885 compiler seconds (26 elapsed)" in said
    assert "apple-684438c419-build-metal-running.log: metal identical, 20 libraries, 2691 compiler seconds (20 elapsed)" in said
    assert "46 rows as toolchain mojo-1.2.0 into" in said
    repo = _repo(tmp_path, "repo", "==1.2.0")
    units = [u["unit"] for u in b["units"]]
    flat = {n: 1.0 for n in units}
    sequence, how = sched.plan_order(units, flat, "host", "identical", None, repo, env={}, more=[out])
    assert sequence[:5] == ["nnrt", "series", "meta", "stats", "trees"] and sequence[-1] == "nnscvi"
    assert how.startswith("compiler seconds of host identical mojo-1.2.0, longest first; 26 by elapsed seconds of rows "
                          "without the compiler's own: nnrt series meta ")
    # metal: its own seconds (nnrt 736, meta 245, lmcausal 231); the six it had not compiled yet are never measured
    sequence, how = sched.plan_order(units, flat, "metal", "identical", None, repo, env={}, more=[out])
    assert sequence[:9] == ["cluster", "evidence", "kernel", "nnscvi", "prep", "trees", "nnrt", "meta", "lmcausal"]
    assert "6 never measured first: cluster evidence kernel nnscvi prep trees" in how
    assert sched.plan_order(units, flat, "sm_89", "identical", None, repo, env={}, more=[out])[1] == (
        "no compiler seconds recorded for sm_89: largest memory first")
    # a log cut before its header has no target: nothing is seeded from it
    cut = tmp_path / "cut.log"
    cut.write_text("capi_split: front          rc=0   107s peak=2.2 GiB (est 2.3)\n")
    assert sched.main(["seed", "--log", str(cut), "--out", str(tmp_path / "none.tsv")]) == 1
    assert not (tmp_path / "none.tsv").exists()
    assert sched.main(["seed", "--log", str(tmp_path / "absent.log"), "--out", str(out)]) == 2
    capsys.readouterr()
    assert sched.main(["show", "--target", "metal", "--history", str(out), "--toolchain", "mojo-1.2.0", "--only"]) == 0
    shown = capsys.readouterr().out.splitlines()
    assert shown[0].startswith("compile_sched show: metal identical mojo-1.2.0; 1 history files: ")
    assert shown[2].split()[:6] == ["nnrt", "736.0", "elapsed", "this", "toolchain", "mojo-1.2.0"]
    assert shown[-1].startswith("20 libraries, 2691 compiler seconds")
    assert sched.main(["show", "--target", "gfx942", "--history", str(out), "--only"]) == 0
    assert "no compiler seconds recorded for gfx942" in capsys.readouterr().out


def test_the_build_ranks_by_the_history_of_its_target_and_writes_it():
    # capi_split `build` cannot run here (it compiles): its two calls are read. The order comes from plan_order with
    # the build's own target and mode, the rows go back through record, and peaks.tsv ranks nothing any more
    src = (ROOT / "tools" / "ops" / "capi_split.py").read_text()
    assert "compile_sched.plan_order([r[0] for r in roots], need, args.target, args.mode, out_dir, REPO," in src
    assert "compile_sched.record(out_dir, args.target, args.mode, REPO, jobs," in src
    # the memory plan: this target's own peaks before a peaks.tsv of unknown column, unless --peaks names one
    assert "measured = compile_sched.history_for(args.target, args.mode, out_dir, REPO, peaks_path)" in src
    assert "        if not args.peaks:\n            peaks.update(compile_sched.target_peaks(measured))\n" in src
    assert "peaks_path, got=measured)" in src
    assert "durations" not in src and not hasattr(sched, "durations") and not hasattr(sched, "history")
    assert src.index("compile_sched.plan_order(") < src.index("threads = [threading.Thread(") < src.index("compile_sched.record(")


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
    # (audit w645a: `foreign_compiles` RECOGNIZES a running compiler by its program name, read from /proc; that names
    # no command line this file builds: the words refused are a command list's `["mojo"`, the flags and the threads)
    for word in ('["mojo"', "--emit", "MOJOLEARN_COMPILE_JOBS", "target_flags"):
        assert word not in body, word   # nothing here names the compiler, its flags or its threads


def test_a_failed_compiles_peak_is_read_at_its_reservation_never_below(tmp_path):
    # audit w590a (cpc1-0001: trees failed at 0.6 GiB, estimated 7.0): a unit whose only measurement is a failed
    # compile is planned at the larger of its peak and the reservation that build gave it, the measured peak kept
    peaks = tmp_path / "peaks.tsv"
    peaks.write_text("unit\tseconds\tpeak_gib\test_gib\trc\n"
                     "front\t300\t5.10\t4.0\t0\n"      # a good compile: kept byte for byte
                     "trees\t40\t0.60\t7.0\t1\n"       # failed low: read at 7.0
                     "prep\t900\t25.60\t3.3\t1\n"      # failed above its estimate: the peak stands (a lower bound)
                     "stats\t5\t-1.00\t2.7\t-9\n")     # no peak read: the reservation
    assert sched.fold_failed_peaks(peaks) == 2
    rows = peaks.read_text().splitlines()
    assert rows[0] == "unit\tseconds\tpeak_gib\test_gib\trc\tfailed_peak_gib"
    assert rows[1:] == ["front\t300\t5.10\t4.0\t0", "trees\t40\t7.00\t7.0\t1\t0.60", "prep\t900\t25.60\t3.3\t1",
                        "stats\t5\t2.70\t2.7\t-9\t-1.00"]
    assert cs.read_peaks(str(peaks)) == {"front": 5.1, "trees": 7.0, "prep": 25.6, "stats": 2.7}
    # folded once: a second pass changes nothing, and a missing file is no error
    before = peaks.read_text()
    assert sched.fold_failed_peaks(peaks) == 0 and peaks.read_text() == before
    assert sched.fold_failed_peaks(tmp_path / "none.tsv") == 0
    # capi_split.py's own kept rows (a build of chosen units) are copied as written, so a folded row stays folded
    assert cs.kept_peak_lines(before, {"front": None}) == rows[2:]
    # the caller folds around every split build of the box; nothing of it is in a key
    store = (ROOT / "tools" / "ops" / "unit_store.py").read_text()
    assert store.count("compile_sched.fold_failed_peaks(out_dir / \"peaks.tsv\")") == 2
    assert not [rel for rel in cs.KEY_BUILD if rel.endswith(("unit_store.py", "compile_sched.py"))]


# ---------------------------------------------------------------- THE BOX'S COMPILE CORES and THE PLAN (lane w645)

def test_the_slot_wrapper_goes_first_only_when_the_job_names_the_slots():
    timing = ["/usr/bin/time", "-f", "MOJOLEARN_PEAK_KB %M\\nMOJOLEARN_TIME %e %U %S"]
    assert sched.time_prefix("linux", True, {}) == timing
    got = sched.time_prefix("linux", True, {sched.SLOTS_DIR_ENV: "/root/cpu-checks/compile-slots"})
    assert got[1:5] == ["-B", str(Path(sched.__file__).resolve()), "slot", "--"] and got[5:] == timing
    assert sched.time_prefix("linux", False, {sched.SLOTS_DIR_ENV: "/x"})[3:] == ["slot", "--"]
    # what is compiled stays capi_split's: the wrapper is in no key, and it only waits and runs the line it is given
    assert not [rel for rel in cs.KEY_BUILD if rel.endswith("compile_sched.py")]
    src = Path(sched.__file__).read_text()
    body = src[src.index("def cmd_slot(a):"):src.index("def running_units(")]
    assert "subprocess.Popen(argv)" in body and "env=" not in body.split("subprocess.Popen(argv)")[0].split("take_slot(")[1]


def test_a_compile_line_names_its_unit_target_and_mode():
    cmd = ["mojo", "build", "-j", "1", "--emit", "shared-lib", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1", "-I", ".", "-o"]
    assert sched.compile_unit(cmd + ["/o/libmojolearn_unit_trees.so", "capi/split/unit_trees.mojo"])[:3] == (
        "trees", "host", "identical")
    assert sched.compile_unit(cmd[:6] + ["-o", "/o/libmojolearn_core_sm_80_fast.so", "r.mojo"])[:3] == (
        "front", "sm_80", "fast")
    assert sched.compile_unit(["mojo", "build", "-o", "/o/libmojolearn_unit_nnrt_gfx942_fast.so"])[:3] == (
        "nnrt", "gfx942", "fast")
    assert sched.compile_unit(["mojo", "build", "-o", "/o/libmojolearn_core.dylib"])[:3] == ("front", "host", "fast")
    assert sched.compile_unit(["true"])[:3] == ("?", "?", "?")


def test_waiting_compiles_take_free_cores_by_priority_then_longest_first(tmp_path):
    # the host library (priority 0) before a GPU-target one (1); a never-measured unit first; then the longest
    assert sorted([sched.slot_rank(1, 900.0, 1), sched.slot_rank(0, 10.0, 5), sched.slot_rank(0, None, 9),
                   sched.slot_rank(0, 600.0, 2)]) == [sched.slot_rank(0, None, 9), sched.slot_rank(0, 600.0, 2),
                                                      sched.slot_rank(0, 10.0, 5), sched.slot_rank(1, 900.0, 1)]
    import os
    import subprocess
    d = tmp_path / "slots"
    (d / "wait").mkdir(parents=True)
    me = os.getpid()
    # a live wrapper (its command line names this module, as /proc shows a real one): a waiter ranking before this one
    waiter = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "compile_sched.py"])
    try:
        other = waiter.pid
        (d / "wait" / str(other)).write_text("0\t-\t1\tfront\thost\tidentical\t-\n")
        (d / "wait" / "999999999").write_text("0\t-\t0\tgone\thost\tidentical\t-\n")   # no such process: removed
        stops = []

        def clock(_s):
            stops.append(1)
            (d / "wait" / str(other)).unlink()   # the one ahead took its core and left

        fd, i = sched.take_slot(d, 1, me, sched.slot_rank(1, 50.0, 2), clock=clock, others=lambda: 0)
    finally:
        waiter.kill()
        waiter.wait()
    assert (i, len(stops)) == (0, 1) and not (d / "wait" / "999999999").exists()
    # the core is held for the compile's life: no other waiter gets it, and it is free again when let go
    assert sched._try_slot(d, 0) is None and sched.free_slots(d, 1) == []
    os.close(fd)
    assert sched.free_slots(d, 2) == [0, 1]


def test_the_wrapper_runs_the_command_and_passes_its_exit_on(tmp_path, monkeypatch):
    monkeypatch.setenv(sched.SLOTS_DIR_ENV, str(tmp_path / "slots"))
    monkeypatch.setenv(sched.SLOTS_ENV, "2")
    assert sched.main(["slot", "--", sys.executable, "-c", "import sys; sys.exit(3)"]) == 3
    assert sched.main(["slot", "--", sys.executable, "-c", "pass"]) == 0
    assert not list((tmp_path / "slots" / "wait").iterdir()) and not list((tmp_path / "slots" / "run").iterdir())
    assert sched.free_slots(tmp_path / "slots", 2) == [0, 1]


def test_the_plan_of_three_builds_on_shared_cores_by_hand():
    builds = [("host identical", 0, {"a": (100.0, True), "b": (50.0, True)}),
              ("sm_80 fast", 1, {"x": (80.0, True), "y": (10.0, False)})]
    sim = sched.simulate_slots(builds, 2)
    # a and b first (the host library); y, never measured, before x; x on the core b leaves after y
    assert sim["start"] == {("host identical", "a"): 0.0, ("host identical", "b"): 0.0, ("sm_80 fast", "y"): 50.0,
                            ("sm_80 fast", "x"): 60.0}
    assert sim["done"] == {"host identical": 100.0, "sm_80 fast": 140.0} and sim["wall_s"] == 140.0
    assert sched.running_series(sim["start"], sim["end"], 50.0) == [2, 2, 1]
    # the cap: (staging + compiles + tests) x margin, + the upload, in whole minutes
    assert sched.plan_cap(1231.0, 0.0, 600.0, 1.5, 20) == 66
    lines, cap = sched.plan_text(builds, 2, tests_s=60.0)
    assert cap == sched.plan_cap(140.0, 60.0) and lines[-1].endswith("= %d min" % cap)
    assert any(line.startswith("PLAN expected busy cores of 2: 0m 2") for line in lines)
    assert any("1 never measured, counted at 10 s each (the median of the units with recorded seconds): y" in line
               for line in lines)
    # a unit with no row counts at the median of its target's measured ones (lane w962: never at the longest)
    got = {"a": {"compiler_s": 30.0}, "b": {"compiler_s": 70.0}, "d": {"compiler_s": 1200.0}}
    assert sched.plan_seconds(["a", "b", "c"], got) == {"a": (30.0, True), "b": (70.0, True), "c": (70.0, False)}
    # a target with no row: the median of the history's rows of the build's mode, else of every row, else the default
    rows = [{"mode": "identical", "compiler_s": 10.0}, {"mode": "identical", "compiler_s": 30.0},
            {"mode": "fast", "compiler_s": 500.0}]
    assert sched.plan_seconds(["c"], {}, rows, "identical") == {"c": (20.0, False)}
    assert sched.plan_seconds(["c"], {}, rows, "other") == {"c": (30.0, False)}
    assert sched.plan_seconds(["c"], {}) == {"c": (sched.UNMEASURED_DEFAULT_S, False)}


def test_a_round_of_new_units_asks_a_cap_the_queue_grants():
    # round r50: 72 libraries with no row on 32 cores; at 3,600 s each their three waves alone passed the queue's 180 minutes
    units = ["u%02d" % i for i in range(72)]
    lines, cap = sched.plan_text([("host identical", 0, sched.plan_seconds(units, {}))], 32)
    # three waves of 163 s: (600 + 489) x 1.5 = 1,633.5 s, 28 minutes in whole ones, and the 20 of the upload
    assert cap == 48 and any("72 never measured, counted at 163 s each" in line for line in lines)


def test_the_plan_command_reads_a_history_and_a_unit_map(tmp_path, capsys):
    import json
    (tmp_path / "map.json").write_text(json.dumps({"units": [{"unit": "trees"}, {"unit": "linear"}]}))
    rows = [{"target": "host", "mode": "identical", "unit": u, "toolchain": sched.toolchain(), "compiler_s": s,
             "basis": "cpu", "seconds": s, "real_s": s, "user_s": s, "sys_s": 0.0, "wait_s": 0.0, "threads": 1.0,
             "peak_gib": 1.0, "host": "t", "when": 1.0} for u, s in (("front", 300.0), ("trees", 700.0), ("linear", 300.0))]
    (tmp_path / "h.tsv").write_text(sched.history_text(rows))
    assert sched.main(["plan", "--cores", "32", "--build", "host:identical:0", "--build", "sm_80:fast:1", "--only",
                       "--history", str(tmp_path / "h.tsv"), "--units-map", str(tmp_path / "map.json")]) == 0
    out = capsys.readouterr().out
    assert "PLAN host identical (priority 0): 3 libraries, 1300 compiler seconds recorded, longest trees 700 s" in out
    # sm_80 has no row: every unit counted at the median of the history's (300, 300, 700), and it is said
    assert "PLAN sm_80 fast (priority 1): 3 libraries" in out and "3 never measured, counted at 300 s each" in out
    # 6 compiles on 32 cores: all at once, the wall is the longest (trees, 700 s)
    assert out.strip().splitlines()[-1] == "CAP %d" % sched.plan_cap(700.0)


# ---------------------------------------------------------------- audit w645a: the cases the lane's tests left out

def test_a_killed_holder_never_keeps_its_core(tmp_path):
    # a stale token must not shrink the box for the rest of the job: the lock dies with its process (flock), and the
    # run entry of a process that is gone is removed where it is read
    import os
    import signal
    import subprocess
    d = tmp_path / "slots"
    (d / "run").mkdir(parents=True)
    code = ("import sys, time; sys.path.insert(0, %r); import compile_sched as s; fd = s._try_slot(%r, 0); "
            "print('held' if fd is not None else 'no', flush=True); time.sleep(120)" % (str(ROOT / "tools" / "ops"), str(d)))
    holder = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert sched.free_slots(d, 2) == [1]
        (d / "run" / str(holder.pid)).write_text("u1\thost\tidentical\t/o/libmojolearn_unit_u1.so\t0\t1\n")
        os.kill(holder.pid, signal.SIGKILL)
        holder.wait()
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait()
    assert sched.free_slots(d, 2) == [0, 1]
    assert sched.running_units(d) == {} and not (d / "run" / str(holder.pid)).exists()


def _proc(root, pid, argv, nice=0):
    p = root / str(pid)
    p.mkdir(parents=True)
    (p / "cmdline").write_bytes(b"\0".join(w.encode() for w in argv) + b"\0")
    # /proc/<pid>/stat: pid (comm) state, then fields 4..; the nice is field 19
    (p / "stat").write_text("%d (%s) %s\n" % (pid, Path(argv[0]).name, " ".join(["R"] + ["0"] * 15 + [str(nice)] + ["0"] * 5)))


def test_the_check_programs_compiles_hold_cores_no_slot_names(tmp_path):
    proc = tmp_path / "proc"
    _proc(proc, 101, ["/env/bin/mojo", "build", "-j", "1", "-o", "/w/build/ts/prog_a", "checks/a_check.mojo"])  # a check
    _proc(proc, 102, ["mojo", "build", "-j", "1", "--emit", "shared-lib", "-o", "/o/libmojolearn_unit_trees.so", "r.mojo"])
    _proc(proc, 103, ["mojo", "build", "-o", "/w/fast/prog_b", "b.mojo"], nice=10)   # a GPU-target fast program: nice 10
    _proc(proc, 104, ["python3", "x.py", "mojo", "build"])
    _proc(proc, 105, ["mojo", "run", "x.mojo"])
    (proc / "self").mkdir()
    assert sched.foreign_compiles(str(proc)) == 1
    assert sched.foreign_compiles(str(tmp_path / "none")) == 0
    # a waiter at the head takes a free core only while the cores its peers hold plus those compiles leave one
    d = tmp_path / "slots"
    (d / "wait").mkdir(parents=True)
    held = sched._try_slot(d, 0)
    running = [2]

    def clock(_s):
        running[0] -= 1   # a check program's compile ended

    fd, i = sched.take_slot(d, 3, 1, sched.slot_rank(0, 100.0, 1), clock=clock, others=lambda: running[0])
    assert (i, running[0]) == (1, 1)   # 3 cores, 1 held, 2 checks: waited; 1 check left: one free core, taken
    import os
    os.close(fd)
    os.close(held)


def test_the_plan_is_the_schedule_on_the_cores_never_all_at_once():
    # 75 libraries (round 5's three builds of 25) of 100 s on 32 cores: three waves, 300 s, not 100
    builds = [(label, prio, {"u%02d" % k: (100.0, True) for k in range(25)})
              for label, prio in (("host identical", 0), ("sm_80 fast", 1), ("gfx942 fast", 1))]
    sim = sched.simulate_slots(builds, 32)
    assert sim["wall_s"] == 300.0 and sim["done"]["host identical"] == 100.0
    assert sched.running_series(sim["start"], sim["end"], 100.0)[:3] == [32, 32, 11]


def test_the_cap_of_three_targets_on_one_box_by_hand():
    # 4 cores; host a 100, b 60 first; then longest first across the two GPU targets: x 90, p 80 at 0, y 30 on b's
    # core at 60, q 20 on p's at 80: the wall is 100 s; the cap (600 + 100) x 1.5 = 1,050 s -> 18 min, + 20
    builds = [("host identical", 0, {"a": (100.0, True), "b": (60.0, True)}),
              ("sm_80 fast", 1, {"x": (90.0, True), "y": (30.0, True)}),
              ("gfx942 fast", 1, {"p": (80.0, True), "q": (20.0, True)})]
    sim = sched.simulate_slots(builds, 4)
    assert sim["start"][("sm_80 fast", "y")] == 60.0 and sim["start"][("gfx942 fast", "q")] == 80.0
    assert sim["done"] == {"host identical": 100.0, "sm_80 fast": 90.0, "gfx942 fast": 100.0} and sim["wall_s"] == 100.0
    lines, cap = sched.plan_text(builds, 4)
    assert cap == 38 == sched.plan_cap(100.0, 0.0, 600.0, 1.5, 20)
    # the same three on three boxes of 4 cores, one target each: each box's own wall
    assert [sched.simulate_slots([b], 4)["wall_s"] for b in builds] == [100.0, 90.0, 80.0]
    # a measured staging replaces the default
    assert sched.plan_text(builds, 4, staging_s=60.0)[1] == sched.plan_cap(100.0, 0.0, 60.0) == 24


# ---------------------------------------------------------------- THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE (w873)

#: a split of three units, before and after the cut of round r41: prep's host stages moved behind a new seam into
#: `stagetests`; prep keeps its name, its root and its row of the map
MAP_BEFORE = {"front": {"overlay": {"core/seam_prep.mojo": "f/seam_prep.mojo", "core/function_rows.mojo": "f/rows.mojo"}},
              "units": [{"unit": "prep", "root": "u/prep.mojo", "families": []},
                        {"unit": "trees", "root": "u/trees.mojo", "families": [3]}]}
MAP_AFTER = {"front": {"overlay": dict(MAP_BEFORE["front"]["overlay"], **{"prep/seam_stages.mojo": "f/seam_stages.mojo"})},
             "units": MAP_BEFORE["units"] + [{"unit": "stagetests", "root": "u/stagetests.mojo", "families": []}]}
CALLS_BEFORE = {"core/seam_prep.mojo": {"prep"}, "core/function_rows.mojo": {"trees"}}
CALLS_AFTER = {"core/seam_prep.mojo": {"prep"}, "core/function_rows.mojo": {"trees", "stagetests"},
               "prep/seam_stages.mojo": {"stagetests"}}
FILES_BEFORE = {"front": {"core/seam_prep.mojo", "core/function_rows.mojo"}, "prep": {"prep/a.mojo", "prep/stages.mojo"},
                "trees": {"trees/t.mojo", "core/seam_prep.mojo", "core/function_rows.mojo"}}
FILES_AFTER = {"front": FILES_BEFORE["front"], "prep": {"prep/a.mojo", "prep/new.mojo", "prep/seam_stages.mojo"},
               "trees": FILES_BEFORE["trees"], "stagetests": {"prep/stages.mojo"}}


def _row(unit, seconds, peak, when, shape, target="host", mode="identical"):
    return {"target": target, "mode": mode, "unit": unit, "toolchain": sched.toolchain(), "compiler_s": seconds,
            "basis": "cpu", "seconds": seconds, "real_s": seconds, "user_s": seconds, "sys_s": 0.0, "wait_s": 0.0,
            "threads": 1.0, "peak_gib": peak, "host": "t", "when": when, "shape": shape}


def _shapes(tmp_path):
    import json
    before = sched.unit_shapes(MAP_BEFORE, FILES_BEFORE, CALLS_BEFORE)
    after = sched.unit_shapes(MAP_AFTER, FILES_AFTER, CALLS_AFTER)
    path = tmp_path / "unit-shapes.json"
    path.write_text(json.dumps(after))
    return before, after, path


def test_a_cut_moves_the_shape_of_the_unit_it_cut_and_of_no_other(tmp_path):
    before, after, path = _shapes(tmp_path)
    assert before["prep"] != after["prep"]
    # an ordinary new module, and one more unit named by a routing table, move nothing
    assert before["trees"] == after["trees"] and before["front"] == after["front"]
    # a seam that calls another unit than before is a cut too; a moved row of the map as well
    calls = dict(CALLS_AFTER, **{"core/seam_prep.mojo": {"stagetests"}})
    assert sched.unit_shapes(MAP_AFTER, FILES_AFTER, calls)["trees"] != after["trees"]
    rows = dict(MAP_AFTER, units=[dict(MAP_AFTER["units"][0], member_rows=["x.mojo"])] + MAP_AFTER["units"][1:])
    assert sched.unit_shapes(rows, FILES_AFTER, CALLS_AFTER)["prep"] != after["prep"]
    assert sched.read_shapes(str(path)) == after
    assert sched.read_shapes("") is None and sched.read_shapes(str(tmp_path / "none")) is None


def test_a_planted_stale_estimate_never_plans_and_the_carried_measurement_overrides_it(tmp_path):
    """The fault injections of round r41: prep's 56 GiB of before the cut is planted in the history AND in the build
    directory's peaks.tsv; a missing measurement takes the stated default and says so."""
    before, after, path = _shapes(tmp_path)
    repo = _repo(tmp_path, "repo", "==1.2.0")   # (its own build/ holds no history: the laptop's would be read)
    env = {sched.SHAPES_ENV: str(path), sched.HISTORY_ENV: str(tmp_path / "h.tsv")}
    libs = tmp_path / "libs"
    libs.mkdir()
    stale_table = "unit\tseconds\tpeak_gib\test_gib\trc\nprep\t428\t56.00\t56.0\t0\ntrees\t700\t3.20\t3.2\t0\n"
    (libs / "peaks.tsv").write_text(stale_table)
    planted = [_row("prep", 428.0, 56.0, 1.0, before["prep"]), _row("trees", 700.0, 3.2, 1.0, before["trees"])]
    (tmp_path / "h.tsv").write_text(sched.history_text(planted))
    units = ["prep", "trees", "stagetests"]
    said = sched.write_planned_peaks(libs, units, "host", "identical", repo, env)
    # (lane w976: the default is the median of the measured ones, here trees' alone)
    assert said == ("memory plan host identical: 1 of 3 units at their carried peak plus 5%; 2 at the default 3.4 GiB "
                    "(the median of the measured ones): prep (its record, 56.0 GiB, is of another cut of the unit), "
                    "stagetests (never measured)")
    got = cs.read_peaks(str(libs / "peaks.tsv"))
    assert got == {"prep": 3.36, "stagetests": 3.36, "trees": 3.36}
    # capi_split.py's own update from the history (target_peaks over history_for) does not bring the stale figure back,
    # and the unit ranks as never measured: first
    rows = sched.history_for("host", "identical", libs, repo, env=env)
    assert "prep" not in rows and "prep" not in sched.target_peaks(rows)
    assert sched.order(units, got, {u: r["compiler_s"] for u, r in rows.items()}) == ["prep", "stagetests", "trees"]
    # the build measures it (record writes the shape): the next plan reserves the measurement plus the margin
    built = {"prep": {"rc": 0, "seconds": 128, "peak_gib": 1.04, "real_s": 128.0, "user_s": 126.0, "sys_s": 2.0}}
    sched.record(libs, "host", "identical", repo, 1, built, env=env, now=2.0)
    assert {r["unit"]: r["shape"] for r in sched.read_history(tmp_path / "h.tsv")
            if r["toolchain"] == "mojo-1.2.0"}["prep"] == after["prep"]
    said = sched.write_planned_peaks(libs, units, "host", "identical", repo, env)
    # (1.04 and 3.2 measured, 5 percent more each: the median is 2.226)
    assert "1 at the default 2.2 GiB (the median of the measured ones): stagetests (never measured)" in said
    assert cs.read_peaks(str(libs / "peaks.tsv"))["prep"] == round(1.04 * 1.05, 3)
    # a failed compile that reached more than the default bounds the next reservation from below
    (libs / "peaks.tsv").write_text("unit\tseconds\tpeak_gib\test_gib\trc\nstagetests\t9\t25.60\t10.0\t1\n")
    sched.write_planned_peaks(libs, units, "host", "identical", repo, env)
    assert cs.read_peaks(str(libs / "peaks.tsv"))["stagetests"] == 25.6
    # no history of the column at all: the directory's own table stands, and it is said
    (libs / "peaks.tsv").write_text(stale_table)
    assert "no compile history of this column" in sched.write_planned_peaks(libs, units, "gfx942", "fast", repo, env)
    assert (libs / "peaks.tsv").read_text() == stale_table


def test_an_unmeasured_unit_is_reserved_at_the_median_so_new_units_do_not_idle_the_box():
    # lane w976, round r50's first plan by hand: 72 libraries never measured on 32 cores in 202 GiB. At 10 GiB each
    # 20 compile at once and 12 cores wait; at the stated default all 32 do
    units = ["u%02d" % i for i in range(72)]
    got = {"a": {"tier": 0, "peak_gib": 1.0}, "b": {"tier": 0, "peak_gib": 2.0}, "c": {"tier": 0, "peak_gib": 8.0},
           "d": {"tier": 2, "peak_gib": 90.0}}   # (another mode's measurement says nothing of this one's memory)
    assert {k: round(v[0], 3) for k, v in sched.carried_peaks(["a", "new", "d"], got).items()} == {
        "a": 1.05, "new": 2.1, "d": 2.1}
    none = sched.carried_peaks(units, {})
    assert {v[0] for v in none.values()} == {sched.UNMEASURED_PEAK_GIB}
    assert "72 at the default 2.0 GiB (none measured): " in sched.carried_text(none)
    builds = [("h", 0, {u: (100.0, False) for u in units})]
    before = sched.simulate_slots(builds, 32, {"h": dict.fromkeys(units, 10.0)}, 202.0)
    after = sched.simulate_slots(builds, 32, {"h": {u: v[0] for u, v in none.items()}}, 202.0)
    # before: four waves of 20, 20, 20, 12, twelve cores idle for memory in the first three; after: 32, 32, 8, none
    assert (before["wall_s"], before["held_s"]) == (400.0, 3600.0) and (after["wall_s"], after["held_s"]) == (300.0, 0.0)
    # what a failed compile reached still bounds its reservation from below
    assert sched.carried_peaks(["new"], got, failed={"new": 25.6})["new"][0] == 25.6


def test_a_row_without_a_shape_is_taken_from_round_r41_on_and_never_from_before(tmp_path):
    _before, after, _path = _shapes(tmp_path)
    old, new = _row("prep", 428.0, 56.15, sched.SHAPE_SINCE - 1, ""), _row("prep", 128.0, 1.04, sched.SHAPE_SINCE, "")
    tool = sched.toolchain()
    stale = {}
    assert sched.match([old], "host", "identical", tool, after, stale) == {} and stale["prep"]["peak_gib"] == 56.15
    assert sched.match([old, new], "host", "identical", tool, after)["prep"]["peak_gib"] == 1.04
    # no shapes known (the laptop): matched as before
    assert sched.match([old], "host", "identical", tool)["prep"]["peak_gib"] == 56.15
    # a history file of before the column reads, and its rows are written back with an empty shape
    text = sched.history_text([new]).replace("\tshape", "")
    (tmp_path / "old.tsv").write_text("\n".join(ln.rstrip("\t") for ln in text.splitlines()) + "\n")
    rows = sched.read_history(tmp_path / "old.tsv")
    assert len(rows) == 1 and rows[0]["peak_gib"] == 1.04 and "shape" not in rows[0]
    assert sched.match(rows, "host", "identical", tool, after)["prep"]["compiler_s"] == 128.0


def test_the_check_programs_base_leaves_a_stale_unit_out_and_names_it(tmp_path, capsys):
    before, after, path = _shapes(tmp_path)
    (tmp_path / "h.tsv").write_text(sched.history_text([_row("prep", 428.0, 56.15, 1.0, before["prep"]),
                                                        _row("trees", 700.0, 3.2, 1.0, after["trees"])]))
    out = tmp_path / "lib-peaks.tsv"
    assert sched.main(["lib-peaks", "--history", str(tmp_path / "h.tsv"), "--target", "host", "--mode", "identical",
                       "--shapes", str(path), "--out", str(out)]) == 0
    assert "host identical prep: no measurement of this cut" in capsys.readouterr().out
    assert cs.read_peaks(str(out)) == {"trees": 3.2}


def test_long_compiles_rank_with_the_check_programs_whatever_their_priority():
    long_s = sched.LONG_COMPILE_S
    ranks = {"host short": sched.slot_rank(0, 10.0, 9), "gpu long": sched.slot_rank(2, 1500.0, 9),
             "check long": sched.slot_rank(1, 1100.0, 1), "fast program long": sched.slot_rank(3, long_s, 1),
             "check short": sched.slot_rank(1, 20.0, 1), "gpu short": sched.slot_rank(2, long_s - 1, 1),
             "fast program short": sched.slot_rank(3, 30.0, 1)}
    assert sorted(ranks, key=ranks.get) == ["host short", "gpu long", "check long", "fast program long", "check short",
                                            "gpu short", "fast program short"]
    # what it saves, by hand on 2 cores: six checks of 100 s, then a GPU compile of 700 s. Behind the checks it would
    # start at 300 and end alone at 1,000; started first, the checks fill the other core and the wall is 700
    checks = {"c%d" % i: (100.0, True) for i in range(6)}
    sim = sched.simulate_slots([("checks host", 1, checks), ("sm_80 fast", 2, {"nnseq": (700.0, True)})], 2)
    assert sim["start"][("sm_80 fast", "nnseq")] == 0.0 and sim["wall_s"] == 700.0
    assert sched.running_series(sim["start"], sim["end"], 100.0) == [2, 2, 2, 2, 2, 2, 1]


def test_the_plan_sees_the_memory_a_stale_reservation_would_hold(tmp_path, capsys):
    # round r41's tail by hand: four check programs of 100 s on 4 cores in 200 GiB. Reserved at 62 GiB each (the
    # planted stale figure) three run and one waits: 200 s and 100 idle core seconds waiting for memory... at their
    # measured 5 GiB all four run at once
    builds = [("checks host", 1, {"p%d" % i: (100.0, True) for i in range(4)})]
    stale = sched.simulate_slots(builds, 4, {"checks host": {"p%d" % i: 62.0 for i in range(4)}}, 200.0)
    assert (stale["wall_s"], stale["held_s"], stale["peak_gib"]) == (200.0, 100.0, 186.0)
    good = sched.simulate_slots(builds, 4, {"checks host": {"p%d" % i: 5.0 for i in range(4)}}, 200.0)
    assert (good["wall_s"], good["held_s"]) == (100.0, 0.0)
    # one compile larger than the budget still runs alone, and a smaller one passes a larger one that does not fit
    big = sched.simulate_slots([("a", 0, {"big": (10.0, True), "huge": (9.0, True), "s": (5.0, True)})], 3,
                               {"a": {"big": 150.0, "huge": 300.0, "s": 10.0}}, 200.0)
    assert big["start"] == {("a", "big"): 0.0, ("a", "s"): 0.0, ("a", "huge"): 10.0}
    # the command: the reservations are the carried table's, defaults named, and the memory line printed
    import json
    (tmp_path / "map.json").write_text(json.dumps({"units": [{"unit": "trees"}]}))
    (tmp_path / "h.tsv").write_text(sched.history_text([_row("trees", 700.0, 4.0, 1.0, "")]))
    assert sched.main(["plan", "--cores", "2", "--build", "host:identical:0", "--only", "--history",
                       str(tmp_path / "h.tsv"), "--units-map", str(tmp_path / "map.json"), "--budget-gib", "20"]) == 0
    out = capsys.readouterr().out
    assert "PLAN host identical: 1 of 2 units at their carried peak plus 5%; 1 at the default 4.2 GiB (the median of the " \
           "measured ones): front (never measured)" in out
    assert "PLAN memory: budget 20.0 GiB, at most 8.4 reserved at once; 0 core minutes idle waiting for memory" in out
    assert "PLAN expected busy mean of the compiles: 2.0 of 2" in out

# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/compile_board.py (lane w57-board, 2026-12-13): the board of a finished library build read
from its own log, the incremental view by the library build keys, and the simulation table. The fixture logs are
tools/tests/data/compile_board/: box job cpc1-0105's library stage (its capi_split lines, its /usr/bin/time report,
its busy cores) and the laptop's Apple build of ea51e7676f (its capi_split lines and the time report of one unit's
log). Nothing is staged or compiled, and no git command runs."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import compile_board as board  # noqa: E402
import compile_sched as sched  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "compile_board"


def _job(tmp_path):
    """Box job 0105's results as the job leaves them, the parts the board reads."""
    job = tmp_path / "job"
    (job / "logs").mkdir(parents=True)
    (job / "time").mkdir()
    (job / "logs" / "lib-cpu.log").write_text((DATA / "job-0105-lib-cpu.log").read_text())
    (job / "time" / "lib-cpu.txt").write_text((DATA / "job-0105-time-lib-cpu.txt").read_text())
    (job / "busy_cores.txt").write_text((DATA / "job-0105-busy_cores.txt").read_text())
    (job / "notes.txt").write_text("box: d379611a7199, 32 cores, 238 GiB; busy cores of 32: mean 15.5, max 32.0\n")
    (job / "SUMMARY.md").write_text("# CPU box checks 8a58b246b3 suite all tier main\n\n- library: units rebuilt all\n"
                                    "- source 8a58b246b33f6a4c9e742d28d97d54806c64daa7; tools tree 8a58b246b3; box d379611a7199\n")
    (job / "command.log").write_text("[03:35:10 cpu-box-checks] start lib-cpu (estimate 12.0 GiB, with the build lock, "
                                     "waited 7 s; reserved now 26.4 of 202.7 GiB)\n")
    return job


def _lines_file(tmp_path):
    reach = tmp_path / "reach"
    reach.mkdir()
    (reach / "units.tsv").write_text("library\tfiles\tlines\tcore_files\tcore_lines\tother_files\tother_lines\n"
                                     "front\t297\t113968\t291\t102196\t6\t11772\nnnrt\t800\t310400\t200\t60000\t600\t250400\n")
    return reach


def test_the_board_of_job_0105(tmp_path, capsys):
    job, out = _job(tmp_path), tmp_path / "out"
    rc = board.main(["board", "--log", str(job / "logs" / "lib-cpu.log"), "--job", str(job), "--reach",
                     str(_lines_file(tmp_path)), "--stage-end-s", "1760", "--out", str(out)])
    assert rc == 0
    said = capsys.readouterr().out
    assert "host identical: 26 libraries, clean total 16661 s, wall 1747 s, tail 305 s (nnrt)" in said
    rows, figures = board.read_board(out / board.BOARD_TSV)
    assert list(rows) == ["host identical"] and len(rows["host identical"]) == 26
    nnrt, front = rows["host identical"]["nnrt"], rows["host identical"]["front"]
    assert (nnrt["wall_s"], nnrt["peak_gib"], nnrt["rc"], nnrt["lines"], nnrt["s_per_kline"]) == (
        "1552", "10.200", "0", "310400", "5.000")
    assert (nnrt["cpu_s"], nnrt["wait_s"], nnrt["lock_s"], nnrt["bytes"]) == ("-1.000", "-1.000", "-1.000", "-1")
    assert front["lines"] == "113968" and rows["host identical"]["trees"]["lines"] == "-1"   # no row in units.tsv
    fig = figures["host identical"]
    assert (fig["status"], fig["libraries"], fig["workers"], fig["cores"], fig["gib"]) == ("PASS", "26", "26", "32", "229")
    assert fig["clean_total_s"] == "16661.000"
    assert fig["wall_s"] == "1747.790" and fig["wall_from"].startswith("the job stage's /usr/bin/time")
    # the lines carry no compiler CPU: the stage's own report is all there is (13831.40 user + 216.44 system)
    assert fig["cpu_s"] == "14047.840" and fig["utilisation"] == "0.843" and "job stage" in fig["cpu_from"]
    assert (fig["last"], fig["last_end_s"], fig["next"], fig["tail_s"]) == ("nnrt", "1552.000", "series", "305.000")
    assert "all started together" in fig["ends_basis"]
    assert fig["critical_path"] == "nnrt (started at 0 s, compiled 1552 s)"
    assert (fig["stage_elapsed_s"], fig["stage_waited_s"], fig["stage_percent"]) == ("1747.79", "7", "803")
    assert fig["stage_busy_samples"] == "0 29"
    assert fig["job_busy_cores_every_60s"].split()[:3] == ["18", "3.8", "11.1"]
    running = [int(v) for v in fig["running_every_60s"].split()]
    assert running[0] == 26 and running[-1] == 1 and len(running) == 26   # 1552 s in 60 s steps
    text = (out / board.BOARD_TSV).read_text()
    assert "# sha\t8a58b246b33f6a4c9e742d28d97d54806c64daa7\n" in text and "# host\td379611a7199, 32 cores, 238 GiB\n" in text
    md = (out / board.BOARD_MD).read_text()
    assert "## host identical: 26 libraries, PASS" in md
    assert "- tail: only nnrt still compiled for the last 305 s (the library before it, series, ended then)" in md
    assert "| nnrt | 0 | 1552 | 9.3% | 10.2 | - | - | - | - | - | 310400 | 5.00 |" in md
    assert "the library stage is samples 0 to 29: mean 22.0, min 1.4, 9 of 30 under half the cores" in md
    assert md.index("| nnrt |") < md.index("| series |") < md.index("| nnscvi |")   # the longest first


def test_the_board_of_the_apple_build_with_one_worker_and_a_units_own_time_report(tmp_path):
    # the metal column of that build, as its log printed nnrt; the unit's log (libs/logs/nnrt.log) holds the BSD report
    build = tmp_path / "libs"
    (build / "logs").mkdir(parents=True)
    (build / "logs" / "nnrt.log").write_text("mojo output\n" + (DATA / "apple-ea51e7676f-nnrt-time.txt").read_text())
    (build / "logs" / "front.log").write_text("      100.00 real        90.00 user         5.00 sys\n"
                                              "          1073741824  maximum resident set size\n")   # another compile's
    (build / "libmojolearn_unit_nnrt_metal_identical.dylib").write_bytes(b"x" * 2097152)
    host = tmp_path / "build-host.log"
    host.write_text((DATA / "apple-ea51e7676f-build-host.log").read_text())
    metal = tmp_path / "build-metal.log"
    metal.write_text("capi_split: metal identical, 2 libraries, up to 1 at once (10 cores allowed, -2 GiB for compiles, "
                     "peaks: measured) -> libs\n"
                     "capi_split: nnrt           rc=0   704s peak=4.8 GiB (est 4.4)\n"
                     "capi_split: front          rc=0   320s peak=4.3 GiB (est 4.3)\n"
                     "capi_split: PASS (libs/units.json); libs/peaks.tsv\n")
    out, latest = tmp_path / "out", tmp_path / "latest"
    assert board.main(["board", "--log", str(host), "--log", str(metal), "--build", str(build), "--sha", "ea51e7676f",
                       "--host", "the laptop", "--reach", str(tmp_path / "no-reach-tables"),   # no line counts
                       "--out", str(out), "--latest-dir", str(latest)]) == 0
    rows, figures = board.read_board(latest / board.BOARD_TSV)
    assert (latest / board.BOARD_TSV).read_text() == (out / board.BOARD_TSV).read_text()
    assert sorted(rows) == ["host identical", "metal identical"] and len(rows["host identical"]) == 26
    fig = figures["host identical"]
    assert (fig["clean_total_s"], fig["wall_s"], fig["tail_s"], fig["last"], fig["last_end_s"]) == (
        "5954.000", "5954.000", "-1.000", "kernel", "5954.000")
    assert fig["wall_from"].startswith("one worker") and fig["critical_path"] == "kernel (started at 5751 s, compiled 203 s)"
    assert "stage_elapsed_s" not in fig and "job_busy_cores_every_60s" not in fig   # no job was given
    assert rows["host identical"]["nnrt"]["cpu_s"] == "-1.000"     # the unit logs are the LAST build's (metal)
    nnrt, front = rows["metal identical"]["nnrt"], rows["metal identical"]["front"]
    assert (nnrt["user_s"], nnrt["sys_s"], nnrt["cpu_s"], nnrt["utilisation"]) == ("665.390", "31.560", "696.950", "0.990")
    assert nnrt["lock_s"] == "0.000" and nnrt["bytes"] == "2097152"   # 704 s line, 704.17 s real: no slot wait
    assert front["cpu_s"] == "-1.000" and front["bytes"] == "-1"       # that log's peak is not this line's
    md = (latest / board.BOARD_MD).read_text()
    assert "- source: ea51e7676f" in md and "- host: the laptop" in md
    assert "| nnrt | 0 | 704 | 68.8% | 4.8 | 696 | 99% | - | 0 | 2.0 | - | - |" in md
    assert "- tail: not applicable or not known (no wait recorded; one worker" in md


def test_a_build_that_records_its_waits_and_its_wall(tmp_path):
    log = tmp_path / "build.log"
    log.write_text("\n".join([
        "capi_split: host identical, 3 libraries, up to 2 at once (8 cores allowed, 20 GiB for compiles, peaks: measured) -> /x",
        "capi_split: order (measured seconds, longest first): nnrt front lmbyte",
        "capi_split: front          rc=0   300s peak=6.0 GiB (est 6.0)" + sched.unit_text(
            {"user_s": 280.0, "sys_s": 10.0, "real_s": 295.0}, 0.0, 1048576),
        "capi_split: lmbyte         rc=0    50s peak=0.6 GiB (est 0.6)" + sched.unit_text(
            {"user_s": 44.0, "sys_s": 1.0, "real_s": 50.0}, 300.0, 524288),
        "capi_split: nnrt           rc=0   700s peak=10.0 GiB (est 9.8)" + sched.unit_text(
            {"user_s": 600.0, "sys_s": 30.0, "real_s": 700.0}, 0.0, 4194304),
        sched.wall_text(760, 40, 700, 20, 3, 1050, 965),
        "capi_split: PASS (/x/units.json); /x/peaks.tsv"]) + "\n")
    budget = tmp_path / "budget.tsv"
    budget.write_text("# margin_percent\t2\nlibrary\tlines\tcore_lines\tother_lines\nnnrt\t350000\t50000\t300000\n")
    builds = sched.parse_log(log.read_text())
    rows = board.unit_rows(builds[0], board.read_lines(str(budget)))
    fig = board.build_figures(builds[0], rows)
    by = {r["library"]: r for r in rows}
    assert (by["front"]["cpu_s"], by["front"]["lock_s"], by["front"]["bytes"]) == (290.0, 5.0, 1048576)
    assert round(by["nnrt"]["utilisation"], 2) == 0.9 and by["nnrt"]["s_per_kline"] == 2.0 and by["nnrt"]["core_lines"] == 50000
    assert (fig["wall_s"], fig["prepare_s"], fig["compile_s"], fig["finish_s"]) == (760.0, 40.0, 700.0, 20.0)
    assert (fig["cpu_s"], fig["clean_total_s"]) == (965.0, 1050.0) and fig["cpu_from"].startswith("the libraries' compilers")
    assert (fig["last"], fig["last_end_s"], fig["next"], fig["tail_s"]) == ("nnrt", 700.0, "lmbyte", 350.0)
    assert fig["ends_basis"] == "each library's recorded wait"
    assert fig["critical_path"] == "prepare 40 s > nnrt (started at 0 s, compiled 700 s) > seams, record and checks 20 s"
    assert fig["running"] == [2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]
    md = board.board_md({"sha": "abc"}, [(fig, rows)])
    assert "- build wall: 760 s (prepare 40 s, compiles 700 s, seams, record and checks 20 s); from the build's wall= line" in md
    assert "- start order (measured seconds, longest first): nnrt front lmbyte" in md
    assert "| lmbyte | 0 | 50 | 4.8% | 0.6 | 45 | 90% | 300 | 0 | 0.5 | - | - |" in md


def test_a_log_with_no_build_writes_no_board(tmp_path, capsys):
    log = tmp_path / "lib-cpu.log"
    log.write_text("check_tiers lib: host identical: libraries to build: none (by the build keys of 26 libraries)\n")
    assert board.main(["board", "--log", str(log), "--out", str(tmp_path / "out")]) == 0
    assert "no split build" in capsys.readouterr().out and not (tmp_path / "out").exists()
    assert board.main(["board", "--log", str(tmp_path / "absent.log"), "--out", str(tmp_path / "out")]) == 2


def test_the_time_report_and_the_line_tables_are_read():
    got = board.parse_time_v((DATA / "job-0105-time-lib-cpu.txt").read_text())
    assert abs(got.pop("elapsed_s") - 1747.79) < 1e-6          # 29:07.79
    assert got == {"user_s": 13831.40, "sys_s": 216.44, "percent": 803.0, "max_rss_kb": 12634392.0}
    assert board.parse_time_v("\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03\n") == {"elapsed_s": 3723.0}
    assert board.read_lines(str(ROOT / "tools" / "ops" / "core_reach_budget.tsv"))["front"][0] > 0   # the committed baseline
    assert board.read_lines("") == {} and board.read_lines(str(DATA / "job-0105-busy_cores.txt")) == {}


def test_the_incremental_view_prices_the_invalidated_libraries_on_the_board(tmp_path, capsys):
    job, out = _job(tmp_path), tmp_path / "out"
    assert board.main(["board", "--log", str(job / "logs" / "lib-cpu.log"), "--job", str(job), "--out", str(out)]) == 0
    libraries = [u["unit"] for u in sched.parse_log((DATA / "job-0105-lib-cpu.log").read_text())[0]["units"]]
    base = {name: "k-" + name for name in libraries}
    head = dict(base, front="moved", nnrt="moved", trees="moved", brandnew="k")
    del head["nnscvi"]
    assert board.invalidated(base, head) == (["front", "brandnew", "nnrt", "trees"], ["nnscvi"])
    assert board.invalidated(base, base) == ([], [])
    # a store's record (check_tiers lib: {"build": {...}, "units": {...}}) and core_reach's plain file both read
    (tmp_path / "base.json").write_text(json.dumps({"target": "host", "build": base, "units": {"x": "verify key"}}))
    (tmp_path / "head.json").write_text(json.dumps(head))
    capsys.readouterr()
    assert board.main(["incremental", "--board", str(out / board.BOARD_TSV), "--keys-base", str(tmp_path / "base.json"),
                       "--keys-head", str(tmp_path / "head.json")]) == 0
    said = capsys.readouterr().out
    assert "invalidated: 4 of 26 libraries: front brandnew nnrt trees" in said
    assert "no longer built at head: nnscvi" in said
    assert "not on the board (no seconds; new libraries): brandnew" in said
    # front 929 + nnrt 1552 + trees 955 = 3436 s for one worker; side by side the longest, nnrt; the tail to trees
    assert ("cost by the board's seconds: 3436 s for one worker (21% of the clean total 16661 s); 1552 s when all compile "
            "side by side (the longest); 1552 s simulated at 26 workers within 229 GiB (tail 597 s)") in said
    assert board.main(["incremental", "--board", str(out / board.BOARD_TSV), "--keys-base", str(tmp_path / "base.json"),
                       "--keys-head", str(tmp_path / "head.json"), "--workers", "1"]) == 0
    assert "3436 s simulated at 1 workers" in capsys.readouterr().out
    assert board.main(["incremental", "--board", str(out / board.BOARD_TSV), "--column", "metal identical",
                       "--keys-base", str(tmp_path / "base.json"), "--keys-head", str(tmp_path / "head.json")]) == 2
    assert board.main(["incremental", "--board", str(out / board.BOARD_TSV)]) == 2          # no keys given
    assert board.main(["incremental", "--board", str(tmp_path / "none.tsv"), "--base", "a", "--head", "b"]) == 2


def test_the_simulation_table_of_job_0105(tmp_path, capsys):
    log = tmp_path / "lib-cpu.log"
    log.write_text((DATA / "job-0105-lib-cpu.log").read_text())
    assert board.main(["simulate", "--log", str(log), "--workers", "26,8"]) == 0
    said = capsys.readouterr().out.splitlines()
    assert said[0].startswith("compile_board simulate: host identical, 26 libraries, 16661 s in all, the longest 1552 s; "
                              "memory for compiles 229 GiB")
    table = {(line.split()[0], line.split()[1]): line.split()[2:] for line in said[2:8]}
    # a worker per library: every order gives the longest library's seconds and the same tail
    for name in ("duration", "memory", "shortest-first"):
        assert table[("26", name)][:2] == ["1552", "305"] and table[("26", name)][-1] == "nnrt"
    # eight workers: longest first 2266 s; shortest first starts nnrt at 1391 s and ends at 2943 s
    assert table[("8", "duration")][0] == "2266" and table[("8", "shortest-first")][:1] == ["2943"]
    assert table[("8", "shortest-first")][-1] == "nnrt"
    assert board.main(["simulate", "--log", str(log), "--column", "metal identical"]) == 2

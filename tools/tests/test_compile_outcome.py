# SPDX-License-Identifier: Apache-2.0
"""A compile that was ended can not be reported as successful (lane w1462, 2027-01-02): tools/ops/compile_outcome.py, the
build of tools/ops/capi_split.py around it, tools/ops/compile_round_summary.py, tools/ops/o0_check.sh and
tools/compile_slot.sh. In the check of 2027-01-02 two units the memory watcher had ended (exit 143, no library) were read as
compiled, because their logs held no "error:" line. A stand-in named `mojo` does here what each case asks: nothing is
compiled, and no case needs the repository's toolchain."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path.insert(0, str(OPS))
import capi_split as cs  # noqa: E402
import compile_outcome as co  # noqa: E402
import compile_round_summary as crs  # noqa: E402
import compile_sched as sched  # noqa: E402

GUARD = ("COMPILE_GUARD ended reason=tree limit=16.00GiB seen=16.40GiB tree_gib=16.40 record=/r/guard-1.txt exit=143 "
         "seconds=406 unit=libmojolearn_unit_alpha.so")
#: what the stand-in compiler does for a library, by the word in $FAKE_MOJO/<the library's file name>
FAKE = r"""#!/bin/sh
prev=""; out=""
for a in "$@"; do [ "$prev" = -o ] && out=$a; prev=$a; done
case $(cat "$FAKE_MOJO/$(basename "$out")" 2> /dev/null || echo good) in
    good) echo "a library" > "$out" ;;
    ended) exit 143 ;;
    killed) kill -9 $$ ;;
    nothing) exit 0 ;;
    empty) : > "$out" ;;
    errors) echo "/s/core/a.mojo:3:5: error: no such name"; exit 1 ;;
    silent) exit 1 ;;
    timeout) exit 124 ;;
    watcher) echo "$FAKE_GUARD" >&2; exit 97 ;;
    memory) echo "LLVM ERROR: out of memory"; exit 1 ;;
esac
"""
EXT = ".dylib" if sys.platform == "darwin" else ".so"


@pytest.fixture
def mojo(tmp_path, monkeypatch):
    """Call with (library file name, word) to say what the stand-in compiler does for it."""
    bin_dir, words = tmp_path / "bin", tmp_path / "words"
    bin_dir.mkdir()
    words.mkdir()
    for name, text in (("mojo", FAKE), ("objdump", "#!/bin/sh\nexit 0\n")):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_MOJO", str(words))
    monkeypatch.setenv("FAKE_GUARD", GUARD)
    monkeypatch.setattr(sched, "time_prefix", lambda *a, **k: [])
    return lambda library, word: (words / library).write_text(word)


# ---------------------------------------------------------------- one compile

CASES = [("good", False, "compiled", 0), ("ended", False, "terminated", 143), ("killed", False, "terminated", -9),
         ("nothing", False, "no-artifact", co.NO_ARTIFACT_RC), ("empty", False, "no-artifact", co.NO_ARTIFACT_RC),
         ("nothing", True, "no-artifact", co.NO_ARTIFACT_RC), ("ended", True, "terminated", 143),
         ("watcher", True, "out-of-memory", co.GUARD_RC), ("memory", False, "out-of-memory", 1),
         ("timeout", False, "timeout", 124), ("errors", False, "errors", 1), ("silent", False, "unknown", 1)]


@pytest.mark.parametrize("word, stale, kind, rc", CASES)
def test_one_compile_is_judged_by_its_exit_status_and_its_library(tmp_path, mojo, word, stale, kind, rc):
    out = tmp_path / ("libmojolearn_unit_alpha" + EXT)
    if stale:   # an earlier successful build left its library there
        out.write_text("the library of an earlier build")
        os.utime(out, (1000, 1000))
    mojo(out.name, word)
    got, _secs, peak, used = cs.compile_one(tmp_path, "alpha", "alpha.mojo", out, [], 1, tmp_path / "alpha.log", False, False)
    assert (used["outcome"]["kind"], got) == (kind, rc)
    assert (got == 0) == (kind == "compiled")
    assert out.is_file() == (word in ("good", "empty"))      # nothing of an earlier build is left to be taken for this one's
    if word == "watcher":
        assert peak == 16.4 and "reason tree" in used["outcome"]["why"]      # a lower bound of what it needs
    if word == "errors":
        assert used["outcome"]["first_error"].endswith("error: no such name")


def test_a_compile_does_not_start_over_what_it_can_not_remove_and_the_watchers_line_decides(tmp_path, mojo):
    # what cannot be removed stays there, and the compiler (it would say `good`) never starts
    held = tmp_path / ("libmojolearn_unit_alpha" + EXT)
    (held / "inside").mkdir(parents=True)
    with pytest.raises(OSError):
        cs.compile_one(tmp_path, "alpha", "alpha.mojo", held, [], 1, tmp_path / "alpha.log", False, False)
    assert not (tmp_path / "alpha.log").exists()
    # the watcher's line decides over an exit status of 0, and a file's time decides nothing (a clock that was set back)
    lib = tmp_path / "lib.so"
    lib.write_text("new")
    os.utime(lib, (1000, 1000))
    assert co.judge(0, lib)["kind"] == "compiled"
    assert co.judge(0, lib, GUARD)["rc"] == co.GUARD_RC
    # no status, and a status nothing explains, are never a compile
    assert co.judge(None, lib)["kind"] == "unknown" and co.judge(None, lib)["rc"] != 0
    assert co.judge(7, lib)["kind"] == "unknown"


# ---------------------------------------------------------------- the split build

MAP = {"units": [{"unit": u, "families": [], "function_rows": []} for u in ("alpha", "beta")]}


@pytest.fixture
def build(tmp_path, monkeypatch, mojo):
    """build(units) -> capi_split.build's exit status, its staging, audits and symbol readers replaced."""
    monkeypatch.setenv("MOJOLEARN_STAGE_HOME", str(tmp_path / "stage"))
    monkeypatch.delenv(sched.HISTORY_ENV, raising=False)
    roots = [("front", "front.mojo"), ("alpha", "alpha.mojo"), ("beta", "beta.mojo")]
    header = set(cs.HEADER_FN.findall((cs.SRC / cs.HEADER).read_text()))
    for name, value in {
            "check": lambda m: [], "stage": lambda m, tree: list(roots), "library_target_problems": lambda *a: [],
            "plan": lambda m, tree, r, peaks: ([{"unit": n, "est_gib": 0.5} for n, _ in r], []),
            "seam_digests": lambda *a, **k: {"alpha": "s", "beta": "s"}, "identical_key_skip": lambda *a: frozenset(),
            "linked": lambda path: "", "family_names": lambda: {},
            "exported": lambda path: header if "_core" in path.name else {"mjunit_%s_v1" % path.stem.split("_")[2]}}.items():
        monkeypatch.setattr(cs, name, value)
    monkeypatch.setattr(cs.host_math, "staged", lambda *a: False)
    monkeypatch.setattr(cs.built_bytes, "build_paths", lambda *a: {})
    monkeypatch.setattr(cs.built_bytes, "file_code_digest", lambda *a: "c")
    monkeypatch.setattr(sched, "history_for", lambda *a, **k: {})

    def run(units=""):
        return cs.build(MAP, argparse.Namespace(
            target="host", mode="identical", out_dir=str(tmp_path / "out"), units=units, workers=2, reserve_gib=0.0,
            reserve_cores=0, peaks="", slot=False, keep_stage="", reuse_from="", explain=False, flags="-D X"))
    return run


def _rows(out):
    doc = json.loads((out / "units.json").read_text())
    return {r["unit"] for r in doc["units"]}, doc.get("failed", {})


def _peaks(out):
    lines = (out / "peaks.tsv").read_text().splitlines()
    return {line.split("\t")[0]: dict(zip(lines[0].split("\t"), line.split("\t"))) for line in lines[1:]}


@pytest.mark.parametrize("word, kind, group", [
    ("ended", "terminated", "terminated=1"), ("killed", "terminated", "terminated=1"),
    ("watcher", "out-of-memory", "terminated=1"), ("nothing", "no-artifact", "other=1"), ("errors", "errors", "errors=1")])
def test_a_build_with_a_unit_that_did_not_compile_is_red_and_says_what_it_was(tmp_path, mojo, build, capsys, word, kind, group):
    mojo("libmojolearn_unit_alpha" + cs.library_suffix("host", "identical"), word)
    out = tmp_path / "out"
    assert build() != 0
    said = capsys.readouterr().out
    assert "capi_split: COMPILES built=2 reused=0 " in said and group in said and "NOT COMPILED" in said
    assert any(line.startswith("capi_split: alpha ") and line.endswith("kind=" + kind) for line in said.splitlines())
    rows, failed = _rows(out)
    assert rows == {"beta"} and failed["libmojolearn_core" + cs.library_suffix("host", "identical")]["alpha"]["kind"] == kind
    assert _peaks(out)["alpha"]["kind"] == kind and _peaks(out)["alpha"]["rc"] != "0"
    assert _peaks(out)["beta"]["kind"] == "compiled"
    assert crs.main([str(out)]) == 1
    summary = capsys.readouterr().out
    assert "alpha" in summary.splitlines()[0] and kind in summary.splitlines()[0]
    assert "COMPILE ROUND RESULT: NOT COMPILED, %s: alpha" % kind in summary


def test_the_library_of_an_earlier_good_build_does_not_hide_an_ended_rebuild(tmp_path, mojo, build, capsys):
    library = "libmojolearn_unit_alpha" + cs.library_suffix("host", "identical")
    out = tmp_path / "out"
    assert build() == 0
    assert _rows(out) == ({"alpha", "beta"}, {}) and crs.main([str(out)]) == 0
    assert '"failed"' not in (out / "units.json").read_text()
    mojo(library, "ended")
    assert build("alpha") != 0
    rows, failed = _rows(out)
    assert rows == {"beta"} and "alpha" in next(iter(failed.values())) and not (out / library).exists()
    capsys.readouterr()
    assert crs.main([str(out)]) == 1 and "terminated: alpha" in capsys.readouterr().out
    # compiled again, it is whole again, and nothing of the failure is left
    mojo(library, "good")
    assert build("alpha") == 0
    assert _rows(out) == ({"alpha", "beta"}, {}) and crs.main([str(out)]) == 0


@pytest.mark.parametrize("stop", [OSError, SystemExit])
def test_a_worker_that_stops_leaves_its_unit_not_compiled(tmp_path, monkeypatch, build, capsys, stop):
    real = cs.compile_one

    def compile_one(tree, name, *rest):
        if name == "alpha":
            raise stop("No space left on device")
        return real(tree, name, *rest)
    monkeypatch.setattr(cs, "compile_one", compile_one)
    assert build() != 0
    rows, failed = _rows(tmp_path / "out")
    assert rows == {"beta"} and "No space left" in next(iter(failed.values()))["alpha"]["why"]
    capsys.readouterr()
    assert crs.main([str(tmp_path / "out")]) == 1
    said = capsys.readouterr().out
    assert "unknown: alpha" in said and "No space left" in said


def test_a_worker_that_stops_before_its_turn_holds_nobody(tmp_path, monkeypatch, build):
    real = cs.MemoryGate.admit
    failed = []

    def admit(self, gib):
        if not failed:
            failed.append(gib)
            raise OSError("the memory could not be read")
        return real(self, gib)
    monkeypatch.setattr(cs.MemoryGate, "admit", admit)
    assert build() != 0      # (it ends: the units behind the one that stopped had their turn)
    _rows_now, failures = _rows(tmp_path / "out")
    assert len(next(iter(failures.values()))) == 1


def test_a_refused_library_is_not_a_compiled_unit(tmp_path, monkeypatch, build):
    monkeypatch.setattr(cs, "library_target_problems", lambda out, target: ["no"] if "alpha" in out.name else [])
    assert build() != 0
    assert co.read_record(co.record_path(tmp_path / "out", "alpha"))["kind"] == "refused"


# ---------------------------------------------------------------- the tables

def test_the_table_of_peaks_keeps_older_rows_and_is_folded_by_its_own_columns(tmp_path):
    kept = ["front\t300\t5.10\t4.0\t0", "trees\t40\t7.00\t7.0\t1\t0.60"]
    text = co.peaks_text([("meta", 406, -1.0, 6.4, 143, "terminated")], "unit\tseconds\tpeak_gib\test_gib\trc\tfailed_peak_gib",
                         kept)
    assert text.splitlines() == ["unit\tseconds\tpeak_gib\test_gib\trc\tkind\tfailed_peak_gib",
                                 "front\t300\t5.10\t4.0\t0\t-","trees\t40\t7.00\t7.0\t1\tunknown\t0.60",
                                 "meta\t406\t-1.00\t6.4\t143\tterminated"]
    table = tmp_path / "peaks.tsv"
    table.write_text(text)
    # a compile whose peak nothing read is planned by its estimate, never at -1 GiB
    assert cs.read_peaks(str(table)) == {"front": 5.1, "trees": 7.0}
    assert sched.fold_failed_peaks(table) == 1
    assert table.read_text().splitlines()[3] == "meta\t406\t6.40\t6.4\t143\tterminated\t-1.00"
    assert sched.failed_peaks(table) == {"trees": 0.6, "meta": -1.0} and sched.fold_failed_peaks(table) == 0


def test_a_failed_unit_leaves_units_json_when_its_row_is_written():
    old = {"f.so": {"alpha": {"kind": "terminated"}, "front": {"kind": "errors"}}}
    assert co.still_failed(old, [{"unit": "alpha", "front": "f.so"}], {"f.so": {"sha256": "x"}}) == ""
    assert "alpha" in co.still_failed(old, [{"unit": "alpha", "front": "g.so"}], {"f.so": {"seams": {}}})
    assert co.still_failed(None, [], {}) == ""


# ---------------------------------------------------------------- the round's summary

UNIT = "capi_split: %-14s rc=%d %5ds peak=%s GiB (est %.1f)%s\n"


def _log(directory, unit, rc, peak, tail, more=""):
    directory.mkdir(exist_ok=True)
    (directory / (unit + ".log")).write_text(
        "capi_split: host identical, 1 libraries, up to 1 at once (10 cores allowed, -2 GiB for compiles, peaks: measured) -> /x\n"
        "capi_split: order (largest memory first): %s\n" % unit + UNIT % (unit, rc, 406, peak, 6.4, tail) + more)


def test_the_two_units_of_january_2_are_not_compiled(tmp_path, capsys):
    # the lines of ~/mojolearn-evidence/first-runs-092/join-r52/o0_wave3, written before the kinds
    logs = tmp_path / "logs-of-the-round"
    for unit in ("meta", "nnimport"):
        _log(logs, unit, 143, "?", " wait=0s", "capi_split: %s did not compile: /x/logs/%s.log\n"
             "capi_split:   no error line in its log (stopped or out of memory?)\n" % (unit, unit))
    _log(logs, "random", 0, "2.1", " user=60s wait=0s bytes=5000")
    _log(logs, "linear", 1, "1.0", " wait=0s", "capi_split: linear did not compile: /x/logs/linear.log\n"
         "capi_split:   linear/ols.mojo:3:1: error: a raising call\n")
    assert crs.main([str(logs)]) == 1
    said = capsys.readouterr().out
    assert "errors: linear; terminated: meta, nnimport" in said and " compiled=1 " in said
    assert "error: a raising call" in next(line for line in said.splitlines() if line.startswith("linear"))


def test_a_round_is_good_only_when_every_unit_it_names_compiled(tmp_path, capsys):
    logs = tmp_path / "round"
    _log(logs, "a", 0, "2.1", " wait=0s bytes=5000")
    _log(logs, "b", 0, "2.1", " wait=0s bytes=5000")
    assert crs.main([str(logs), "--out", str(tmp_path / "s.txt")]) == 0
    assert (tmp_path / "s.txt").read_text() == capsys.readouterr().out
    assert crs.main([str(logs), "--units", "a b c"]) == 1                       # c was never compiled
    _log(logs, "b", 0, "2.1", " wait=0s")                                      # status 0 and no library
    assert crs.main([str(logs)]) == 1 and "no-artifact: b" in capsys.readouterr().out
    (logs / "b.log").write_text("no errors here\n")                             # a log that says nothing
    assert crs.main([str(logs)]) == 1 and "unknown: b" in capsys.readouterr().out
    (tmp_path / "nothing").mkdir()
    assert crs.main([str(tmp_path / "nothing")]) == 2 and crs.main([str(tmp_path / "absent")]) == 2


def _built(out, unit, size=10):
    (out / "logs").mkdir(parents=True, exist_ok=True)
    lib = out / ("lib%s.so" % unit)
    lib.write_bytes(b"x" * size)
    return co.settle(out, "front.so", unit, co.judge(0, lib), lib, 0, 5, 1.0), lib


def test_a_record_counts_only_with_its_library_and_in_its_round(tmp_path):
    out = tmp_path / "out"
    _doc, lib = _built(out, "a")
    assert crs.main([str(out)]) == 0 and crs.main([str(out / "logs")]) == 0
    assert crs.main([str(out), "--units", "a", "--since", str(time.time() + 60)]) == 1     # an earlier round's record
    lib.write_bytes(b"another library")
    assert crs.main([str(out)]) == 1
    lib.unlink()
    assert crs.main([str(out)]) == 1
    # a build that was itself ended: its units were recorded as not finished before the first compile
    _built(out, "a")
    co.begin(out, "front.so", ["a", "b"], whole=True)
    rows = crs.collect(out)
    assert {u: r["kind"] for u, r in rows.items()} == {"a": "unknown", "b": "unknown"}


def test_a_unit_one_column_did_not_compile_is_not_hidden_by_the_other_columns_record(tmp_path, capsys):
    # two columns of one directory write one record a unit: the host's `a` was ended, then the Metal one compiled
    out = tmp_path / "out"
    _built(out, "a")
    ended = {"a": {"kind": "terminated", "rc": 143, "why": "ended by signal 15 (exit 143)", "first_error": "",
                   "seconds": 406, "peak_gib": -1.0}}
    units = out / "units.json"
    units.write_text(json.dumps({"units": [], "fronts": {}, "failed": {"host.so": ended}}))
    assert crs.main([str(out)]) == 1 and "terminated: a" in capsys.readouterr().out
    units.write_text(json.dumps({"units": [], "fronts": {}}))
    assert crs.main([str(out)]) == 0


def test_the_round_of_january_2_names_a_unit_whose_build_was_stopped(tmp_path, capsys):
    # odr.log of that round ends after its order line: the build never said how the unit ended
    logs = tmp_path / "round"
    logs.mkdir()
    (logs / "odr.log").write_text("capi_split: order (no compiler seconds recorded for host: largest memory first): odr\n")
    assert crs.main([str(logs)]) == 1 and "unknown: odr" in capsys.readouterr().out


def test_a_library_taken_by_key_is_compiled_and_a_whole_build_drops_records_of_gone_units(tmp_path):
    out = tmp_path / "out"
    _built(out, "gone")
    _built(out, "a")
    co.begin(out, "front.so", ["a"], whole=True, reused=None)
    assert sorted(p.name for p in (out / "logs").iterdir()) == ["a.outcome.json"]
    co.begin(out, "front.so", [], whole=False, reused={"a": "liba.so"})
    rows = crs.collect(out)
    assert rows["a"]["kind"] == "compiled" and "taken by key" in rows["a"]["text"]


# ---------------------------------------------------------------- the scripts

def _slot(tmp_path, *command, **env):
    base = {k: v for k, v in os.environ.items() if k not in ("MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_COMPILE_SLOTS")}
    return subprocess.run(["bash", str(ROOT / "tools" / "compile_slot.sh"), *command], env=dict(base, HOME=str(tmp_path), **env),
                          capture_output=True, text=True, timeout=120)


def test_the_slot_passes_a_compiles_own_status_on(tmp_path):
    for command, rc in (("exit 0", 0), ("exit 1", 1), ("exit 143", 143)):
        got = _slot(tmp_path, "sh", "-c", command)
        assert got.returncode == rc and "COMPILE_GUARD" not in got.stderr, command
    assert "\nGUARD_STATUS=%d\n" % co.GUARD_RC in (ROOT / "tools" / "compile_slot.sh").read_text()


@pytest.mark.skipif(sys.platform != "darwin", reason="the memory watcher reads macOS's processes")
def test_a_compile_the_memory_watcher_ends_says_so_and_has_a_status_of_its_own(tmp_path):
    got = _slot(tmp_path, "sh", "-c", "sleep 60; :", "-o", "/x/libmojolearn_unit_alpha.dylib", MOJOLEARN_COMPILE_MEM_GB="0.00001")
    assert got.returncode == co.GUARD_RC
    lines = [line for line in got.stderr.splitlines() if line.startswith("COMPILE_GUARD ended ")]
    assert len(lines) == 1
    said = co.guard_line(got.stderr)
    assert said["reason"] == "tree" and said["unit"] == "libmojolearn_unit_alpha.dylib" and float(said["tree_gib"]) >= 0
    assert set(said) >= {"limit", "seen", "seconds", "exit", "record"} and Path(said["record"]).is_file()
    assert co.judge(got.returncode, tmp_path / "none", got.stderr)["kind"] == "out-of-memory"
    home = tmp_path / "mojolearn-evidence"
    assert not list((home / "compile-slots").iterdir()) and not list((home / "compile-guard").glob("ended.*"))


def _slot_with(tmp_path, guard):
    """compile_slot.sh of a tree whose watcher is the script GUARD ($3: the mark), on a machine that says it is a Mac."""
    tree, bin_dir = tmp_path / "tree", tmp_path / "bin"
    (tree / "ops").mkdir(parents=True)
    bin_dir.mkdir()
    text = (ROOT / "tools" / "compile_slot.sh").read_text()
    assert "\nGUARD_WAIT_S=30\n" in text
    (tree / "compile_slot.sh").write_text(text.replace("\nGUARD_WAIT_S=30\n", "\nGUARD_WAIT_S=2\n"))
    (tree / "ops" / "compile_memory_guard.sh").write_text(guard)
    (bin_dir / "uname").write_text("#!/bin/sh\necho Darwin\n")
    (bin_dir / "uname").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_COMPILE_SLOTS")}
    env.update(HOME=str(tmp_path), PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    return subprocess.run(["bash", str(tree / "compile_slot.sh"), "sh", "-c", "sleep 2; exit 143"], env=env,
                          capture_output=True, text=True, timeout=60)


def test_a_watcher_that_hangs_does_not_hold_the_slot(tmp_path):
    began = time.time()
    got = _slot_with(tmp_path, 'echo "COMPILE_GUARD ended reason=swap tree_gib=9.00" > "$3"\nexec sleep 300\n')
    assert got.returncode == co.GUARD_RC and time.time() - began < 50
    assert co.guard_line(got.stderr)["exit"] == "143"
    assert not list((tmp_path / "mojolearn-evidence" / "compile-slots").iterdir())
    assert not list((tmp_path / "mojolearn-evidence" / "compile-guard").iterdir())


def test_the_watcher_ends_a_compile_with_a_full_disk_and_never_claims_one_it_did_not_read():
    text = (OPS / "compile_memory_guard.sh").read_text()
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert "<<<" not in code     # (bash 3.2 writes a here-string to a file)
    # its own lines, over one answer of its reader: every word, and no process read means nothing to end
    lines = code[code.index("    why=${out%%|*}"):code.index("    mkdir -p \"$rec\"")]
    for pids, ended in (("11 12 ", True), ("", False)):
        got = subprocess.run(
            ["bash", "-c", 'sleep() { :; }\nout=$1; n=0\nwhile [ "$n" = 0 ]; do n=1\n' + lines
             + '\necho "$why/$big/$pids/$reason/$limit/$seen/$tree_gib"\ndone', "_",
             "it holds 17.0 GiB|12|%s|tree|16.00GiB|17.00GiB|17.02" % pids], capture_output=True, text=True)
        assert got.stdout == ("it holds 17.0 GiB/12/11 12 /tree/16.00GiB/17.00GiB/17.02\n" if ended else ""), got.stderr
    # the limits are Andrew's (2026-12-26): never raised to get a compile through
    for limit in ("MOJOLEARN_METAL_TOOL_MEM_GB:-4}", "MOJOLEARN_COMPILE_SWAP_GB:-3}", "MOJOLEARN_COMPILE_FREE_FLOOR:-15}"):
        assert limit in text


def test_the_single_library_build_asks_for_exit_0_and_a_library(tmp_path):
    text = (OPS / "capi_build.sh").read_text()
    body = text[text.index("compiled() {"):]
    body = body[:body.index("\n}\n") + 3]
    lib = tmp_path / "lib.so"
    for content, rc, good in (("x", 0, True), ("", 0, False), (None, 0, False), ("x", 143, False), ("x", 1, False)):
        lib.unlink(missing_ok=True)
        if content is not None:
            lib.write_text(content)
        got = subprocess.run(["bash", "-c", 'root=r.mojo\n' + body + 'compiled "$1" "$2" words', "_", str(rc), str(lib)],
                             capture_output=True, text=True)
        assert (got.returncode == 0) == good, (content, rc)
    # the library of an earlier build is gone before the compile that writes it starts
    assert text.index('\nrm -f "$out"\n') < text.index('mojo build -j "$5"') < text.index('compiled "$rc" "$out"')


CAPI_SPLIT = """import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_outcome as co
args = sys.argv
unit, out = args[args.index("--units") + 1], Path(args[args.index("--out-dir") + 1])
assert args[-1].endswith(" -O0") and "--slot" in args
(out / "logs").mkdir(parents=True, exist_ok=True)
lib = out / ("lib%s.so" % unit)
if unit == "refused_before_it_compiled":
    sys.exit(2)
co.begin(out, "front.so", [unit], whole=False)
if unit == "stopped":
    sys.exit(137)
rc = 143 if unit == "ended" else 0
if not rc:
    lib.write_text("x")
print("no error line here")
outcome = co.judge(rc, lib)
co.settle(out, "front.so", unit, outcome, lib, outcome["rc"], 1, 1.0)
sys.exit(1)   # (one unit beside no front: the build ends FAIL whatever its compile did)
"""


def test_the_laptop_check_is_green_only_when_every_unit_compiled(tmp_path):
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    (repo / "tools" / "ops").mkdir(parents=True)
    bin_dir.mkdir()
    for name in ("o0_check.sh", "compile_round_summary.py", "compile_outcome.py", "compile_sched.py"):
        shutil.copyfile(OPS / name, repo / "tools" / "ops" / name)
    (repo / "tools" / "ops" / "capi_split.py").write_text(CAPI_SPLIT)
    (repo / "tools" / "ops" / "write_build_sources.sh").write_text("exit 0\n")
    (repo / "tools" / "ops" / "capi_build.sh").write_text("echo '--target-cpu x -D A=1'\n")
    (bin_dir / "git").write_text("#!/bin/sh\necho 0123456789\n")
    (bin_dir / "git").chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])

    def check(*units):
        logs = tmp_path / "logs"
        got = subprocess.run(["bash", "tools/ops/o0_check.sh", "--logs", str(logs), *units], cwd=repo, env=env,
                             capture_output=True, text=True, timeout=120)
        return got.returncode, (logs / "summary.txt").read_text() if (logs / "summary.txt").is_file() else ""
    assert check("a,b", "c")[0] == 0
    for unit, kind in (("ended", "terminated"), ("stopped", "unknown"), ("refused_before_it_compiled", "unknown")):
        rc, summary = check("a", unit)
        assert rc == 1 and "NOT COMPILED, %s: %s" % (kind, unit) in summary, unit
    assert check()[0] == 2

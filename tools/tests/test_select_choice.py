# SPDX-License-Identifier: Apache-2.0
"""THE NVIDIA LIBRARY CHOICE of adapters/select/mojolearn_select.c (2026-12-16; the PTX rule by the rows' "code",
2026-12-20): a release ships sm_89 `identical` (cubins) and PTX libraries in both modes (sm_80, sm_75), and no sm_89
`fast` library (tools/ops/release_targets.py TARGETS). A card gets the library of its own target when there is one,
else the PTX library of the highest target at or below its capability: an sm_89 card asking `fast` gets sm_80_fast and
asking `identical` sm_89_identical; every other card of 8.0 or newer gets sm_80 in either mode; an sm_75 card the
sm_75 libraries; below the lowest PTX target `identical` is the CPU library and `fast` is refused. A cubin library
never serves another card than its own target's. THE METAL RULE's tests, for every language, are at the end.

The selector's program form is compiled once here (cc, as tools/ops/capi_build.sh builds it) and asked with the test
variable MOJOLEARN_SELECT_CUDA_CC standing for the driver's compute capability (the header's A TEST VARIABLE), over a
directory whose columns.json lists the release's Linux libraries as empty files (the choice asks only whether a listed
file exists). No GPU, no driver. Each case is one process; the cases run in parallel under pytest -n.
"""
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "adapters" / "select" / "mojolearn_select.c"
spec = importlib.util.spec_from_file_location("capi_wheel_for_select", ROOT / "tools/ops/capi_wheel.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

CPU = "mojolearn_core"


def _row(target, mode, code=None):
    library = CPU if target == "host" else "mojolearn_core_%s_%s" % (target, mode)
    row = {"library": library, "file": "lib%s.so" % library, "project": "", "target": target,
           "vendor": "cpu" if target == "host" else "cuda" if target.startswith("sm_") else W.VENDOR_OF[target],
           "numeric_mode": mode, "sha256": "-"}
    if target != "host":
        row["code"] = code or W.RT.device_code(target)
    return row


#: the release's Linux CPU and NVIDIA libraries (the AMD ones are left out: no AMD device is probed then)
RELEASE = [_row("host", "identical")] + [_row(t, m) for t, m in W.release_libraries("linux") if t.startswith("sm_")]


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("no C compiler to build the selector's program form")
    out = tmp_path_factory.mktemp("select") / "mojolearn_select"
    subprocess.run([cc, "-O2", "-DMOJOLEARN_SELECT_MAIN", "-o", str(out), str(SOURCE), "-ldl"], check=True)
    return out


def _libdir(tmp_path, rows):
    d = tmp_path / "lib"
    d.mkdir()
    (d / "columns.json").write_text(W.columns_text("9.9.9", "linux", rows))
    for r in rows:
        (d / r["file"]).write_bytes(b"")
    return d


def _choose(program, libdir, cc, mode, probed=True):
    env = {k: v for k, v in os.environ.items()
           if k not in ("MOJOLEARN_LIB_NAME", "MOJOLEARN_VENDOR", "MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_SELECT_KFD_ROOT")}
    env.update(MOJOLEARN_SELECT_CUDA_CC=str(cc), MOJOLEARN_NUMERIC_MODE=mode)
    p = subprocess.run([str(program), str(libdir)], capture_output=True, text=True, env=env)
    # (the card is asked only when an NVIDIA library of the mode is installed)
    assert ("MOJOLEARN_SELECT_CUDA_CC is set (a test variable)" in p.stderr) == probed, p.stderr
    return p.returncode, (p.stdout if p.returncode == 0 else p.stderr).strip().splitlines()[-1]


def test_the_release_ships_ptx_in_both_modes_and_no_sm_89_fast_library():
    assert [r["library"] for r in RELEASE] == [
        CPU, "mojolearn_core_sm_75_identical", "mojolearn_core_sm_75_fast", "mojolearn_core_sm_80_identical",
        "mojolearn_core_sm_80_fast", "mojolearn_core_sm_89_identical"]
    assert {r["library"]: r["code"] for r in RELEASE if "code" in r} == {
        "mojolearn_core_sm_75_identical": "ptx", "mojolearn_core_sm_75_fast": "ptx",
        "mojolearn_core_sm_80_identical": "ptx", "mojolearn_core_sm_80_fast": "ptx",
        "mojolearn_core_sm_89_identical": "cubin"}


@pytest.mark.parametrize("cc, identical, fast", [
    (75, "mojolearn_core_sm_75_identical", "mojolearn_core_sm_75_fast"),    # T4, RTX 20: the sm_75 PTX
    (80, "mojolearn_core_sm_80_identical", "mojolearn_core_sm_80_fast"),    # A100
    (86, "mojolearn_core_sm_80_identical", "mojolearn_core_sm_80_fast"),    # A40, RTX 30
    (89, "mojolearn_core_sm_89_identical", "mojolearn_core_sm_80_fast"),    # L40S, RTX 40: fast is sm_80's
    (90, "mojolearn_core_sm_80_identical", "mojolearn_core_sm_80_fast"),    # H100
    (120, "mojolearn_core_sm_80_identical", "mojolearn_core_sm_80_fast"),   # RTX 50
])
def test_each_card_gets_its_own_library_or_the_highest_ptx_one_at_or_below_it(tmp_path, program, cc, identical, fast):
    libdir = _libdir(tmp_path, RELEASE)
    assert _choose(program, libdir, cc, "identical") == (0, identical)
    assert _choose(program, libdir, cc, "fast") == (0, fast)


def test_a_card_below_every_ptx_target_gets_the_cpu_library_and_fast_is_refused(tmp_path, program):
    # sm_61 (GTX 10, Tesla P100): below sm_75, the lowest PTX target
    libdir = _libdir(tmp_path, RELEASE)
    assert _choose(program, libdir, 61, "identical") == (0, CPU)
    rc, text = _choose(program, libdir, 61, "fast")
    assert rc == 1 and "MOJOLEARN_NUMERIC_MODE=fast, but no installed `fast` GPU library" in text
    assert "compute capability 6.1" in text
    # without the sm_75 libraries an sm_75 card is in that case too (what 0.9.1 shipped)
    other = tmp_path / "other"
    other.mkdir()
    libdir = _libdir(other, [r for r in RELEASE if r["target"] != "sm_75"])
    assert _choose(program, libdir, 75, "identical") == (0, CPU)
    assert _choose(program, libdir, 75, "fast")[0] == 1


def test_planted_a_cubin_library_serves_its_own_target_only(tmp_path, program):
    # PLANTED: only the native sm_89 identical library and the CPU one: an sm_90 card must NOT be given sm_89's
    # machine code (it is no PTX), and gets the CPU library
    libdir = _libdir(tmp_path, [r for r in RELEASE if r["library"] in (CPU, "mojolearn_core_sm_89_identical")])
    assert _choose(program, libdir, 89, "identical") == (0, "mojolearn_core_sm_89_identical")
    assert _choose(program, libdir, 90, "identical") == (0, CPU)
    # PLANTED: a PTX library built for a NEWER target than the card is never chosen (sm_80 PTX on an sm_75 card)
    other = tmp_path / "other"
    other.mkdir()
    libdir = _libdir(other, [r for r in RELEASE if r["target"] in ("host", "sm_80")])
    assert _choose(program, libdir, 75, "identical") == (0, CPU)


def test_planted_the_choice_follows_what_is_installed(tmp_path, program):
    # PLANTED (1): an sm_89 fast library installed beside the others (what the 0.9.1 build shipped) is what an sm_89
    # card's `fast` takes: so the release's list (release_targets.py), not the selector, is what gives it sm_80_fast
    libdir = _libdir(tmp_path, RELEASE + [_row("sm_89", "fast", "ptx")])
    assert _choose(program, libdir, 89, "fast") == (0, "mojolearn_core_sm_89_fast")
    # PLANTED (2): without any PTX fast library an sm_89 card's `fast` is refused by name, never given an identical
    # library or the CPU one
    other = tmp_path / "other"
    other.mkdir()
    libdir = _libdir(other, [r for r in RELEASE if r["numeric_mode"] != "fast"])
    rc, text = _choose(program, libdir, 89, "fast", probed=False)
    assert rc == 1 and "no installed `fast` GPU library" in text and "no `fast` NVIDIA library installed" in text


def test_a_packed_set_counts_as_installed_by_its_archive(tmp_path, program):
    """THE PACKED SETS (tools/ops/packed_sets.py): the NVIDIA fronts travel in the vendor's archive, named by each
    row's "packed" field, and the adapter unpacks the chosen set at its first use; the choice counts a column installed
    when the archive is there (the library file is not yet), and only then."""
    archive = W.PS.archive_name("cuda")
    rows = [dict(r, packed=archive) if r["target"].startswith("sm_") else r for r in RELEASE]
    libdir = _libdir(tmp_path, rows)
    for r in rows:
        if "packed" in r:
            (libdir / r["file"]).unlink()
    (libdir / archive).write_bytes(b"")
    assert _choose(program, libdir, 89, "fast") == (0, "mojolearn_core_sm_80_fast")
    assert _choose(program, libdir, 89, "identical") == (0, "mojolearn_core_sm_89_identical")
    assert _choose(program, libdir, 75, "identical") == (0, "mojolearn_core_sm_75_identical")
    # PLANTED: neither the libraries nor their archive: refused by name, as any library that is not installed
    (libdir / archive).unlink()
    rc, text = _choose(program, libdir, 89, "fast", probed=False)
    assert rc == 1 and "no installed `fast` GPU library" in text


# ---- THE METAL RULE (lane w704, 2026-12-22): an old macOS, or a Metal that does not start, takes the CPU library with one
# message; a Metal library named by the user that cannot run is an error in words. Asked of BOTH forms of the selector
# for every language (adapter_templates/plan.py COLUMN_CHOICE says which form each asks): the program, and the shared
# library built here with -DMOJOLEARN_SELECT_TEST, the build that reads the test variables. Any OS, no GPU.

_plan = importlib.util.spec_from_file_location("plan_for_select", ROOT / "tools/ops/adapter_templates/plan.py")
PLAN = importlib.util.module_from_spec(_plan)
_plan.loader.exec_module(PLAN)
FORM_OF = dict({lang: "library" for lang in PLAN.COLUMN_CHOICE["at_run_time"]},
               **{lang: "program" for lang in PLAN.COLUMN_CHOICE["at_build_time"]})
METAL, METAL_FAST = "mojolearn_core_metal_identical", "mojolearn_core_metal_fast"
MINIMUM = W.macos_floor.METAL_MINIMUM_MACOS
REFUSAL = "This library is using a deployment target that is not supported on this OS"
MESSAGE = "mojolearn: using the CPU library (%s), not the GPU library %s: " % (CPU, METAL)
# the shared library as an adapter calls it, from eight threads at once and then once more, and the message as an adapter
# asks for it, after each choice (it is handed over once, and the library itself writes nothing)
CHILD = """import ctypes, sys, threading
lib = ctypes.CDLL(sys.argv[1])
fn, note = lib.mojolearn_select_library, lib.mojolearn_select_note
fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64]
note.argtypes = [ctypes.c_char_p, ctypes.c_int64]
fn.restype = note.restype = ctypes.c_int64
answers, notes = [], []

def choose():
    text = ctypes.create_string_buffer(4096)
    rc = fn(sys.argv[2].encode(), sys.argv[3].encode(), text, len(text))
    answers.append((rc, text.value.decode()))
    said = ctypes.create_string_buffer(4096)
    if note(said, len(said)):
        notes.append(said.value.decode())

threads = [threading.Thread(target=choose) for _ in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
choose()
assert len(set(answers)) == 1, answers
for text in notes:
    print(text, file=sys.stderr)
print(answers[0][1])
sys.exit(answers[0][0])
"""
# THE METAL RULE as a Metal library already loaded asks it (src/core/column_forward.mojo)
CHILD_METAL = """import ctypes, sys
fn = ctypes.CDLL(sys.argv[1]).mojolearn_select_metal
fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64]
fn.restype = ctypes.c_int64
for _ in range(2):
    text = ctypes.create_string_buffer(4096)
    rc = fn(sys.argv[2].encode(), text, len(text))
print(text.value.decode())
sys.exit(rc)
"""


def _build(where, source, test=True, seconds=None):
    """{"program": path, "library": path} of one selector source; `seconds` the start check's bound (None: the source's
    own, the one that ships)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("no C compiler to build the selector")
    text = where / "select.c"
    text.write_text(source)
    built = {"program": where / "mojolearn_select", "library": where / "libmojolearn_select.so"}
    bound = [] if seconds is None else ["-DSEL_START_SECONDS=%d" % seconds]
    subprocess.run([cc, "-O2", *bound, "-DMOJOLEARN_SELECT_MAIN", "-o", str(built["program"]), str(text), "-ldl"],
                   check=True)
    subprocess.run([cc, "-O2", "-shared", "-fPIC", *bound, *(["-DMOJOLEARN_SELECT_TEST"] if test else []), "-o",
                    str(built["library"]), str(text), "-ldl"], check=True)
    return built


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("select-metal"), SOURCE.read_text())


@pytest.fixture(scope="module")
def built_short(tmp_path_factory):
    """The same with a bound of one second, for the start check that never answers. Every other case keeps the bound that
    ships: on a busy machine a new program can take more than a second to start."""
    return _build(tmp_path_factory.mktemp("select-short"), SOURCE.read_text(), seconds=1)


def _mac_dir(where, leave_out=()):
    """A macOS package's library directory: the CPU library and the two Metal ones, as empty files."""
    rows = []
    for library, mode in ((CPU, "identical"), (METAL, "identical"), (METAL_FAST, "fast")):
        row = {"library": library, "file": "lib%s.dylib" % library, "project": "mojolearn", "sha256": "-",
               "target": "host" if library == CPU else "metal", "vendor": "cpu" if library == CPU else "metal",
               "numeric_mode": mode}
        if library != CPU:
            row.update(code="metallib", minimum_macos=MINIMUM, probe=W.macos_floor.PROBE_FILE)
        rows.append(row)
    where.mkdir(parents=True, exist_ok=True)
    (where / "columns.json").write_text(W.columns_text("9.9.9", "macos", rows))
    for r in rows:
        if r["library"] not in leave_out:
            (where / r["file"]).write_bytes(b"")
    return where


def _ask(built, form, libdir, macos=None, init=None, name="", mode="identical"):
    """(exit code, the answer or refusal, the rest of standard error)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MOJOLEARN_SELECT_") and k not in ("MOJOLEARN_LIB_NAME", "MOJOLEARN_VENDOR")}
    env["MOJOLEARN_NUMERIC_MODE"] = mode
    if macos:
        env["MOJOLEARN_SELECT_MACOS"] = macos
    if init:
        env["MOJOLEARN_SELECT_METAL_INIT"] = init
    command = ([str(built["program"])] if form == "program" else [sys.executable, "-c", CHILD, str(built["library"])])
    p = subprocess.run([*command, str(libdir), name], capture_output=True, text=True, env=env)
    said = [line for line in p.stderr.splitlines() if "(a test variable)" not in line]
    if form == "program" and p.returncode:
        return p.returncode, said[-1], "\n".join(said[:-1])
    return p.returncode, p.stdout.strip(), "\n".join(said)


def _broken(built, form, libdir):
    """The parts of the rule that BUILT's form does not keep: [] for the selector that ships."""
    out = []

    def want(part, holds):
        if not holds:
            out.append(part)

    rc, answer, said = _ask(built, form, libdir, macos="14.6.1", init="ok")
    want("an older macOS takes the CPU library", (rc, answer) == (0, CPU))
    want("one message names the macOS found, the minimum and how to choose",
         said.count("using the CPU library") == 1 and said.startswith(MESSAGE) and "macOS 14.6.1" in said
         and "needs macOS %s or later" % MINIMUM in said and "MOJOLEARN_LIB_NAME=%s " % CPU in said
         and "MOJOLEARN_LIB_NAME=%s " % METAL in said)
    for macos in ("26.5", "27.2.1"):   # the build's own macOS, and one newer than it
        rc, answer, said = _ask(built, form, libdir, macos=macos, init=REFUSAL)
        want("a Metal that does not start takes the CPU library", (rc, answer) == (0, CPU))
        want("the message gives Metal's own reason", said.count(MESSAGE) == 1 and REFUSAL in said
             and "macOS " + macos in said)
    for macos in (MINIMUM, "26.5", "27.2.1"):
        want("a macOS at or above the minimum whose Metal starts takes the Metal library, in silence",
             _ask(built, form, libdir, macos=macos, init="ok") == (0, METAL, ""))
    for macos, init, word in (("14.6.1", "ok", "needs macOS %s or later" % MINIMUM), ("27.2.1", REFUSAL, REFUSAL)):
        rc, answer, said = _ask(built, form, libdir, macos=macos, init=init, name=METAL)
        want("a named Metal library that cannot run is an error in words",
             rc == 1 and answer.startswith("mojolearn: the library %s " % METAL) and "cannot run here" in answer
             and "macOS " + macos in answer and word in answer and said == "")
    want("a named CPU library is taken in silence",
         _ask(built, form, libdir, macos="14.6.1", init="ok", name=CPU) == (0, CPU, ""))
    rc, answer, said = _ask(built, form, libdir, macos="14.6.1", init="ok", mode="fast")
    want("`fast` has no CPU library to fall back to and is refused with the reason",
         rc == 1 and "macOS 14.6.1" in answer and "needs macOS %s or later" % MINIMUM in answer)
    return out


@pytest.mark.parametrize("language", sorted(FORM_OF))
def test_every_language_keeps_the_metal_rule(tmp_path, built, language):
    choice = PLAN.COLUMN_CHOICE
    asked = dict(choice["at_run_time"], **choice["at_build_time"])[language]
    word = choice["entry"] if FORM_OF[language] == "library" else choice["program"]
    text = (ROOT / asked).read_text()
    assert word in text, "%s does not ask the one rule in %s" % (language, asked)
    if language in choice["at_run_time"]:   # the message, asked for once and said with the language's own call
        assert choice["note_entry"] in text and choice["says_with"][language] in text, language
    assert _broken(built, FORM_OF[language], _mac_dir(tmp_path / "lib")) == []


def test_without_a_cpu_library_a_metal_that_cannot_run_is_an_error(tmp_path, built):
    libdir = _mac_dir(tmp_path / "lib", leave_out=(CPU,))
    for form in ("program", "library"):
        rc, answer, said = _ask(built, form, libdir, macos="14.6.1", init="ok")
        assert rc == 1 and "no CPU library" in answer and "macOS 14.6.1" in answer and said == ""


@pytest.mark.parametrize("line, fault, parts", [
    ("sel_version(os) < sel_version(col->minimum)", "0", ("an older macOS takes", "is an error in words")),
    ('ok = !strcmp(test_init, "ok");', "ok = 1;", ("does not start takes", "is an error in words")),
    ('!strcmp(cols[i].vendor, "metal") && !sel_metal(', "0 && !sel_metal(", ("is an error in words",)),
    ("if (refused >= 0) sel_say_cpu(", "if (0) sel_say_cpu(", ("one message names", "Metal's own reason")),
], ids=["version", "start", "named", "message"])
def test_fault_arms_of_the_metal_rule_are_caught(tmp_path, line, fault, parts):
    """FAULT ARMS: the selector with one step of the rule taken out, in both forms, fails the checks above."""
    source = SOURCE.read_text()
    assert source.count(line) == 1, line
    faulty = _build(tmp_path, source.replace(line, fault))
    libdir = _mac_dir(tmp_path / "lib")
    for form in ("program", "library"):
        broken = _broken(faulty, form, libdir)
        assert all(any(part in text for text in broken) for part in parts), (form, broken)


# ---- THE START CHECK in a process of its own (sel_start_asked): the program beside the libraries, here a stand-in that
# answers, crashes, hangs or says nothing, and writes one line per execution. Any OS, no Metal.
WRONG = "a kernel gave a wrong answer (3 in place of 7)"
STARTS = {"ok": ("echo ok", None), "reason": ("echo '%s'; exit 1" % WRONG, WRONG),
          "crash": ("kill -SEGV $$", "the check that starts Metal crashed (signal 11)"),
          "hang": ("exec sleep 30", "the check that starts Metal gave no answer in 1 seconds"),
          "silent": ("exit 0", "the check that starts Metal stopped before it answered")}


def _start_dir(where, body):
    libdir = _mac_dir(where)
    program = libdir / "mojolearn_select"
    program.write_text('#!/bin/sh\necho "$1 $2" >> "%s"\n%s\n' % (libdir / "executions", body))
    program.chmod(0o755)
    return libdir


def _start_broken(built, where, only=STARTS):
    """The parts of the start check that BUILT does not keep, in both forms and for a loaded Metal library."""
    out = []
    for case in only:
        body, reason = STARTS[case]
        for form in ("library", "program"):
            libdir = _start_dir(where / form / case, body)
            rc, answer, said = _ask(built, form, libdir, macos="27.2.1")
            if (rc, answer) != (0, CPU if reason else METAL):
                out.append("%s: the choice" % case)
            if (said.count(MESSAGE), said.count(reason or MESSAGE)) != ((1, 1) if reason else (0, 0)):
                out.append("%s: the message" % case)
            record = libdir / "executions"
            asked = record.read_text().splitlines() if record.exists() else []
            once = ["--metal-start %s" % (libdir / W.macos_floor.PROBE_FILE)]
            # (a start check stopped at its bound may be stopped before the stand-in's first line: no line is not two)
            if asked != once and not (case == "hang" and not asked):
                out.append("%s: once per process" % case)   # (the library form: nine choices, eight at once)
        libdir = _start_dir(where / "loaded" / case, body)
        env = dict(os.environ, MOJOLEARN_SELECT_MACOS="27.2.1")
        env.pop("MOJOLEARN_SELECT_METAL_INIT", None)
        p = subprocess.run([sys.executable, "-c", CHILD_METAL, str(built["library"]), str(libdir)],
                           capture_output=True, text=True, env=env)
        if (p.returncode, (reason or "") in p.stdout, bool(p.stdout.strip())) != (int(bool(reason)), True, bool(reason)):
            out.append("%s: a loaded Metal library" % case)
    return out


@pytest.mark.parametrize("case", sorted(STARTS))
def test_a_start_check_that_fails_in_any_way_takes_the_cpu_library_with_its_reason(tmp_path, built, built_short, case):
    assert _start_broken(built_short if case == "hang" else built, tmp_path, [case]) == []


@pytest.mark.parametrize("line, fault, case, part", [
    ("if (asked >= 0) ok = asked;", "if (asked >= 0) ok = 1;", "crash", "the choice"),
    ("if (late) (void)kill(pid, SIGKILL);", "if (late) return 1;", "hang", "the choice"),
    ("if (strcmp(sel_kept.of, of) != 0) {", "if (1) {", "reason", "once per process"),
    ("    sel_note[0] = 0;\n", "", "reason", "the message"),
], ids=["answer", "bound", "kept", "handed-once"])
def test_fault_arms_of_the_start_check_are_caught(tmp_path, line, fault, case, part):
    source = SOURCE.read_text()
    assert source.count(line) == 1, line
    faulty = _build(tmp_path, source.replace(line, fault), seconds=1 if case == "hang" else None)
    broken = _start_broken(faulty, tmp_path, [case])
    assert "%s: %s" % (case, part) in broken, broken


def test_a_loaded_metal_library_on_an_older_macos_is_told_why(tmp_path, built):
    libdir = _mac_dir(tmp_path / "lib")
    env = dict(os.environ, MOJOLEARN_SELECT_MACOS="14.6.1", MOJOLEARN_SELECT_METAL_INIT="ok")
    p = subprocess.run([sys.executable, "-c", CHILD_METAL, str(built["library"]), str(libdir)], capture_output=True,
                       text=True, env=env)
    assert p.returncode == 1 and "macOS 14.6.1" in p.stdout and "needs macOS %s or later" % MINIMUM in p.stdout


def test_the_library_that_ships_reads_no_test_variable(tmp_path):
    shipped = _build(tmp_path, SOURCE.read_text(), test=False)["library"].read_bytes()
    assert b"mojolearn_select_library" in shipped and b"MOJOLEARN_SELECT_" not in shipped


@pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64", reason="starts the real Metal framework")
def test_on_a_mac_a_probe_metal_refuses_takes_the_cpu_library(tmp_path):
    """The real start, no test variable: a probe file that is no Metal library is refused by Metal itself (or the
    machine has no Metal device): the CPU library, one message, no crash; the same with the program beside the
    libraries (the start check in its own process) and without it."""
    shipped = _build(tmp_path, SOURCE.read_text(), test=False)
    libdir = _mac_dir(tmp_path / "lib")
    (libdir / W.macos_floor.PROBE_FILE).write_bytes(b"MTLB is not enough")
    alone = _ask(shipped, "library", libdir)
    assert alone[:2] == (0, CPU) and alone[2].count(MESSAGE) == 1
    shutil.copy2(shipped["program"], libdir / "mojolearn_select")
    assert _ask(shipped, "library", libdir) == alone


@pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64", reason="starts the real Metal framework")
def test_on_a_mac_the_start_check_compares_a_kernels_answer(tmp_path):
    """The real start check: one kernel run on this Mac's GPU gives the numbers it must (a machine with no Metal device
    says so). FAULT ARM: a check that expects other numbers says the answer is wrong."""
    source, line = SOURCE.read_text(), "if (cells[i] != 4 * i + 3) {"
    assert source.count(line) == 1

    def start(where, text):
        where.mkdir()
        p = subprocess.run([str(_build(where, text, test=False)["program"]), "--metal-start"], capture_output=True,
                           text=True)
        return p.returncode, p.stdout.strip()

    rc, said = start(tmp_path / "shipped", source)
    if (rc, said) == (1, "Metal finds no GPU device"):
        return   # (a virtual Mac: nothing to run a kernel on, and the check says so)
    assert (rc, said) == (0, "ok")
    rc, said = start(tmp_path / "fault", source.replace(line, "if (cells[i] != 4 * i + 4) {"))
    assert rc == 1 and said.startswith("a kernel gave a wrong answer (3 in place of")

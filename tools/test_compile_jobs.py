# SPDX-License-Identifier: Apache-2.0
"""ONE COMPILER THREAD PER UNIT (AGENTS.md "Compiles", Andrew 2026-12-06: a build of the core C library at the
compiler's default thread count came out with wrong constants, `-j 1` of the same source was correct): the core
library's build (tools/ops/capi_build.sh) compiles at `-j 1` unless MOJOLEARN_COMPILE_JOBS overrides it, and every
other compile line of the build and check tooling names its thread count. The cores are used by compiling several
units at once (tools/build_sizing.py, tools/test_build_sizing.py). Nothing is compiled.

The old package's per-binding helper (bindings/compile_jobs.sh) and its build scripts went with the old package."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_core_library_build_defaults_to_one_thread():
    text = (ROOT / "tools" / "ops" / "capi_build.sh").read_text().replace("\\\n", " ")
    lines = [l for l in text.splitlines() if "mojo build" in l and not l.lstrip().startswith("#")]
    assert lines
    for line in lines:
        assert re.search(r'mojo build (-O0 )?-j "\$5"', line), line
        assert '"${MOJOLEARN_COMPILE_JOBS:-1}"' in line, line


# Every other `mojo build` / `mojo run` line this repository's build and check tooling forms (shell scripts, pixi
# tasks, workflows, Python that shells out): a fixed `-j N` with N > 1 brings back the compiler default's defect,
# and no `-j` at all IS the defect (mojo's default is every thread). The scan covers EVERY tracked .sh, .py and
# workflow file and pixi.toml (git ls-files: bench/, ensemble/, extratrees/, packaging/, sequence/, gemm/ ... as well
# as tools/ and bindings/; 2026-12-06 audit: tools/native_only_smoke.py built at mojo's default and
# the Apple metrics A/B script (deleted since) at -j 2, both outside the first version's globs), except the historical records
# (verification/, experiments/, docs/, bench/results/) and the test files themselves.
TOOLING_SUFFIXES = (".sh", ".py", ".yml")
TOOLING_SKIP = re.compile(r"(^(verification|experiments|docs|bench/results)/|(^|/)test_[^/]*\.py$|(^|/)tests/)")
MOJO_LINE = re.compile(r"""(\bmojo\s+(build|run)\b|["']mojo["'],\s*["'](build|run)["']|\[mojo,\s*["'](build|run)["'])""")
FIXED_MANY = re.compile(r"""(-j\s*["']?[2-9]|-j\s*["']?[1-9][0-9]|["']-j["'],\s*["'][2-9])""")


def tooling_files():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    for rel in sorted(p for p in out.split("\0") if p):
        if TOOLING_SKIP.search(rel):
            continue
        if rel == "pixi.toml" or (rel.endswith(TOOLING_SUFFIXES) and (not rel.endswith(".yml")
                                                                      or rel.startswith(".github/workflows/"))):
            path = ROOT / rel
            if path.is_file():
                yield rel, path


def code_part(line):
    """The line without a trailing `# comment` (a comment never satisfies or fails a scan)."""
    return re.split(r"\s#(\s|$)", line, maxsplit=1)[0]


def tooling_lines():
    for rel, path in tooling_files():
        text = path.read_text(errors="replace").replace("\\\n", " ")
        for n, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if s.startswith("#") or not MOJO_LINE.search(s):
                continue
            yield rel, n, s


def test_the_scan_reaches_beyond_tools_and_bindings():
    rels = {rel for rel, _ in tooling_files()}
    for rel in ("tools/native_only_smoke.py", "bench/ensemble/quiet_window.py",
                "docs-site/tools/build.sh", ".github/workflows/native-only-smoke.yml", "pixi.toml"):
        assert rel in rels, rel
    assert not any(TOOLING_SKIP.search(rel) for rel in rels)


#: A shell, workflow or pixi compile line (`pixi run [-q] [--] mojo build|run`) must name its thread count. The two
#: allowed exceptions carry the count another way, and each holds only while the line that carries it is there.
SHELL_COMPILE = re.compile(r"pixi\s+run\s+(-q\s+)?(--\s+)?mojo\s+(build|run)\b")
SHELL_CARRIED = {
    # form 2 runs a pixi task's own text ($rest), and every pixi task names -j 1
    # (test_every_pixi_task_names_its_thread_count)
    ("tools/with_identical_mode.sh", "$rest"): 'threads="-j ${MOJOLEARN_COMPILE_JOBS:-1}"',
    # -j is the first word of TS_FLAGS (and so of every reuse key)
    ("tools/ops/native_testsuite.sh", "$TS_FLAGS"): 'TS_FLAGS="-j $TS_CJ ',
}
#: A Python argv list that runs the compiler: `"mojo", "build"|"run", ...` or `<compiler var>, "build"|"run", ...`.
PY_COMPILE = re.compile(r"""(["']mojo["']|(?<![\w.])(?:str\()?(?:mojo|compiler|args\.mojo)\)?)\s*,\s*["'](build|run)["']\s*,(?P<rest>[^\]]*)\]""")
PY_CARRIED = {
    # the -j is the first entry of `flags`, which the argv splices in (and which is in the cache key)
    "tools/native_only_smoke.py": 'flags = ["-j", str(args.compile_threads)',
}


def test_every_compile_line_names_its_thread_count():
    offenders = []
    for rel, path in tooling_files():
        text = path.read_text(errors="replace")
        if rel.endswith(".py"):
            for m in PY_COMPILE.finditer(text):
                if re.search(r"""["']-j""", m.group("rest")):
                    continue
                if rel in PY_CARRIED and PY_CARRIED[rel] in text:
                    continue
                offenders.append((rel, text.count("\n", 0, m.start()) + 1, m.group(0)[:160]))
            continue
        for n, line in enumerate(text.replace("\\\n", " ").splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            code = code_part(s)
            m = SHELL_COMPILE.search(code)
            if not m or re.search(r"""-j[\s"'$]""", code[m.end():]):
                continue
            if any(rel == f and token in code and evidence in text for (f, token), evidence in SHELL_CARRIED.items()):
                continue
            offenders.append((rel, n, s[:160]))
    assert offenders == []


def test_a_trailing_comment_satisfies_nothing():
    assert code_part('pixi run mojo build -I . x.mojo  # -j 1') == 'pixi run mojo build -I . x.mojo '
    assert not re.search(r"""-j[\s"'$]""", code_part('pixi run mojo build -I . x.mojo  # -j 1'))
    assert PY_COMPILE.search('cmd = ["pixi", "run", "mojo", "build", "-I", "."]  # "-j", "1"')
    m = PY_COMPILE.search('cmd = ["pixi", "run", "mojo", "build", "-I", "."]  # "-j", "1"')
    assert not re.search(r"""["']-j""", m.group("rest"))


def test_no_tooling_line_passes_more_than_one_thread():
    offenders = [(rel, n, s[:160]) for rel, n, s in tooling_lines() if FIXED_MANY.search(s)]
    assert offenders == []


#: A thread count of every core (`-j "$(nproc)"`, `-j $cores`) on a compile line, or MOJOLEARN_COMPILE_JOBS set or
#: defaulted to more than one thread or to the core count, anywhere in the build and check tooling.
CORES_ON_LINE = re.compile(r"""-j\s*["']?\$\(nproc|-j\s*["']?\$\{?(CORES|NPROC|ncpu)\b""")
COMPILE_JOBS_MANY = re.compile(
    r"""MOJOLEARN_COMPILE_JOBS(=|:-|["'][,:]\s*|=str\()["']?(\$\(nproc|\$\{?(CORES|cores|JOBS)\b|[2-9]|[1-9][0-9]|cores\b|os\.cpu_count)""")


def test_no_tooling_sets_the_compiler_threads_to_many_or_to_the_cores():
    offenders = []
    for rel, path in tooling_files():
        for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            if COMPILE_JOBS_MANY.search(s) or (MOJO_LINE.search(s) and CORES_ON_LINE.search(s)):
                offenders.append((rel, n, s[:160]))
    assert offenders == []


def test_units_side_by_side_on_rented_hosts_one_on_the_laptop():
    # The unit-count helpers fill a rented box (tools/build_sizing.py: usable cores at one thread a unit, bounded by
    # memory) and never fan out on macOS, where tools/compile_slot.sh allows one compile.
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import build_sizing
    r = build_sizing.size_build(64, 512 * 2 ** 30, platform="linux")
    assert (r["jobs"], r["compile_threads"]) == (64, 1)
    # (the leg bodies that sourced tools/units_side_by_side.sh, and tools/six_lane_grid_prebuild.py, built the old
    # Python package's bindings and were deleted in lane old-python-tools, 2026-12-08; the helper, sourced by nothing
    # after them, went in old-python-core r4 C1)
    # (bench/ensemble/rf_candidate_sweep.py, the second sized caller, was deleted by agent task w220, 2026-12-14)
    for rel in ("tools/native_only_smoke.py",):
        text = (ROOT / rel).read_text()
        assert "build_sizing" in text and 'sys.platform == "darwin"' in text.replace("'", '"'), rel


def test_every_pixi_task_names_its_thread_count():
    text = (ROOT / "pixi.toml").read_text()
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("#") or not re.search(r"\bmojo (build|run) ", s) or "--print-effective-target" in s:
            continue
        assert re.search(r"\bmojo (build|run) -j 1 ", s), ("pixi.toml", n, s[:160])


def test_the_laptop_rule_lives_in_the_compile_slot():
    text = (ROOT / "tools" / "compile_slot.sh").read_text()
    assert re.search(r'uname -s\)" = Darwin \] && \[ -z "\$\{MOJOLEARN_COMPILE_JOBS:-\}" \]', text)
    assert "export MOJOLEARN_COMPILE_JOBS=1" in text
    # the export comes before the slot loop runs the command
    assert text.index("export MOJOLEARN_COMPILE_JOBS=1") < text.index('nice -n 19 "$@"')



def _through_the_slot(tmp_path, *args, **env):
    """MACOSX_DEPLOYMENT_TARGET as a command run by tools/compile_slot.sh sees it ("unset" when it has none)."""
    import os
    base = {k: v for k, v in os.environ.items()
            if k not in ("MACOSX_DEPLOYMENT_TARGET", "MOJOLEARN_NUMERIC_MODE", "MOJOLEARN_COMPILE_SLOTS")}
    got = subprocess.run(["bash", str(ROOT / "tools" / "compile_slot.sh"), "sh", "-c",
                          'echo "${MACOSX_DEPLOYMENT_TARGET-unset}"', "_", *args],
                         env=dict(base, HOME=str(tmp_path), **env), capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    return got.stdout.strip()


def test_a_metal_compile_is_given_the_stated_minimum_macos_and_no_other_compile_is(tmp_path):
    # lane w943: Apple's `metal` takes the SDK's macOS without it, and every kernel came out for macOS 26
    assert _through_the_slot(tmp_path, "mojo", "build", "--target-accelerator", "apple-m1", "x.mojo") == "15.0"
    assert _through_the_slot(tmp_path, "mojo", "build", "--target-accelerator=apple-m1", "x.mojo") == "15.0"
    assert _through_the_slot(tmp_path, "--target-accelerator", "apple-m1", MACOSX_DEPLOYMENT_TARGET="26.0") == "15.0"


def _left_slot(tmp_path, pid):
    """The one slot of a home, taken before any Mac now running started, with PID in it ("" for an empty pid file)."""
    import os
    slot = tmp_path / "mojolearn-evidence" / "compile-slots" / "slot1"
    slot.mkdir(parents=True)
    (slot / "pid").write_text("%s\n" % pid if pid else "")
    os.utime(slot, (1000, 1000))
    return slot


@pytest.mark.skipif(sys.platform != "darwin", reason="the start of the machine is read on macOS only")
def test_a_slot_a_crash_left_is_taken_over_and_never_one_a_compile_holds(tmp_path):
    # lane w943a: a slot taken over while its owner lives is two compilers on a 16 GB laptop, which is the crash
    import os
    import time

    def slot_run(home):
        base = {k: v for k, v in os.environ.items() if k != "MOJOLEARN_NUMERIC_MODE"}
        return subprocess.Popen(["bash", str(ROOT / "tools" / "compile_slot.sh"), "touch", str(home / "ran")],
                                env=dict(base, HOME=str(home), MOJOLEARN_COMPILE_SLOTS="1"),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    other = subprocess.Popen(["sleep", "90"])                                        # the number is another program's
    owner = subprocess.Popen(["sh", "-c", "sleep 90; :", "tools/compile_slot.sh"])   # a compile that lives
    homes = {"other": other.pid, "empty": "", "owner": owner.pid}
    runs = {}
    try:
        for name, pid in homes.items():
            _left_slot(tmp_path / name, pid)
            runs[name] = slot_run(tmp_path / name)
        # (a freed slot is taken at the next look, 15 s later)
        assert runs["other"].wait(timeout=60) == 0 and (tmp_path / "other" / "ran").exists()
        assert runs["empty"].wait(timeout=60) == 0 and (tmp_path / "empty" / "ran").exists()
        time.sleep(1)
        assert runs["owner"].poll() is None and not (tmp_path / "owner" / "ran").exists()
        held = tmp_path / "owner" / "mojolearn-evidence" / "compile-slots" / "slot1" / "pid"
        assert held.read_text().strip() == str(owner.pid)
    finally:
        for p in [*runs.values(), other, owner]:
            if p.poll() is None:
                p.kill()
            p.wait()
    assert _through_the_slot(tmp_path, "mojo", "build", "--target-cpu", "apple-m1", "x.mojo") == "unset"
    assert _through_the_slot(tmp_path, "--target-accelerator", "apple-m1-metal4") == "unset"
    assert _through_the_slot(tmp_path, "--target-accelerator", "sm_89") == "unset"

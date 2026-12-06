# SPDX-License-Identifier: Apache-2.0
"""bindings/compile_jobs.sh: the one `-j` rule of every binding build. ONE COMPILER THREAD PER UNIT (AGENTS.md
"Compiles", Andrew 2026-12-06: a build of the core C library at the compiler's default thread count came out with
wrong constants, `-j 1` of the same source was correct): unset, the compile line's `-j` is 1 on every platform, on
any core count and under any cgroup quota; MOJOLEARN_COMPILE_JOBS stays the explicit override. The cores are used by
compiling several units at once (tools/build_sizing.py, tools/test_build_sizing.py). Fake `uname` / `nproc` and a
fake cgroup tree stand in for the host; nothing is compiled."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "bindings" / "compile_jobs.sh"
SOURCE_LINE = '. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"'


def resolve(tmp_path, system="Linux", cores="64", jobs=None, reproduce=None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, out in (("uname", system), ("nproc", cores)):
        p = bin_dir / name
        p.write_text("#!/bin/sh\necho %s\n" % out)
        p.chmod(0o755)
    env = {"PATH": "%s:/usr/bin:/bin" % bin_dir}
    if jobs is not None:
        env["MOJOLEARN_COMPILE_JOBS"] = jobs
    if reproduce is not None:
        env["MOJOLEARN_REPRODUCE_COMPILER_DEFECT"] = reproduce
    r = subprocess.run(["/bin/sh", "-c", 'set -eu; . "%s"; echo "$MOJOLEARN_COMPILE_JOBS_RESOLVED"' % HELPER],
                       env=env, capture_output=True, text=True)
    return r.returncode, r.stdout.strip(), r.stderr


def test_one_thread_is_used_as_is(tmp_path):
    assert resolve(tmp_path, jobs="1")[:2] == (0, "1")
    assert resolve(tmp_path, system="Darwin", jobs="1")[:2] == (0, "1")


@pytest.mark.parametrize("many", ["2", "3", "4", "64"])
def test_more_than_one_thread_is_refused_without_the_reproduce_switch(tmp_path, many):
    # An environment left over from before 2026-12-06 (a box job exporting MOJOLEARN_COMPILE_JOBS=4) must stop the
    # build, not compile wrong constants; the switch must be exactly 1.
    for reproduce in (None, "", "0", "yes"):
        rc, out, err = resolve(tmp_path, jobs=many, reproduce=reproduce)
        assert rc == 2 and out == "", (many, reproduce)
        assert "MOJOLEARN_COMPILE_JOBS=%s refused" % many in err and "MOJOLEARN_REPRODUCE_COMPILER_DEFECT=1" in err


def test_more_than_one_thread_only_to_reproduce_the_defect(tmp_path):
    assert resolve(tmp_path, jobs="3", reproduce="1")[:2] == (0, "3")
    assert resolve(tmp_path, cores="64", jobs="64", reproduce="1")[:2] == (0, "64")


@pytest.mark.parametrize("bad", ["0", "-1", "two", "2 3", "08"])
def test_a_malformed_count_stops_the_build(tmp_path, bad):
    for reproduce in (None, "1"):
        rc, _, err = resolve(tmp_path, jobs=bad, reproduce=reproduce)
        assert rc == 2 and "MOJOLEARN_COMPILE_JOBS" in err and "not a positive integer" in err


def test_the_gate_checks_any_named_value(tmp_path):
    # bindings/linux/build_sets.sh passes MOJOLEARN_AMD_COMPILE_JOBS through the same gate.
    def check(value, reproduce=None):
        env = {"PATH": "/usr/bin:/bin"}
        if reproduce is not None:
            env["MOJOLEARN_REPRODUCE_COMPILER_DEFECT"] = reproduce
        r = subprocess.run(["/bin/sh", "-c", '. "%s" 2>/dev/null; mojolearn_compile_jobs_check "$1" '
                            'MOJOLEARN_AMD_COMPILE_JOBS' % HELPER, "sh", value],
                           env=env, capture_output=True, text=True)
        return r.returncode, r.stdout.strip(), r.stderr
    assert check("1")[:2] == (0, "1")
    rc, _, err = check("8")
    assert rc == 2 and "MOJOLEARN_AMD_COMPILE_JOBS=8 refused" in err
    assert check("8", reproduce="1")[:2] == (0, "8")
    assert check("")[0] == 2 and check("x")[0] == 2


@pytest.mark.parametrize("system, cores", [("Linux", "64"), ("Linux", "4"), ("Linux", "1"), ("Darwin", "12"),
                                           ("FreeBSD", "8")])
def test_unset_is_one_thread_everywhere(tmp_path, system, cores):
    assert resolve(tmp_path, system=system, cores=cores)[:2] == (0, "1")
    assert resolve(tmp_path, system=system, cores=cores, jobs="")[:2] == (0, "1")


def test_the_resolved_count_is_printed_once(tmp_path):
    rc, out, err = resolve(tmp_path)
    assert rc == 0 and out == "1"
    lines = [l for l in err.splitlines() if "compiler thread(s) per unit" in l]
    assert len(lines) == 1 and lines[0].startswith("compile: 1 compiler thread(s) per unit"), err
    _, _, err = resolve(tmp_path, jobs="5", reproduce="1")
    assert "compile: 5 compiler thread(s) per unit" in err and "MOJOLEARN_COMPILE_JOBS=5" in err


def test_the_helper_no_longer_reads_cores_or_quotas():
    text = "\n".join(l for l in HELPER.read_text().splitlines() if not l.lstrip().startswith("#"))
    for word in ("nproc", "cpu.max", "cfs_quota", "_NPROCESSORS", "uname"):
        assert word not in text, word


def build_scripts():
    return sorted(p for p in (ROOT / "bindings").glob("*.sh")
                  if any("mojo build" in l and not l.lstrip().startswith("#") for l in p.read_text().splitlines()))


def test_no_build_script_keeps_a_fixed_default():
    offenders = [p.name for p in sorted((ROOT / "bindings").glob("*.sh"))
                 if re.search(r"MOJOLEARN_COMPILE_JOBS:-[0-9]", p.read_text())]
    assert offenders == []


def test_every_compile_line_takes_the_resolved_count():
    scripts = build_scripts()
    assert len(scripts) >= 30
    for path in scripts:
        lines = path.read_text().splitlines()
        assert lines[2].startswith(SOURCE_LINE), path.name + ": compile_jobs.sh not sourced on line 3"
        joined = path.read_text().replace("\\\n", " ")
        compile_lines = [l for l in joined.splitlines() if "mojo build" in l or "build -j" in l]
        compile_lines = [l for l in compile_lines if not l.lstrip().startswith("#")]
        assert compile_lines, path.name
        for line in compile_lines:
            assert re.search(r'build -j "\$(MOJOLEARN_COMPILE_JOBS_RESOLVED|jobs)"', line), (path.name, line)


# Every other `mojo build` / `mojo run` line this repository's build and check tooling forms (shell scripts, pixi
# tasks, workflows, Python that shells out): a fixed `-j N` with N > 1 brings back the compiler default's defect,
# and no `-j` at all IS the defect (mojo's default is every thread).
TOOLING_GLOBS = ("tools/**/*.sh", "tools/**/*.py", "bindings/**/*.sh", "bindings/**/*.py", ".github/workflows/*.yml",
                 "checks/**/*.sh", "checks/**/*.py", "pixi.toml")
#: Lines that only describe a command (a docstring or a printed hint), never run it, and the test files themselves.
TOOLING_SKIP = re.compile(r"(^|/)(test_[^/]*\.py|tests/)")
MOJO_LINE = re.compile(r"""(\bmojo\s+(build|run)\b|["']mojo["'],\s*["'](build|run)["']|\[mojo,\s*["'](build|run)["'])""")
FIXED_MANY = re.compile(r"""(-j\s*["']?[2-9]|-j\s*["']?[1-9][0-9]|["']-j["'],\s*["'][2-9])""")


def tooling_lines():
    for pattern in TOOLING_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            rel = path.relative_to(ROOT).as_posix()
            if TOOLING_SKIP.search(rel) or not path.is_file():
                continue
            text = path.read_text(errors="replace").replace("\\\n", " ")
            for n, line in enumerate(text.splitlines(), 1):
                s = line.strip()
                if s.startswith("#") or not MOJO_LINE.search(s):
                    continue
                yield rel, n, s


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
    for pattern in TOOLING_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            rel = path.relative_to(ROOT).as_posix()
            if TOOLING_SKIP.search(rel) or not path.is_file():
                continue
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                s = line.strip()
                if s.startswith("#"):
                    continue
                if COMPILE_JOBS_MANY.search(s) or (MOJO_LINE.search(s) and CORES_ON_LINE.search(s)):
                    offenders.append((rel, n, s[:160]))
    assert offenders == []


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


def test_the_helper_is_a_keyed_build_input():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import binding_stamps
    import development_build
    assert "bindings/compile_jobs.sh" in binding_stamps.MERGED_INPUTS
    assert "bindings/compile_jobs.sh" in development_build.BUILD_INPUTS

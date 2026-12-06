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
# and no `-j` at all IS the defect (mojo's default is every thread). The scan covers EVERY tracked .sh, .py and
# workflow file and pixi.toml (git ls-files: bench/, ensemble/, extratrees/, packaging/, sequence/, gemm/ ... as well
# as tools/ and bindings/; 2026-12-06 audit: tools/native_only_smoke.py built at mojo's default and
# bench/x_metrics_apple_ab.sh at -j 2, both outside the first version's globs), except the historical records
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
    for rel in ("tools/native_only_smoke.py", "bench/x_metrics_apple_ab.sh", "ensemble/bench/rf_candidate_sweep.py",
                "packaging/native/validate.sh", ".github/workflows/native-only-smoke.yml", "pixi.toml"):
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
    helper = (ROOT / "tools" / "units_side_by_side.sh").read_text()
    assert re.search(r'uname -s\)" = Darwin \]; then\n\s+UNITS=1', helper)
    assert "tools/build_sizing.py\" --jobs auto --shell" in helper
    for rel in ("tools/gpu_class_gaps_nvidia_leg.sh", "tools/gpu_class_gaps_amd_leg.sh", "tools/gap_column_leg.sh",
                "tools/two_device_par_class_amd_leg.sh", "tools/classical_two_datasets_leg.sh",
                "tools/criteo_smoke_leg.sh"):
        text = (ROOT / rel).read_text()
        assert ". tools/units_side_by_side.sh" in text, rel
        assert "unit_start build" in text or "unit_start run " in text, rel
        assert "units_wait" in text, rel
    for rel in ("tools/six_lane_grid_prebuild.py", "tools/native_only_smoke.py", "ensemble/bench/rf_candidate_sweep.py"):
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


def test_the_helper_is_a_keyed_build_input():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import binding_stamps
    import development_build
    assert "bindings/compile_jobs.sh" in binding_stamps.MERGED_INPUTS
    assert "bindings/compile_jobs.sh" in development_build.BUILD_INPUTS

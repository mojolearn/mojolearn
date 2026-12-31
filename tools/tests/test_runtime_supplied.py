# SPDX-License-Identifier: Apache-2.0
"""tools/ops/runtime_supplied.py and its use by tools/ops/capi_wheel.py: the experiment build whose runtime libraries ship
as supplied. No built library: the images are the byte-written ones of tools/tests/test_host_math.py, and each case
writes in its own temporary directory, so the cases run in parallel under pytest -n."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(ROOT / "tools" / "tests"))
import runtime_supplied as RS  # noqa: E402
from test_host_math import elf  # noqa: E402

spec = importlib.util.spec_from_file_location("capi_wheel_supplied_tested", ROOT / "tools/ops/capi_wheel.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

RUNTIME = "libKGENCompilerRTShared.so"
#: a runtime library as a supplier builds it: it imports the platform's math and depends on libm
IMAGE = elf(["log10", "log2f", "memcpy"], ["runtime_entry"], ["libm.so.6", "libc.so.6"])
CORE = elf(["memcpy"], ["mojolearn_fit"], ["libc.so.6"])


def environment(tmp, files, record=None):
    """<tmp>/env with lib/ holding `files` and one package record naming them; `record` replaces a file's row."""
    lib = tmp / "env" / "lib"
    lib.mkdir(parents=True)
    (tmp / "env" / "conda-meta").mkdir()
    paths = []
    for name, data in files.items():
        (lib / name).write_bytes(data)
        paths.append((record or {}).get(name) or {"_path": "lib/" + name, "path_type": "hardlink",
                                                  "sha256": RS.sha256(data)})
    paths.append({"_path": "lib/python/site.py", "sha256": "0" * 64})   # (a file below lib/: no library of it)
    (tmp / "env" / "conda-meta" / "runtime-1.0-0.json").write_text(json.dumps({"paths_data": {"paths": paths}}))
    return lib


def manifest(*rows, word=RS.EXPERIMENT):
    return RS.manifest_text([{"file": n, "sha256": RS.sha256(d), "supplier_sha256": RS.sha256(d), "package": "runtime-1.0-0"}
                             for n, d in rows], word).encode()


def audited(libs):
    notes = []
    problems = W.audit_set([{"platform": "linux", "libs": libs, "columns": None, "units": None, "role": "core"}], notes)
    return problems, notes


# ---------------------------------------------------------------- the switch

def test_the_switch_is_off_unless_it_is_1_or_release():
    assert not RS.enabled({}) and not RS.enabled({RS.SWITCH: ""}) and not RS.enabled({RS.SWITCH: "0"})
    assert RS.enabled({RS.SWITCH: "1"})
    assert RS.enabled({RS.SWITCH: "release"}) and RS.value({RS.SWITCH: "release"}) == RS.RELEASE
    assert RS.value({RS.SWITCH: "1"}) == RS.EXPERIMENT and RS.value({}) == ""
    with pytest.raises(SystemExit, match=RS.SWITCH):
        RS.enabled({RS.SWITCH: "yes"})


def test_no_shell_script_spells_the_switch(capsys):
    # the box job asks for the name, so one place holds it
    assert RS.main(["switch"]) == 0 and capsys.readouterr().out == RS.SWITCH + "\n"
    job = (ROOT / "tools/ops/capi_release_build_job.sh").read_text()
    assert "runtime_supplied.py switch" in job and RS.SWITCH not in job
    assert RS.SWITCH not in (ROOT / "tools/cpu_central.sh").read_text()


# ---------------------------------------------------------------- the supplier's record and the staging

def test_the_supplier_table_reads_the_files_directly_in_the_runtime_directory(tmp_path):
    lib = environment(tmp_path, {RUNTIME: IMAGE})
    assert RS.supplier_table(lib) == {RUNTIME: [{"package": "runtime-1.0-0", "sha256": RS.sha256(IMAGE),
                                                 "sha256_in_prefix": None}]}


def test_a_runtime_library_is_staged_byte_for_byte_and_no_tool_runs(tmp_path, monkeypatch):
    lib = environment(tmp_path, {RUNTIME: IMAGE})
    stage = tmp_path / "stage"
    stage.mkdir()

    def refused(*_a, **_k):
        raise AssertionError("a supplied runtime library was given to a tool")
    monkeypatch.setattr(W, "relocate", refused)
    monkeypatch.setattr(W.subprocess, "run", refused)
    rows = []
    files = W.runtime_files("linux", {RUNTIME: lib / RUNTIME}, stage, {}, None, rows, RS.supplier_table(lib))
    assert files == {"mojolearn/lib/" + RUNTIME: IMAGE} and (stage / RUNTIME).read_bytes() == IMAGE
    assert rows == [{"file": RUNTIME, "sha256": RS.sha256(IMAGE), "supplier_sha256": RS.sha256(IMAGE),
                     "package": "runtime-1.0-0"}]


def test_without_the_switch_a_runtime_library_is_relocated_and_pinned_as_before(tmp_path, monkeypatch):
    lib = environment(tmp_path, {RUNTIME: IMAGE})
    stage = tmp_path / "stage"
    stage.mkdir()
    calls = []

    class Done:
        returncode, stdout, stderr = 0, '{"file": "%s"}\n' % RUNTIME, ""

    def relocate(_platform, src, dst, _tools):
        calls.append("relocate")
        dst.write_bytes(src.read_bytes())
    monkeypatch.setattr(W, "relocate", relocate)
    monkeypatch.setattr(W.subprocess, "run", lambda cmd, **_k: calls.append(cmd[2]) or Done)
    rows = []
    W.runtime_files("linux", {RUNTIME: lib / RUNTIME}, stage, {}, "python3", rows)
    assert calls == ["relocate", "pin"] and rows == [{"file": RUNTIME}]


@pytest.mark.parametrize("record, said", [
    ({"_path": "lib/" + RUNTIME, "sha256": "1" * 64}, "is not the supplier's"),
    ({"_path": "lib/" + RUNTIME, "sha256": "1" * 64, "sha256_in_prefix": RS.sha256(IMAGE)}, "installer rewrote it"),
    ({"_path": "lib/other.so", "sha256": "1" * 64}, "no package record")])
def test_planted_a_file_that_is_not_the_suppliers_refuses_the_pack(tmp_path, record, said):
    lib = environment(tmp_path, {RUNTIME: IMAGE}, {RUNTIME: record})
    (tmp_path / "stage").mkdir()
    rows = []
    with pytest.raises(SystemExit) as e:
        RS.stage({RUNTIME: lib / RUNTIME}, tmp_path / "stage", RS.supplier_table(lib), rows)
    assert said in str(e.value) and RUNTIME in str(e.value) and rows == []


# ---------------------------------------------------------------- the audit

def test_the_audit_excuses_a_supplied_library_in_one_line_and_still_reads_ours(monkeypatch):
    monkeypatch.setenv(RS.SWITCH, "1")
    # PLANTED: a core library of ours that imports the platform's math
    libs = {"libmojolearn_core.so": elf(["fmaxf", "memcpy"], ["mojolearn_fit"], ["libc.so.6"]), RUNTIME: IMAGE,
            RS.MANIFEST: manifest((RUNTIME, IMAGE))}
    problems, notes = audited(libs)
    assert not [p for p in problems if RUNTIME in p or RS.MANIFEST in p]
    assert "wheel audit: host math: libmojolearn_core.so: fmaxf" in problems
    assert notes == ["host math: %s: as supplied: not required (platform math: log10, log2f, libm.so.6; sha256 %s is that "
                     "of runtime-1.0-0)" % (RUNTIME, RS.sha256(IMAGE))]


def test_the_audit_says_an_absolute_search_path_of_a_supplied_library(monkeypatch):
    monkeypatch.setenv(RS.SWITCH, "1")
    real = W.dependencies
    monkeypatch.setattr(W, "dependencies", lambda platform, data: (real(platform, data)[0], ["/opt/lib"]))
    problems, notes = audited({"libmojolearn_core.so": CORE, RUNTIME: IMAGE, RS.MANIFEST: manifest((RUNTIME, IMAGE))})
    assert "search path: %s: as supplied: not required (it searches the absolute path /opt/lib)" % RUNTIME in notes
    assert "libmojolearn_core.so searches the absolute path /opt/lib" in problems
    assert not [p for p in problems if p.startswith(RUNTIME)]


def test_an_experiment_build_fails_the_audit_without_its_switch(monkeypatch):
    monkeypatch.delenv(RS.SWITCH, raising=False)
    problems, notes = audited({"libmojolearn_core.so": CORE, RUNTIME: IMAGE, RS.MANIFEST: manifest((RUNTIME, IMAGE))})
    assert any("never released" in p for p in problems) and notes == []
    assert "wheel audit: host math: %s: log10" % RUNTIME in problems   # nothing is excused either


def test_the_switch_wants_a_manifest_and_an_ordinary_wheel_is_audited_as_before(monkeypatch):
    libs = {"libmojolearn_core.so": CORE, RUNTIME: IMAGE}
    monkeypatch.delenv(RS.SWITCH, raising=False)
    problems, notes = audited(libs)
    assert "wheel audit: host math: %s: log10" % RUNTIME in problems and notes == []
    assert not [p for p in problems if RS.MANIFEST in p]
    monkeypatch.setenv(RS.SWITCH, "1")
    assert [p for p in audited(libs)[0] if "packed without the switch" in p]


def test_planted_a_manifest_that_lies_excuses_nothing():
    changed = IMAGE + b"changed"
    # the shipped bytes are not the listed ones
    names, problems, lines = RS.audit({RUNTIME: changed, RS.MANIFEST: manifest((RUNTIME, IMAGE))}, W.built_here, RS.EXPERIMENT)
    assert names == set() and lines == [] and len(problems) == 1 and "is not the supplier's file" in problems[0]
    # a library of ours is listed; a bundled library is not; a listed one does not ship
    names, problems, _lines = RS.audit(
        {"libmojolearn_core.so": CORE, RUNTIME: IMAGE,
         RS.MANIFEST: manifest(("libmojolearn_core.so", CORE), ("libgone.so", IMAGE))}, W.built_here, RS.EXPERIMENT)
    assert names == set() and len(problems) == 3
    assert any("which this project builds" in p for p in problems)
    assert any("which no audited wheel ships" in p for p in problems)
    assert any("does not list the bundled library " + RUNTIME in p for p in problems)
    # one that cannot be read
    assert RS.audit({RUNTIME: IMAGE, RS.MANIFEST: b"{}"}, W.built_here, RS.EXPERIMENT)[0] == set()


def test_built_here_is_every_library_and_program_of_ours():
    for name in ("libmojolearn_core.so", "libmojolearn_core_sm_80_fast.so", "libmojolearn_unit_linear.dylib",
                 "libmojolearn_select.so", "mojolearn_select", "mojolearn", "libMojolearnMath.so", "libMojolearnMath.dylib"):
        assert W.built_here(name), name
    assert not W.built_here(RUNTIME) and not W.built_here("libz.so.1")


def test_a_release_as_supplied_is_audited_without_the_switch_and_still_by_its_bytes(monkeypatch):
    monkeypatch.delenv(RS.SWITCH, raising=False)
    libs = {"libmojolearn_core.so": CORE, RUNTIME: IMAGE, RS.MANIFEST: manifest((RUNTIME, IMAGE), word=RS.RELEASE)}
    problems, notes = audited(libs)
    assert not [p for p in problems if RUNTIME in p or RS.MANIFEST in p] and len(notes) == 1
    # PLANTED: the shipped file is not the supplier's
    problems, notes = audited(dict(libs, **{RUNTIME: IMAGE + b"changed"}))
    assert any("is not the supplier's file" in p for p in problems) and notes == []


@pytest.mark.parametrize("packed, on", [(RS.EXPERIMENT, RS.RELEASE), (RS.RELEASE, RS.EXPERIMENT)])
def test_planted_a_manifest_of_the_other_value_excuses_nothing(packed, on):
    names, problems, lines = RS.audit({RUNTIME: IMAGE, RS.MANIFEST: manifest((RUNTIME, IMAGE), word=packed)}, W.built_here, on)
    assert names == set() and lines == [] and len(problems) == 1 and "audited with" in problems[0]


def test_planted_a_release_with_one_platform_changed_is_refused(monkeypatch):
    monkeypatch.delenv(RS.SWITCH, raising=False)
    supplied = {"libmojolearn_core.so": CORE, RUNTIME: IMAGE, RS.MANIFEST: manifest((RUNTIME, IMAGE), word=RS.RELEASE)}
    infos = [{"platform": "linux", "libs": supplied, "columns": None, "units": None, "role": "core"},
             {"platform": "macos", "libs": {}, "columns": None, "units": None, "role": "full"}]
    assert any("ship as supplied on linux and changed on macos" in p for p in W.audit_set(infos))


def test_the_command_line_keeps_the_owned_host_math_in_a_release_as_supplied(tmp_path, monkeypatch):
    # hm_py given (a release): staged as without the switch; not given (an experiment build): relocated only
    calls = []
    monkeypatch.setattr(W, "runtime_files", lambda *a, **_k: calls.append("pin") or {})
    monkeypatch.setattr(W, "relocate", lambda _p, src, dst, _t: calls.append("relocate") or dst.write_bytes(b"x"))
    monkeypatch.setattr(W.PP, "files", lambda pack: pack.place("mojolearn", tmp_path / "program"))
    args = type("Args", (), {"part": None})()
    W.package_part_files("linux", args, {}, tmp_path, {}, "python3", [], {"a": []})
    W.package_part_files("linux", args, {}, tmp_path, {}, None, [], {"a": []})
    assert calls == ["pin", "relocate"]


# ---------------------------------------------------------------- the release

def test_the_release_tool_refuses_the_switch(monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    from release_tool import driver
    monkeypatch.setenv(RS.SWITCH, "1")
    for argv in (["9.9.9", "--plan"], ["candidate", "--commit", "HEAD"]):
        with pytest.raises(SystemExit, match="experiment build"):
            driver.main(argv)


@pytest.mark.parametrize("word, handed", [(None, False), ("0", False), ("release", True)])
def test_the_linux_build_is_handed_the_word_of_a_release_and_nothing_without_it(tmp_path, monkeypatch, word, handed):
    import contextlib
    import types
    sys.path.insert(0, str(ROOT / "tools"))
    from release_tool import build_linux as BL
    monkeypatch.delenv(RS.SWITCH, raising=False)
    if word is not None:
        monkeypatch.setenv(RS.SWITCH, word)
    seen = []

    class Submitted(Exception):
        pass

    def run(cmd, *_a, **_k):
        seen.append(cmd)
        raise Submitted
    monkeypatch.setattr(BL, "run", run)
    release = types.SimpleNamespace(state={"steps": {}}, rel=tmp_path, commit="c" * 40, version="9.9.9", measurement_build=False,
                                    record_all=False, args=types.SimpleNamespace(modes=""), orch=None,
                                    records_map=lambda _columns: contextlib.nullcontext(None))
    with pytest.raises(Submitted):
        BL.BuildLinux.step_build_linux(release)
    assert seen == [["bash", "tools/cpu_central.sh", "build", "c" * 40, "--version", "9.9.9", "--full-verify", "--strict"]
                    + (["--runtime-as-supplied=release"] if handed else [])]

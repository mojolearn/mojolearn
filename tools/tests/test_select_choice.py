# SPDX-License-Identifier: Apache-2.0
"""THE NVIDIA LIBRARY CHOICE of adapters/select/mojolearn_select.c (2026-12-16; the PTX rule by the rows' "code",
2026-12-20): a release ships sm_89 `identical` (cubins) and PTX libraries in both modes (sm_80, sm_75), and no sm_89
`fast` library (tools/ops/release_targets.py TARGETS). A card gets the library of its own target when there is one,
else the PTX library of the highest target at or below its capability: an sm_89 card asking `fast` gets sm_80_fast and
asking `identical` sm_89_identical; every other card of 8.0 or newer gets sm_80 in either mode; an sm_75 card the
sm_75 libraries; below the lowest PTX target `identical` is the CPU library and `fast` is refused. A cubin library
never serves another card than its own target's.

The selector's program form is compiled once here (cc, as tools/ops/capi_build.sh builds it) and asked with the test
variable MOJOLEARN_SELECT_CUDA_CC standing for the driver's compute capability (the header's A TEST VARIABLE), over a
directory whose columns.json lists the release's Linux libraries as empty files (the choice asks only whether a listed
file exists). No GPU, no driver. Each case is one process; the cases run in parallel under pytest -n.
"""
import importlib.util
import os
import shutil
import subprocess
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

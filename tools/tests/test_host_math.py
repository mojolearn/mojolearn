# SPDX-License-Identifier: Apache-2.0
"""tools/ops/host_math.py: the stage OWNED HOST MATH and its audit (lane host-math, 2026-12-09), with no built core
library. Ported from the old bindings/portable_math/test_host_math.py, check_log10.py and test_wheel.py (e8b04101e1^):
the symbol read, the refusals and the switch run on small ELF / Mach-O images written here byte by byte (no compiler,
no LIEF); the owned library's numbers, its C ABI and the rename of a real libm import build libMojolearnMath (and one
tiny foreign library) from source with the machine's C compiler and skip without one (the rename also without LIEF).
Python's math is the independent oracle, as in the old tests. Every case writes in its own temporary directory, so
the cases run in parallel under pytest -n."""
import ctypes
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

# tools/ops beside this tools/tests (the tool's own REPO constant names every other path: a move of the sources
# under src/ changes no path here)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))

import host_math as hm  # noqa: E402

ROOT = hm.REPO

DARWIN = sys.platform == "darwin"


# ---------------------------------------------------------------- images written byte by byte

def elf(undefined=(), defined=(), needed=()):
    """A minimal ELF64 little-endian shared object: .dynstr, .dynsym (undefined and defined GLOBAL functions) and
    .dynamic (DT_NEEDED entries), the sections both readers walk."""
    strtab, offs = b"\0", {}
    for s in (*undefined, *defined, *needed):
        if s not in offs:
            offs[s] = len(strtab)
            strtab += s.encode() + b"\0"
    syms = b"\0" * 24
    for s in undefined:
        syms += struct.pack("<IBBHQQ", offs[s], 0x12, 0, 0, 0, 0)  # STB_GLOBAL STT_FUNC, SHN_UNDEF
    for s in defined:
        syms += struct.pack("<IBBHQQ", offs[s], 0x12, 0, 1, 0x1000, 8)
    dyn = b"".join(struct.pack("<qQ", 1, offs[n]) for n in needed) + struct.pack("<qQ", 0, 0)
    str_off = 64
    pad = b"\0" * (-(str_off + len(strtab)) % 8)
    sym_off = str_off + len(strtab) + len(pad)
    dyn_off = sym_off + len(syms)
    sh_off = dyn_off + len(dyn)
    shdr = "<IIQQQQIIQQ"
    sections = (struct.pack(shdr, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                + struct.pack(shdr, 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
                + struct.pack(shdr, 0, 11, 0, 0, sym_off, len(syms), 1, 1, 8, 24)
                + struct.pack(shdr, 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16))
    header = (b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\0" * 8
              + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, sh_off, 0, 64, 56, 0, 64, 4, 0))
    return header + strtab + pad + syms + dyn + sections


def macho(undefined=(), defined=(), dylibs=("/usr/lib/libSystem.B.dylib",)):
    """A minimal 64-bit arm64 Mach-O dylib: LC_LOAD_DYLIB per dependency and LC_SYMTAB (names get their underscore)."""
    strtab, offs = b" \0", {}
    for s in (*undefined, *defined):
        offs[s] = len(strtab)
        strtab += b"_" + s.encode() + b"\0"
    loads = b""
    for d in dylibs:
        name = d.encode() + b"\0"
        name += b"\0" * (-(24 + len(name)) % 8)
        loads += struct.pack("<IIIIII", 0xC, 24 + len(name), 24, 0, 0x10000, 0x10000) + name
    ncmds = len(dylibs) + 1
    sizeofcmds = len(loads) + 24
    symoff = 32 + sizeofcmds
    nsyms = len(undefined) + len(defined)
    stroff = symoff + 16 * nsyms
    symtab = struct.pack("<IIIIII", 0x2, 24, symoff, nsyms, stroff, len(strtab))
    nlist = b"".join(struct.pack("<IBBHQ", offs[s], 0x01, 0, 0, 0) for s in undefined)
    nlist += b"".join(struct.pack("<IBBHQ", offs[s], 0x0F, 1, 0, 0x4000) for s in defined)
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, ncmds, sizeofcmds, 0, 0)
    return header + loads + symtab + nlist + strtab


# ---------------------------------------------------------------- the lists

def test_the_math_list_covers_c99_and_apples_private_entry_points():
    # glibc's fused sin+cos (the formats unit imported `sincos` at 6a304107b2) and Apple's private pairs
    assert {"sin", "sinf", "sinl", "log10", "fmod", "pow", "sincos", "sincosf", "__sincosf_stret", "__sincos_stret",
            "__exp10"} <= hm.MATH_SYMBOLS
    assert set(hm.NAMES) <= hm.MATH_SYMBOLS  # every rename is of a math import the audit would otherwise refuse
    assert all(v == "mojolearn_" + k for k, v in hm.NAMES.items())


def test_the_owned_source_defines_every_required_export_and_no_python_door():
    text = hm.SOURCE.read_text()
    defined = set(re.findall(r"^[a-z][a-z ]*\b(mojolearn_\w+)\(", text, re.M))
    assert hm.HELPER_EXPORTS <= defined
    assert "mojolearn_exp_f64" not in defined  # the old Python door's batch exp went with the door
    assert '"-ffp-contract=off"' in Path(hm.__file__).read_text()  # contraction off: only the explicit fma sites fuse


# ---------------------------------------------------------------- the symbol read

def test_the_elf_read_finds_undefined_and_defined_names():
    fmt, undefined, defined = hm.symbols(elf(["sqrt", "memcpy"], ["mojolearn_core_column"], ["libc.so.6"]))
    assert fmt == "elf" and undefined == {"sqrt", "memcpy"} and defined == {"mojolearn_core_column"}
    assert hm.needed("elf", elf(needed=["libm.so.6", "libc.so.6"])) == ["libm.so.6", "libc.so.6"]


def test_the_macho_read_drops_the_underscore():
    fmt, undefined, defined = hm.symbols(macho(["__sincosf_stret", "memcpy"], ["mojolearn_fit"]))
    assert fmt == "macho" and undefined == {"__sincosf_stret", "memcpy"} and defined == {"mojolearn_fit"}


def test_a_file_that_is_not_a_library_is_not_read():
    assert hm.symbols(b"{\"columns\": []}") == (None, set(), set())
    assert hm.audit_bytes("columns.json", b"{}") == (None, [])


# ---------------------------------------------------------------- the audit

def test_every_offending_pair_is_named():
    row, problems = hm.audit_bytes("libmojolearn_core.so", elf(["sin", "sqrt", "memcpy"], [], ["libm.so.6", "libc.so.6"]))
    assert problems == ["libmojolearn_core.so: sin", "libmojolearn_core.so: sqrt",
                        "libmojolearn_core.so: depends on libm.so.6"]
    assert row["math_imports"] == ["sin", "sqrt"] and row["math_dependencies"] == ["libm.so.6"]


def test_a_clean_identical_library_passes():
    assert hm.audit_bytes("libmojolearn_core_sm_89_identical.so", elf(["memcpy"], ["mojolearn_x"], ["libc.so.6"]))[1] == []


def test_the_apple_private_sincos_is_refused():
    _row, problems = hm.audit_bytes("libmojolearn_core_metal_identical.dylib", macho(["__sincosf_stret"]))
    assert problems == ["libmojolearn_core_metal_identical.dylib: __sincosf_stret"]


@pytest.mark.parametrize("name", ["libmojolearn_core_sm_89_fast.so", "libmojolearn_core_gfx942_fast.so",
                                  "libmojolearn_core_metal_fast.dylib", "libmojolearn_unit_trees_sm_80_fast.so"])
def test_a_fast_library_is_recorded_not_refused(name):
    data = macho(["sin"]) if name.endswith(".dylib") else elf(["sin"], needed=["libm.so.6"])
    row, problems = hm.audit_bytes(name, data)
    assert problems == [] and row["fast_exempt"] is True and row["math_imports"] == ["sin"]


@pytest.mark.parametrize("name", ["libmojolearn_core.so", "libmojolearn_core_sm_89_identical.so",
                                  "libmojolearn_unit_trees_gfx942_identical.so", "libmojolearn_select.so",
                                  "libKGENCompilerRTShared.so", "libAsyncRTRuntimeGlobals.so"])
def test_identical_libraries_units_the_selector_and_runtime_libraries_are_enforced(name):
    assert hm.audit_bytes(name, elf(["log"]))[1] == [name + ": log"]


def test_the_helper_exports_everything_and_imports_nothing():
    good = elf([], sorted(hm.HELPER_EXPORTS))
    assert hm.audit_bytes("libMojolearnMath.so", good)[1] == []
    missing = elf([], sorted(hm.HELPER_EXPORTS - {"mojolearn_log10"}))
    assert hm.audit_bytes("libMojolearnMath.so", missing)[1] == ["libMojolearnMath.so: does not export mojolearn_log10"]
    importing = elf(["memcpy"], sorted(hm.HELPER_EXPORTS))
    assert "imports memcpy" in hm.audit_bytes("libMojolearnMath.so", importing)[1][0]
    assert hm.audit_bytes("libMojolearnMath.dylib", macho(["dyld_stub_binder"], sorted(hm.HELPER_EXPORTS)))[1] == []


def test_the_wheel_audit_reads_every_shipped_library():
    renamed = elf(["mojolearn_sqrt", "memcpy"], ["mojolearn_fit"], ["libMojolearnMath.so", "libc.so.6"])
    helper = elf([], sorted(hm.HELPER_EXPORTS))
    shipped = {"libmojolearn_core.so": renamed, "libAsyncRTRuntimeGlobals.so": elf(["mojolearn_sqrt"]),
               "columns.json": b"{}"}
    assert any("no wheel ships libMojolearnMath" in p for p in hm.audit_shipped(shipped))
    assert hm.audit_shipped(dict(shipped, **{"libMojolearnMath.so": helper})) == []
    thin = elf([], sorted(hm.HELPER_EXPORTS - {"mojolearn_sqrt"}))
    problems = hm.audit_shipped(dict(shipped, **{"libMojolearnMath.so": thin}))
    assert "libMojolearnMath.so: libMojolearnMath.so does not export mojolearn_sqrt (imported by "\
           "libAsyncRTRuntimeGlobals.so, libmojolearn_core.so)" in problems
    with_libm = dict(shipped, **{"libMojolearnMath.so": helper, "libm.so.6": elf([], ["sin"]),
                                 "libmojolearn_core_sm_89_identical.so": elf(["exp"])})
    problems = hm.audit_shipped(with_libm)
    assert "libm.so.6: a bundled platform math library" in problems
    assert "libmojolearn_core_sm_89_identical.so: exp" in problems


def test_an_unreadable_library_is_a_refusal_not_a_crash():
    problems = hm.audit_shipped({"libmojolearn_core.so": b"\x7fELF\x02\x01" + b"\0" * 10})
    assert len(problems) == 1 and problems[0].startswith("libmojolearn_core.so: unreadable")


# ---------------------------------------------------------------- the stage and its switch

@pytest.fixture
def no_nm(monkeypatch):
    # nm read the image and found nothing beyond this file's own read (the byte-written images are not for nm)
    monkeypatch.setattr(hm, "nm_undefined", lambda path, fmt: set())


def test_a_library_of_which_no_import_is_read_is_refused():
    # an empty read is a parse that saw nothing (a stripped table), never a pass; the helper alone imports nothing
    assert hm.audit_bytes("libmojolearn_core.so", elf([], ["mojolearn_fit"]))[1] == [
        "libmojolearn_core.so: no undefined symbol read (a stripped or unreadable symbol table proves nothing)"]
    assert hm.audit_shipped({"libKGENCompilerRTShared.so": macho([], ["KGEN_x"])}) == [
        "libKGENCompilerRTShared.so: no undefined symbol read (a stripped or unreadable symbol table proves nothing)"]


def test_a_missing_nm_is_a_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(hm, "nm_undefined", lambda path, fmt: None)
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["memcpy"], ["mojolearn_fit"], ["libc.so.6"]))
    assert any("nm could not read" in p for p in hm.audit_file(lib)[1])


def test_a_shipped_library_the_audit_cannot_read_is_refused():
    problems = hm.audit_shipped({"libAsyncRTMojoBindings.so": b"not an image", "columns.json": b"{}"})
    assert problems == ["libAsyncRTMojoBindings.so: named as a shared library, but not an ELF or Mach-O image this "
                        "audit reads"]


def test_the_switch_is_on_unless_zero(monkeypatch):
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    assert hm.owned_enabled()
    monkeypatch.setenv(hm.OWNED_SWITCH, "0")
    assert not hm.owned_enabled()
    assert hm.staged("host", "identical") and hm.staged("sm_89", "identical") and not hm.staged("sm_89", "fast")


def test_switch_off_renames_nothing_and_the_audit_fails(tmp_path, monkeypatch, no_nm):
    monkeypatch.setenv(hm.OWNED_SWITCH, "0")
    monkeypatch.setattr(hm, "patch", lambda path: pytest.fail("the switch is off: nothing may be renamed"))
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["sqrt"]))
    row, problems = hm.pin_file(lib)
    assert row["switch"] == "off" and row["rewritten_imports"] == []
    assert problems == ["libmojolearn_core.so: sqrt"]


def test_switch_on_renames_an_identical_library_and_audits_it(tmp_path, monkeypatch, no_nm):
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    monkeypatch.setattr(hm, "system_defined", lambda name: frozenset({"sqrt", "log", "feclearexcept"}))
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["sqrt"], needed=["libm.so.6"]))
    (tmp_path / "libMojolearnMath.so").write_bytes(elf([], sorted(hm.HELPER_EXPORTS)))

    def fake_patch(path):  # what LIEF writes: the import renamed, libm gone, the helper needed
        Path(path).write_bytes(elf(["mojolearn_sqrt"], needed=["libMojolearnMath.so"]))
        return {"rewritten_imports": [["sqrt", "mojolearn_sqrt"]], "removed_dependencies": ["libm.so.6"]}
    monkeypatch.setattr(hm, "patch", fake_patch)
    row, problems = hm.pin_file(lib)
    assert problems == [] and row["switch"] == "on" and row["owned_imports"] == ["mojolearn_sqrt"]
    assert row["rewritten_imports"] == [["sqrt", "mojolearn_sqrt"]]


def test_libm_is_never_dropped_from_under_an_import_it_serves(tmp_path, monkeypatch, no_nm):
    # a non-C99 libm symbol (fenv) would be left unresolved once libm is dropped: refused, and nothing is written
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    monkeypatch.setattr(hm, "system_defined", lambda name: frozenset({"sqrt", "feclearexcept"}))
    monkeypatch.setattr(hm, "patch", lambda path: pytest.fail("libm still serves an import: nothing may be written"))
    lib = tmp_path / "libAsyncRTRuntimeGlobals.so"
    lib.write_bytes(elf(["sqrt", "feclearexcept", "memcpy"], needed=["libm.so.6", "libc.so.6"]))
    _row, problems = hm.pin_file(lib)
    assert problems[0] == ("libAsyncRTRuntimeGlobals.so: feclearexcept (defined by libm.so.6, which the stage would "
                           "drop)")
    assert "libAsyncRTRuntimeGlobals.so: sqrt" in problems
    assert "libAsyncRTRuntimeGlobals.so: depends on libm.so.6" in problems


def test_a_libm_the_build_host_cannot_read_is_a_refusal(tmp_path, monkeypatch, no_nm):
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    monkeypatch.setattr(hm, "system_defined", lambda name: None)
    monkeypatch.setattr(hm, "patch", lambda path: pytest.fail("nothing proved: nothing may be written"))
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["sqrt"], needed=["libm.so.6"]))
    assert "cannot read" in hm.pin_file(lib)[1][0]


def test_an_owned_import_needs_the_helper_beside_it(tmp_path, no_nm):
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["mojolearn_log"], needed=["libMojolearnMath.so"]))
    _row, problems = hm.audit_file(lib)
    assert problems and "no libMojolearnMath.so beside it" in problems[0]


def test_a_fast_library_is_never_renamed(tmp_path, monkeypatch, no_nm):
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    monkeypatch.setattr(hm, "patch", lambda path: pytest.fail("a fast library is never renamed"))
    lib = tmp_path / "libmojolearn_core_sm_89_fast.so"
    lib.write_bytes(elf(["sqrt"]))
    assert hm.pin_file(lib)[1] == []


def test_a_library_with_nothing_to_rename_is_not_written(tmp_path, monkeypatch, no_nm):
    monkeypatch.setattr(hm, "patch", lambda path: pytest.fail("nothing to rename: the file is left as built"))
    lib = tmp_path / "libmojolearn_core.so"
    lib.write_bytes(elf(["memcpy"], ["mojolearn_fit"], ["libc.so.6"]))
    assert hm.pin_file(lib, True)[1] == []


def test_require_refuses_in_words_without_lief(monkeypatch, capsys):
    monkeypatch.delenv(hm.OWNED_SWITCH, raising=False)
    monkeypatch.setattr(hm, "lief_python", lambda install=True: None)
    assert hm.main(["require"]) == 2
    assert "no Python with LIEF" in capsys.readouterr().err


def test_require_with_the_switch_off_needs_no_lief(monkeypatch, capsys):
    monkeypatch.setenv(hm.OWNED_SWITCH, "0")
    monkeypatch.setattr(hm, "lief_python", lambda install=True: pytest.fail("the audit alone needs no LIEF"))
    assert hm.main(["require"]) == 0
    assert capsys.readouterr().out.strip() == sys.executable


def test_the_refusal_lists_every_pair_in_one_line(capsys):
    hm.report([({"file": "a.so"}, ["a.so: sin", "a.so: cos"]), ({"file": "b.so"}, ["b.so: pow"])])
    err = capsys.readouterr().err
    assert "host_math: REFUSING: b.so: pow" in err
    assert "3 refusal(s) (library: symbol): a.so: sin; a.so: cos; b.so: pow" in err


def test_the_build_tools_run_the_stage():
    # one stage, called where the PTX pin is called: the single library, every split library, every bundled runtime
    build = (ROOT / "tools/ops/capi_build.sh").read_text()
    assert "tools/ops/host_math.py pin" in build and "tools/ops/host_math.py require" in build
    assert build.index("host_math.py require") < build.index("mojo build -j")  # refused before the compile
    assert build.index('if [ "$check" = 1 ]') < build.index("host_math.py pin")  # never in the -O0 check
    assert '"pin", str(out)' in (ROOT / "tools/ops/capi_split.py").read_text()
    assert '"host_math.py"), "pin"]' in (ROOT / "tools/ops/capi_wheel.py").read_text()


# ---------------------------------------------------------------- the owned library itself (a C compiler)

def compiler():
    return shutil.which(os.environ.get("CC") or ("clang" if DARWIN else "cc"))


@pytest.fixture
def helper(tmp_path):
    if not compiler():
        pytest.skip("no C compiler to build libMojolearnMath")
    hm.build_helper(tmp_path)
    return tmp_path / hm.HELPER["macho" if DARWIN else "elf"]


def bits(x):
    return struct.pack("<d", x)


def samples():
    rng = random.Random(872)
    return [struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))[0] for _ in range(10000)]


def fn(lib, name, restype, *argtypes):
    f = getattr(lib, name)
    f.restype, f.argtypes = restype, list(argtypes)
    return f


def test_the_built_helper_passes_its_own_audit(helper):
    assert hm.audit_file(helper)[1] == []


def test_transcendental_accuracy(helper):
    lib = ctypes.CDLL(str(helper))
    inputs = [x for x in samples() if math.isfinite(x) and x > 0]
    inputs += [math.ldexp(1.0, e) for e in range(-1074, 1024)]
    inputs += [math.nextafter(x, d) for x in (0.5, 1., 2., 4., 8.) for d in (0., math.inf)]
    for name in ("sqrt", "log", "log2"):
        f = fn(lib, "mojolearn_" + name, ctypes.c_double, ctypes.c_double)
        for x in inputs:
            a, b = f(x), getattr(math, name)(x)
            assert abs(a - b) <= 2 * math.ulp(b), (name, x, a, b)
    exp = fn(lib, "mojolearn_exp", ctypes.c_double, ctypes.c_double)
    for i in range(-5600, 5601):
        x = i / 8
        assert abs(exp(x) - math.exp(x)) <= 2 * math.ulp(math.exp(x)), x
    log2 = fn(lib, "mojolearn_log2", ctypes.c_double, ctypes.c_double)
    for e in range(-1074, 1024):
        assert log2(math.ldexp(1.0, e)) == e
    sqrt = fn(lib, "mojolearn_sqrt", ctypes.c_double, ctypes.c_double)
    for x in samples():
        if math.isfinite(x) and x >= 0:
            assert bits(sqrt(x)) == bits(math.sqrt(x))  # the hardware square root: correctly rounded
    assert bits(sqrt(-0.0)) == bits(-0.0)
    assert exp(-709) == 0  # the checks/numerics.mojo exp flushes below the smallest normal
    for name in ("sqrt", "log", "log2", "exp"):
        assert math.isnan(fn(lib, "mojolearn_" + name, ctypes.c_double, ctypes.c_double)(math.nan))


def test_the_exact_c_abi(helper):
    lib = ctypes.CDLL(str(helper))
    frexp = fn(lib, "mojolearn_frexp", ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int))
    ldexp = fn(lib, "mojolearn_ldexp", ctypes.c_double, ctypes.c_double, ctypes.c_int)
    modf = fn(lib, "mojolearn_modf", ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double))
    lround = fn(lib, "mojolearn_lround", ctypes.c_long, ctypes.c_double)
    rng = random.Random(34)
    for x in samples() + [0., -0., math.inf, -math.inf, math.nan]:
        e = ctypes.c_int()
        m = frexp(x, ctypes.byref(e))
        want, we = math.frexp(x)
        assert bits(m) == bits(want) and e.value == we
        integer = ctypes.c_double()
        f = modf(x, ctypes.byref(integer))
        wf, wi = math.modf(x)
        assert bits(f) == bits(wf) and bits(integer.value) == bits(wi)
        k = rng.randrange(-2100, 2100)
        try:
            want = math.ldexp(x, k)
        except OverflowError:
            want = math.copysign(math.inf, x)
        assert bits(ldexp(x, k)) == bits(want)
    for x in [-2.5, -1.5, -0.5, -0., 0., 0.5, 1.5, 2.5, 1e15]:
        assert lround(x) == (math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5))


def test_log10_is_exact_at_every_normal_decimal_power(helper):
    # the runtime's float formatting truncates log10 to an integer (the old check_log10.py)
    log10 = fn(ctypes.CDLL(str(helper)), "mojolearn_log10", ctypes.c_double, ctypes.c_double)
    inputs = []
    for exponent in range(-307, 309):
        value = float("1e" + str(exponent))
        assert log10(value) == exponent, (value, exponent)
        inputs += [math.nextafter(value, 0.), value, math.nextafter(value, math.inf)]
    rng = random.Random(8810)
    for _ in range(10000):
        v = struct.unpack("<d", rng.getrandbits(64).to_bytes(8, "little"))[0]
        if math.isfinite(v) and v > 0:
            inputs.append(v)
    for v in inputs:
        assert abs(log10(v) - math.log10(v)) <= 2 * math.ulp(math.log10(v)), v
    assert log10(0) == -math.inf and log10(math.inf) == math.inf
    assert math.isnan(log10(-1)) and math.isnan(log10(math.nan))


def test_a_real_foreign_math_import_is_refused(helper):
    src = helper.parent / "foreign.c"
    src.write_text("extern double sin(double); double foreign(double x) { return sin(x); }\n")
    out = helper.parent / ("libforeign.dylib" if DARWIN else "libforeign.so")
    flags = ["-dynamiclib"] if DARWIN else ["-shared", "-fPIC"]
    subprocess.run([compiler(), "-fno-builtin"] + flags + [str(src), "-o", str(out)], check=True)
    _row, problems = hm.audit_file(out)
    assert out.name + ": sin" in problems


def test_the_stage_renames_a_real_libm_import(helper):
    pytest.importorskip("lief")
    src = helper.parent / "user.c"
    src.write_text("extern double sqrt(double); double user(double x) { return sqrt(x); }\n")
    out = helper.parent / ("libuser.dylib" if DARWIN else "libuser.so")
    flags = ["-dynamiclib"] if DARWIN else ["-shared", "-fPIC"]
    subprocess.run([compiler(), "-O0", "-fno-builtin"] + flags + [str(src), "-o", str(out)] + ([] if DARWIN else ["-lm"]),
                   check=True)
    assert "sqrt" in hm.symbols(out.read_bytes())[1]
    row, problems = hm.pin_file(out, True)
    assert problems == [], problems
    assert ["sqrt" if not DARWIN else "_sqrt", "mojolearn_sqrt" if not DARWIN else "_mojolearn_sqrt"] in \
        row["rewritten_imports"]
    _fmt, undefined, _d = hm.symbols(out.read_bytes())
    assert "sqrt" not in undefined and "mojolearn_sqrt" in undefined
    user = fn(ctypes.CDLL(str(out)), "user", ctypes.c_double, ctypes.c_double)
    assert bits(user(2.0)) == bits(math.sqrt(2.0))  # bound straight to the owned square root beside it

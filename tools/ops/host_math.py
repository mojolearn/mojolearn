#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OWNED HOST MATH of the C library: one build stage, "OWNED HOST MATH", and its audit.

    python3 tools/ops/host_math.py require                 # print the Python that has LIEF (exit 2 in words: none)
    python3 tools/ops/host_math.py helper DIR [--cc CC]    # build libMojolearnMath.{so,dylib} into DIR
    python3 tools/ops/host_math.py pin   LIB...            # rename libm imports to the owned ones, then audit
    python3 tools/ops/host_math.py audit LIB...            # the audit alone

RESTORED (lane host-math, 2026-12-09; Andrew: "why can't we restore the owned host math?") from the old package's
bindings/portable_math/stage.py and wheel.py (deleted with bindings/ in e8b04101e1; text at e8b04101e1^), which the
old wheel build ran on every wheel. The C library's builds lost it; they call this again: tools/ops/capi_build.sh on
the single library, tools/ops/capi_split.py on the front and each unit in its build worker (before units.json hashes
it), and tools/ops/capi_wheel.py pack on every Mojo runtime library it bundles; tools/ops/capi_wheel.py audit re-reads
the packed bytes (`audit_shipped`). The rename, the list of names and the owned library are the old ones; what changed:
which files they are given (every identical library the build makes, not only the wheel's runtime directory), the
Mach-O load of the helper (`@loader_path/...`, so no rpath edit is needed), an ELF library that gains the helper also
gains `$ORIGIN` in its search path (a build directory's library finds the helper beside it), and the audit's symbol read
is this file's own (pure Python, plus `nm` where the file is on disk) instead of LIEF's.

WHY. The CPU column is a column of the identity contract: the same version gives the same bits on every machine. The
Mojo runtime libraries the C library loads (libKGENCompilerRTShared, libAsyncRTRuntimeGlobals, ...) and any host code
that reaches a C99 math function call the MACHINE's libm, and libm's log, log2, log10 differ in the last bit between
glibc versions, musl and Apple's libSystem. So the stage renames each such import (`sqrt` -> `mojolearn_sqrt`, NAMES)
and adds the owned library, libMojolearnMath (tools/ops/portable_math/portable_math.c: the checks/numerics.mojo
polynomials, contraction off, exact bit operations for frexp/ldexp/modf/lround, the hardware square root), as a
dependency in libm's place. At run time nothing is added but the renamed call itself: the dynamic linker binds the
import straight to the owned function, no wrapper, no indirection beyond the PLT slot the libm call already used.

WHY NOT AT THE SOURCE. The Mojo core's own identical code reaches the exact routines of checks/numerics.mojo and imports
no libm (tools/identity_math_lint.py); the runtime libraries are Modular's binaries, and Mojo has no way to supply or
pin the host math library they link. The ask for Modular: "a way to supply or pin the host math library the runtime
links" (docs/build/HOST_MATH.md). Until then this rewrites toolchain output, which AGENTS.md "Wait for Mojo and
Modular" otherwise forbids: an authorized exception, like the PTX .rn pin (tools/ops/ptx_contract.py).

THE SWITCH. MOJOLEARN_HOST_MATH_OWNED, default 1 (on, as the old build ran it unconditionally). Off (=0), nothing is
renamed and no helper is built: the AUDIT alone runs, so an identical library or a bundled runtime library that still
imports a C99 math function FAILS its build; tools/ops/capi_wheel.py pack and the release box job refuse the switch
off outright. It never ships unprotected.

THE AUDIT refuses, in every identical library, every unit, the selector, every bundled runtime library: an undefined
symbol in MATH_SYMBOLS (the C99 math entry points in their double, float and long double forms, and the private
Apple entry points its compiler lowers sin/cos pairs to), a dependency on libm or libmvec (ELF), a bundled libm, and a
library that imports an owned name the shipped helper does not export. The helper must export HELPER_EXPORTS and
import nothing. Every refusal names its (library, symbol) pair, so the first box build lists exactly what the list
misses. `fast` libraries are recorded, never refused and never renamed (the old FAST_SET rule: `fast` promises no
bits across machines); the runtime libraries are shared by both modes and are always renamed.

LIEF (1.0.0, pixi.toml [feature.pkg.pypi-dependencies]) is a BUILD tool only, needed by `pin` when a rename is due;
`require` finds a Python that has it (MOJOLEARN_HOST_MATH_PYTHON, this interpreter, the pixi `pkg` environment, else
`pixi install --locked -e pkg` once) and refuses in words without it. The audit needs no LIEF; on disk it also reads
every library with `nm` (refused without it).

PARALLEL PLAN (AGENTS.md hard rules): the libraries are independent units; `pin` and `audit` given several run them in
a process pool, workers = min(libraries, the cores this process may use, the memory available / (4 x the largest
library): LIEF holds a parsed copy and the written one). capi_split.py runs one `pin` per library in that library's
build worker; capi_wheel.py pack runs one `pin` over every runtime library it bundles; `audit_shipped` reads the
packed libraries in a process pool. Building the helper is one small C compile (a second): serial by nature.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent / "portable_math" / "portable_math.c"
CONSTANTS = SOURCE.with_name("powers_of_ten.h")

#: THE RENAMES (the old stage.py NAMES, verbatim). MAX 26.7 (Mojo 1.2): libAsyncRTRuntimeGlobals newly imports `sqrt`;
#: mojolearn_sqrt is the hardware square root (correctly rounded on every platform), so that rename keeps the bits. A
#: name added here needs its owned body in portable_math.c (and in HELPER_EXPORTS through this table); any other C99
#: import still fails the audit closed, naming its library.
NAMES = {name: "mojolearn_" + name for name in ("sqrt", "log", "log2", "log2f", "log10", "frexp", "ldexp", "lround",
                                                "modf")}
#: what the shipped helper must export (the old wheel.py `required`): every rename target, and the owned exp
HELPER_EXPORTS = frozenset(NAMES.values()) | {"mojolearn_exp"}
#: C99 math entry points, including float/long-double variants (the old wheel.py ROOTS / MATH_SYMBOLS, verbatim). A new
#: runtime dependency must fail closed instead of being silently removed by the stage.
ROOTS = ("acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc exp exp2 expm1 fabs fdim floor fma "
         "fmax fmin fmod frexp hypot ilogb ldexp lgamma llrint llround log log10 log1p log2 logb lrint lround modf "
         "nearbyint nextafter nexttoward pow remainder remquo rint round scalbln scalbn sin sincos sinh sqrt tan tanh "
         "tgamma trunc").split()
MATH_SYMBOLS = frozenset(root + suffix for root in ROOTS for suffix in ("", "f", "l")) | frozenset({
    # Apple's compiler lowers sin+cos pairs (and sinpi/cospi) to these private libSystem entry points; 0.8.19's macOS
    # audit missed __sincosf_stret.
    "__sincosf_stret", "__sincos_stret", "__sincospif_stret", "__sincospi_stret",
    "__sinpif", "__cospif", "__tanpif", "__sinpi", "__cospi", "__tanpi", "__exp10f", "__exp10"})
HELPER = {"elf": "libMojolearnMath.so", "macho": "libMojolearnMath.dylib"}
HELPER_NAMES = frozenset(HELPER.values())
#: the Mach-O load command the stage adds: the helper always ships in the same directory as what loads it
MACHO_HELPER_LOAD = "@loader_path/libMojolearnMath.dylib"
LIBM = re.compile(r"^lib(?:m|mvec)(?:[.-]|$)", re.I)
#: a file name of a shared library (lib/foo.so, lib/foo.so.6, lib/foo.dylib)
SHARED_NAME = re.compile(r"\.(?:so(?:\.[0-9.]+)?|dylib)$")
#: a `fast` core library or split unit of the C library (tools/ops/capi_build.sh names it ..._<target>_fast.<ext>)
FAST = re.compile(r"_(?:metal|sm_[0-9]+[a-z]*|gfx[0-9a-f]+)_fast\.(?:so|dylib)$")
#: an image's own import of the dynamic-linker helper on older macOS targets: not math, allowed in the helper
MACHO_LINKER = frozenset({"dyld_stub_binder"})

#: THE STAGE SWITCH: one named build stage, "OWNED HOST MATH", on unless MOJOLEARN_HOST_MATH_OWNED=0
OWNED_SWITCH = "MOJOLEARN_HOST_MATH_OWNED"
#: the Python with LIEF the stage runs under, when it is not the one running this file
PYTHON_VAR = "MOJOLEARN_HOST_MATH_PYTHON"


def owned_enabled():
    """True unless MOJOLEARN_HOST_MATH_OWNED=0."""
    return os.environ.get(OWNED_SWITCH, "1") != "0"


def staged(target, mode):
    """True for the libraries the build renames and refuses: every `identical` library (the host column is identical
    only). `fast` libraries are recorded, never renamed or refused (the old FAST_SET rule)."""
    return mode == "identical"


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- the symbol read (pure Python: runs anywhere)

def binary_format(data):
    """'elf', 'macho' or None (not a shared library this audit reads)."""
    head = bytes(data[:4])
    if head == b"\x7fELF":
        return "elf"
    if head in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
        return "macho"
    return None


def _elf_symbols(data):
    """(undefined, defined) names of an ELF64 little-endian image's dynamic symbol table (.dynsym): undefined is every
    named entry with section index 0 (SHN_UNDEF; the old audit read the same, because LIEF marks an unversioned
    undefined symbol as not imported), defined every GLOBAL or WEAK entry with a section."""
    if data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    if e_shoff == 0:
        raise ValueError("an ELF image with no section headers")
    if e_shnum == 0:  # more than 0xff00 sections: the count is section 0's sh_size
        e_shnum = struct.unpack_from("<Q", data, e_shoff + 0x20)[0]
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    undefined, defined, tables = set(), set(), 0
    for (_n, sh_type, _f, _a, off, size, link, _i, _al, entsize) in secs:
        if sh_type != 11:  # SHT_DYNSYM
            continue
        tables += 1
        str_off = secs[link][4]
        ent = entsize or 24
        for k in range(1, size // ent):
            st_name, st_info, _other, st_shndx, _value, _size = struct.unpack_from("<IBBHQQ", data, off + k * ent)
            if not st_name:
                continue
            start = str_off + st_name
            name = bytes(data[start:data.index(b"\0", start)]).decode("ascii", "replace")
            if st_shndx == 0:
                undefined.add(name)
            elif st_info >> 4 in (1, 2):  # STB_GLOBAL, STB_WEAK
                defined.add(name)
    if not tables:
        raise ValueError("an ELF image with no dynamic symbol table")
    return undefined, defined


def _macho_thin(data):
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == 0xBEBAFECA:  # fat, big-endian header: the arm64 slice
        n = struct.unpack_from(">I", data, 4)[0]
        for i in range(n):
            cputype, _s, offset, size, _a = struct.unpack_from(">iiIII", data, 8 + 20 * i)
            if cputype == 0x0100000C:
                return data[offset:offset + size]
        raise ValueError("fat Mach-O without an arm64 slice")
    if magic != 0xFEEDFACF:
        raise ValueError("not a 64-bit Mach-O file")
    return data


def _macho_symbols(data):
    """(undefined, defined) external names of a 64-bit Mach-O image's symbol table (LC_SYMTAB), the leading
    underscore removed: undefined is N_UNDF, defined N_SECT; debugging (N_STAB) entries are skipped."""
    data = _macho_thin(data)
    ncmds = struct.unpack_from("<I", data, 16)[0]
    off, symtab = 32, None
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x2:  # LC_SYMTAB
            symtab = struct.unpack_from("<IIII", data, off + 8)
        off += size
    if symtab is None:
        raise ValueError("a Mach-O image with no symbol table")
    symoff, nsyms, stroff, _strsize = symtab
    undefined, defined = set(), set()
    for k in range(nsyms):
        n_strx, n_type, _sect, _desc, _value = struct.unpack_from("<IBBHQ", data, symoff + 16 * k)
        if n_type & 0xE0 or not n_type & 0x01 or not n_strx:  # N_STAB, not N_EXT, no name
            continue
        start = stroff + n_strx
        name = bytes(data[start:data.index(b"\0", start)]).decode("ascii", "replace")
        name = name[1:] if name.startswith("_") else name
        kind = n_type & 0x0E
        if kind == 0x0:  # N_UNDF
            undefined.add(name)
        elif kind == 0xE:  # N_SECT
            defined.add(name)
    return undefined, defined


def symbols(data):
    """(format, undefined names, defined names) of a shared library's bytes; (None, set(), set()) for anything else."""
    fmt = binary_format(data)
    if fmt == "elf":
        return (fmt,) + _elf_symbols(data)
    if fmt == "macho":
        return (fmt,) + _macho_symbols(data)
    return None, set(), set()


def needed(fmt, data):
    """The libraries an image depends on (DT_NEEDED / LC_LOAD_DYLIB): tools/ops/capi_wheel.py's pure-Python readers."""
    import capi_wheel  # noqa: E402  (tools/ops; imported here: capi_wheel imports this file inside its audit)
    return capi_wheel.dependencies("linux" if fmt == "elf" else "macos", data)[0]


def nm_undefined(path, fmt):
    """The undefined symbols `nm` reads from a library on disk (a second, independent read; None: no nm, or it failed).
    GNU and LLVM nm both take -u; the dynamic table of an ELF image with -D. The version (`sqrt@GLIBC_2.2.5`) and the
    Mach-O leading underscore are removed."""
    tool = shutil.which("nm") or shutil.which("llvm-nm")
    if not tool:
        return None
    cmd = [tool, "-D", "-u", str(path)] if fmt == "elf" else [tool, "-u", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    out = set()
    for line in r.stdout.splitlines():
        line = line.strip()
        if not line or line.endswith(":"):
            continue
        name = line.split()[-1].split("@")[0]
        if fmt == "macho" and name.startswith("_"):
            name = name[1:]
        out.add(name)
    return out


# ---------------------------------------------------------------- the audit

def audit_bytes(name, data, extra_undefined=None):
    """One library's audit: (row, problems). `row` records what it imports; `problems` are refusal lines, one per
    (library, symbol) pair, empty for a `fast` library (recorded in the row, not refused) and for a non-binary.
    `extra_undefined`: a second read of the undefined symbols (nm), joined to this file's own.
    A library (not the helper) of which no undefined symbol is read is REFUSED: every shared library the build makes or
    bundles imports at least its C runtime, so an empty read is a parse that saw nothing (a stripped or unusual table),
    never a pass (audit of lane host-math, 2026-12-09)."""
    fmt, undefined, defined = symbols(data)
    if fmt is None:
        return None, []
    if extra_undefined:
        undefined = undefined | set(extra_undefined)
    if not undefined and name not in HELPER_NAMES:
        return ({"file": name, "format": fmt, "sha256": sha(data), "error": "no undefined symbol read"},
                ["%s: no undefined symbol read (a stripped or unreadable symbol table proves nothing)" % name])
    deps = needed(fmt, data)
    bad = sorted(undefined & MATH_SYMBOLS)
    bad_deps = sorted(d for d in deps if LIBM.match(d.rsplit("/", 1)[-1]))
    owned = sorted(undefined & HELPER_EXPORTS)
    row = {"file": name, "format": fmt, "sha256": sha(data), "math_imports": bad, "math_dependencies": bad_deps,
           "owned_imports": owned}
    problems = []
    if name in HELPER_NAMES:
        # the owned library itself: every required entry point exported, and nothing imported (on older macOS targets
        # the linker's own dyld_stub_binder is not math)
        missing = sorted(HELPER_EXPORTS - defined)
        imports = sorted(undefined - MACHO_LINKER)
        row.update({"helper": True, "missing_exports": missing, "imports": imports})
        problems += ["%s: does not export %s" % (name, s) for s in missing]
        problems += ["%s: imports %s (the owned host math imports nothing)" % (name, s) for s in imports]
        return row, problems
    if FAST.search(name):
        # FAST promises no bits across machines, so a fast library may call the platform's math: recorded, not refused
        row["fast_exempt"] = bool(bad or bad_deps)
        return row, []
    problems += ["%s: %s" % (name, s) for s in bad]
    problems += ["%s: depends on %s" % (name, d) for d in bad_deps]
    return row, problems


def helper_problems(name, helper_path, owned):
    """A library on disk that imports owned names needs the helper beside it, exporting them."""
    if not owned:
        return []
    if not helper_path.is_file():
        return ["%s: imports %s but no %s beside it (tools/ops/host_math.py helper DIR)" % (name, ", ".join(owned),
                                                                                            helper_path.name)]
    _fmt, _u, exported = symbols(helper_path.read_bytes())
    return ["%s: %s does not export %s" % (name, helper_path.name, s) for s in owned if s not in exported]


def audit_file(path):
    """The audit of one library on disk: (row, problems), with nm's read joined to this file's own."""
    path = Path(path)
    data = path.read_bytes()
    fmt = binary_format(data)
    if fmt is None:
        return {"file": path.name, "format": None}, ["%s: not a shared library" % path.name]
    extra = nm_undefined(path, fmt)
    row, problems = audit_bytes(path.name, data, extra)
    row["nm"] = "unavailable" if extra is None else "read"
    if extra is None:
        # the second read is part of the audit on disk: a missing or failing nm is a refusal, never a quiet pass
        # (audit of lane host-math; the box bootstrap installs binutils, macOS has the Xcode nm)
        problems.append("%s: nm could not read its undefined symbols (no nm or llvm-nm on PATH, or it failed)"
                        % path.name)
    if path.name not in HELPER_NAMES and not FAST.search(path.name):
        problems += helper_problems(path.name, path.parent / HELPER[fmt], row.get("owned_imports", []))
    return row, problems


def audit_entry(item):
    """(name, bytes) -> (row, problems): one shipped library of a wheel (a process-pool unit of audit_shipped). An
    unreadable library is a refusal with its name, never a crash of the whole audit."""
    try:
        return audit_bytes(item[0], item[1])
    except (ValueError, struct.error, IndexError) as exc:
        return {"file": item[0], "error": repr(exc)}, ["%s: unreadable symbol table: %r" % (item[0], exc)]


def audit_shipped(shipped):
    """THE WHEEL-LEVEL AUDIT (tools/ops/capi_wheel.py audit_set; the old wheel.py audit_tree): every binary of one
    platform's wheels, {basename: bytes}. Refusal lines, one per (library, symbol) pair."""
    items = sorted((n, d) for n, d in shipped.items() if binary_format(d) is not None)
    problems = ["%s: a bundled platform math library" % n for n in sorted(shipped) if LIBM.match(n)]
    # a shipped file named as a shared library that this audit cannot read is refused, never skipped
    problems += ["%s: named as a shared library, but not an ELF or Mach-O image this audit reads" % n
                 for n in sorted(shipped) if SHARED_NAME.search(n) and binary_format(shipped[n]) is None]
    if not items:
        return problems
    workers = max(1, min(len(items), cores()))
    if workers == 1:
        results = [audit_entry(i) for i in items]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(audit_entry, items))
    owned = {}
    for row, found in results:
        problems += found
        if row and "owned_imports" in row and not row.get("helper") and not FAST.search(row["file"]):
            for s in row["owned_imports"]:
                owned.setdefault(s, []).append(row["file"])
    helpers = [n for n in shipped if n in HELPER_NAMES]
    if owned and not helpers:
        problems.append("%s import the owned host math but no wheel ships libMojolearnMath"
                        % ", ".join(sorted({f for fs in owned.values() for f in fs})))
    for h in helpers:
        try:
            _fmt, _u, exported = symbols(shipped[h])
        except (ValueError, struct.error, IndexError):
            continue  # already refused by its own row above
        for s, files in sorted(owned.items()):
            if s not in exported:
                problems.append("%s: %s does not export %s (imported by %s)" % (h, h, s, ", ".join(files)))
    return problems


# ---------------------------------------------------------------- the stage (LIEF: build time only)

def _ensure_origin_elf(binary, lief):
    """The library finds the helper beside it: `$ORIGIN` appended to its RUNPATH or RPATH, or, when it has neither, a
    new DT_RPATH (NOT a DT_RUNPATH): glibc ignores the loading program's DT_RPATH for the dependencies of a library that
    has a DT_RUNPATH, and the Go, C++ and MATLAB adapters find the core's Mojo runtime libraries through exactly
    that program DT_RPATH (--disable-new-dtags), so a new DT_RUNPATH on a dev-tree core
    would hide them (audit of lane host-math). capi_wheel.py pack later sets the shipped copy's search path to $ORIGIN
    (patchelf), where every library sits beside it."""
    tags = lief.ELF.DynamicEntry.TAG
    for tag in (tags.RUNPATH, tags.RPATH):
        if binary.has(tag):
            entry = binary.get(tag)
            if "$ORIGIN" not in list(entry.paths):
                entry.append("$ORIGIN")
            return
    binary.add(lief.ELF.DynamicEntryRpath("$ORIGIN"))  # the one-path constructor


#: where this build host's glibc keeps libm.so.6 / libmvec.so.1 (Debian/Ubuntu multiarch first, then RHEL, then plain)
SYSTEM_LIB_DIRS = ("/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/lib/aarch64-linux-gnu",
                   "/usr/lib/aarch64-linux-gnu", "/lib64", "/usr/lib64", "/lib", "/usr/lib")


def system_defined(name):
    """The names this build host's system library `name` (libm.so.6, libmvec.so.1) defines, read with this file's own
    ELF reader; None when it is not found or cannot be read."""
    for d in SYSTEM_LIB_DIRS:
        p = Path(d) / name
        if p.is_file():
            try:
                return frozenset(_elf_symbols(p.read_bytes())[1])
            except (ValueError, struct.error, IndexError, OSError):
                return None
    return None


def libm_left_problems(name, data):
    """Before the stage drops an ELF library's libm dependency: every undefined symbol the libm it depends on DEFINES,
    other than the names NAMES renames and the C99 names the audit refuses anyway, would be left unresolved (fenv,
    `nan`, `__fpclassify`, `signgam`, ...; a glibc libm symbol also in libc may be versioned against libm). Each is a
    refusal, so libm is never dropped from under an import (audit of lane host-math; the old stage dropped libm
    unconditionally). A libm this host cannot read is a refusal too: nothing is proved without it."""
    fmt, undefined, _d = symbols(data)
    if fmt != "elf":
        return []
    deps = [d for d in needed(fmt, data) if LIBM.match(d)]
    problems, provided = [], set()
    for d in deps:
        defs = system_defined(d)
        if defs is None:
            problems.append("%s: depends on %s, which this build host cannot read (%s) to prove the library imports "
                            "nothing else from it" % (name, d, ", ".join(SYSTEM_LIB_DIRS)))
        else:
            provided |= defs
    left = sorted((undefined & provided) - set(NAMES) - MATH_SYMBOLS)
    problems += ["%s: %s (defined by %s, which the stage would drop)" % (name, s, "/".join(deps)) for s in left]
    return problems


def needs_rename(data):
    """True when the stage has work in this library: an import NAMES renames, or (ELF) a libm dependency."""
    fmt, undefined, _d = symbols(data)
    if fmt is None:
        return False
    if undefined & set(NAMES):
        return True
    return fmt == "elf" and any(LIBM.match(d) for d in needed(fmt, data))


def patch(path):
    """Rename one library's libm imports to the owned ones in place (the old stage.py `patch`): the renamed imports, the
    libm dependency removed (ELF), the helper added as a dependency. A library with nothing to rename is not written."""
    import lief
    path = Path(path)
    before = sha(path.read_bytes())
    rewrites, removed = [], []
    if path.read_bytes()[:4] == b"\x7fELF":
        binary = lief.ELF.parse(str(path))
        if binary is None:
            raise ValueError("unreadable ELF: " + str(path))
        for symbol in binary.dynamic_symbols:
            if symbol.name in NAMES and symbol.shndx == 0:
                old = symbol.name
                symbol.name = NAMES[old]
                if symbol.symbol_version is not None:
                    symbol.symbol_version.as_global()
                rewrites.append([old, symbol.name])
        for name in list(binary.libraries):
            if LIBM.match(name):
                binary.remove_version_requirement(name)
                binary.remove_library(name)
                removed.append(name)
        if rewrites and HELPER["elf"] not in binary.libraries:
            binary.add_library(HELPER["elf"])
            _ensure_origin_elf(binary, lief)
        if rewrites or removed:
            temporary = path.with_name(path.name + ".hostmath.tmp")
            binary.write(str(temporary))
            temporary.replace(path)
    else:
        fat = lief.MachO.parse(str(path))
        if fat is None or len(fat) != 1:
            raise ValueError("expected a single-architecture Mach-O: " + str(path))
        binary = fat.at(0)
        found = [s for s in binary.imported_symbols if s.name.startswith("_") and s.name[1:] in NAMES]
        if found:
            loads = [x for x in binary.libraries if x.command != lief.MachO.LoadCommand.TYPE.ID_DYLIB]
            if not any(x.name == MACHO_HELPER_LOAD for x in loads):
                binary.add_library(MACHO_HELPER_LOAD)
            loads = [x for x in binary.libraries if x.command != lief.MachO.LoadCommand.TYPE.ID_DYLIB]
            ordinal = next(i + 1 for i, x in enumerate(loads) if x.name == MACHO_HELPER_LOAD)
            for symbol in found:
                old = symbol.name
                symbol.name = "_" + NAMES[old[1:]]
                symbol.description = (symbol.description & 255) | (ordinal << 8)
                rewrites.append([old, symbol.name])
            renamed = {new for _, new in rewrites}
            for binding in binary.bindings:
                if binding.has_symbol and binding.symbol.name in renamed:
                    binding.library_ordinal = ordinal
            temporary = path.with_name(path.name + ".hostmath.tmp")
            binary.write(str(temporary))
            temporary.replace(path)
            if sys.platform == "darwin":
                # arm64 refuses an image whose signature no longer matches its bytes
                subprocess.run(["codesign", "--force", "--sign", "-", str(path)], check=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return {"before_sha256": before, "after_sha256": sha(path.read_bytes()), "rewritten_imports": rewrites,
            "removed_dependencies": removed}


def pin_file(path, rewrite=None):
    """THE STAGE on one library: rename (unless the switch is off, `rewrite` False, the library is `fast` or is the
    helper), then audit: (row, problems)."""
    path = Path(path)
    if rewrite is None:
        rewrite = owned_enabled()
    rename = rewrite and path.name not in HELPER_NAMES and not FAST.search(path.name)
    change = {"rewritten_imports": [], "removed_dependencies": []}
    left = []
    if rename:
        data = path.read_bytes()
        if needs_rename(data):
            # nothing is written while libm still serves an import the stage does not rename: the audit below then
            # also refuses the libm dependency and every C99 import, all named at once
            left = libm_left_problems(path.name, data)
            if not left:
                change = patch(path)
    row, problems = audit_file(path)
    problems = left + problems
    row.update(change)
    row["switch"] = "on" if rewrite else "off"
    return row, problems


def _pin_unit(item):
    path, rewrite = item
    try:
        return pin_file(path, rewrite)
    except Exception as exc:  # one library's failure is reported with its name; the others finish
        return {"file": Path(path).name, "error": repr(exc)}, ["%s: the stage failed: %r" % (Path(path).name, exc)]


def _audit_unit(path):
    try:
        return audit_file(path)
    except Exception as exc:
        return {"file": Path(path).name, "error": repr(exc)}, ["%s: unreadable: %r" % (Path(path).name, exc)]


def cores():
    """The cores this process may use (the affinity / cgroup allocation on a rented box, AGENTS.md hard rules)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def mem_available():
    """Bytes of memory available (Linux MemAvailable; elsewhere the physical memory), or None."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def workers_for(paths):
    """min(libraries, cores, memory / (4 x the largest library)): LIEF holds a parsed copy and the written one."""
    n = max(1, min(len(paths), cores()))
    largest = max((Path(p).stat().st_size for p in paths), default=0)
    avail = mem_available()
    if avail and largest:
        n = max(1, min(n, avail // (4 * largest)))
    return n


def run_all(unit, items, paths):
    """`unit` over `items` in a process pool sized by workers_for(paths) (one item runs here)."""
    if len(items) == 1:
        return [unit(items[0])]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers_for(paths)) as pool:
        return list(pool.map(unit, items))


# ---------------------------------------------------------------- the helper and the build tool

def build_helper(directory, cc=None):
    """Build libMojolearnMath into `directory` (the old stage.py `build`): -O2, contraction off, no fast math; Linux
    -march=x86-64-v3 (armv8-a on ARM64 Linux, where the source uses only base AArch64 fmadd/fsqrt) with no libc;
    macOS arm64 / apple-m1, macOS 11, ad-hoc signed. Written to a temporary name and moved into place, so builds side
    by side in one directory never read a half-written helper. Returns the receipt."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    darwin = sys.platform == "darwin"
    output = directory / HELPER["macho" if darwin else "elf"]
    compiler = cc or os.environ.get("CC") or ("clang" if darwin else "cc")
    # -fno-stack-protector (audit of lane host-math): Ubuntu's GCC turns -fstack-protector-strong on by default, which
    # would make a function with an addressable local import __stack_chk_fail (unversioned under -nostdlib: the old
    # LIEF audit did not see it; this audit refuses any helper import). Code generation of the arithmetic is unchanged.
    args = [compiler, "-O2", "-ffp-contract=off", "-fno-fast-math", "-fno-stack-protector"]
    if darwin:
        # Apple's dynamic linker requires libSystem even with no undefined symbols; no math symbol is imported from it.
        # -headerpad_max_install_names (2026-12-15): Homebrew renames the install name of every library of the
        # formula's keg to its own longer path when it installs it (docs/release/HOMEBREW.md); link layout only
        args += ["-dynamiclib", "-arch", "arm64", "-mcpu=apple-m1", "-mmacosx-version-min=11.0",
                 "-Wl,-install_name,@rpath/libMojolearnMath.dylib", "-Wl,-headerpad_max_install_names"]
    else:
        machine = os.uname().machine.lower()
        march = "-march=armv8-a" if machine in ("aarch64", "arm64") else "-march=x86-64-v3"
        args += ["-shared", "-fPIC", march, "-nostdlib", "-Wl,-soname,libMojolearnMath.so"]
    temporary = output.with_name("%s.%d.tmp" % (output.name, os.getpid()))
    try:
        subprocess.run(args + [str(SOURCE), "-o", str(temporary)], check=True)
        if darwin:
            # A FIXED SIGNING IDENTIFIER (lane w506, 2026-12-18). Without one, codesign takes the identifier from the
            # file's name, and the file is signed under its temporary name, which holds this process's id: two builds
            # of the same source differed in those digits (measured on the 0.9.1 Mac builds: 5 bytes). The three
            # library sets of a Mac build share one directory and each build writes this helper again, so the keys of
            # a set built earlier named bytes that were gone, the wheel pack found their chain broken and shipped the
            # Metal `identical` library WITHOUT its keys (tools/ops/capi_wheel.py write_shipped_keys; no file for it in
            # dist/macos/unit-keys of any 0.9.1 pack). Signed under one name, the helper is the same bytes each time
            subprocess.run(["codesign", "--force", "--sign", "-", "--identifier", "libMojolearnMath", str(temporary)],
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    data = output.read_bytes()
    return {"helper": str(output), "source_sha256": sha(SOURCE.read_bytes()),
            "constants_sha256": sha(CONSTANTS.read_bytes()), "output_sha256": sha(data), "command": args}


def _has_lief(python):
    try:
        return subprocess.run([str(python), "-c", "import lief"], capture_output=True).returncode == 0
    except OSError:
        return False


def lief_python(install=True):
    """The Python the stage's rename runs under: MOJOLEARN_HOST_MATH_PYTHON (only it, when set), else this interpreter,
    else the pixi `pkg` environment's (pixi.toml [feature.pkg.pypi-dependencies] lief), installed once with
    `pixi install --locked -e pkg` when pixi is at hand. None: no Python with LIEF."""
    named = os.environ.get(PYTHON_VAR)
    if named:
        return named if _has_lief(named) else None
    pkg = REPO / ".pixi" / "envs" / "pkg" / "bin" / "python3"
    for candidate in (Path(sys.executable), pkg):
        if candidate.is_file() and _has_lief(candidate):
            return str(candidate)
    pixi = shutil.which("pixi")
    if install and pixi:
        subprocess.run([pixi, "install", "--locked", "-e", "pkg", "--manifest-path", str(REPO / "pixi.toml")],
                       stdout=sys.stderr, stderr=sys.stderr)
        if pkg.is_file() and _has_lief(pkg):
            return str(pkg)
    return None


def report(rows_problems, stream=sys.stdout):
    """One JSON row per library on `stream`; every refusal on stderr, one (library, symbol) pair per line, then the
    whole list in one line. Returns the problems."""
    problems = []
    for row, found in rows_problems:
        print(json.dumps(row, sort_keys=True), file=stream)
        problems += found
    for p in problems:
        print("host_math: REFUSING: " + p, file=sys.stderr)
    if problems:
        print("host_math: %d refusal(s) (library: symbol): %s" % (len(problems), "; ".join(problems)), file=sys.stderr)
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("require", help="print the Python with LIEF the stage runs under (exit 2: none)")
    h = sub.add_parser("helper", help="build libMojolearnMath into DIR")
    h.add_argument("directory", type=Path)
    h.add_argument("--cc")
    for name in ("pin", "audit"):
        s = sub.add_parser(name)
        s.add_argument("paths", nargs="+", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "require":
        if not owned_enabled():
            # the switch off: nothing is renamed, the audit alone runs, and it needs no LIEF
            print(sys.executable)
            return 0
        python = lief_python()
        if not python:
            print("host_math: REFUSING: no Python with LIEF for the OWNED HOST MATH stage (pixi install --locked -e pkg: "
                  "pixi.toml [feature.pkg.pypi-dependencies] lief; or set %s; or %s=0, which fails every identical "
                  "library that imports libm)" % (PYTHON_VAR, OWNED_SWITCH), file=sys.stderr)
            return 2
        print(python)
        return 0
    if a.cmd == "helper":
        print(json.dumps(build_helper(a.directory, a.cc), sort_keys=True))
        return 0
    if a.cmd == "pin":
        rewrite = owned_enabled()
        results = run_all(_pin_unit, [(str(p), rewrite) for p in a.paths], a.paths)
    else:
        results = run_all(_audit_unit, [str(p) for p in a.paths], a.paths)
    return 1 if report(results) else 0


if __name__ == "__main__":
    sys.exit(main())

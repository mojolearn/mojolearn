#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASED PYTHON WHEELS: the core's C library and the Python adapter over it (lane old-python-release,
2026-12-08; Andrew: "MOVE EVERYTHING ... from old python into mojo core", "DO NOT USE OLD PYTHON ONLY CODE").

What users install is the generated Python adapter (python_capi/mojolearn_capi, installed as the import package
`mojolearn`) with the core libraries of capi/mojolearn_core.h beside it (tools/ops/capi_build.sh, one library per column
and mode). Nothing of the old package (bindings/mojolearn, its _mojolearn_* doors, identity tables or merged indexes) is
read, packed or allowed: `audit` refuses a wheel that carries any of it.

    capi_wheel.py pack --platform linux|macos --libs DIR --out DIR [--runtime-dir DIR] [--modes identical,fast]
                       [--version V] [--patchelf PATH]
        the wheels of one platform from the libraries in DIR (build/capi of tools/ops/capi_build.sh):
          macos  mojolearn          the adapter, libmojolearn_core (CPU column) and libmojolearn_core_metal_<mode>
          linux  mojolearn-core     the adapter and libmojolearn_core (CPU column)
                 mojolearn-nvidia   the libraries of every NVIDIA target of tools/ops/release_targets.py (requires the
                                    core): PTX ones in both modes, the native sm_89 one in `identical`
                 mojolearn-amd      the libraries of every AMD target of that list (requires the core)
                 mojolearn          file-free: requires mojolearn-core, mojolearn-nvidia and mojolearn-amd
        (the same four PyPI projects and Trusted Publisher environments the old package used; `pip install mojolearn`
        installs every column, `pip install mojolearn-nvidia` the core and NVIDIA). Every library lands in
        mojolearn/lib/, where the adapter loads it (python_capi/mojolearn_capi/_runtime.py `_load`), with its runtime
        closure (the Mojo runtime libraries and, on Linux, the archive codecs the core opens by name), RUNPATH `$ORIGIN`
        (Linux, patchelf) or LC_RPATH `@loader_path` and install name `@rpath/<file>` (macOS, install_name_tool + an
        ad-hoc re-sign), and
        mojolearn/lib/columns.json naming each library's column. Writes SHA256SUMS beside the wheels.
        THE PACKED SETS (tools/ops/packed_sets.py: every GPU set, `identical` and `fast`, of every target of
        tools/ops/release_targets.py): the fronts and units of all of a vendor's sets travel as ONE xz archive,
        lib/libmojolearn_sets_<vendor>.tar.xz, of their final bytes (written after every step above), in place of one
        zip member each; columns.json lists the archive's sha256, its sets and each member's sha256 and size under
        "packs", and each front's row names it ("packed"). The adapter unpacks the chosen library's set at its first
        use (python_capi/mojolearn_capi/_packed.py), or `mojolearn unpack` ahead of time; `pip install` installs the
        same projects as before. The CPU library stays a plain file: it is what a machine with no GPU imports.
        THE OWNED HOST MATH (tools/ops/host_math.py, switch MOJOLEARN_HOST_MATH_OWNED, default on): libMojolearnMath
        (built beside the libraries by capi_build.sh / capi_split.py) ships in the package's wheel, and every bundled
        Mojo runtime library has its libm imports renamed to it (stage OWNED HOST MATH; host_math.json beside the
        wheels records each rename); a runtime library left importing a C99 math function refuses the pack.
        AN EXPERIMENT BUILD (tools/ops/runtime_supplied.py, MOJOLEARN_RUNTIME_AS_SUPPLIED=1, default off) ships the
        bundled runtime libraries byte for byte as supplied, with lib/runtime_supplied.json listing them; the audit
        then says "as supplied: not required" for each of them, and refuses such a wheel without the switch. The switch
        at `release` ships the same files in a release: the audit takes those wheels without the switch, and refuses a
        release in which one platform ships them as supplied and another changed.
        The package's wheel also carries the adapter's subpackages (adapters/), its data (models/: the three pretrained
        networks the public verify runs and their notices, PACKAGE_DATA), mojolearn_diagnostics.py beside the package
        with the console script `mojolearn = mojolearn_diagnostics:main`, and libmojolearn_select
        (adapters/select/mojolearn_select.c: which library the adapter loads, from columns.json and a device probe)
        with its program form mojolearn_select (SELECT_PROGRAM: what the adapters that link when they are built run;
        the native archive carries it from here).
        WHAT ELSE A PACKAGE CARRIES (its data files, its programs, the parts given as --part NAME=PATH) is listed in
        tools/ops/package_parts.py, which no key reads.
    capi_wheel.py columns DIR [--version V]
        (re)writes DIR/columns.json from the core libraries DIR holds, one column per line (capi_build.sh runs it).
    capi_wheel.py modes TARGET [--platform linux|macos]
        the modes the release builds TARGET in, comma-separated (MODES_OF; the release build job asks it).
    capi_wheel.py audit WHEEL... [--version V] [--json PATH] [--require PART]...
        RECORD (every file once, its sha256 and size), METADATA (project, version, Requires-Python), WHEEL (tag,
        Root-Is-Purelib), the adapter's version, columns.json against lib/, every core library's dependencies closed
        within the audited wheels (system and GPU-driver libraries excepted; no libpython; no absolute RUNPATH), the
        PyPI file limit (each wheel's size and its share of the limit printed and in the JSON; a warning at 90 %,
        a failure past the limit), NOTHING of the old package, no library of a set the release does not build
        (MODES_OF), the native NVIDIA sets' machine code (each set embeds fatbins), and the owned host math
        (tools/ops/host_math.py audit_shipped: no identical library, unit, selector or bundled runtime library imports
        a C99 math function or depends on libm; the shipped libMojolearnMath exports what they import; `fast`
        libraries recorded, not refused). A packed set's archive is read back and its members audited as the
        libraries they are by every check above, the archive checked against columns.json "packs" (pack_problems), and
        its packed and unpacked sizes printed beside the wheel sizes. Pure Python: runs anywhere.
    capi_wheel.py smoke --wheels DIR --out DIR [--column NAME]... [--python PY] [--full] [--verify-must-pass]
        the INSTALLED wheels: a fresh venv, `pip install --no-index --find-links DIR mojolearn`, then per column
        (MOJOLEARN_LIB_NAME; default the CPU column) `import mojolearn` and `python -m mojolearn verify --quick
        --json-out` (the core verify through the adapter; lane verify-in-core owns what it runs), from a directory
        outside the checkout with no MOJOLEARN_LIB_DIR, PYTHONPATH or MOJOLEARN_RUNTIME_LIB_DIR. smoke.json per column.
        Then `mojolearn unpack --check` over the install (THE PACKED SETS: every archive unpacked and re-read).
        --verify-must-pass: verify exit 0 (VERIFIED) or 5 (NO REFERENCE: lanes OWED, recorded from this run) passes;
        a DIFFERS against a recorded reference, an UNSTABLE or REFUSED lane, a refused run or a crash fails.
    capi_wheel.py published --version V --manifest SHA256SUMS --out DIR [--index-url URL]
        after a publish: each wheel the manifest names downloaded by its own platform tag (no deps), sha256 equal to
        the manifest; then `pip install mojolearn==V` in a fresh venv, `import mojolearn`, `verify --quick` (CPU).
The native archives of these wheels and the Homebrew formula are tools/ops/native_archive.py (docs/release/HOMEBREW.md):
this file is an input of every verify key (tools/ops/capi_split.py KEY_BUILD, for `relocate`), and they change no
shipped byte.

PARALLEL PLAN (AGENTS.md hard rules): the wheels of `pack` are independent units, written at once (one thread per
wheel, workers = min(wheels, cores)); `audit` reads every wheel at once the same way; `smoke` runs the CPU columns at
once (one process each, workers = min(columns, cores)) and the columns of one GPU one after another (they share the
device: running them together measures nothing and can exhaust its memory); `published` downloads every file at once.
"""

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import macos_floor  # noqa: E402  (the macOS floor of the wheels, and the Metal libraries' one stated minimum)
import package_parts as PP  # noqa: E402  (what a package carries beside its libraries: data, programs, parts)
import packed_sets as PS  # noqa: E402  (THE PACKED SETS: the archives, their layout and their readers)
import release_targets as RT  # noqa: E402  (THE ONE LIST of GPU targets: vendors, modes, the form of the device code)
import runtime_supplied as RS  # noqa: E402  (the runtime libraries as supplied, off by default)

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "python_capi" / "mojolearn_capi"
PYPROJECT = ROOT / "python_capi" / "pyproject.toml"
README = ROOT / "README.md"
LICENSES = (ROOT / "LICENSE", ROOT / "NOTICE")
IMPORT = "mojolearn"
LIBDIR = IMPORT + "/lib"
# the licence texts of what is not ours (audit w986a): the archive codecs a package ships, each its upstream release's own
# text byte for byte (packaging/licenses/README.md: source and sha256), by the stem of the library's file name; and
# the Unicode data the libraries' tables are made from. NOTICE names the same files. write_wheel puts a codec's text
# only beside the codec; the native archives take the wheel's licenses/ directory whole (native_archive.py).
CODEC_LICENSES = (("libz.", ROOT / "packaging/licenses/ZLIB-1.3.2-LICENSE.txt"),
                  ("libbz2.", ROOT / "packaging/licenses/BZIP2-1.0.8-LICENSE.txt"),
                  ("liblzma.", ROOT / "packaging/licenses/XZ-5.8.3-COPYING.0BSD.txt"),
                  ("libzstd.", ROOT / "packaging/licenses/ZSTD-1.5.7-LICENSE.txt"))
UNICODE_LICENSE = ROOT / "docs/licenses/UNICODE-LICENSE.txt"
# The Apache License v2.0 with LLVM Exceptions, as the Modular repository carries it: NOTICE says which parts of the libraries
# are adapted from Modular's Apache-licensed sources (Andrew, 2026-01-01); the text goes with every wheel that holds a library.
MODULAR_SOURCE_LICENSE = ROOT / "packaging/licenses/MODULAR-APACHE-2.0-LLVM-EXCEPTIONS-LICENSE.txt"
# the diagnostics module (doctor / bug-report), a top-level module beside the package (it must run when the package
# cannot import), and the console script that runs it: origin/main's `mojolearn = "mojolearn_diagnostics:main"`
DIAGNOSTICS = ROOT / "python_capi" / "mojolearn_diagnostics.py"
CONSOLE_SCRIPTS = "[console_scripts]\nmojolearn = mojolearn_diagnostics:main\n"
# the package's data files (mojolearn/models/), the list of tools/ops/package_parts.py DATA
PACKAGE_DATA = PP.DATA
# THE LIBRARY CHOICE (adapters/select/mojolearn_select.c, the one place the rule lives): shipped beside the core
# libraries with the package, and the columns file it reads (one column per line, the selector reads it line-wise)
SELECT_SOURCE = ROOT / "adapters" / "select" / "mojolearn_select.c"
SELECT_LIB = "libmojolearn_select"
# its program form, and every program of lib/ (tools/ops/package_parts.py says what each is)
SELECT_PROGRAM = PP.SELECT_PROGRAM
PROGRAMS = PP.PROGRAMS
COLUMNS_FILE = "columns.json"

# the platform tags. Linux: the glibc of the build box's image (runpod/base ubuntu 22.04: glibc 2.35, the tag the old
# split wheels measured with auditwheel); macOS: DERIVED at pack time from the shipped libraries (tools/ops/macos_floor.py:
# the highest Mach-O minos, embedded metallib platform version and the Mojo runtime's 15.0; the old
# bindings/macos/compatibility.py rule, restored by the audit of lane lost-mechanisms, P3); the value below is only the
# runtime floor's form, the least a macOS wheel can say.
PLATFORM_TAG = {"linux": "manylinux_2_35_x86_64", "macos": "macosx_15_0_arm64"}
# THE LINUX TAG FOLLOWS THE HOST CODE (2026-12-20, lane w521): the libraries are built on the machine that packs them
# (capi_build.sh pins the CPU of each), so the tag is read from the CPU library's own ELF header (e_machine), never
# from the machine that happens to run this tool: x86-64 (62) or AArch64 (183: Graviton, Ampere, Jetson, DGX Spark).
LINUX_TAGS = {62: "manylinux_2_35_x86_64", 183: "manylinux_2_35_aarch64"}
EXT = {"linux": ".so", "macos": ".dylib"}


def linux_tag(data):
    """The platform tag of a Linux wheel whose host code is the ELF image `data` (LINUX_TAGS by e_machine); a machine
    the release does not build for is refused in words."""
    machine = struct.unpack_from("<H", data, 18)[0] if data[:4] == b"\x7fELF" and len(data) >= 20 else None
    if machine not in LINUX_TAGS:
        raise SystemExit("capi_wheel: the CPU library is built for ELF machine %r: no Linux wheel tag for it "
                         "(LINUX_TAGS: x86-64 and AArch64)" % machine)
    return LINUX_TAGS[machine]


# the core libraries (capi_build.sh names): the CPU column, and one per GPU target and mode (an AMD target's name may
# end in a hex letter: gfx90a)
LIB_RE = re.compile(r"^libmojolearn_core(?:_(metal|sm_[0-9]+|gfx[0-9a-f]+)_(identical|fast))?\.(so|dylib)$")
# THE SPLIT LIBRARY'S FAMILY UNITS (lane split-build, 2026-12-08; core/split_unit.mojo, tools/ops/capi_split.py): a front
# library named as above loads libmojolearn_unit_<unit><suffix> from its own directory, <suffix> being the front's name
# after libmojolearn_core; the units ship beside their front in the front's wheel, never in columns.json (the selector
# chooses fronts only), and units.json lists them (unit, file, front, sha256 of the shipped bytes, what each serves)
UNIT_RE = re.compile(r"^libmojolearn_unit_([a-z]+)((?:_(?:metal|sm_[0-9]+|gfx[0-9a-f]+)_(?:identical|fast))?\.(?:so|dylib))$")
UNITS_FILE = "units.json"


def units_of(libs, front_name):
    """The family units built beside the front library `front_name` in `libs` (an empty list: a single library)."""
    suffix = front_name[len("libmojolearn_core"):]
    return [p for p in sorted(libs.iterdir()) if UNIT_RE.match(p.name) and UNIT_RE.match(p.name).group(2) == suffix]
# THE GPU TARGETS, THEIR VENDORS AND THEIR MODES ARE READ FROM THE ONE LIST (tools/ops/release_targets.py, lane w521,
# 2026-12-20): a new architecture is a row there and nothing here. The three names below are that list's, kept under the
# names this file's readers use.
# THE MODES (2026-12-16): NVIDIA's `fast` libraries are PTX ones only. Measured on the 0.9.1 release build cpc1-0020
# (91696e0857): both fast sets held PTX only (9,046 modules, 0 cubins), and every module of the sm_89 fast set equalled
# one of the sm_80 fast set byte for byte once the `.target sm_8x` line was masked (0 found only in either); the driver
# compiles that PTX for the card it is on, so `fast` on an sm_89 card is the sm_80 library (adapters/select/
# mojolearn_select.c answers it: no library of that target and mode, so the PTX one at or below it). The sm_89 fast set
# was 84.0 MB of a 378 MB NVIDIA wheel over PyPI's 262 MB. tools/ops/capi_release_build_job.sh builds exactly the
# list's libraries (`capi_wheel.py modes`), and the audit refuses any other.
GPU_TARGETS = {platform: RT.targets(platform) for platform in ("macos", "linux")}
VENDOR_OF = {t: RT.vendor_of(t) for t in RT.targets()}
MODES_OF = {t: RT.modes_of(t) for t in RT.targets()}


def release_libraries(platform, modes=("identical", "fast")):
    """[(target, mode)] of the GPU libraries a release of `platform` builds and ships, in the `modes` asked."""
    return RT.release_libraries(platform, modes)

# the projects of each platform: (project, role, the targets whose libraries it carries). The four Linux projects and
# their Trusted Publisher environments are the old package's (pypi, pypi-core, pypi-nvidia, pypi-amd): the order of
# publication is core, then the vendors, then the file-free mojolearn. The vendor projects' targets are the list's
# (release_targets.py PROJECT: which wheel carries a vendor's libraries).
ROLE_OF_VENDOR = {"cuda": "nvidia", "hip": "amd"}
PROJECTS = {
    "macos": (("mojolearn", "full", ("host",) + RT.targets("macos")),),
    "linux": ((("mojolearn-core", "core", ("host",)),)
              + tuple((RT.project_of("linux", v), ROLE_OF_VENDOR[v], RT.vendor_targets("linux", v))
                      for v in RT.vendors("linux"))
              + (("mojolearn", "meta", ()),)),
}
PUBLISH_ORDER = ("mojolearn-core", "mojolearn-nvidia", "mojolearn-amd", "mojolearn")
ENVIRONMENT_SUFFIX = {"mojolearn": "", "mojolearn-core": "-core", "mojolearn-nvidia": "-nvidia", "mojolearn-amd": "-amd"}

# the Mojo runtime libraries the adapter opens first by full path (_runtime.py `_load`), and the archive codecs the core
# opens BY NAME on Linux (core/native_archive_codec.mojo, core/native_archive_write.mojo): DT_NEEDED cannot find those,
# so they are closure roots when the runtime directory holds them (else the system's are used)
RUNTIME_ROOTS = ("libKGENCompilerRTShared", "libAsyncRTMojoBindings")
LINUX_CODECS = ("libz.so.1", "libbz2.so.1.0", "liblzma.so.5", "libzstd.so.1")
SYSTEM_PREFIXES = ("libc.so", "libm.so", "libdl.so", "libpthread.so", "librt.so", "libstdc++.so", "libgcc_s.so",
                   "ld-linux", "libutil.so", "libresolv.so")
# the GPU driver's own libraries: never shipped (they belong to the installed driver)
DRIVER_PREFIXES = ("libcuda.so", "libnvidia-", "libcudart", "libnvrtc", "libnvptxcompiler", "libamdhip64.so",
                   "libhsa-runtime64.so", "libhsakmt", "libdrm", "libhiprtc", "libamd_comgr", "librocm")
MACOS_SYSTEM = ("/usr/lib/", "/System/")

# what the old package shipped and the new wheels must never carry (audit): its compiled doors, their merged
# indexes, the per-vendor binding trees, the identity tables, its diagnostics module and its .libs closure
OLD_PACKAGE = re.compile(r"(^|/)(_mojolearn_[A-Za-z0-9_]*\.(so|dylib)|_mojolearn_merged\.json|identity_columns/|"
                         r"verify_reference/|reference_cards/|\.libs/|\.dylibs/|"
                         r"gpu_plugin\.json|_backend\.py|_verify[A-Za-z0-9_]*\.py)|^mojolearn/(host|cuda|hip|identical)/")

# PyPI's per-file limits: the values PyPI granted (packaging/pypi_limits.json)
DEFAULT_FILE_LIMIT = 100 * 1024 * 1024


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_hash(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def workers(units):
    return max(1, min(units, os.cpu_count() or 1))


def file_limits():
    path = ROOT / "packaging" / "pypi_limits.json"
    if path.is_file():
        doc = json.loads(path.read_text())
        default = int(doc.get("defaults", {}).get("file_bytes", DEFAULT_FILE_LIMIT))
        return default, {k: int(v.get("file_bytes", default)) for k, v in doc.get("projects", {}).items()}
    return DEFAULT_FILE_LIMIT, {}


def pyproject():
    """The project table of python_capi/pyproject.toml (the one place for name, summary, extras, URLs, classifiers)."""
    try:
        import tomllib
    except ImportError:  # Python 3.10
        try:
            import tomli as tomllib
        except ImportError:
            raise SystemExit("capi_wheel: needs Python 3.11+ (tomllib) or tomli; run it with `pixi run python3`")
    return tomllib.loads(PYPROJECT.read_text())["project"]


def adapter_version():
    found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", (ADAPTER / "_generated_constants.py").read_text(), re.M)
    if not found:
        raise SystemExit("capi_wheel: python_capi/mojolearn_capi/_generated_constants.py has no __version__")
    return found.group(1)


def adapter_files():
    """The adapter's own source files (its modules, generated and hand-written, subpackages included, and their type
    stubs): tools/ops/package_parts.py's list."""
    return PP.source_files(ADAPTER)


def package_files():
    """{arcname: Path} of everything the package's wheel carries from the source tree: the adapter's modules, its data
    files (PACKAGE_DATA) and the diagnostics module beside the package."""
    files = {IMPORT + "/" + p.relative_to(ADAPTER).as_posix(): p for p in adapter_files()}
    for rel in PACKAGE_DATA:
        src = ADAPTER / rel
        if not src.is_file():
            raise SystemExit("capi_wheel: the package data file %s is missing" % src)
        files[IMPORT + "/" + rel] = src
    if not DIAGNOSTICS.is_file():
        raise SystemExit("capi_wheel: %s is missing" % DIAGNOSTICS)
    files[DIAGNOSTICS.name] = DIAGNOSTICS
    return files


def column_row(path, project=""):
    """One core library's columns.json row (the selector, adapters/select/mojolearn_select.c, reads these fields).
    "code" is the form of a GPU library's device code (release_targets.py DEVICE CODE): the selector gives a card with
    no library of its own target the `ptx` library of the highest target at or below the card's capability."""
    m = LIB_RE.match(path.name)
    target = m.group(1) or "host"
    row = {"library": path.name[3:].rsplit(".", 1)[0], "file": path.name, "project": project, "target": target,
           "vendor": "cpu" if target == "host" else VENDOR_OF.get(target, "metal" if target == "metal" else "?"),
           "numeric_mode": m.group(2) or "identical", "sha256": sha256_file(path)}
    if target != "host":
        row["code"] = RT.device_code(target)
    if target == "metal":
        row["minimum_macos"] = macos_floor.METAL_MINIMUM_MACOS
    return row


def metal_probe(rows, paths):
    """THE METAL PROBE (lane w704): {file name: bytes} to write beside the libraries, the small Metal library the library
    choice loads to see whether Metal starts on a Mac (adapters/select/mojolearn_select.c THE METAL RULE), and its name
    put in every Metal row of ROWS ("probe"). Taken from PATHS, the libraries the rows describe (their fronts and
    units). {} when no row is Metal's or no Metal library embeds a kernel: the choice then asks for the device only."""
    metal = [r for r in rows if r["vendor"] == "metal"]
    blob = macos_floor.probe(p for p in paths if "_metal_" in Path(p).name) if metal else None
    if blob is None:
        return {}
    for r in metal:
        r["probe"] = macos_floor.PROBE_FILE
    return {macos_floor.PROBE_FILE: blob}


def columns_text(version, platform, rows, packs=()):
    """columns.json: a JSON object whose columns are written ONE PER LINE (the C selector reads it line by line; keep
    each row on one line). PACKS (THE PACKED SETS, tools/ops/packed_sets.py): each archive's row under "packs", its
    members one per line; a packed front's column row names its archive under "packed" (the selector counts the
    column installed when that archive is; a member line has no "library" field, so the selector never reads it as a
    column)."""
    rows = sorted(rows, key=lambda c: c["file"])
    lines = ['{"schema": "mojolearn.capi-columns.v1", "version": %s, "platform": %s, "columns": ['
             % (json.dumps(version), json.dumps(platform))]
    for i, r in enumerate(rows):
        lines.append(" " + json.dumps(r, sort_keys=True) + ("," if i + 1 < len(rows) else ""))
    if not packs:
        lines.append("]}")
        return "\n".join(lines) + "\n"
    lines.append('], "packs": [')
    packs = sorted(packs, key=lambda p: p["archive"])
    for i, p in enumerate(packs):
        head = {k: v for k, v in p.items() if k != "members"}
        lines.append(" " + json.dumps(head, sort_keys=True)[:-1] + ', "members": [')
        members = p["members"]
        for j, m in enumerate(members):
            lines.append("  " + json.dumps(m, sort_keys=True) + ("," if j + 1 < len(members) else ""))
        lines.append(" ]}" + ("," if i + 1 < len(packs) else ""))
    lines.append("]}")
    return "\n".join(lines) + "\n"


def write_columns(args):
    """`columns DIR`: (re)write DIR/columns.json from the core libraries DIR holds (tools/ops/capi_build.sh runs it
    after each build, so a checkout's build/capi is chosen from by the same rule as an installed package)."""
    d = Path(args.dir).resolve()
    platform = "macos" if sys.platform == "darwin" else "linux"
    libraries = [p for p in sorted(d.iterdir()) if LIB_RE.match(p.name) or UNIT_RE.match(p.name)]
    rows = [column_row(p) for p in libraries if LIB_RE.match(p.name)]
    for name, data in metal_probe(rows, libraries).items():
        (d / name).write_bytes(data)
    (d / COLUMNS_FILE).write_text(columns_text(args.version or adapter_version(), platform, rows))
    print("capi_wheel: %s lists %d libraries" % (d / COLUMNS_FILE, len(rows)))
    return 0


# ---------------------------------------------------------------- dependency readers (pure Python: run anywhere)

DT_NULL, DT_NEEDED, DT_RPATH, DT_RUNPATH = 0, 1, 15, 29


def elf_dynamic(data):
    """(needed, runpath) of an ELF64 little-endian image (bytes)."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    secs = []
    for i in range(e_shnum):
        (_n, sh_type, _f, _a, sh_offset, sh_size, sh_link, _i, _al, _es) = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        secs.append((sh_type, sh_offset, sh_size, sh_link))
    dyn = [s for s in secs if s[0] == 6]
    if not dyn:
        return [], []
    _t, off, size, link = dyn[0]
    strs = data[secs[link][1]:secs[link][1] + secs[link][2]]
    needed, paths = [], []
    for i in range(size // 16):
        tag, val = struct.unpack_from("<qQ", data, off + i * 16)
        if tag == DT_NULL:
            break
        if tag in (DT_NEEDED, DT_RUNPATH, DT_RPATH):
            text = strs[val:strs.index(b"\0", val)].decode()
            if tag == DT_NEEDED:
                needed.append(text)
            else:
                paths += [p for p in text.split(":") if p]
    return needed, paths


LC_REQ_DYLD = 0x80000000
LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_RPATH = 0xC, 0x18 | LC_REQ_DYLD, 0x1F | LC_REQ_DYLD, 0x1C | LC_REQ_DYLD


def macho_dynamic(data):
    """(dylibs, rpaths) of a 64-bit Mach-O image (bytes); a fat image is read at its arm64 slice."""
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic in (0xBEBAFECA,):  # fat, big-endian header
        n = struct.unpack_from(">I", data, 4)[0]
        for i in range(n):
            cputype, _s, offset, size, _a = struct.unpack_from(">iiIII", data, 8 + 20 * i)
            if cputype == 0x0100000C:  # arm64
                return macho_dynamic(data[offset:offset + size])
        raise ValueError("fat Mach-O without an arm64 slice")
    if magic != 0xFEEDFACF:
        raise ValueError("not a 64-bit Mach-O file")
    ncmds = struct.unpack_from("<I", data, 16)[0]
    off, dylibs, rpaths = 32, [], []
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd in (LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_RPATH):
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            raw = data[off + name_off:off + size]
            text = raw[:raw.index(b"\0")].decode()
            (rpaths if cmd == LC_RPATH else dylibs).append(text)
        off += size
    return dylibs, rpaths


LC_ID_DYLIB = 0xD


def macho_id(data):
    """The install name (LC_ID_DYLIB) of a 64-bit Mach-O image, None when it has none; a fat image at its arm64 slice."""
    if struct.unpack_from("<I", data, 0)[0] == 0xBEBAFECA:
        n = struct.unpack_from(">I", data, 4)[0]
        for i in range(n):
            cputype, _s, offset, size, _a = struct.unpack_from(">iiIII", data, 8 + 20 * i)
            if cputype == 0x0100000C:
                return macho_id(data[offset:offset + size])
        return None
    ncmds = struct.unpack_from("<I", data, 16)[0]
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == LC_ID_DYLIB:
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            raw = data[off + name_off:off + size]
            return raw[:raw.index(b"\0")].decode()
        off += size
    return None


def dependencies(platform, data):
    """(names it needs, its search paths): basenames for every non-system dependency, with the system ones marked."""
    if platform == "linux":
        return elf_dynamic(data)
    dylibs, rpaths = macho_dynamic(data)
    return dylibs, rpaths


def classify(platform, name):
    if platform == "linux":
        if name.startswith(SYSTEM_PREFIXES):
            return "system"
        if name.startswith(DRIVER_PREFIXES):
            return "driver"
        return "bundle"
    if name.startswith(MACOS_SYSTEM):
        return "system"
    return "bundle"


def basename(platform, name):
    return name.rsplit("/", 1)[-1] if platform == "macos" else name


# ---------------------------------------------------------------- pack

def core_libraries(platform, libs, modes):
    """{target: [Path]} of the core libraries in `libs` for this platform, every required one present."""
    ext = EXT[platform]
    found = {}
    for p in sorted(libs.iterdir()):
        m = LIB_RE.match(p.name)
        if not m or not p.name.endswith(ext):
            continue
        target, mode = m.group(1) or "host", m.group(2) or "identical"
        if target != "host" and (target, mode) not in release_libraries(platform):
            # (a library of no release set, e.g. an sm_89 fast one left in the directory: never shipped, MODES_OF)
            print("capi_wheel: %s is not a library of the release (MODES_OF): not packed" % p.name)
            continue
        if mode not in modes:
            continue
        found.setdefault(target, []).append(p)
    missing = []
    if "host" not in found:
        missing.append("libmojolearn_core" + ext)
    for target, mode in release_libraries(platform, modes):
        name = "libmojolearn_core_%s_%s%s" % (target, mode, ext)
        if not (libs / name).is_file():
            missing.append(name)
    if missing:
        raise SystemExit("capi_wheel: %s has no %s (tools/ops/capi_build.sh --target T --mode M builds each)"
                         % (libs, ", ".join(missing)))
    return found


def closure(platform, roots, runtime_dir, already=()):
    """The runtime libraries the `roots` need, walked to the end: {basename: Path in runtime_dir}. A dependency that is
    neither system, driver, already shipped nor in runtime_dir fails the pack (the build box would find it through its
    own RUNPATH and hide the gap; every user's machine would not)."""
    staged, unresolved, queue, seen = {}, [], list(roots), set(already)
    while queue:
        frontier, queue = queue, []
        for path in frontier:
            needed, _paths = dependencies(platform, path.read_bytes())
            for dep in needed:
                if classify(platform, dep) != "bundle":
                    continue
                name = basename(platform, dep)
                if name in seen or LIB_RE.match(name):
                    continue
                src = runtime_dir / name if runtime_dir else None
                if src is None or not src.is_file():
                    unresolved.append("%s -> %s" % (path.name, dep))
                    continue
                seen.add(name)
                staged[name] = src.resolve()
                queue.append(src.resolve())
    if unresolved:
        raise SystemExit("capi_wheel: dependencies neither system, driver nor in the runtime directory %s:\n  %s"
                         % (runtime_dir, "\n  ".join(unresolved)))
    return staged


def relocate(platform, src, dst, tools):
    """Copy `src` to `dst` and point its library search at its own directory: RUNPATH $ORIGIN (Linux) or LC_RPATH
    @loader_path in place of every absolute one (macOS, then `strip -x` and an ad-hoc re-sign: arm64 refuses an image
    whose signature no longer matches). Linux: `strip --strip-unneeded` first (THE UNNEEDED SYMBOLS GO, below)."""
    shutil.copyfile(src, dst)
    if platform == "linux":
        # THE UNNEEDED SYMBOLS GO (2026-12-16; the 0.9.1 NVIDIA wheel was 378,301,554 bytes, over PyPI's 262,144,000):
        # `strip --strip-unneeded` on every shipped Linux library (each core front and unit of every column, CPU, NVIDIA
        # and AMD, the selector, libMojolearnMath and the bundled runtime) as it is staged: measured 17.8 MB packed over
        # the four NVIDIA sets. It drops the static symbol table and debug sections only; .dynsym / .dynstr (every
        # exported entry: the C interface, what a front resolves in its units, what the host math audit reads), the
        # dynamic section and every allocated section stay, at the same addresses, so the device code the build placed
        # (the `.rn` PTX, the fatbins written over it and the lea references repointed to them: tools/ops/
        # cubin_contract.py) is the same bytes at the same addresses. ORDER: after the build's PTX pin, cubin placement
        # and audits (capi_build.sh / capi_split.py, on the built bytes); here BEFORE patchelf (patchelf rewrites the
        # program headers, and a strip after it can break the image) and before host_math.py pin's LIEF rename of the
        # runtime libraries (runtime_files, after this); every digest that ships (columns.json, units.json, the shipped
        # keys' sha256 and code digests, SHA256SUMS) is taken after relocation, so it is of the stripped bytes. The
        # built files in --libs are never touched: the shipped keys' chain still reads their built sha256.
        if not tools.get("strip"):
            raise SystemExit("capi_wheel: no strip (GNU binutils) to strip %s: the Linux wheels ship stripped libraries"
                             % src.name)
        subprocess.run([tools["strip"], "--strip-unneeded", str(dst)], check=True)
        data = dst.read_bytes()
        _needed, paths = elf_dynamic(data)
        if paths != ["$ORIGIN"]:
            if not tools.get("patchelf"):
                raise SystemExit("capi_wheel: %s has RUNPATH %s; --patchelf (pip install patchelf) sets $ORIGIN"
                                 % (src.name, ":".join(paths) or "(none)"))
            # THE SAME RUN PATH BYTES IN EVERY PACK (lane w506; check_tiers.canonical_runtime): the job's own directory
            # in the old run path is written over with a fixed word first, so what patchelf leaves of the old string
            # behind `$ORIGIN` is the same bytes whichever job built or fetched this library
            import check_tiers
            check_tiers.canonical_runtime(dst)
            subprocess.run([tools["patchelf"], "--set-rpath", "$ORIGIN", str(dst)], check=True)
        return
    _dylibs, rpaths = macho_dynamic(dst.read_bytes())
    for rp in rpaths:
        if rp.startswith("/"):
            subprocess.run(["install_name_tool", "-delete_rpath", rp, str(dst)], check=True)
    if "@loader_path" not in rpaths:
        subprocess.run(["install_name_tool", "-add_rpath", "@loader_path", str(dst)], check=True)
    # THE INSTALL NAME @rpath/<file> (the native archive, 2026-12-15): a program linked against the library records its
    # install name as the path to load, so a name of the build tree would send every C, C++, Rust, Go or Mojo program
    # linked against the archive's lib/ to a directory that does not exist; @rpath/<file> is found through the
    # program's own rpath to wherever lib/ is. The wheel ships the same bytes (Python opens the files by path, so the
    # name changes nothing for it); libMojolearnMath is already linked so (tools/ops/host_math.py)
    if macho_id(dst.read_bytes()) not in (None, "@rpath/" + dst.name):
        subprocess.run(["install_name_tool", "-id", "@rpath/" + dst.name, str(dst)], check=True)
    # THE LOCAL SYMBOLS GO (w34-tools, 2026-12-12: the Apple wheel was 262,291,365 bytes, over PyPI's 262,144,000; the
    # per-unit Metal dylibs are most of its 900 MB unpacked): `strip -x` drops the non-exported local symbols only, so
    # every exported entry (the C interface, the kernels a loader resolves by name) and every section stays. It runs
    # on every shipped library, after the load-command edits and BEFORE the ad-hoc re-sign (a strip invalidates the
    # signature; arm64 refuses an image whose signature does not match). Linux: --strip-unneeded, above.
    subprocess.run(["strip", "-x", str(dst)], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(dst)], check=True)


#: the owned host math library (tools/ops/host_math.py HELPER), shipped in the package's wheel beside the libraries
HOST_MATH_HELPER = {"linux": "libMojolearnMath.so", "macos": "libMojolearnMath.dylib"}


def built_here(name):
    """True for a library or program of lib/ this project builds: a core library, a family unit, the library choice, the
    owned host math. Every other binary there is a bundled runtime library."""
    return bool(LIB_RE.match(name) or UNIT_RE.match(name) or name in PROGRAMS
                or name.startswith(SELECT_LIB + ".") or name in HOST_MATH_HELPER.values())


def runtime_files(platform, runtime, stage, tools, hm_py, rows, supplier=None):
    """{arcname: bytes} of bundled runtime libraries ({basename: source path}): each copied into `stage` and relocated
    (one thread per library: patchelf / install_name_tool and codesign are separate processes), then STAGE "OWNED HOST
    MATH" over all of them at once (tools/ops/host_math.py pin, a process per library inside it; the old
    bindings/portable_math/stage.py ran on the wheel's runtime directory): their libm imports renamed to
    libMojolearnMath's, the rename recorded in `rows` (`hm_py`: the Python with LIEF; pack refuses the switch
    off). A runtime library left importing a C99 math function (a name tools/ops/host_math.py NAMES does not rename)
    refuses the pack, every (library: symbol) named.
    `supplier` (the switch of runtime_supplied.py: its `supplier_table`): none of that; each file is copied as it is,
    checked against its supplier's sha256, and `rows` gets its manifest row."""
    if supplier is not None:
        return {LIBDIR + "/" + n: data for n, data in RS.stage(runtime, stage, supplier, rows).items()}
    items = sorted(runtime.items())
    if not items:
        return {}
    dsts = [stage / name for name, _src in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(items))) as pool:
        list(pool.map(lambda pair: relocate(platform, pair[0][1], pair[1], tools), zip(items, dsts)))
    r = subprocess.run([hm_py, str(ROOT / "tools" / "ops" / "host_math.py"), "pin"] + [str(d) for d in dsts],
                       capture_output=True, text=True)
    rows.extend(json.loads(line) for line in r.stdout.splitlines() if line.strip().startswith("{"))
    if r.returncode != 0:
        raise SystemExit("capi_wheel: REFUSING: a bundled runtime library still imports the platform's math after "
                         "the OWNED HOST MATH stage (tools/ops/host_math.py NAMES; each (library: symbol) below):\n"
                         + r.stderr)
    return {LIBDIR + "/" + d.name: d.read_bytes() for d in dsts}


def package_part_files(platform, args, files, stage, tools, hm_py, rows, supplier):
    """{arcname: bytes} of the parts (tools/ops/package_parts.py PARTS) for the package's wheel, whose files so far are
    `files`. A part's program, which this project builds, is relocated and staged for the owned host math whether or not
    the runtime libraries ship as supplied (`rows` gets its record); in an experiment build (no `hm_py`: no LIEF is at
    hand) it is relocated only. A part adds files and changes none: one
    that gives a member the package has, or a file of lib/ that is no program of the list, refuses the pack, so no
    library's bytes ever depend on that file, which no key reads."""
    carried = {n[len(LIBDIR) + 1:] for n in files if n.startswith(LIBDIR + "/")}

    def place(name, src):
        if supplier is None or hm_py is not None:
            return runtime_files(platform, {name: src}, stage, tools, hm_py, rows)
        relocate(platform, src, stage / name, tools)
        return {LIBDIR + "/" + name: (stage / name).read_bytes()}

    def not_carried(data):
        needed = [d for d in dependencies(platform, data)[0] if classify(platform, d) == "bundle"]
        return sorted({basename(platform, d) for d in needed} - carried)

    made = PP.files(types.SimpleNamespace(platform=platform, stage=stage, options=PP.options(getattr(args, "part", None)),
                                          place=place, not_carried=not_carried))
    wrong = sorted(n for n in made if n in files
                   or (n.startswith(LIBDIR + "/") and n[len(LIBDIR) + 1:] not in PROGRAMS))
    if wrong:
        raise SystemExit("capi_wheel: REFUSING: a part of tools/ops/package_parts.py gives %s, which is the package's own or a "
                         "library's place" % ", ".join(wrong[:5]))
    return made


def project_extras(role, version, extras):
    """The extras of a wheel. The file-free Linux `mojolearn` forwards every extra of mojolearn-core, so that
    `pip install "mojolearn[torch]"`, which the docs give, installs torch there as on a Mac (the 0.9.1 builds before
    2026-12-17 had none). The vendor wheels have none."""
    if role == "meta":
        return {name: ["mojolearn-core[%s]==%s" % (name, version)] for name in extras}
    return extras if role in ("full", "core") else {}


def metadata(project, version, role, meta, requires, extras):
    lines = ["Metadata-Version: 2.1", "Name: " + project, "Version: " + version,
             "Summary: " + meta["description"]]
    for a in meta.get("authors", []):
        lines.append("Author: " + a["name"])
    for a in meta.get("maintainers", []):
        lines.append("Maintainer: " + a["name"])
    lic = meta.get("license", {})
    lines.append("License: " + (lic.get("text", "") if isinstance(lic, dict) else str(lic)))
    for label, url in meta.get("urls", {}).items():
        lines.append("Project-URL: %s, %s" % (label, url))
    for c in meta.get("classifiers", []):
        lines.append("Classifier: " + c)
    lines.append("Requires-Python: " + meta["requires-python"])
    for r in requires:
        lines.append("Requires-Dist: " + r)
    for extra, reqs in extras.items():
        lines.append("Provides-Extra: " + extra)
        for r in reqs:
            lines.append('Requires-Dist: %s; extra == "%s"' % (r, extra))
    lines.append("Description-Content-Type: text/markdown")
    body = README.read_text() if README.is_file() else meta["description"]
    # Keep the public proof, examples and citation, with the generated Python opening on PyPI.
    if README.is_file():
        guide = (ROOT / "python_capi/README.md").read_text()
        start = "<!-- generated by tools/ops/gen_adapters.py --lang descriptions -->"
        end = "<!-- end generated introduction -->"
        prefix, overview = body.split(start)
        _, suffix = overview.split("<!-- end repository overview -->")
        _, marked = guide.split(start)
        intro, _ = marked.split(end)
        body = prefix + intro.strip() + suffix
    return ("\n".join(lines) + "\n\n" + body).encode()


def third_party_licenses(names):
    """The licence texts a wheel holding these files needs beside LICENSE and NOTICE (CODEC_LICENSES, UNICODE_LICENSE, MODULAR_SOURCE_LICENSE)."""
    libs = [n[len(LIBDIR) + 1:].rsplit("/", 1)[-1] for n in names if n.startswith(LIBDIR + "/")]
    need = [path for stem, path in CODEC_LICENSES if any(lib.startswith(stem) for lib in libs)]
    return need + ([UNICODE_LICENSE, MODULAR_SOURCE_LICENSE] if any(lib.startswith("libmojolearn_") for lib in libs) else [])


def write_wheel(out, project, version, tag, files, meta_text, entry_points):
    """A wheel from {arcname: bytes}: deterministic (sorted, fixed time, fixed modes), RECORD last."""
    dist = project.replace("-", "_")
    info = "%s-%s.dist-info" % (dist, version)
    entries = dict(files)
    entries[info + "/METADATA"] = meta_text
    entries[info + "/WHEEL"] = ("Wheel-Version: 1.0\nGenerator: mojolearn tools/ops/capi_wheel.py\n"
                                "Root-Is-Purelib: false\nTag: py3-none-%s\n" % tag).encode()
    if entry_points:
        entries[info + "/entry_points.txt"] = entry_points.encode()
    for lic in LICENSES:
        if lic.is_file():
            entries[info + "/licenses/" + lic.name] = lic.read_bytes()
    for lic in third_party_licenses(files):   # a missing text stops the pack here
        entries[info + "/licenses/" + lic.name] = lic.read_bytes()
    record = io.StringIO()
    for name in sorted(entries):
        record.write("%s,%s,%d\n" % (name, record_hash(entries[name]), len(entries[name])))
    record.write(info + "/RECORD,,\n")
    entries[info + "/RECORD"] = record.getvalue().encode()
    path = out / ("%s-%s-py3-none-%s.whl" % (dist, version, tag))
    order = sorted(n for n in entries if not n.startswith(info)) + sorted(n for n in entries if n.startswith(info)
                                                                         and not n.endswith("/RECORD"))
    order.append(info + "/RECORD")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in order:
            zi = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            zi.external_attr = ((0o100755 if executable(name) else 0o100644) << 16)
            zi.compress_type = zipfile.ZIP_DEFLATED
            # the level is given per entry: writestr with a ZipInfo takes the ZipInfo's level, never the ZipFile's
            # compresslevel=9 above, so every entry was written at zlib's default (6) (w34-tools, 2026-12-12)
            z.writestr(zi, entries[name], compresslevel=9)
    return path


#: the keys format tools/ops/capi_split.py writes (KEYS_FORMAT) and tools/release_changed.py binds
KEYS_FORMAT = "mojolearn.verify-unit-keys.v2"
#: where pack writes the shipped keys, under --out (a directory: every reader of the wheels globs *.whl in --out)
SHIPPED_KEYS_DIR = "unit-keys"


def write_shipped_keys(libs, out, per_project, projects):
    """THE SHIPPED KEYS (audit changed-only, D3; the call site in `pack` says why): for every lib*.unit-keys.json the
    build wrote in LIBS whose front this pack shipped, OUT/unit-keys/<same name> with "libraries" and each unit's
    "library_sha256" the sha256 of the SHIPPED (relocated) bytes, the built ones kept as "built_libraries" /
    "built_library_sha256", "runtime" the other libraries of mojolearn/lib/ that ship with the front (the core or full
    wheel's and the front's own project's), and "shipped_by". Nothing is written for a keys file that is not v2, whose
    front did not ship, or whose built files no longer have the keyed bytes (then the column only records every unit).
    Returns the count written. Serial by nature: a few keys files; the libraries' bytes are already in memory."""
    shipped, runtime_of = {}, {}
    # THE IDENTITY OF WHAT SHIPS (2026-12-16; tools/release_changed.py invariant 3): the digest of each SHIPPED front
    # and unit, written over the build's `code_sha256` / `front_code_sha256` (kept as "built_..."): the relocation
    # rewrites every library, so the digest a column compares must be of the relocated bytes, never the built ones
    # (lane w506, 2026-12-19; Andrew: one rule on every platform) what ships beside a shipped library as its
    # `code_sha256` is its CONTENT IDENTITY (tools/ops/content_identity.py: the file's sha256 with the build id, or the
    # Mach-O UUID and signature, read as zeros; nothing else left out): the word a column compares to decide that a
    # unit is the library it already verified (tools/release_changed.py _same_bytes, built_bytes.same)
    import content_identity
    shipped_code = {}
    base = projects[0][0]
    for project, (role, files) in per_project.items():
        names = []
        for arc, data in files.items():
            if not arc.startswith(LIBDIR + "/"):
                continue
            name = arc[len(LIBDIR) + 1:]
            shipped[name] = sha256_bytes(data)
            if LIB_RE.match(name) or UNIT_RE.match(name):
                shipped_code[name] = content_identity.identity(bytes(data))
            if not (LIB_RE.match(name) or UNIT_RE.match(name) or name.startswith(SELECT_LIB) or name in PP.NOT_VERIFIED
                    or name.startswith("libMojolearnMath.") or name.endswith(".json")):
                names.append(name)
        runtime_of[project] = names
    project_of = {name: project for project, (_role, files) in per_project.items()
                  for name in (a[len(LIBDIR) + 1:] for a in files if a.startswith(LIBDIR + "/"))}
    dest = Path(out) / SHIPPED_KEYS_DIR
    n = 0
    for keys_path in sorted(Path(libs).glob("lib*.unit-keys.json")):
        try:
            doc = json.loads(keys_path.read_text())
        except (OSError, ValueError):
            continue
        front = doc.get("library") if isinstance(doc, dict) else None
        if doc.get("schema") != KEYS_FORMAT or front not in shipped:
            continue
        built = dict(doc.get("libraries") or {})
        units = doc.get("units") or {}
        keyed = dict(built)
        for row in units.values():
            if isinstance(row, dict) and row.get("file"):
                keyed[row["file"]] = row.get("library_sha256", "-")
        # the chain: what is relocated is what was keyed (a library rebuilt after its keys breaks it: no keys shipped)
        if any(not s or s == "-" or not (Path(libs) / f).is_file() or sha256_file(Path(libs) / f) != s
               for f, s in keyed.items()):
            continue
        if any(f not in shipped for f in keyed):
            continue
        out_doc = dict(doc)
        out_doc["built_libraries"] = built
        out_doc["libraries"] = {f: shipped[f] for f in built}
        new_units = {}
        for u, row in units.items():
            row = dict(row) if isinstance(row, dict) else row
            if isinstance(row, dict) and row.get("file"):
                row["built_library_sha256"] = row.get("library_sha256")
                row["library_sha256"] = shipped[row["file"]]
                row["built_code_sha256"] = row.get("code_sha256", "-")
                row["code_sha256"] = shipped_code.get(row["file"], "-")
            new_units[u] = row
        out_doc["units"] = new_units
        out_doc["built_front_code_sha256"] = doc.get("front_code_sha256", "-")
        out_doc["front_code_sha256"] = shipped_code.get(front, "-")
        mine = sorted(set(runtime_of.get(base, [])) | set(runtime_of.get(project_of.get(front, base), [])))
        out_doc["runtime"] = {name: shipped[name] for name in mine}
        out_doc["shipped_by"] = "tools/ops/capi_wheel.py pack"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / keys_path.name).write_text(json.dumps(out_doc, indent=1, sort_keys=True) + "\n")
        n += 1
    print("capi_wheel: %d shipped keys files -> %s" % (n, dest))
    return n


def pack_sets(platform, per_project):
    """THE PACKED SETS (tools/ops/packed_sets.py): for every GPU vendor of `platform`, the fronts and units of every
    set of that vendor that a project of `per_project` ({project: (role, {arcname: bytes})}) ships (every LIBDIR front
    or unit whose name carries one of the vendor's targets), written as ONE archive from the bytes the wheel would
    otherwise carry, the final bytes (after strip, relocation, the owned host math, cubin placement and the macOS
    signature). A vendor's sets are in one project (release_targets.py PROJECT); a vendor split over two is refused.
    Returns [(project, archive name, archive bytes, {member: bytes}, manifest row)]; nothing is changed in
    `per_project` (`pack` swaps the members for the archive once the shipped keys are written). PARALLEL: the archives
    at once, one thread each (lzma compresses without the interpreter lock); one archive is one LZMA2 stream, serial by
    nature (packed_sets.py)."""
    jobs = []
    for vendor, sets in PS.groups(platform):
        wanted = {PS.set_name(t, m) for t, m in sets}
        holders = []
        for project, (_role, files) in sorted(per_project.items()):
            members = {a[len(LIBDIR) + 1:]: data for a, data in files.items()
                       if a.startswith(LIBDIR + "/") and PS.set_of(a[len(LIBDIR) + 1:]) in wanted}
            if members:
                holders.append((project, members))
        if len(holders) > 1:
            raise SystemExit("capi_wheel: the %s sets are in %s: one project carries a vendor's sets "
                             "(tools/ops/release_targets.py PROJECT)" % (vendor, ", ".join(p for p, _m in holders)))
        for project, members in holders:
            jobs.append((project, PS.archive_name(vendor), members))

    def one(job):
        project, name, members = job
        data = PS.write_archive(members)
        return project, name, data, members, PS.manifest(name, data, members)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(jobs))) as pool:
        made = list(pool.map(one, jobs))
    for _project, name, data, members, _row in made:
        print("capi_wheel: packed %s: %d members, %d bytes -> %d bytes" % (
            name, len(members), sum(len(b) for b in members.values()), len(data)))
    return made


def pack(args):
    platform = args.platform
    libs = Path(args.libs).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    modes = tuple(m for m in args.modes.split(",") if m)
    if not modes or set(modes) - {"identical", "fast"}:
        raise SystemExit("capi_wheel: --modes is identical, fast or both")
    version = args.version or adapter_version()
    if version != adapter_version():
        raise SystemExit("capi_wheel: --version %s but the adapter says %s (regenerate it: tools/ops/gen_adapters.py "
                         "--lang python)" % (version, adapter_version()))
    runtime_dir = Path(args.runtime_dir).resolve() if args.runtime_dir else None
    tools = {"patchelf": args.patchelf or shutil.which("patchelf"), "strip": shutil.which("strip")}
    if platform == "linux" and not tools["strip"]:
        raise SystemExit("capi_wheel: REFUSING: no strip on PATH (GNU binutils): the Linux wheels ship every library "
                         "stripped of its unneeded symbols (relocate)")
    meta = pyproject()
    if meta["name"] != "mojolearn":
        raise SystemExit("capi_wheel: python_capi/pyproject.toml names %r, not mojolearn" % meta["name"])
    found = core_libraries(platform, libs, modes)
    # (Linux: the tag of the CPU library's own machine, LINUX_TAGS; macOS: derived below from the staged libraries)
    tag = linux_tag(found["host"][0].read_bytes()) if platform == "linux" else PLATFORM_TAG[platform]
    # THE OWNED HOST MATH (tools/ops/host_math.py): the helper the identical libraries were staged against, from the
    # libraries' directory: it must be there (it ships) and LIEF must be at hand (the runtime libraries are renamed
    # here), both refused in words before anything is written. A wheel is shipped bytes: packing with the stage switched
    # off (MOJOLEARN_HOST_MATH_OWNED=0) is REFUSED, never a wheel without the owned host math (audit of lane host-math)
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    import host_math  # noqa: E402
    helper = libs / HOST_MATH_HELPER[platform]
    if not host_math.owned_enabled():
        raise SystemExit("capi_wheel: REFUSING: %s=0 (the OWNED HOST MATH stage off): a wheel never ships without the "
                         "owned host math (tools/ops/host_math.py)" % host_math.OWNED_SWITCH)
    if not helper.is_file():
        raise SystemExit("capi_wheel: %s is missing (tools/ops/capi_build.sh builds it beside an identical library; "
                         "tools/ops/host_math.py helper DIR)" % helper)
    # the runtime libraries as supplied (runtime_supplied.py): an experiment build changes none, so it needs no LIEF here;
    # a release that ships them so still stages the command line, which is ours, for the owned host math
    supplied_as = RS.value()
    supplier = RS.supplier_table(runtime_dir) if supplied_as and runtime_dir else None
    if supplied_as and supplier is None:
        raise SystemExit("capi_wheel: REFUSING: %s=%s needs --runtime-dir" % (RS.SWITCH, supplied_as))
    hm_py = None if supplied_as == RS.EXPERIMENT else host_math.lief_python()
    if supplied_as != RS.EXPERIMENT and not hm_py:
        raise SystemExit("capi_wheel: REFUSING: no Python with LIEF for the OWNED HOST MATH stage of the runtime "
                         "libraries and the command line (pixi install --locked -e pkg; or MOJOLEARN_HOST_MATH_PYTHON)")
    host_math_rows = []   # the owned host math's record of each file it staged
    supplied_rows = []    # the manifest's row of each runtime library that ships as supplied
    runtime_rows = host_math_rows if supplier is None else supplied_rows
    stage = Path(tempfile.mkdtemp(prefix="capi-wheel-", dir=str(out)))
    try:
        # beside every library in the staging directory before any runtime library is renamed against it
        shipped_helper = stage / helper.name
        relocate(platform, helper, shipped_helper, tools)
        # the closure: the host library's runtime goes with the package (core / full); what a vendor library needs
        # beyond it goes with that vendor
        roots = {t: ps for t, ps in found.items()}
        extra_roots = []
        if runtime_dir:
            extra_roots = [runtime_dir / (r + EXT[platform]) for r in RUNTIME_ROOTS
                           if (runtime_dir / (r + EXT[platform])).is_file()]
            if platform == "linux":
                extra_roots += [runtime_dir / c for c in LINUX_CODECS if (runtime_dir / c).is_file()]
        package_targets = PROJECTS[platform][0][2]
        # a split front's units are closure roots with it (their runtime is the front's; capi_split.py builds both)
        roots = {t: ps + [u for p in ps for u in units_of(libs, p.name)] for t, ps in roots.items()}
        built_units = {}
        built_fronts = {}   # front file -> its record of units.json "fronts" (its device program: same_program_problems)
        if (libs / UNITS_FILE).is_file():
            built_doc = json.loads((libs / UNITS_FILE).read_text())
            for row in built_doc.get("units", []):
                built_units[row["file"]] = row
            built_fronts = {f: r for f, r in (built_doc.get("fronts") or {}).items() if isinstance(r, dict)}
        unit_rows = []
        base_roots = [p for t in package_targets for p in roots.get(t, [])]
        # libMojolearnMath is shipped from the libraries' directory (above), never looked up in the runtime directory
        own = {helper.name}
        base = closure(platform, base_roots + extra_roots, runtime_dir, already=own)
        for r in extra_roots:
            base.setdefault(r.name, r.resolve())
        per_project, columns = {}, []
        for project, role, targets in PROJECTS[platform]:
            files = {}
            if role in ("full", "core"):
                for arc, p in package_files().items():
                    files[arc] = p.read_bytes()
                # the library choice (adapters/select/mojolearn_select.c), built beside the core libraries
                select = libs / (SELECT_LIB + EXT[platform])
                if not select.is_file():
                    raise SystemExit("capi_wheel: %s is missing (tools/ops/capi_build.sh builds it beside the core "
                                     "library)" % select)
                dst = stage / select.name
                relocate(platform, select, dst, tools)
                files[LIBDIR + "/" + select.name] = dst.read_bytes()
                # its program form (SELECT_PROGRAM), copied as built: it links only the system's C library and loader
                # (it opens the driver and the HIP / HSA runtimes by name), so it has no search path to point at lib/,
                # and on macOS the linker's ad-hoc signature is left whole (nothing is edited). Staged so that the macOS
                # floor below reads its minimum with the libraries'
                program = libs / SELECT_PROGRAM
                if not program.is_file():
                    raise SystemExit("capi_wheel: %s is missing (tools/ops/capi_build.sh builds it beside the core "
                                     "library: cc -DMOJOLEARN_SELECT_MAIN adapters/select/mojolearn_select.c)" % program)
                shutil.copyfile(program, stage / SELECT_PROGRAM)
                files[LIBDIR + "/" + SELECT_PROGRAM] = (stage / SELECT_PROGRAM).read_bytes()
                files[LIBDIR + "/" + shipped_helper.name] = shipped_helper.read_bytes()
                files.update(runtime_files(platform, base, stage, tools, hm_py, runtime_rows, supplier))
                files.update(package_part_files(platform, args, files, stage, tools, hm_py, host_math_rows, supplier))
            mine = [p for t in targets for p in roots.get(t, [])]
            if role not in ("full", "core") and mine:
                files.update(runtime_files(platform, closure(platform, mine, runtime_dir, already=set(base) | own),
                                           stage, tools, hm_py, runtime_rows, supplier))
            # the project's fronts and units relocated (stripped, then patchelf / install_name_tool) all at once: one
            # thread per library, each running its own strip and patchelf processes (workers = min(libraries, cores))
            dsts = [stage / p.name for p in mine]
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(mine))) as pool:
                list(pool.map(lambda pair: relocate(platform, pair[0], pair[1], tools), zip(mine, dsts)))
            for p, dst in zip(mine, dsts):
                files[LIBDIR + "/" + p.name] = dst.read_bytes()
                if UNIT_RE.match(p.name):
                    # a split front's unit: beside its front, listed in units.json with its shipped bytes' digest
                    row = dict(built_units.get(p.name, {"unit": UNIT_RE.match(p.name).group(1), "file": p.name}))
                    row["sha256"] = sha256_bytes(files[LIBDIR + "/" + p.name])
                    # (the build's `code_sha256` is of the built bytes, which the relocation rewrote: it does not ship
                    # beside the shipped bytes' sha256; the shipped digest is in the shipped keys, write_shipped_keys)
                    row.pop("code_sha256", None)
                    row["project"] = project
                    unit_rows.append(row)
                    continue
                row = column_row(dst, project)   # the shipped (relocated) bytes' digest
                row["file"] = p.name
                if "program" in built_fronts.get(p.name, {}):
                    # THE DEVICE PROGRAM of a front's pinned PTX as its build read it (capi_split.py build; an NVIDIA
                    # `identical` front): beside the front's row, as a unit's is in its row of units.json, so the
                    # audit of the wheels reads it for a front whose PTX the cubin stage replaced
                    row["program"] = built_fronts[p.name]["program"]
                columns.append(row)
            per_project[project] = (role, files)
        # the stage's record beside the wheels: each runtime library's renames, removed dependencies and audit row
        (out / "host_math.json").write_text(json.dumps(
            {"schema": "mojolearn.host-math.v1", "switch": "on", "helper": helper.name,
             "runtime_libraries": sorted(host_math_rows + supplied_rows, key=lambda r: r.get("file", ""))},
            indent=1, sort_keys=True) + "\n")
        if supplier is not None:
            # the manifest of the files as supplied, in the package's wheel and beside the wheels (runtime_supplied.py)
            text = RS.manifest_text(supplied_rows, supplied_as)
            per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + RS.MANIFEST] = text.encode()
            (out / RS.MANIFEST).write_text(text)
            print("capi_wheel: %s=%s: %d runtime libraries shipped as supplied (%s)%s"
                  % (RS.SWITCH, supplied_as, len(supplied_rows), RS.MANIFEST,
                     ": an experiment build, never released" if supplied_as == RS.EXPERIMENT else ""))
        if unit_rows:
            # units.json, one unit per line (as columns.json), in the package's wheel beside columns.json
            per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + UNITS_FILE] = (
                '{"schema": "mojolearn.capi-units.v1", "version": %s, "units": [\n%s\n]}\n'
                % (json.dumps(version), ",\n".join(" " + json.dumps(r, sort_keys=True)
                                                   for r in sorted(unit_rows, key=lambda r: r["file"])))).encode()
        # ONE VERIFICATION PER VENDOR, HELD BY THE BYTES (same_program_problems, audit w521a): every NVIDIA `identical`
        # library the release does not verify is the device program of the one it does, or nothing is packed
        differs = same_program_problems(
            {a[len(LIBDIR) + 1:]: data for _role, files in per_project.values() for a, data in files.items()
             if a.startswith(LIBDIR + "/")},
            dict({f: r["program"] for f, r in built_units.items() if "program" in r},
                 **{f: r["program"] for f, r in built_fronts.items() if "program" in r}))
        if differs:
            raise SystemExit("capi_wheel: " + "\ncapi_wheel: ".join(differs))
        # THE PACKED SETS (tools/ops/packed_sets.py): each packed set's front and units as one archive of their final
        # bytes; the front's column row names its archive ("packed"), the archive's row goes under "packs"
        packed = pack_sets(platform, per_project)
        archive_of = {}
        for _project, name, _data, members, _row in packed:
            archive_of.update({m: name for m in members})
        for row in columns:
            if row["file"] in archive_of:
                row["packed"] = archive_of[row["file"]]
        if platform == "macos":
            # the macOS floor of these wheels, from every staged library's own metadata (one tag for the release's macOS
            # wheels: they install together); it is the minimum the Metal rows state, so the library choice compares a
            # Mac with what the shipped kernels really need
            staged = sorted(p for p in stage.iterdir() if p.suffix == EXT[platform] or p.name in PROGRAMS)
            report = macos_floor.inspect(staged, getattr(args, "macos_floor", None))
            tag = report["tag"]
            (out / "macos_floor.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
            print("capi_wheel: macOS floor %s (required %s): %s" % (report["selected_floor"], report["required_floor"],
                                                                   tag))
            for row in columns:
                if row["vendor"] == "metal":
                    row["minimum_macos"] = report["selected_floor"]
            for name, data in metal_probe(columns, staged).items():
                per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + name] = data
        # columns.json: every core library of the platform, in the package's wheel (the vendor wheels' libraries are
        # listed there too: the selector skips a listed library whose file is not installed, nor its archive)
        per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + COLUMNS_FILE] = \
            columns_text(version, platform, columns, [row for *_rest, row in packed]).encode()
        # THE SHIPPED KEYS (audit changed-only, 2026-12-10, D3): `relocate` REWRITES every library it ships (patchelf
        # --set-rpath $ORIGIN on Linux whenever the built RUNPATH is not exactly $ORIGIN, which a build tree's never is:
        # host_math.py appends $ORIGIN to the pixi environment's path; install_name_tool + an ad-hoc codesign on macOS),
        # so the keys tools/ops/capi_build.sh wrote beside a built library name bytes no wheel carries, and a column run
        # over the unpacked wheels (the CPU column, the GPU gates) could never bind them: no unit was ever reused. Here,
        # after the last rewrite, each built library's keys are written again as SHIPPED KEYS (out/unit-keys/), naming
        # the shipped bytes, only when the chain holds: every file the build keyed still has its built sha256 in --libs
        # (the bytes relocated are the bytes keyed). The built digests are kept beside ("built_libraries", per unit
        # "built_library_sha256"), and "runtime" names the Mojo runtime and codec libraries shipped with the front (the
        # loaded runtime is an input of every lane: tools/release_changed.py compares it with the prior's).
        write_shipped_keys(libs, out, per_project, PROJECTS[platform])
        # the packed members leave their wheel and the archive takes their place (after the shipped keys, which name
        # each member's shipped bytes: the bytes the archive holds)
        for project, name, data, members, _row in packed:
            files = per_project[project][1]
            for m in members:
                del files[LIBDIR + "/" + m]
            files[LIBDIR + "/" + name] = data
        extras ={k: v for k, v in meta.get("optional-dependencies", {}).items()}
        script = CONSOLE_SCRIPTS

        def one(item):
            project, (role, files) = item
            requires = []
            if role in ("nvidia", "amd"):
                requires = ["mojolearn-core==" + version]
            elif role == "meta":
                requires = ["mojolearn-core==" + version, "mojolearn-nvidia==" + version, "mojolearn-amd==" + version]
            text = metadata(project, version, role, meta, requires, project_extras(role, version, extras))
            return write_wheel(out, project, version, tag, files, text, script if role in ("full", "core") else "")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(per_project))) as pool:
            wheels = list(pool.map(one, sorted(per_project.items())))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    sums = out / "SHA256SUMS"
    lines = {}
    if sums.is_file():
        for line in sums.read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                lines[n.strip()] = h
    for w in wheels:
        lines[w.name] = sha256_file(w)
    sums.write_text("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))
    for w in wheels:
        print("capi_wheel: %s %s (%d bytes)" % (lines[w.name], w.name, w.stat().st_size))
    return 0


# ---------------------------------------------------------------- audit

WHEEL_NAME = re.compile(r"^(?P<dist>[A-Za-z0-9_]+)-(?P<version>[^-]+)-py3-none-(?P<plat>[A-Za-z0-9_.]+)\.whl$")


def audit_one(path, version, require=()):
    """The problems of one wheel (a list of strings) and what it ships: (problems, info). `require`: the parts of
    tools/ops/package_parts.py the package step made, which the package's wheel must then hold."""
    problems = []
    m = WHEEL_NAME.match(path.name)
    if not m:
        return ["%s: not a py3-none-<platform> wheel name" % path.name], {}
    dist, wver, plat = m.group("dist"), m.group("version"), m.group("plat")
    project = dist.replace("_", "-")
    platform = "macos" if plat.startswith("macosx") else "linux" if "linux" in plat else None
    if platform == "macos":
        # derived at pack time (tools/ops/macos_floor.py): any macosx_<major>_<minor>_arm64 at or above the runtime floor
        why = macos_floor.tag_problem(plat)
        if why:
            problems.append("%s: platform tag %s" % (path.name, why))
    elif platform is None or plat != PLATFORM_TAG["linux"]:
        # (audit w521a: the audit took every tag of LINUX_TAGS, so an aarch64 Linux wheel, which no release builds or
        # verifies yet, would have passed the release's audit. `pack` on an Arm host still tags its wheel truthfully,
        # linux_tag; the audit admits the platform when a release builds it: PLATFORM_TAG)
        problems.append("%s: platform tag %s is not one this release writes (%s)" % (
            path.name, plat, ", ".join([PLATFORM_TAG["linux"], PLATFORM_TAG["macos"]])))
        platform = platform or "linux"
    if version and wver != version:
        problems.append("%s: version %s, the release is %s" % (path.name, wver, version))
    roles = {p: r for p, r, _t in PROJECTS[platform]}
    if project not in roles:
        problems.append("%s: project %s is not one of %s" % (path.name, project, ", ".join(roles)))
    role = roles.get(project, "?")
    info_dir = "%s-%s.dist-info/" % (dist, wver)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        data = {n: z.read(n) for n in names}
    # RECORD: every file once, hash and size; nothing outside it
    record = data.get(info_dir + "RECORD")
    if record is None:
        problems.append("%s: no RECORD" % path.name)
    else:
        listed = {}
        for row in record.decode().splitlines():
            if not row.strip():
                continue
            name, digest, size = row.rsplit(",", 2)
            if name in listed:
                problems.append("%s: RECORD lists %s twice" % (path.name, name))
            listed[name] = (digest, size)
        for n in names:
            if n.endswith("/"):
                continue
            if n not in listed:
                problems.append("%s: %s is not in RECORD" % (path.name, n))
            elif n != info_dir + "RECORD":
                digest, size = listed[n]
                if digest != record_hash(data[n]) or size != str(len(data[n])):
                    problems.append("%s: RECORD hash or size of %s does not match its bytes" % (path.name, n))
        for n in listed:
            if n not in data:
                problems.append("%s: RECORD lists %s, which the wheel does not hold" % (path.name, n))
    # the licence text of every library in it that is not ours (audit w986a)
    for lic in third_party_licenses(names):
        if data.get(info_dir + "licenses/" + lic.name) != lic.read_bytes():
            problems.append("%s: no licenses/%s, the licence of what it ships" % (path.name, lic.name))
    # METADATA and WHEEL
    meta = data.get(info_dir + "METADATA", b"").decode()
    head = dict(line.split(": ", 1) for line in meta.split("\n\n", 1)[0].splitlines() if ": " in line)
    if head.get("Name") != project or head.get("Version") != wver:
        problems.append("%s: METADATA says %s %s" % (path.name, head.get("Name"), head.get("Version")))
    if head.get("Requires-Python") != ">=3.10":
        problems.append("%s: Requires-Python %r" % (path.name, head.get("Requires-Python")))
    wheel = data.get(info_dir + "WHEEL", b"").decode()
    if "Root-Is-Purelib: false" not in wheel or ("Tag: py3-none-%s" % plat) not in wheel:
        problems.append("%s: WHEEL does not say Root-Is-Purelib false and Tag py3-none-%s" % (path.name, plat))
    requires = [line.split(": ", 1)[1] for line in meta.split("\n\n", 1)[0].splitlines()
                if line.startswith("Requires-Dist: ") and "extra ==" not in line]
    want = {"nvidia": ["mojolearn-core==" + wver], "amd": ["mojolearn-core==" + wver],
            "meta": ["mojolearn-core==" + wver, "mojolearn-nvidia==" + wver, "mojolearn-amd==" + wver]}.get(role, [])
    if sorted(requires) != sorted(want):
        problems.append("%s: Requires-Dist %s, expected %s" % (path.name, requires, want))
    # the extras: the package's own on the wheel that holds it, the same names forwarded by the file-free one
    heads = meta.split("\n\n", 1)[0].splitlines()
    given = {name: [] for name in (line.split(": ", 1)[1] for line in heads if line.startswith("Provides-Extra: "))}
    for line in heads:
        found = re.match(r'Requires-Dist: (.+); extra == "([^"]+)"$', line)
        if found:
            given.setdefault(found.group(2), []).append(found.group(1))
    stated = project_extras(role, wver, pyproject().get("optional-dependencies", {}))
    if given != stated:
        problems.append("%s: extras %s, expected %s" % (path.name, given, stated))
    # contents: the package and the libraries only; nothing of the old package
    # the package's own files: the adapter's modules (adapters/ included), its data files, the diagnostics module
    allowed = set(package_files())
    payload = [n for n in names if not n.startswith(info_dir) and not n.endswith("/")]
    if role == "meta" and payload:
        problems.append("%s: the file-free mojolearn carries %s" % (path.name, ", ".join(payload[:5])))
    libs = {}
    for n in payload:
        if OLD_PACKAGE.search(n):
            problems.append("%s: %s belongs to the old Python package" % (path.name, n))
        elif n.startswith(LIBDIR + "/"):
            libs[n[len(LIBDIR) + 1:]] = data[n]
        elif PP.beside_lib(n):
            continue   # (a part's file: PP.problems, below)
        elif n not in allowed:
            problems.append("%s: %s is not a file of the package (python_capi: the adapter's modules, %s, %s) nor a "
                            "library" % (path.name, n, ", ".join(PACKAGE_DATA), DIAGNOSTICS.name))
        elif role not in ("full", "core"):
            problems.append("%s: a vendor wheel carries the package file %s" % (path.name, n))
    # THE PACKED SETS (tools/ops/packed_sets.py): every archive read back and its members audited as the libraries they
    # are (every reader below sees the members; the archive itself is checked against columns.json by audit_set). An
    # archive of a vendor this platform has no target of, or in a wheel whose project does not carry that vendor's
    # targets, is refused, and so is a member that is no library of one of that vendor's sets.
    packs = {}
    for n in sorted(libs):
        m = PS.ARCHIVE_RE.match(n)
        if not m:
            continue
        vendor = m.group(1)
        sets = dict(PS.groups(platform)).get(vendor)
        if sets is None:
            problems.append("%s: %s is the archive of a vendor with no %s target (release_targets.py TARGETS)"
                            % (path.name, n, platform))
            sets = []
        targets = {p: t for p, _r, t in PROJECTS[platform]}.get(project, ())
        if any(t not in targets for t, _m in sets):
            problems.append("%s: %s holds the %s sets, which %s does not carry" % (path.name, n, vendor, project))
        try:
            members = PS.read_archive(libs[n])
        except ValueError as e:
            problems.append("%s: %s: %s" % (path.name, n, e))
            members = []
        wanted = {PS.set_name(t, mode) for t, mode in sets}
        for member, _data in members:
            if PS.set_of(member) not in wanted or not member.endswith(EXT[platform]):
                problems.append("%s: %s holds %s, which is no library of its sets" % (path.name, n, member))
            elif member in libs:
                problems.append("%s: %s holds %s, which the wheel also carries unpacked" % (path.name, n, member))
        packs[n] = {"sha256": sha256_bytes(libs[n]), "size": len(libs[n]),
                    "members": {member: (sha256_bytes(data), len(data)) for member, data in members},
                    "identities": {member: PS.CI.identity(data) for member, data in members}}
        del libs[n]
        libs.update(dict(members))
    problems += ["%s: %s" % (path.name, p) for p in PP.problems(role in ("full", "core"), {n: data[n] for n in payload},
                                                                wver, require)]
    if role in ("full", "core"):
        missing = allowed - set(payload)
        if missing:
            problems.append("%s: the package's %s missing" % (path.name, ", ".join(sorted(missing))))
        for select in (SELECT_LIB + EXT[platform], SELECT_PROGRAM):
            if select not in libs:
                problems.append("%s: no %s (the library choice, adapters/select/mojolearn_select.c)"
                                % (path.name, select))
        entry = data.get(info_dir + "entry_points.txt", b"").decode()
        if "mojolearn = mojolearn_diagnostics:main" not in entry:
            problems.append("%s: no console script mojolearn = mojolearn_diagnostics:main" % path.name)
        consts = data.get(IMPORT + "/_generated_constants.py", b"").decode()
        found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", consts, re.M)
        if not found or found.group(1) != wver:
            problems.append("%s: the adapter's __version__ is %s, the wheel %s"
                            % (path.name, found.group(1) if found else None, wver))
    size, limit = path.stat().st_size, file_limit(project)
    if size > limit:
        problems.append("%s: %d bytes, over PyPI's %d for %s" % (path.name, size, limit, project))
    return problems, {"project": project, "role": role, "platform": platform, "libs": libs, "packs": packs,
                      "columns": data.get(LIBDIR + "/columns.json"), "units": data.get(LIBDIR + "/" + UNITS_FILE),
                      "sha256": sha256_file(path), "size": size, "limit": limit}


#: THE SIZE WARNING (2026-12-16): a wheel at this share of its PyPI limit or more is named in the audit's output (a
#: warning, the audit still passes); over the limit it fails, as before
SIZE_WARN_SHARE = 0.90


def file_limit(project):
    """PyPI's per-file limit for `project` (packaging/pypi_limits.json, else the default)."""
    limit_default, limits = file_limits()
    return limits.get(project, limit_default)


def size_line(name, size, limit, project):
    """The audit's line of one wheel's size and its share of the limit: (text, level) with level "ok", "warn" (at
    SIZE_WARN_SHARE or more) or "over" (past the limit: also a problem of audit_one)."""
    share = size / limit if limit else float("inf")
    level = "over" if size > limit else "warn" if share >= SIZE_WARN_SHARE else "ok"
    text = "%s: %d bytes, %.1f%% of PyPI's %d for %s" % (name, size, 100.0 * share, limit, project)
    if level == "warn":
        text += " (WARNING: at %d%% of the limit or more)" % round(100 * SIZE_WARN_SHARE)
    elif level == "over":
        text += " (OVER the limit)"
    return text, level


#: target and mode of a shipped core library or split unit ("" target for the CPU column)
_TARGET_MODE = re.compile(r"_(metal|sm_[0-9]+|gfx[0-9a-f]+)_(identical|fast)\.(?:so|dylib)$")


def device_code_problems(shipped):
    """THE WHEEL-LEVEL RE-AUDIT OF IDENTICAL DEVICE CODE (audit of lane lost-mechanisms, item P7; the old wheel audit,
    bindings/portable_math/wheel.py, ran ptx_contract.audit_tree and cubin_contract.audit_tree on the packed bytes):
    a library built outside tools/ops/capi_build.sh / capi_split.py, or changed after them, is refused here. Every
    `identical` NVIDIA library and unit: no float op without a rounding modifier and no approximate instruction in its
    PTX (tools/ops/ptx_contract.py); the native ones (sm_89): nothing left for the driver to JIT
    (tools/ops/cubin_contract.py: a front or unit with no device code at all passes alone, and each native SET, the
    front and its units, must embed fatbins: cubin_contract.set_errors names a set with none). Byte reads only, no
    tool. The AMD and Metal audits need a disassembler and run where the libraries are built."""
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    import cubin_contract  # noqa: E402
    import ptx_contract  # noqa: E402
    problems, sets = [], {}
    for name, data in sorted(shipped.items()):
        if not (LIB_RE.match(name) or UNIT_RE.match(name)):
            continue
        m = _TARGET_MODE.search(name)
        if not m or not ptx_contract.pinned(m.group(1), m.group(2)):
            continue
        report = ptx_contract.audit_bytes(data)
        problems += ["wheel audit: " + e for e in ptx_contract.errors_of(name, report)]
        if cubin_contract.pinned(m.group(1), m.group(2)):
            row = cubin_contract.audit_bytes(data, m.group(1))
            problems += ["wheel audit: %s: %s" % (name, e) for e in row["errors"]]
            sets.setdefault("%s_%s" % (m.group(1), m.group(2)), {})[name] = row
    for set_name, rows in sorted(sets.items()):
        problems += ["wheel audit: " + e for e in cubin_contract.set_errors(rows, set_name)]
    return problems


def same_program_problems(shipped, recorded):
    """ONE VERIFICATION PER VENDOR, HELD BY THE BYTES (audit w521a, 2026-12-20; AGENTS.md "One verification per vendor,
    however many devices it supports"). The release verifies ONE NVIDIA library, the PTX one release_targets.py VERIFY
    names, and ships `identical` libraries of other NVIDIA targets that no verification runs. Each of them must be THE
    SAME DEVICE PROGRAM as the verified library, unit for unit (tools/ops/ptx_contract.py program_digest: the PTX
    modules compared with their `.version` and `.target` lines masked), or its bits are nobody's to promise:
      a PTX library (sm_75)       its device program is read HERE from its shipped bytes;
      a cubin library (sm_89)     its PTX is gone (tools/ops/cubin_contract.py wrote the pinned ptxas's machine code
                                  over it), so the program is the one its build read before that stage and recorded
                                  (`recorded`: {file: program} from units.json's rows and the fronts' records). A
                                  library with no record must hold no machine code at all, as its verified twin holds
                                  no PTX.
    `shipped`: {file name: bytes} of the libraries of one platform. Returns the refusals ([] when every unverified
    NVIDIA `identical` library is its verified twin's program, or when the verified library is not among `shipped`).
    A refusal means a kernel's code depends on the architecture it was compiled for: fix that in the source (a
    difference between two devices of one vendor is a bug to fix in code), or take the target's row out of
    tools/ops/release_targets.py. `fast` libraries are not compared: nothing promises their bits.
    AMD has one target and no text form to compare; a second AMD target needs its own proof before it is a row.
    PARALLEL: the libraries are hashed side by side on a thread pool (hashlib releases the interpreter lock)."""
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    import cubin_contract  # noqa: E402
    import ptx_contract  # noqa: E402
    by_target = {}   # target -> {"front" or the unit's name: file}, `identical` libraries only
    for name in shipped:
        tm = _TARGET_MODE.search(name)
        unit = UNIT_RE.match(name)
        if not tm or tm.group(2) != "identical" or not (unit or LIB_RE.match(name)):
            continue
        by_target.setdefault(tm.group(1), {})[unit.group(1) if unit else "front"] = name
    problems, jobs = [], []
    for vendor in RT.vendors():
        verified = RT.verify_target(vendor)
        if RT.device_code(verified) not in ("ptx", "cubin") or verified not in by_target:
            continue
        # (every other target of this vendor among the libraries: the list's, and one built by hand)
        for target in sorted(t for t in by_target if t != verified and RT.CODES.get(RT.device_code(t)) == vendor):
            for key, name in sorted(by_target[target].items()):
                twin = by_target[verified].get(key)
                if twin is not None:   # (a unit one front lacks is audit_set's refusal: every front holds every unit)
                    jobs.append((verified, twin, target, name))
    if not jobs:
        return problems
    read_here = sorted({n for v, twin, t, name in jobs for target, n in ((v, twin), (t, name))
                        if RT.device_code(target) == "ptx"})
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(read_here))) as pool:
        program = dict(zip(read_here, pool.map(lambda n: ptx_contract.program_digest(shipped[n]), read_here)))

    def program_of(target, name):
        """The device program of a library ("" with no kernel); None when it holds machine code of no recorded PTX."""
        if RT.device_code(target) == "ptx":
            return program[name]
        if name in recorded:
            return recorded[name] or ""
        return None if cubin_contract.fatbins(shipped[name]) else ""

    unrecorded = set()
    for verified, twin, target, name in jobs:
        want, got = program_of(verified, twin), program_of(target, name)
        unrecorded |= {n for n, p in ((twin, want), (name, got)) if p is None}
        if want is not None and got is not None and got != want:
            problems.append("same program: %s is not the device program of %s, the library the release verifies "
                            "(%s, verified %s): a kernel depends on the architecture it is compiled for; fix it in "
                            "the source or take %s out of tools/ops/release_targets.py"
                            % (name, twin, got or "no PTX", want or "no PTX", target))
    for name in sorted(unrecorded):
        problems.append("same program: %s has no record of the PTX its machine code was made from (units.json "
                        "\"program\", written by tools/ops/capi_split.py build): build it again, not from an "
                        "older store" % name)
    return problems


def pack_problems(platform, doc, packs, shipped):
    """THE PACKED SETS against columns.json (`doc`), across the wheels of one platform: every shipped archive (`packs`:
    {archive: {"sha256", "size", "members": {file: (sha256, size)}, "identities": {file: content identity}}} as
    audit_one read them) has its row under "packs" with its own sha256 and size and exactly its members, each with its
    sha256 and size (what the adapter checks every unpacked file against), its set and its content identity (what the
    release's carry keys bind a verification to: read here from the bytes, never taken from the row); the row's "sets"
    are exactly the sets of its members, each naming under "needs" only sets of the same archive, a fast set its
    target's identical set (the adapter unpacks a chosen set with what it needs); no row names an archive that is not
    shipped; a packed front's column row names its archive under "packed" and no other row does; and every GPU front
    that ships ships packed, never as a plain member (every GPU set is packed: packed_sets.py groups)."""
    problems = []
    rows = {p.get("archive"): p for p in doc.get("packs") or []}
    for name in sorted(set(rows) - set(packs)):
        problems.append("%s: columns.json lists the archive %s, which no audited wheel ships" % (platform, name))
    for name, got in sorted(packs.items()):
        row = rows.get(name)
        if row is None:
            problems.append("%s: %s is shipped but columns.json has no row for it under packs" % (platform, name))
            continue
        if row.get("sha256") != got["sha256"] or row.get("size") != got["size"]:
            problems.append("%s: columns.json sha256 or size of the archive %s is not its bytes" % (platform, name))
        listed = {m.get("file"): (m.get("sha256"), m.get("size")) for m in row.get("members") or []}
        if set(listed) != set(got["members"]):
            problems.append("%s: columns.json lists %s in %s, the archive holds %s"
                            % (platform, sorted(listed), name, sorted(got["members"])))
        for member in sorted(set(listed) & set(got["members"])):
            if listed[member] != got["members"][member]:
                problems.append("%s: columns.json sha256 or size of %s in %s is not its bytes" % (platform, member, name))
        # each member's set and content identity, and the row's sets (what the adapter unpacks together)
        member_sets = set()
        for m in row.get("members") or []:
            f = m.get("file")
            if f not in got["members"]:
                continue
            member_sets.add(PS.set_of(f))
            if m.get("set") != PS.set_of(f):
                problems.append("%s: columns.json says %s of %s is of the set %s" % (platform, f, name, m.get("set")))
            if "identities" in got and m.get("identity") != got["identities"].get(f):
                problems.append("%s: columns.json content identity of %s in %s is not that of its bytes" % (platform, f, name))
        set_rows = {s.get("set"): s for s in row.get("sets") or [] if isinstance(s, dict)}
        if set(set_rows) != member_sets:
            problems.append("%s: columns.json lists the sets %s of %s, its members are of %s"
                            % (platform, sorted(set_rows), name, sorted(str(s) for s in member_sets)))
        for s, set_row in sorted(set_rows.items()):
            needs = set_row.get("needs") or []
            if [n for n in needs if n not in set_rows or n == s]:
                problems.append("%s: the set %s of %s needs %s, which that archive does not hold" % (
                    platform, s, name, ", ".join(needs)))
            target, _sep, mode = str(s).rpartition("_")
            twin = PS.set_name(target, "identical")
            if mode == "fast" and twin in set_rows and twin not in needs:
                problems.append("%s: the fast set %s of %s does not name %s under needs (a fast library opens its "
                                "target's identical library beside it)" % (platform, s, name, twin))
    in_archive = {m: a for a, p in packs.items() for m in p["members"]}
    for col in doc.get("columns") or []:
        f = col.get("file")
        if in_archive.get(f) != col.get("packed"):
            problems.append("%s: the column %s says packed in %s, it ships %s" % (
                platform, f, col.get("packed") or "nothing", ("in " + in_archive[f]) if f in in_archive else "unpacked"))
    for vendor, sets in PS.groups(platform):
        for target, mode in sets:
            front = "libmojolearn_core" + PS.set_suffix(target, mode, EXT[platform])
            if front in shipped and front not in in_archive:
                problems.append("%s: %s ships unpacked; every GPU set is packed (packed_sets.py: %s)"
                                % (platform, front, PS.archive_name(vendor)))
            elif front in in_archive and in_archive[front] != PS.archive_name(vendor):
                problems.append("%s: %s ships in %s, its vendor's archive is %s"
                                % (platform, front, in_archive[front], PS.archive_name(vendor)))
    return problems


def metal_row_problems(platform, doc, shipped):
    """What the library choice reads of a Metal library (THE METAL RULE, adapters/select/mojolearn_select.c) is in its
    row and true: a minimum macOS, and the probe file, shipped and one of the Metal libraries' own payloads."""
    problems = []
    metal = [c for c in doc.get("columns") or [] if c.get("vendor") == "metal"]
    for col in metal:
        if not re.fullmatch(r"[0-9]+\.[0-9]+", col.get("minimum_macos") or ""):
            problems.append("%s: columns.json states no minimum macOS for %s" % (platform, col.get("file")))
        if col.get("probe") != macos_floor.PROBE_FILE:
            problems.append("%s: columns.json names no Metal probe for %s" % (platform, col.get("file")))
    probe = shipped.get(macos_floor.PROBE_FILE)
    if metal and probe is None:
        problems.append("%s: no %s (the Metal probe of the library choice)" % (platform, macos_floor.PROBE_FILE))
    elif probe is not None and not any(probe in data for n, data in shipped.items() if "_metal_" in n):
        problems.append("%s: %s is no payload of a shipped Metal library" % (platform, macos_floor.PROBE_FILE))
    return problems


def audit_set(infos, notes=None):
    """Across the wheels of one platform: every core library's bundle dependencies are shipped, no libpython, no
    absolute search path, and columns.json names exactly the core libraries shipped, with their bytes. `notes` (a list)
    gets one line per check a runtime library that ships as supplied is excused from (runtime_supplied.py)."""
    problems = []
    notes = [] if notes is None else notes
    as_supplied, changed = [], []   # the platforms whose wheels hold RS.MANIFEST, and those whose do not
    for platform in sorted({i["platform"] for i in infos}):
        group = [i for i in infos if i["platform"] == platform]
        shipped = {}
        for i in group:
            shipped.update(i["libs"])
        # the split library's units (lane split-build): each beside its front, and units.json naming exactly them
        units = {n for n in shipped if UNIT_RE.match(n)}
        for n in sorted(units):
            front = "libmojolearn_core" + UNIT_RE.match(n).group(2)
            if front not in shipped:
                problems.append("%s: the unit %s ships without its front %s" % (platform, n, front))
        # (lane reuse-probe, 2026-12-11: Linux ships the split library too) EVERY FRONT HOLDS EVERY UNIT: the map
        # (tools/ops/capi_units.json) gives every column the same units, and a front opens a unit only at its first use,
        # so a unit missing beside one front (or a single library packed beside split ones) would load, import and pass
        # a quick verify, and fail only when a user first reaches that family
        if units:
            by_front = {}
            for n in units:
                by_front.setdefault("libmojolearn_core" + UNIT_RE.match(n).group(2), set()).add(UNIT_RE.match(n).group(1))
            names = set().union(*by_front.values())
            for front in sorted(n for n in shipped if LIB_RE.match(n)):
                lacking = sorted(names - by_front.get(front, set()))
                if lacking:
                    problems.append("%s: the front %s ships without the units %s that the other fronts carry"
                                    % (platform, front, ", ".join(lacking[:6]) + (" ..." if len(lacking) > 6 else "")))
        unit_docs = [i["units"] for i in group if i.get("units")]
        if units or unit_docs:
            if len(unit_docs) != 1:
                problems.append("%s: %d units.json for %d units (one, in the package's wheel)"
                                % (platform, len(unit_docs), len(units)))
            else:
                listed_units = {r["file"]: r["sha256"] for r in json.loads(unit_docs[0]).get("units", [])}
                if set(listed_units) != units:
                    problems.append("%s: units.json lists %s, the wheels ship %s"
                                    % (platform, sorted(listed_units), sorted(units)))
                for n in units & set(listed_units):
                    if listed_units[n] != sha256_bytes(shipped[n]):
                        problems.append("%s: units.json sha256 of %s is not its bytes" % (platform, n))
        # THE RUNTIME LIBRARIES THAT SHIP AS SUPPLIED (none without a manifest): what they are excused from is in `notes`
        (as_supplied if RS.MANIFEST in shipped else changed).append(platform)
        supplied, found, said = RS.audit(shipped, built_here)
        problems += ["%s: %s" % (platform, p) for p in found]
        notes += said
        for name, data in sorted(shipped.items()):
            if name in ("columns.json", UNITS_FILE, macos_floor.PROBE_FILE, RS.MANIFEST):
                continue
            try:
                needed, paths = dependencies(platform, data)
            except ValueError as e:
                problems.append("%s: %s" % (name, e))
                continue
            for dep in needed:
                base = basename(platform, dep)
                if "python" in base.lower():
                    problems.append("%s links %s (the core holds no Python)" % (name, dep))
                elif classify(platform, dep) == "bundle" and base not in shipped:
                    problems.append("%s needs %s, which no audited %s wheel ships" % (name, dep, platform))
            for p in paths:
                if p.startswith("/") and name in supplied:
                    notes.append("search path: %s: as supplied: not required (it searches the absolute path %s)"
                                 % (name, p))
                elif p.startswith("/"):
                    problems.append("%s searches the absolute path %s" % (name, p))
        problems += device_code_problems(shipped)
        # THE OWNED HOST MATH, re-read from the packed bytes (the old wheel.py audit_tree; tools/ops/host_math.py
        # audit_shipped, the libraries read in a process pool): no identical library, unit, selector or bundled runtime
        # library imports a C99 math function or depends on libm, every (library: symbol) pair named; the shipped
        # libMojolearnMath exports what they import and imports nothing; `fast` libraries recorded, not refused
        sys.path.insert(0, str(ROOT / "tools" / "ops"))
        import host_math  # noqa: E402
        problems += ["wheel audit: host math: " + p for p in host_math.audit_shipped(
            {n: data for n, data in shipped.items() if n not in supplied} if supplied else shipped)]
        cores = {n for n in shipped if LIB_RE.match(n)}
        # THE MODES OF EACH GPU TARGET (MODES_OF): a front or unit of no release set is refused (an sm_89 `fast` library
        # is the sm_80 one's PTX: shipping it again cost 84 MB of the NVIDIA wheel)
        for n in sorted(n for n in shipped if LIB_RE.match(n) or UNIT_RE.match(n)):
            tm = _TARGET_MODE.search(n)
            if tm and (tm.group(1), tm.group(2)) not in release_libraries(platform):
                problems.append("%s: %s is no library of the release (%s %s is not built: MODES_OF)"
                                % (platform, n, tm.group(1), tm.group(2)))
        docs = [i["columns"] for i in group if i["columns"]]
        if len(docs) != 1:
            problems.append("%s: %d columns.json (one, in the package's wheel)" % (platform, len(docs)))
            continue
        doc = json.loads(docs[0])
        listed = {c["file"]: c["sha256"] for c in doc.get("columns", [])}
        if set(listed) != cores:
            problems.append("%s: columns.json lists %s, the wheels ship %s" % (platform, sorted(listed), sorted(cores)))
        for n in cores & set(listed):
            if listed[n] != sha256_bytes(shipped[n]):
                problems.append("%s: columns.json sha256 of %s is not its bytes" % (platform, n))
        problems += metal_row_problems(platform, doc, shipped)
        problems += pack_problems(platform, doc, {a: p for i in group for a, p in (i.get("packs") or {}).items()},
                                  shipped)
        # ONE VERIFICATION PER VENDOR, HELD BY THE BYTES (same_program_problems, audit w521a), read again from the
        # wheels: a PTX library's device program from its bytes, a cubin library's from the record that ships beside
        # it (a unit's row of units.json, a front's row of columns.json)
        recorded = {c["file"]: c["program"] for c in doc.get("columns", []) if "program" in c}
        for text in unit_docs:
            recorded.update({r["file"]: r["program"] for r in json.loads(text).get("units", []) if "program" in r})
        problems += ["%s: %s" % (platform, p) for p in same_program_problems(shipped, recorded)]
        roles ={i["role"] for i in group}
        want = {r for _p, r, _t in PROJECTS[platform]}
        if roles != want:
            problems.append("%s: audited %s, a release ships %s" % (platform, sorted(roles), sorted(want)))
    if as_supplied and changed:
        problems.append("the runtime libraries ship as supplied on %s and changed on %s: one release packs every platform "
                        "with one value of %s" % (", ".join(as_supplied), ", ".join(changed), RS.SWITCH))
    return problems


def audit(args):
    wheels = [Path(w).resolve() for w in args.wheels]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(wheels))) as pool:
        results = list(pool.map(lambda w: audit_one(w, args.version, getattr(args, "require", None) or ()), wheels))
    problems = [p for ps, _i in results for p in ps]
    infos = [i for _ps, i in results if i]
    notes = []
    problems += audit_set(infos, notes)
    # every wheel's size and its share of its PyPI limit, in the output and the JSON (THE SIZE WARNING)
    sizes = []
    for w, (_p, i) in zip(wheels, results):
        if "size" in i:
            text, level = size_line(w.name, i["size"], i["limit"], i["project"])
            sizes.append({"file": w.name, "size": i["size"], "limit": i["limit"],
                          "share": i["size"] / i["limit"] if i["limit"] else None,
                          "level": level, "text": text})
    # each packed set's archive: its size in the wheel and the size it unpacks to (THE PACKED SETS)
    packed = []
    for w, (_p, i) in zip(wheels, results):
        for name, p in sorted((i.get("packs") or {}).items()):
            unpacked = sum(size for _sha, size in p["members"].values())
            packed.append({"wheel": w.name, "archive": name, "size": p["size"], "unpacked_size": unpacked,
                           "members": len(p["members"]),
                           "text": "%s in %s: %d bytes packed, %d bytes unpacked (%d libraries)"
                                   % (name, w.name, p["size"], unpacked, len(p["members"]))})
    report = {"schema": "mojolearn.capi-wheel-audit.v1", "version": args.version,
              "wheels": [dict({"file": w.name, "sha256": i.get("sha256"), "project": i.get("project")},
                              **({"size": i["size"], "limit": i["limit"]} if "size" in i else {}))
                         for w, (_p, i) in zip(wheels, results)],
              "sizes": sizes, "warnings": [s["text"] for s in sizes if s["level"] == "warn"], "packed": packed,
              "problems": problems, "passed": not problems}
    if notes:   # only where runtime libraries ship as supplied
        report["as_supplied"] = notes
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for s in sizes:
        print("capi_wheel audit: size %s" % s["text"])
    for p in packed:
        print("capi_wheel audit: packed %s" % p["text"])
    for n in notes:
        print("capi_wheel audit: " + n)
    for p in problems:
        print("capi_wheel audit: " + p)
    print("capi_wheel audit: %s (%d wheels, %d problems, %d size warnings)"
          % ("PASS" if not problems else "FAIL", len(wheels), len(problems), len(report["warnings"])))
    return 0 if not problems else 1


# ---------------------------------------------------------------- smoke (installed wheels)

def clean_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR", "MOJOLEARN_LIB_NAME",
                        "MOJOLEARN_UNPACK_DIR", "PYTHONHOME", "VIRTUAL_ENV")}
    env["PYTHONNOUSERSITE"] = "1"
    return env


def venv(python, where, wheels_dir, requirement, index_url=None):
    subprocess.run([python, "-m", "venv", str(where)], check=True)
    py = where / "bin" / "python"
    cmd = [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir", requirement]
    if wheels_dir:
        cmd[5:5] = ["--no-index", "--find-links", str(wheels_dir)]
    if index_url:
        cmd[5:5] = ["--index-url", index_url]
    subprocess.run(cmd, check=True, env=clean_env())
    return py


IMPORT_PROBE = ("import json, mojolearn; "
                "print(json.dumps({'version': mojolearn.__version__, 'file': mojolearn.__file__, "
                "'column': mojolearn.column(), 'library': mojolearn._runtime.LIBRARY_NAME}, default=str))")


#: the core verify's exit codes (core/verify_documents.mojo): 0 VERIFIED, 1 MISMATCH (a lane DIFFERS from its recorded
#: reference or is UNSTABLE), 2 usage, 3 refused (a fast library), 4 cannot run (a lane REFUSED, or the run refused
#: whole), 5 NO REFERENCE (every lane that ran matched or has no recorded reference yet: OWED). Anything else is a
#: crash (a signal, an unhandled error).
VERIFY_EXIT_VERIFIED = 0
VERIFY_EXIT_NO_REFERENCE = 5


def verify_passed(rc):
    """Whether a `verify` exit code passes --verify-must-pass: VERIFIED, or NO REFERENCE (lanes OWED: no reference is
    recorded yet, and this run is the one they are recorded from: tools/ops/gen_verify_table.py --record; the verify
    gives NO REFERENCE only when nothing differed, was unstable or was refused). A DIFFERS against a recorded
    reference, an UNSTABLE or REFUSED lane, a refused run and a crash do not pass."""
    return rc in (VERIFY_EXIT_VERIFIED, VERIFY_EXIT_NO_REFERENCE)


def smoke_column(py, column, out, quick=True, verify=True):
    """One column of the installed package: import, then (verify) the core verify through `python -m mojolearn verify`.
    A `fast` column is imported only: `fast` is never compared against references (AGENTS.md part 4)."""
    env = clean_env()
    if column not in ("mojolearn_core", "auto"):
        env["MOJOLEARN_LIB_NAME"] = column
    cwd = out  # outside the checkout: the installed package, never python_capi/
    row = {"column": column}
    p = subprocess.run([str(py), "-c", IMPORT_PROBE], cwd=cwd, env=env, capture_output=True, text=True)
    row["import_rc"] = p.returncode
    (out / ("import-%s.log" % column)).write_text(p.stdout + p.stderr)
    if p.returncode == 0:
        row["imported"] = json.loads(p.stdout.strip().splitlines()[-1])
        if not str(row["imported"].get("file", "")).startswith(str(py.parent.parent)):
            row["import_rc"] = 99
            row["why"] = "imported %s, not the venv's package" % row["imported"].get("file")
    if row["import_rc"] != 0 or not verify:
        return row
    report = out / ("verify-%s.json" % column)
    cmd = [str(py), "-m", "mojolearn", "verify", "--json-out", str(report)] + (["--quick"] if quick else [])
    with open(out / ("verify-%s.log" % column), "w") as log:
        v = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    row["verify_rc"] = v.returncode
    row["verify_report"] = str(report) if report.is_file() else None
    return row


def smoke(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wheels = Path(args.wheels).resolve()
    py = venv(args.python, out / "venv", wheels, "mojolearn")
    columns = args.column or ([] if args.import_column else ["mojolearn_core"])
    imports = list(args.import_column)
    cpu = [c for c in columns if c == "mojolearn_core"]
    gpu = [(c, True) for c in columns if c != "mojolearn_core"] + [(c, False) for c in imports]

    def serial(cols):
        return [smoke_column(py, c, out, quick=not args.full, verify=v) for c, v in cols]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(cpu) + (1 if gpu else 0))) as pool:
        futures = [pool.submit(smoke_column, py, c, out, not args.full) for c in cpu]
        gpu_future = pool.submit(serial, gpu) if gpu else None
        rows = [f.result() for f in futures] + (gpu_future.result() if gpu_future else [])
    # THE LIBRARY CHOICE (adapters/select/mojolearn_select.c): with no MOJOLEARN_LIB_NAME the installed package loads
    # the library the rule picks for this machine; --expect-auto names it (the GPU box: its identical GPU library; a
    # CPU-only machine: mojolearn_core)
    if args.expect_auto:
        auto = smoke_column(py, "auto", out, verify=False)
        got = (auto.get("imported") or {}).get("library")
        if auto.get("import_rc") == 0 and got != args.expect_auto:
            auto["import_rc"] = 98
            auto["why"] = "the package chose %s with no MOJOLEARN_LIB_NAME, expected %s" % (got, args.expect_auto)
        rows.append(auto)
    # EVERY FAMILY UNIT OF THE INSTALLED SPLIT WHEEL OPENS (audit reuse-probe, 2026-12-11): the front opens a unit only
    # at its first use and the verify above opens only units that carry lanes (and --quick fewer), so a unit with no
    # lanes that is missing or does not load passes everything else. tools/ops/wheel_units_load.py, run by the venv's
    # `python -I` over the installed mojolearn/lib (one process per unit, side by side), the fronts of the columns
    # smoked here only; a single library passes.
    lib_dir = None
    for r in rows:
        f = (r.get("imported") or {}).get("file")
        if r.get("import_rc") == 0 and f:
            lib_dir = Path(f).parent / "lib"
            break
    units_row = {"column": "units-load"}
    if lib_dir is None or not lib_dir.is_dir():
        units_row.update(import_rc=97, why="no installed mojolearn/lib to open the units of (no column imported)")
    else:
        # only the fronts this smoke loads (a CPU box opens no GPU column's units)
        only = [a for c in list(columns) + list(imports) if c != "auto" for a in ("--front", c)]
        p = subprocess.run([str(py), "-I", str(ROOT / "tools" / "ops" / "wheel_units_load.py"), str(lib_dir)] + only,
                           cwd=out, env=clean_env(), capture_output=True, text=True)
        (out / "units-load.log").write_text(p.stdout + p.stderr)
        units_row["import_rc"] = p.returncode
        tail = (p.stdout.strip().splitlines() or [""])[-1]
        units_row["why"] = tail[:300]
    rows.append(units_row)
    # THE PACKED SETS OF THE INSTALLED WHEELS (tools/ops/packed_sets.py): `mojolearn unpack --check` (the console
    # script's module, by the venv's python) unpacks every packed set the install holds, as the adapter does at a first
    # use (a GPU column imported above already unpacked its own), and re-reads every unpacked file against its sha256: a
    # CPU box that loads no GPU library still reads every archive. Nothing packed: it says so and passes.
    p = subprocess.run([str(py), "-I", "-m", "mojolearn_diagnostics", "unpack", "--check"], cwd=out,
                       env=clean_env(), capture_output=True, text=True)
    (out / "unpack.log").write_text(p.stdout + p.stderr)
    rows.append({"column": "unpack", "import_rc": p.returncode,
                 "why": ((p.stdout + p.stderr).strip().splitlines() or [""])[-1][:300]})
    verified = set(columns)
    for r in rows:
        if "verify_rc" in r:
            r["verify_passed"] = verify_passed(r["verify_rc"])
    failed = [r for r in rows if r.get("import_rc") != 0
              or (r["column"] in verified and ((args.verify_must_pass and not verify_passed(r.get("verify_rc")))
                                               or r.get("verify_report") is None))]
    doc = {"schema": "mojolearn.capi-wheel-smoke.v1", "wheels": sorted(p.name for p in wheels.glob("*.whl")),
           "sha256": {p.name: sha256_file(p) for p in sorted(wheels.glob("*.whl"))}, "columns": rows,
           "verify_must_pass": bool(args.verify_must_pass), "passed": not failed}
    (out / "smoke.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    for r in rows:
        print("capi_wheel smoke: %s import rc=%s verify rc=%s %s" % (r["column"], r.get("import_rc"),
                                                                    r.get("verify_rc"), r.get("why", "")))
    print("capi_wheel smoke: %s (%d columns)" % ("PASS" if not failed else "FAIL", len(rows)))
    return 0 if not failed else 1


# ---------------------------------------------------------------- published (after a publish)

def published(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for line in Path(args.manifest).read_text().splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            expected[n.strip()] = h
    index = args.index_url or "https://pypi.org/simple"

    def fetch(name):
        m = WHEEL_NAME.match(name)
        dest = out / "download" / m.group("plat")
        dest.mkdir(parents=True, exist_ok=True)
        req = "%s==%s" % (m.group("dist").replace("_", "-"), m.group("version"))
        got = dest / name
        # THE INDEX LISTS A FILE SOME TIME AFTER ITS UPLOAD (lane w506, 2026-12-19: the 0.9.1 check ran seconds after
        # the last upload and read "sha256 None" for a package PyPI had not listed yet). A file that is not there yet
        # is asked for again, every 30 seconds for up to 20 minutes (PUBLISHED_WAIT_TRIES); a file that IS there is
        # hashed once and never asked for again, whatever its hash: other bytes are other bytes at once.
        import time
        tries = int(os.environ.get("PUBLISHED_WAIT_TRIES", "40"))
        for attempt in range(1, max(1, tries) + 1):
            p = subprocess.run([args.python, "-m", "pip", "download", "--disable-pip-version-check", "--no-deps",
                                "--no-cache-dir", "--only-binary", ":all:", "--platform", m.group("plat"),
                                "--index-url", index, "-d", str(dest), req], capture_output=True, text=True)
            # (only pip's own words for "the index does not list it" are waited on; any other failure is said at once)
            if got.is_file() or attempt == tries or not re.search(
                    r"No matching distribution found|Could not find a version that satisfies", p.stdout + p.stderr):
                break
            time.sleep(float(os.environ.get("PUBLISHED_WAIT_SECONDS", "30")))
        return {"file": name, "rc": p.returncode, "sha256": sha256_file(got) if got.is_file() else None,
                "expected": expected[name], "tries": attempt, "log": (p.stdout + p.stderr)[-2000:]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(expected))) as pool:
        rows = list(pool.map(fetch, sorted(expected)))
    bad = [r for r in rows if r["sha256"] != r["expected"]]
    install = {}
    if not bad:
        try:
            py = venv(args.python, out / "venv", None, "mojolearn==" + args.version, index_url=index)
            install = smoke_column(py, "mojolearn_core", out)
        except subprocess.CalledProcessError as e:
            install = {"error": str(e)}
    ok = not bad and install.get("import_rc") == 0 and install.get("verify_rc") == 0
    doc = {"schema": "mojolearn.capi-published-check.v1", "version": args.version, "index": index,
           "downloads": rows, "install": install, "passed": ok}
    (out / "published-report.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    for r in bad:
        print("capi_wheel published: %s sha256 %s, expected %s" % (r["file"], r["sha256"], r["expected"]))
    print("capi_wheel published: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def executable(name):
    """A shipped library or a program of lib/ (PROGRAMS; wheel members, and the native archive's,
    tools/ops/native_archive.py): written with mode 0755, every other file 0644."""
    return name.endswith((".so", ".dylib")) or ".so." in name or name.rsplit("/", 1)[-1] in PROGRAMS


# (the native archives and the Homebrew formula: tools/ops/native_archive.py, outside the verify key this file is in)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--platform", required=True, choices=sorted(PLATFORM_TAG))
    p.add_argument("--libs", required=True, help="the directory of the built core libraries (build/capi)")
    p.add_argument("--out", required=True)
    p.add_argument("--runtime-dir", default="", help="the Mojo runtime libraries (<pixi env>/lib)")
    p.add_argument("--modes", default="identical,fast")
    p.add_argument("--version", default="")
    p.add_argument("--patchelf", default="")
    p.add_argument("--part", action="append", default=[], metavar="NAME=PATH",
                   help="a part made for this pack (tools/ops/package_parts.py: %s); repeatable" % ", ".join(PP.NAMES))
    p.add_argument("--macos-floor", default=None,
                   help="macOS: the floor the wheel is tagged at (e.g. 15.0); a shipped library or Metal payload whose "
                        "minimum is above it refuses the pack (tools/ops/macos_floor.py)")
    a = sub.add_parser("audit")
    a.add_argument("wheels", nargs="+")
    a.add_argument("--version", default="")
    a.add_argument("--json", default="")
    a.add_argument("--require", action="append", default=[], choices=PP.NAMES,
                   help="a part the package step made: the package's wheel must hold it; repeatable")
    s = sub.add_parser("smoke")
    s.add_argument("--wheels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--column", action="append", default=[],
                   help="a core library name (mojolearn_core, mojolearn_core_<target>_<mode>) to import and verify; "
                        "repeatable")
    s.add_argument("--import-column", action="append", default=[],
                   help="a core library to import only (a fast column: never compared against references)")
    s.add_argument("--python", default=sys.executable)
    s.add_argument("--expect-auto", default="",
                   help="the library the package must load with no MOJOLEARN_LIB_NAME on this machine")
    s.add_argument("--full", action="store_true", help="verify every lane (default --quick)")
    s.add_argument("--verify-must-pass", action="store_true",
                   help="a verify that is not VERIFIED (0) or NO REFERENCE (5: lanes OWED, recorded from this run) "
                        "fails the smoke (the release); default: recorded only (a round)")
    q = sub.add_parser("published")
    q.add_argument("--version", required=True)
    q.add_argument("--manifest", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--python", default=sys.executable)
    q.add_argument("--index-url", default="")
    c = sub.add_parser("columns", help="(re)write DIR/columns.json from the core libraries DIR holds")
    c.add_argument("dir")
    c.add_argument("--version", default="")
    m = sub.add_parser("modes", help="the modes a release builds TARGET in (MODES_OF), comma-separated")
    m.add_argument("target", help="host, or a GPU target of the platform")
    m.add_argument("--platform", default="linux", choices=sorted(PLATFORM_TAG))
    args = ap.parse_args(argv)
    return {"pack": pack, "audit": audit, "smoke": smoke, "published": published,
            "columns": write_columns, "modes": print_modes}[args.cmd](args)


def print_modes(args):
    """`modes TARGET`: the modes the release builds TARGET in (tools/ops/capi_release_build_job.sh asks before it
    queues a library): identical for the CPU column, MODES_OF for a GPU target; an unknown target is refused."""
    if args.target == "host":
        print("identical")
        return 0
    if args.target not in GPU_TARGETS[args.platform]:
        print("capi_wheel: %s is no %s target of the release (host, %s: tools/ops/release_targets.py TARGETS)"
              % (args.target, args.platform, ", ".join(GPU_TARGETS[args.platform])), file=sys.stderr)
        return 2
    print(",".join(MODES_OF[args.target]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
                 mojolearn-nvidia   libmojolearn_core_sm_80_<mode>, libmojolearn_core_sm_89_<mode> (requires the core)
                 mojolearn-amd      libmojolearn_core_gfx942_<mode> (requires the core)
                 mojolearn          file-free: requires mojolearn-core, mojolearn-nvidia and mojolearn-amd
        (the same four PyPI projects and Trusted Publisher environments the old package used; `pip install mojolearn`
        installs every column, `pip install mojolearn-nvidia` the core and NVIDIA). Every library lands in
        mojolearn/lib/, where the adapter loads it (python_capi/mojolearn_capi/_runtime.py `_load`), with its runtime
        closure (the Mojo runtime libraries and, on Linux, the archive codecs the core opens by name), RUNPATH `$ORIGIN`
        (Linux, patchelf) or LC_RPATH `@loader_path` and install name `@rpath/<file>` (macOS, install_name_tool + an
        ad-hoc re-sign), and
        mojolearn/lib/columns.json naming each library's column. Writes SHA256SUMS beside the wheels.
        THE OWNED HOST MATH (tools/ops/host_math.py, switch MOJOLEARN_HOST_MATH_OWNED, default on): libMojolearnMath
        (built beside the libraries by capi_build.sh / capi_split.py) ships in the package's wheel, and every bundled
        Mojo runtime library has its libm imports renamed to it (stage OWNED HOST MATH; host_math.json beside the
        wheels records each rename); a runtime library left importing a C99 math function refuses the pack.
        The package's wheel also carries the adapter's subpackages (adapters/), its data (models/: the MNIST ONNX model
        and its notice, as origin/main shipped them), mojolearn_diagnostics.py beside the package with the console
        script `mojolearn = mojolearn_diagnostics:main`, and libmojolearn_select (adapters/select/mojolearn_select.c:
        which library the adapter loads, from columns.json and a device probe).
    capi_wheel.py columns DIR [--version V]
        (re)writes DIR/columns.json from the core libraries DIR holds, one column per line (capi_build.sh runs it).
    capi_wheel.py audit WHEEL... [--version V] [--json PATH]
        RECORD (every file once, its sha256 and size), METADATA (project, version, Requires-Python), WHEEL (tag,
        Root-Is-Purelib), the adapter's version, columns.json against lib/, every core library's dependencies closed
        within the audited wheels (system and GPU-driver libraries excepted; no libpython; no absolute RUNPATH), the
        PyPI file limit, NOTHING of the old package, and the owned host math (tools/ops/host_math.py audit_shipped: no
        identical library, unit, selector or bundled runtime library imports a C99 math function or depends on libm;
        the shipped libMojolearnMath exports what they import; `fast` libraries recorded, not refused). Pure Python:
        runs anywhere.
    capi_wheel.py smoke --wheels DIR --out DIR [--column NAME]... [--python PY] [--full] [--verify-must-pass]
        the INSTALLED wheels: a fresh venv, `pip install --no-index --find-links DIR mojolearn`, then per column
        (MOJOLEARN_LIB_NAME; default the CPU column) `import mojolearn` and `python -m mojolearn verify --quick
        --json-out` (the core verify through the adapter; lane verify-in-core owns what it runs), from a directory
        outside the checkout with no MOJOLEARN_LIB_DIR, PYTHONPATH or MOJOLEARN_RUNTIME_LIB_DIR. smoke.json per column.
        --verify-must-pass: verify exit 0 (VERIFIED) or 5 (NO REFERENCE: lanes OWED, recorded from this run) passes;
        a DIFFERS against a recorded reference, an UNSTABLE or REFUSED lane, a refused run or a crash fails.
    capi_wheel.py published --version V --manifest SHA256SUMS --out DIR [--index-url URL]
        after a publish: each wheel the manifest names downloaded by its own platform tag (no deps), sha256 equal to
        the manifest; then `pip install mojolearn==V` in a fresh venv, `import mojolearn`, `verify --quick` (CPU).
    capi_wheel.py archive --wheels DIR --out DIR
        THE NATIVE ARCHIVES (docs/release/HOMEBREW.md): every wheel of DIR that carries libraries, checked against
        DIR/SHA256SUMS and repackaged (never rebuilt) as <project>-<version>-<wheel tag>.tar.gz: the wheel's
        mojolearn/lib/ byte for byte under mojolearn-<version>/lib/, the commit's headers under include/ (the core
        archive), the licence, VERSION and SHA256SUMS; NATIVE-SHA256SUMS beside them. For C, C++, Rust, Go, Julia, R,
        Lean and Mojo users without Python, and the Homebrew formula's download.
    capi_wheel.py formula --native DIR... --url-base URL --out FILE [--platforms macos-arm64,linux-x86_64]
        the Homebrew formula (packaging/homebrew/mojolearn.rb.in filled with the version and each platform's core
        archive URL and sha256).

PARALLEL PLAN (AGENTS.md hard rules): the wheels of `pack` are independent units, written at once (one thread per
wheel, workers = min(wheels, cores)); `audit` reads every wheel at once the same way; `smoke` runs the CPU columns at
once (one process each, workers = min(columns, cores)) and the columns of one GPU one after another (they share the
device: running them together measures nothing and can exhaust its memory); `published` downloads every file at once;
`archive` writes the archive of every wheel at once (one thread per wheel); `formula` is one small file, serial by nature.
"""

import argparse
import base64
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "python_capi" / "mojolearn_capi"
PYPROJECT = ROOT / "python_capi" / "pyproject.toml"
README = ROOT / "README.md"
LICENSES = (ROOT / "LICENSE", ROOT / "NOTICE")
IMPORT = "mojolearn"
LIBDIR = IMPORT + "/lib"
# the diagnostics module (doctor / bug-report), a top-level module beside the package (it must run when the package
# cannot import), and the console script that runs it: origin/main's `mojolearn = "mojolearn_diagnostics:main"`
DIAGNOSTICS = ROOT / "python_capi" / "mojolearn_diagnostics.py"
CONSOLE_SCRIPTS = "[console_scripts]\nmojolearn = mojolearn_diagnostics:main\n"
# the package's data files shipped as origin/main shipped them (mojolearn/models/: the MNIST ONNX model and its
# notice); every other non-Python file of the tree is refused by the audit
PACKAGE_DATA = ("models/mnist-12-opset13.onnx", "models/MNIST-NOTICE.txt")
# THE LIBRARY CHOICE (adapters/select/mojolearn_select.c, the one place the rule lives): shipped beside the core
# libraries with the package, and the columns file it reads (one column per line, the selector reads it line-wise)
SELECT_SOURCE = ROOT / "adapters" / "select" / "mojolearn_select.c"
SELECT_LIB = "libmojolearn_select"
COLUMNS_FILE = "columns.json"

# the platform tags. Linux: the glibc of the build box's image (runpod/base ubuntu 22.04: glibc 2.35, the tag the old
# split wheels measured with auditwheel); macOS: DERIVED at pack time from the shipped libraries (tools/ops/macos_floor.py:
# the highest Mach-O minos, embedded metallib platform version and the Mojo runtime's 15.0; the old
# bindings/macos/compatibility.py rule, restored by the audit of lane lost-mechanisms, P3); the value below is only the
# runtime floor's form, the least a macOS wheel can say.
PLATFORM_TAG = {"linux": "manylinux_2_35_x86_64", "macos": "macosx_15_0_arm64"}
EXT = {"linux": ".so", "macos": ".dylib"}

# the core libraries (capi_build.sh names): the CPU column, and one per GPU target and mode
LIB_RE = re.compile(r"^libmojolearn_core(?:_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast))?\.(so|dylib)$")
# THE SPLIT LIBRARY'S FAMILY UNITS (lane split-build, 2026-12-08; core/split_unit.mojo, tools/ops/capi_split.py): a front
# library named as above loads libmojolearn_unit_<unit><suffix> from its own directory, <suffix> being the front's name
# after libmojolearn_core; the units ship beside their front in the front's wheel, never in columns.json (the selector
# chooses fronts only), and units.json lists them (unit, file, front, sha256 of the shipped bytes, what each serves)
UNIT_RE = re.compile(r"^libmojolearn_unit_([a-z]+)((?:_(?:metal|sm_[0-9]+|gfx[0-9]+)_(?:identical|fast))?\.(?:so|dylib))$")
UNITS_FILE = "units.json"


def units_of(libs, front_name):
    """The family units built beside the front library `front_name` in `libs` (an empty list: a single library)."""
    suffix = front_name[len("libmojolearn_core"):]
    return [p for p in sorted(libs.iterdir()) if UNIT_RE.match(p.name) and UNIT_RE.match(p.name).group(2) == suffix]
GPU_TARGETS = {"macos": ("metal",), "linux": ("sm_80", "sm_89", "gfx942")}
VENDOR_OF = {"metal": "metal", "sm_80": "cuda", "sm_89": "cuda", "gfx942": "hip"}

# the projects of each platform: (project, role, the targets whose libraries it carries). The four Linux projects and
# their Trusted Publisher environments are the old package's (pypi, pypi-core, pypi-nvidia, pypi-amd): the order of
# publication is core, then the vendors, then the file-free mojolearn.
PROJECTS = {
    "macos": (("mojolearn", "full", ("host", "metal")),),
    "linux": (("mojolearn-core", "core", ("host",)),
              ("mojolearn-nvidia", "nvidia", ("sm_80", "sm_89")),
              ("mojolearn-amd", "amd", ("gfx942",)),
              ("mojolearn", "meta", ())),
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
    """The adapter's own modules (the generated and the hand-written ones, subpackages included: adapters/): every .py
    under python_capi/mojolearn_capi."""
    return sorted(p for p in ADAPTER.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts)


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
    """One core library's columns.json row (the selector, adapters/select/mojolearn_select.c, reads these fields)."""
    m = LIB_RE.match(path.name)
    target = m.group(1) or "host"
    return {"library": path.name[3:].rsplit(".", 1)[0], "file": path.name, "project": project, "target": target,
            "vendor": "cpu" if target == "host" else VENDOR_OF.get(target, "metal" if target == "metal" else "?"),
            "numeric_mode": m.group(2) or "identical", "sha256": sha256_file(path)}


def columns_text(version, platform, rows):
    """columns.json: a JSON object whose columns are written ONE PER LINE (the C selector reads it line by line; keep
    each row on one line)."""
    rows = sorted(rows, key=lambda c: c["file"])
    lines = ['{"schema": "mojolearn.capi-columns.v1", "version": %s, "platform": %s, "columns": ['
             % (json.dumps(version), json.dumps(platform))]
    for i, r in enumerate(rows):
        lines.append(" " + json.dumps(r, sort_keys=True) + ("," if i + 1 < len(rows) else ""))
    lines.append("]}")
    return "\n".join(lines) + "\n"


def write_columns(args):
    """`columns DIR`: (re)write DIR/columns.json from the core libraries DIR holds (tools/ops/capi_build.sh runs it
    after each build, so a checkout's build/capi is chosen from by the same rule as an installed package)."""
    d = Path(args.dir).resolve()
    platform = "macos" if sys.platform == "darwin" else "linux"
    rows = [column_row(p) for p in sorted(d.iterdir()) if LIB_RE.match(p.name)]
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
        if target != "host" and target not in GPU_TARGETS[platform]:
            continue
        if mode not in modes:
            continue
        found.setdefault(target, []).append(p)
    missing = []
    if "host" not in found:
        missing.append("libmojolearn_core" + ext)
    for target in GPU_TARGETS[platform]:
        for mode in modes:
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
    whose signature no longer matches)."""
    shutil.copyfile(src, dst)
    data = dst.read_bytes()
    if platform == "linux":
        _needed, paths = elf_dynamic(data)
        if paths != ["$ORIGIN"]:
            if not tools.get("patchelf"):
                raise SystemExit("capi_wheel: %s has RUNPATH %s; --patchelf (pip install patchelf) sets $ORIGIN"
                                 % (src.name, ":".join(paths) or "(none)"))
            subprocess.run([tools["patchelf"], "--set-rpath", "$ORIGIN", str(dst)], check=True)
        return
    _dylibs, rpaths = macho_dynamic(data)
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
    # signature; arm64 refuses an image whose signature does not match). Linux libraries are not stripped here.
    subprocess.run(["strip", "-x", str(dst)], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", str(dst)], check=True)


#: the owned host math library (tools/ops/host_math.py HELPER), shipped in the package's wheel beside the libraries
HOST_MATH_HELPER = {"linux": "libMojolearnMath.so", "macos": "libMojolearnMath.dylib"}


def runtime_files(platform, runtime, stage, tools, hm_py, rows):
    """{arcname: bytes} of bundled runtime libraries ({basename: source path}): each copied into `stage` and relocated
    (one thread per library: patchelf / install_name_tool and codesign are separate processes), then STAGE "OWNED HOST
    MATH" over all of them at once (tools/ops/host_math.py pin, a process per library inside it; the old
    bindings/portable_math/stage.py ran on the wheel's runtime directory): their libm imports renamed to
    libMojolearnMath's, the rename recorded in `rows` (`hm_py`: the Python with LIEF; pack refuses the switch
    off). A runtime library left importing a C99 math function (a name tools/ops/host_math.py NAMES does not rename)
    refuses the pack, every (library: symbol) named."""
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
    return ("\n".join(lines) + "\n\n" + body).encode()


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
    base = projects[0][0]
    for project, (role, files) in per_project.items():
        names = []
        for arc, data in files.items():
            if not arc.startswith(LIBDIR + "/"):
                continue
            name = arc[len(LIBDIR) + 1:]
            shipped[name] = sha256_bytes(data)
            if not (LIB_RE.match(name) or UNIT_RE.match(name) or name.startswith(SELECT_LIB)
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
            new_units[u] = row
        out_doc["units"] = new_units
        mine = sorted(set(runtime_of.get(base, [])) | set(runtime_of.get(project_of.get(front, base), [])))
        out_doc["runtime"] = {name: shipped[name] for name in mine}
        out_doc["shipped_by"] = "tools/ops/capi_wheel.py pack"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / keys_path.name).write_text(json.dumps(out_doc, indent=1, sort_keys=True) + "\n")
        n += 1
    print("capi_wheel: %d shipped keys files -> %s" % (n, dest))
    return n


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
    tools = {"patchelf": args.patchelf or shutil.which("patchelf")}
    meta = pyproject()
    if meta["name"] != "mojolearn":
        raise SystemExit("capi_wheel: python_capi/pyproject.toml names %r, not mojolearn" % meta["name"])
    found = core_libraries(platform, libs, modes)
    tag = PLATFORM_TAG[platform]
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
    hm_py = host_math.lief_python()
    if not hm_py:
        raise SystemExit("capi_wheel: REFUSING: no Python with LIEF for the OWNED HOST MATH stage of the runtime "
                         "libraries (pixi install --locked -e pkg; or MOJOLEARN_HOST_MATH_PYTHON)")
    host_math_rows = []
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
        if (libs / UNITS_FILE).is_file():
            for row in json.loads((libs / UNITS_FILE).read_text()).get("units", []):
                built_units[row["file"]] = row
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
                files[LIBDIR + "/" + shipped_helper.name] = shipped_helper.read_bytes()
                files.update(runtime_files(platform, base, stage, tools, hm_py, host_math_rows))
            mine = [p for t in targets for p in roots.get(t, [])]
            if role not in ("full", "core") and mine:
                files.update(runtime_files(platform, closure(platform, mine, runtime_dir, already=set(base) | own),
                                           stage, tools, hm_py, host_math_rows))
            for p in mine:
                dst = stage / p.name
                relocate(platform, p, dst, tools)
                files[LIBDIR + "/" + p.name] = dst.read_bytes()
                if UNIT_RE.match(p.name):
                    # a split front's unit: beside its front, listed in units.json with its shipped bytes' digest
                    row = dict(built_units.get(p.name, {"unit": UNIT_RE.match(p.name).group(1), "file": p.name}))
                    row["sha256"] = sha256_bytes(files[LIBDIR + "/" + p.name])
                    row["project"] = project
                    unit_rows.append(row)
                    continue
                row = column_row(dst, project)   # the shipped (relocated) bytes' digest
                row["file"] = p.name
                columns.append(row)
            per_project[project] = (role, files)
        # the stage's record beside the wheels: each runtime library's renames, removed dependencies and audit row
        (out / "host_math.json").write_text(json.dumps(
            {"schema": "mojolearn.host-math.v1", "switch": "on", "helper": helper.name,
             "runtime_libraries": sorted(host_math_rows, key=lambda r: r.get("file", ""))},
            indent=1, sort_keys=True) + "\n")
        if unit_rows:
            # units.json, one unit per line (as columns.json), in the package's wheel beside columns.json
            per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + UNITS_FILE] = (
                '{"schema": "mojolearn.capi-units.v1", "version": %s, "units": [\n%s\n]}\n'
                % (json.dumps(version), ",\n".join(" " + json.dumps(r, sort_keys=True)
                                                   for r in sorted(unit_rows, key=lambda r: r["file"])))).encode()
        # columns.json: every core library of the platform, in the package's wheel (the vendor wheels' libraries are
        # listed there too: the selector skips a listed library whose file is not installed)
        per_project[PROJECTS[platform][0][0]][1][LIBDIR + "/" + COLUMNS_FILE] = \
            columns_text(version, platform, columns).encode()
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
        extras = {k: v for k, v in meta.get("optional-dependencies", {}).items()}
        script = CONSOLE_SCRIPTS

        def one(item):
            project, (role, files) = item
            requires = []
            if role in ("nvidia", "amd"):
                requires = ["mojolearn-core==" + version]
            elif role == "meta":
                requires = ["mojolearn-core==" + version, "mojolearn-nvidia==" + version, "mojolearn-amd==" + version]
            text = metadata(project, version, role, meta, requires, extras if role in ("full", "core") else {})
            return write_wheel(out, project, version, tag, files, text, script if role in ("full", "core") else "")

        if platform == "macos":
            # the macOS floor of these wheels, from every staged library's own metadata (one tag for the release's macOS
            # wheels: they install together)
            sys.path.insert(0, str(ROOT / "tools" / "ops"))
            import macos_floor  # noqa: E402
            staged = sorted(p for p in stage.iterdir() if p.suffix == EXT[platform])
            report = macos_floor.inspect(staged, getattr(args, "macos_floor", None))
            tag = report["tag"]
            (out / "macos_floor.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
            print("capi_wheel: macOS floor %s (required %s): %s" % (report["selected_floor"], report["required_floor"],
                                                                   tag))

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


def audit_one(path, version):
    """The problems of one wheel (a list of strings) and what it ships: (problems, info)."""
    problems = []
    m = WHEEL_NAME.match(path.name)
    if not m:
        return ["%s: not a py3-none-<platform> wheel name" % path.name], {}
    dist, wver, plat = m.group("dist"), m.group("version"), m.group("plat")
    project = dist.replace("_", "-")
    platform = "macos" if plat.startswith("macosx") else "linux" if "linux" in plat else None
    if platform == "macos":
        # derived at pack time (tools/ops/macos_floor.py): any macosx_<major>_<minor>_arm64 at or above the runtime floor
        sys.path.insert(0, str(ROOT / "tools" / "ops"))
        import macos_floor  # noqa: E402
        why = macos_floor.tag_problem(plat)
        if why:
            problems.append("%s: platform tag %s" % (path.name, why))
    elif platform is None or PLATFORM_TAG[platform] != plat:
        problems.append("%s: platform tag %s is not one this release writes (%s)" % (path.name, plat,
                                                                                    ", ".join(PLATFORM_TAG.values())))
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
        elif n not in allowed:
            problems.append("%s: %s is not a file of the package (python_capi: the adapter's modules, %s, %s) nor a "
                            "library" % (path.name, n, ", ".join(PACKAGE_DATA), DIAGNOSTICS.name))
        elif role not in ("full", "core"):
            problems.append("%s: a vendor wheel carries the package file %s" % (path.name, n))
    if role in ("full", "core"):
        missing = allowed - set(payload)
        if missing:
            problems.append("%s: the package's %s missing" % (path.name, ", ".join(sorted(missing))))
        if (SELECT_LIB + EXT[platform]) not in libs:
            problems.append("%s: no %s (the library choice, adapters/select/mojolearn_select.c)"
                            % (path.name, SELECT_LIB + EXT[platform]))
        entry = data.get(info_dir + "entry_points.txt", b"").decode()
        if "mojolearn = mojolearn_diagnostics:main" not in entry:
            problems.append("%s: no console script mojolearn = mojolearn_diagnostics:main" % path.name)
        consts = data.get(IMPORT + "/_generated_constants.py", b"").decode()
        found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", consts, re.M)
        if not found or found.group(1) != wver:
            problems.append("%s: the adapter's __version__ is %s, the wheel %s"
                            % (path.name, found.group(1) if found else None, wver))
    limit_default, limits = file_limits()
    limit = limits.get(project, limit_default)
    if path.stat().st_size > limit:
        problems.append("%s: %d bytes, over PyPI's %d for %s" % (path.name, path.stat().st_size, limit, project))
    return problems, {"project": project, "role": role, "platform": platform, "libs": libs,
                      "columns": data.get(LIBDIR + "/columns.json"), "units": data.get(LIBDIR + "/" + UNITS_FILE),
                      "sha256": sha256_file(path)}


#: target and mode of a shipped core library or split unit ("" target for the CPU column)
_TARGET_MODE = re.compile(r"_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast)\.(?:so|dylib)$")


def device_code_problems(shipped):
    """THE WHEEL-LEVEL RE-AUDIT OF IDENTICAL DEVICE CODE (audit of lane lost-mechanisms, item P7; the old wheel audit,
    bindings/portable_math/wheel.py, ran ptx_contract.audit_tree and cubin_contract.audit_tree on the packed bytes):
    a library built outside tools/ops/capi_build.sh / capi_split.py, or changed after them, is refused here. Every
    `identical` NVIDIA library and unit: no float op without a rounding modifier and no approximate instruction in its
    PTX (tools/ops/ptx_contract.py); the native ones (sm_89): nothing left for the driver to JIT
    (tools/ops/cubin_contract.py; a unit with no device code passes). Byte reads only, no tool. The AMD and Metal
    audits need a disassembler and run where the libraries are built."""
    sys.path.insert(0, str(ROOT / "tools" / "ops"))
    import cubin_contract  # noqa: E402
    import ptx_contract  # noqa: E402
    problems = []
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
            if not (UNIT_RE.match(name) and row["ptx_modules"] == 0 and row["fatbins"] == 0):
                problems += ["wheel audit: %s: %s" % (name, e) for e in row["errors"]]
    return problems


def audit_set(infos):
    """Across the wheels of one platform: every core library's bundle dependencies are shipped, no libpython, no
    absolute search path, and columns.json names exactly the core libraries shipped, with their bytes."""
    problems = []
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
        for name, data in sorted(shipped.items()):
            if name in ("columns.json", UNITS_FILE):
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
                if p.startswith("/"):
                    problems.append("%s searches the absolute path %s" % (name, p))
        problems += device_code_problems(shipped)
        # THE OWNED HOST MATH, re-read from the packed bytes (the old wheel.py audit_tree; tools/ops/host_math.py
        # audit_shipped, the libraries read in a process pool): no identical library, unit, selector or bundled runtime
        # library imports a C99 math function or depends on libm, every (library: symbol) pair named; the shipped
        # libMojolearnMath exports what they import and imports nothing; `fast` libraries recorded, not refused
        sys.path.insert(0, str(ROOT / "tools" / "ops"))
        import host_math  # noqa: E402
        problems += ["wheel audit: host math: " + p for p in host_math.audit_shipped(shipped)]
        cores = {n for n in shipped if LIB_RE.match(n)}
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
        roles = {i["role"] for i in group}
        want = {r for _p, r, _t in PROJECTS[platform]}
        if roles != want:
            problems.append("%s: audited %s, a release ships %s" % (platform, sorted(roles), sorted(want)))
    return problems


def audit(args):
    wheels = [Path(w).resolve() for w in args.wheels]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(wheels))) as pool:
        results = list(pool.map(lambda w: audit_one(w, args.version), wheels))
    problems = [p for ps, _i in results for p in ps]
    infos = [i for _ps, i in results if i]
    problems += audit_set(infos)
    report = {"schema": "mojolearn.capi-wheel-audit.v1", "version": args.version,
              "wheels": [{"file": w.name, "sha256": i.get("sha256"), "project": i.get("project")}
                         for w, (_p, i) in zip(wheels, results)],
              "problems": problems, "passed": not problems}
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for p in problems:
        print("capi_wheel audit: " + p)
    print("capi_wheel audit: %s (%d wheels, %d problems)" % ("PASS" if not problems else "FAIL", len(wheels),
                                                             len(problems)))
    return 0 if not problems else 1


# ---------------------------------------------------------------- smoke (installed wheels)

def clean_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR", "MOJOLEARN_LIB_NAME",
                        "PYTHONHOME", "VIRTUAL_ENV")}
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
        p = subprocess.run([args.python, "-m", "pip", "download", "--disable-pip-version-check", "--no-deps",
                            "--no-cache-dir", "--only-binary", ":all:", "--platform", m.group("plat"),
                            "--index-url", index, "-d", str(dest), req], capture_output=True, text=True)
        got = dest / name
        return {"file": name, "rc": p.returncode, "sha256": sha256_file(got) if got.is_file() else None,
                "expected": expected[name], "log": (p.stdout + p.stderr)[-2000:]}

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


# ---------------------------------------------------------------- archive (the native archive of each wheel)

#: the headers the core archive carries, from the checkout of the release's commit (the C interface and the generated
#: estimator and function headers that mojolearn_core.h documents beside it)
HEADERS = tuple(ROOT / "src" / "capi" / h for h in ("mojolearn_core.h", "mojolearn_estimators.h",
                                                     "mojolearn_functions.h"))
#: the manifest of the native archives beside them (sha256sum's format, as SHA256SUMS of the wheels)
NATIVE_SUMS = "NATIVE-SHA256SUMS"
#: the archive of each wheel that carries libraries: the core wheel's (Linux mojolearn-core, macOS mojolearn) is
#: `mojolearn`, with the headers; a vendor wheel's is its own, its libraries only, unpacked over the core archive
ARCHIVE_PROJECT = {"mojolearn_core": "mojolearn", "mojolearn": "mojolearn", "mojolearn_nvidia": "mojolearn-nvidia",
                   "mojolearn_amd": "mojolearn-amd"}
#: <project>-<version>-<the wheel's platform tag>.tar.gz: the tag says the platform and its floor (glibc, macOS)
NATIVE_NAME = re.compile(r"^(?P<project>mojolearn(?:-nvidia|-amd)?)-(?P<version>[^-]+)-"
                         r"(?P<tag>(?:manylinux|macosx)_[A-Za-z0-9_]+)\.tar\.gz$")
#: the time every archive member carries (the wheels' fixed 1980-01-01): the archive is a function of its inputs
ARCHIVE_TIME = 315532800


def executable(name):
    """A shipped library (wheel and archive members alike): written with mode 0755, every other file 0644."""
    return name.endswith((".so", ".dylib")) or ".so." in name


class _Hashing:
    """A reader that hashes what it hands on (tarfile reads the member's bytes once, through it)."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, n=-1):
        data = self.f.read(n)
        self.h.update(data)
        return data


def _member(name, size, mode, kind=tarfile.REGTYPE):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime, info.type = size, mode, ARCHIVE_TIME, kind
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def archive_one(wheel, out):
    """THE NATIVE ARCHIVE of one wheel: OUT/<project>-<version>-<tag>.tar.gz, or None for a wheel with no library (the
    Linux file-free mojolearn). Every file of the wheel's mojolearn/lib/ (the libraries, their family units, the runtime
    closure, libMojolearnMath, libmojolearn_select, columns.json, units.json) with the EXACT bytes the wheel holds, read
    from the wheel, under mojolearn-<version>/lib/; the wheel's licence files; VERSION; for the core archive the headers
    under include/; then SHA256SUMS (a vendor's: SHA256SUMS-<vendor>, so a vendor archive unpacked over the core one
    keeps both) naming every other member. Deterministic: sorted members, fixed time, owner and modes, gzip without a
    name or time. The libraries already look for what they load in their own directory (pack's `relocate`: RUNPATH
    $ORIGIN, LC_RPATH @loader_path and install name @rpath/<file> on macOS), so lib/ loads wherever it is moved;
    columns.json there lets the library choice (adapters/select/mojolearn_select.c) find the vendor libraries a vendor
    archive puts beside the core one, and skip the ones not unpacked."""
    m = WHEEL_NAME.match(wheel.name)
    if not m or m.group("dist") not in ARCHIVE_PROJECT:
        raise SystemExit("capi_wheel archive: %s is not a wheel of %s" % (wheel.name, ", ".join(sorted(ARCHIVE_PROJECT))))
    project, version = ARCHIVE_PROJECT[m.group("dist")], m.group("version")
    core = project == "mojolearn"
    with zipfile.ZipFile(wheel) as z:
        libs = sorted(n for n in z.namelist() if n.startswith(LIBDIR + "/") and not n.endswith("/"))
        if not libs:
            return None
        licences = sorted(n for n in z.namelist() if re.match(r"^[^/]+\.dist-info/licenses/[^/]+$", n))
        if not licences:
            raise SystemExit("capi_wheel archive: %s carries no licence (dist-info/licenses/)" % wheel.name)
        top = "mojolearn-%s" % version
        name = "%s-%s-%s.tar.gz" % (project, version, m.group("plat"))
        dest = out / name
        part = out / (name + ".part")
        sums = []
        with open(part, "wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz, \
                tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            dirs = {"lib"} | ({"include"} if core else set())
            dirs |= {str(Path("lib", n[len(LIBDIR) + 1:]).parent) for n in libs}
            tar.addfile(_member(top, 0, 0o755, tarfile.DIRTYPE))
            for d in sorted(dirs):
                tar.addfile(_member(top + "/" + d, 0, 0o755, tarfile.DIRTYPE))

            def add_bytes(rel, data, mode=0o644):
                tar.addfile(_member(top + "/" + rel, len(data), mode), io.BytesIO(data))
                sums.append((sha256_bytes(data), rel))

            if core:
                for h in HEADERS:
                    if not h.is_file():
                        raise SystemExit("capi_wheel archive: %s is missing" % h)
                    add_bytes("include/" + h.name, h.read_bytes())
            for n in libs:
                rel = "lib/" + n[len(LIBDIR) + 1:]
                with z.open(n) as f:
                    reader = _Hashing(f)
                    tar.addfile(_member(top + "/" + rel, z.getinfo(n).file_size, 0o755 if executable(n) else 0o644),
                                reader)
                sums.append((reader.h.hexdigest(), rel))
            for n in licences:
                add_bytes(n.rsplit("/", 1)[-1], z.read(n))
            add_bytes("VERSION", (version + "\n").encode())
            listing = "".join("%s  %s\n" % (h, rel) for h, rel in sorted(sums, key=lambda s: s[1])).encode()
            tar.addfile(_member(top + "/" + ("SHA256SUMS" if core else "SHA256SUMS-" + project.split("-", 1)[1]),
                                len(listing), 0o644), io.BytesIO(listing))
    os.replace(part, dest)
    return dest


def archive(args):
    """`archive --wheels DIR --out DIR`: the native archive of every wheel in DIR that carries libraries (archive_one),
    each checked first against DIR/SHA256SUMS (the bytes repackaged are the release's), and OUT/NATIVE-SHA256SUMS
    naming them. PARALLEL: one archive per wheel, at once (workers = min(wheels, cores)); gzip and the hashing run in C
    without the interpreter lock."""
    wheels_dir = Path(args.wheels).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wheels = sorted(wheels_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit("capi_wheel archive: no wheel in %s" % wheels_dir)
    sums = wheels_dir / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit("capi_wheel archive: no SHA256SUMS in %s (the archives repackage the release's wheels)"
                         % wheels_dir)
    listed = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            listed[n.strip()] = h

    def one(wheel):
        if listed.get(wheel.name) != sha256_file(wheel):
            raise SystemExit("capi_wheel archive: %s does not match %s" % (wheel, sums))
        return archive_one(wheel, out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers(len(wheels))) as pool:
        made = [p for p in pool.map(one, wheels) if p is not None]
    if not any(NATIVE_NAME.match(p.name).group("project") == "mojolearn" for p in made):
        raise SystemExit("capi_wheel archive: no core wheel (mojolearn-core, or mojolearn on macOS) in %s" % wheels_dir)
    (out / NATIVE_SUMS).write_text("".join("%s  %s\n" % (sha256_file(p), p.name) for p in sorted(made)))
    for p in sorted(made):
        print("capi_wheel archive: %s (%d bytes)" % (p.name, p.stat().st_size))
    return 0


# ---------------------------------------------------------------- formula (the Homebrew formula of the core archives)

FORMULA_TEMPLATE = ROOT / "packaging" / "homebrew" / "mojolearn.rb.in"
#: the platforms the formula serves: its name in the template's `# @begin <name>` blocks, from the archive's tag
FORMULA_PLATFORMS = {"macos-arm64": re.compile(r"^macosx_(\d+)_(\d+)_arm64$"),
                     "linux-x86_64": re.compile(r"^manylinux_\d+_\d+_x86_64$")}
#: Homebrew's name of each macOS major release, for `depends_on macos:` (the macOS floor of the archive's tag)
MACOS_NAMES = {11: "big_sur", 12: "monterey", 13: "ventura", 14: "sonoma", 15: "sequoia", 26: "tahoe"}


def formula_text(template, version, archives, url_base, platforms):
    """The formula from TEMPLATE: @VERSION@, and per platform of PLATFORMS its core archive's URL (URL_BASE/<file>) and
    sha256 (ARCHIVES {platform: (file, sha256, tag)}), @MACOS_FLOOR@ Homebrew's name of the macOS archive's floor; the
    `# @begin <platform>` ... `# @end <platform>` block of a platform not in PLATFORMS is dropped (the install check's
    local formula serves the machine's own platform only). Refused: a platform asked with no archive, an unknown macOS
    floor, a placeholder left."""
    lines, keep, block = [], True, None
    for line in template.splitlines(keepends=True):
        b = re.match(r"^\s*# @(begin|end) (\S+)\s*$", line)
        if b:
            if b.group(2) not in FORMULA_PLATFORMS:
                raise SystemExit("capi_wheel formula: %s names an unknown platform %s" % (FORMULA_TEMPLATE, b.group(2)))
            block = b.group(2) if b.group(1) == "begin" else None
            keep = block is None or block in platforms
            continue
        if keep:
            lines.append(line)
    text = "".join(lines).replace("@VERSION@", version)
    for plat in platforms:
        if plat not in archives:
            raise SystemExit("capi_wheel formula: no core archive for %s (the archives: %s)"
                             % (plat, ", ".join(sorted(archives)) or "none"))
        name, digest, tag = archives[plat]
        key = plat.upper().replace("-", "_")
        text = text.replace("@%s_URL@" % key, url_base.rstrip("/") + "/" + name).replace("@%s_SHA256@" % key, digest)
        if plat == "macos-arm64":
            major = int(FORMULA_PLATFORMS[plat].match(tag).group(1))
            if major not in MACOS_NAMES:
                raise SystemExit("capi_wheel formula: macOS %d (the archive's floor, %s) has no Homebrew name here "
                                 "(MACOS_NAMES)" % (major, tag))
            text = text.replace("@MACOS_FLOOR@", MACOS_NAMES[major])
    left = sorted(set(re.findall(r"@[A-Z][A-Z0-9_]*@", text)))
    if left:
        raise SystemExit("capi_wheel formula: placeholders left in the formula: %s" % ", ".join(left))
    return text


def formula(args):
    """`formula --native DIR... --url-base URL --out FILE [--platforms a,b]`: the Homebrew formula of the core archives
    named in each DIR/NATIVE-SHA256SUMS (formula_text over packaging/homebrew/mojolearn.rb.in), every archive checked
    against its line first. The release writes it with the candidate's download URL (tools/release_capi.py candidate;
    docs/release/HOMEBREW.md); the install check with a file:// URL to the archive it installs."""
    archives, versions = {}, set()
    for d in args.native:
        d = Path(d).resolve()
        sums = d / NATIVE_SUMS
        if not sums.is_file():
            raise SystemExit("capi_wheel formula: no %s in %s" % (NATIVE_SUMS, d))
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            h, n = line.split(None, 1)
            n = n.strip()
            m = NATIVE_NAME.match(n)
            if not m or m.group("project") != "mojolearn":
                continue
            if not (d / n).is_file() or sha256_file(d / n) != h:
                raise SystemExit("capi_wheel formula: %s does not match %s" % (d / n, sums))
            plat = next((p for p, rx in FORMULA_PLATFORMS.items() if rx.match(m.group("tag"))), None)
            if plat is None:
                continue
            if plat in archives:
                raise SystemExit("capi_wheel formula: two core archives for %s (%s, %s)" % (plat, archives[plat][0], n))
            archives[plat] = (n, h, m.group("tag"))
            versions.add(m.group("version"))
    if len(versions) != 1:
        raise SystemExit("capi_wheel formula: the core archives carry %s, not one version"
                         % (", ".join(sorted(versions)) or "no version"))
    platforms = [p for p in args.platforms.split(",") if p]
    if not platforms or set(platforms) - set(FORMULA_PLATFORMS):
        raise SystemExit("capi_wheel formula: --platforms is a comma list of %s" % ", ".join(FORMULA_PLATFORMS))
    text = formula_text(FORMULA_TEMPLATE.read_text(), versions.pop(), archives, args.url_base, platforms)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print("capi_wheel formula: %s (%s)" % (out, ", ".join("%s %s" % (p, archives[p][0]) for p in platforms)))
    return 0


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
    a = sub.add_parser("audit")
    a.add_argument("wheels", nargs="+")
    a.add_argument("--version", default="")
    a.add_argument("--json", default="")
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
    n = sub.add_parser("archive", help="the native archive of every wheel of DIR that carries libraries")
    n.add_argument("--wheels", required=True, help="the wheels and their SHA256SUMS (pack's --out)")
    n.add_argument("--out", required=True)
    f = sub.add_parser("formula", help="the Homebrew formula of the core archives")
    f.add_argument("--native", action="append", required=True, help="a directory of archives and NATIVE-SHA256SUMS; "
                                                                    "repeatable (one per platform)")
    f.add_argument("--url-base", required=True, help="where the archives are downloaded from (the file name is added)")
    f.add_argument("--out", required=True)
    f.add_argument("--platforms", default=",".join(FORMULA_PLATFORMS))
    args = ap.parse_args(argv)
    return {"pack": pack, "audit": audit, "smoke": smoke, "published": published,
            "columns": write_columns, "archive": archive, "formula": formula}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE ARCHIVES AND THE HOMEBREW FORMULA (2026-12-15; docs/release/HOMEBREW.md): the release's library files,
repackaged from its wheels (never rebuilt), for C, C++, Rust, Go, Julia, R, Lean 4 and Mojo users without Python, and
the Homebrew formula that installs them.

    native_archive.py archive --wheels DIR --out DIR [--mojo-package FILE]
        every wheel of DIR that carries libraries, checked against DIR/SHA256SUMS and repackaged as
        <project>-<version>-<wheel tag>.tar.gz: the wheel's mojolearn/lib/ byte for byte under mojolearn-<version>/lib/
        (the libraries, columns.json and the selector, libmojolearn_select with its program mojolearn_select; a packed
        set's archive, tools/ops/packed_sets.py, as its members: the other languages get plain libraries), the
        licence, VERSION and SHA256SUMS; the core archive also carries the commit's headers under include/ (the C
        headers, and the C++ adapter's headers under include/mojolearn/), the C++ adapter's CMake package under
        lib/cmake/mojolearn/ (cpp/cmake/: find_package(mojolearn), the imported target mojolearn::cpp) and, given
        --mojo-package, the Mojo API's precompiled package at lib/mojo/mojo_api.mojoc; NATIVE-SHA256SUMS beside them.
    native_archive.py mojo --out DIR [--mojo MOJO]
        the Mojo API (src/mojo_api: its modules, not its tests/ and install_check/ programs) precompiled by the pinned
        toolchain (`mojo precompile`, through pixi of this checkout unless --mojo names a compiler) into
        DIR/mojo_api.mojoc, the file `archive --mojo-package` takes; a Mojo program then builds with
        `-I <the archive's lib/mojo>` and no checkout (src/mojo_api/LINKING.md).
    native_archive.py formula --native DIR... --url-base URL --out FILE [--platforms macos-arm64,linux-x86_64]
        the Homebrew formula (packaging/homebrew/mojolearn.rb.in filled with the version and each platform's core
        archive URL and sha256).
    native_archive.py r --native DIR... --url-base URL [--out FILE]
        the R package's record of the archives (r/mojolearn/R/native_archives.R: the file and sha256 of each platform's
        core and vendor archive), which install_mojolearn() checks a download against (docs/release/R.md).

WHY A FILE OF ITS OWN: tools/ops/capi_wheel.py is an input of every verify key (tools/ops/capi_split.py KEY_BUILD:
its `relocate` rewrites every shipped library). The archive and the formula change no shipped byte, so they live here,
outside that key: an edit of the formula or of the archive layout re-verifies nothing. The install rows that use them
key this file (tools/ops/verdict_table.py INSTALL_TOOL). The wheel helpers (the wheel name, the library directory, the
file modes, the hashes) are read from capi_wheel.py, never copied.

PARALLEL PLAN (AGENTS.md hard rules): `archive` writes the archive of every wheel at once (one thread per wheel,
workers = min(wheels, cores); gzip and the hashing run in C without the interpreter lock); `formula` is one small
file, serial by nature; `mojo` is one compile of one package by the toolchain (serial by nature: one `mojo
precompile` of one directory; the release job runs it once, after its library builds, on the box it already has).
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capi_wheel as CW  # noqa: E402  (the wheel name, the library directory, the modes and the hashes: one source)

ROOT = CW.ROOT

# ---------------------------------------------------------------- archive (the native archive of each wheel)

#: the headers the core archive carries, from the checkout of the release's commit (the C interface and the generated
#: estimator and function headers that mojolearn_core.h documents beside it)
HEADERS = tuple(ROOT / "src" / "capi" / h for h in ("mojolearn_core.h", "mojolearn_estimators.h",
                                                     "mojolearn_functions.h"))
#: THE C++ ADAPTER WITHOUT A CHECKOUT (2026-12-15): it is header-only (cpp/include/mojolearn/: the runtime header and the
#: generated ones; no source of its own to compile), so the core archive carries those headers under include/mojolearn/
#: beside the C headers, and its CMake package under lib/cmake/mojolearn/: the config and the target body it shares with
#: cpp/CMakeLists.txt (one body: cpp/cmake/mojolearn_target.cmake), and the version file written from its template.
#: `find_package(mojolearn)` with CMAKE_PREFIX_PATH at the unpacked archive (or Homebrew's keg) then gives mojolearn::cpp
CPP_HEADER_DIR = ROOT / "cpp" / "include" / "mojolearn"
CPP_CMAKE_DIR = ROOT / "cpp" / "cmake"
CPP_CMAKE_FILES = ("mojolearnConfig.cmake", "mojolearn_target.cmake")
CPP_CMAKE_VERSION = "mojolearnConfigVersion.cmake"
CPP_CMAKE_PLACE = "lib/cmake/mojolearn"
#: THE MOJO API WITHOUT A CHECKOUT (2026-12-15): src/mojo_api precompiled (`mojo precompile`, Mojo 1.2.0: the form
#: pixi's build-pkg task uses; non-elaborated code, so the program that imports it is
#: compiled for its own target, by the same Mojo version) into the core archive at lib/mojo/<MOJO_PACKAGE>; a program
#: imports it as from the checkout (`from mojo_api.estimators_generated import KMeans`) with `-I <prefix>/lib/mojo`
MOJO_API = ROOT / "src" / "mojo_api"
MOJO_PACKAGE = "mojo_api.mojoc"
MOJO_PLACE = "lib/mojo"
#: the package's __init__.mojo, written into the stage only (the checkout imports src/mojo_api without one)
MOJO_INIT = ("# SPDX-License-Identifier: Apache-2.0\n"
             "# The Mojo API of Mojolearn (src/mojo_api), precompiled for the release's native archive by\n"
             "# tools/ops/native_archive.py mojo: an adapter over the exported C functions of libmojolearn_core.\n")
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


def cpp_files(version):
    """[(member path under the archive's top directory, bytes)] of the C++ adapter the core archive carries: its headers
    under include/mojolearn/ and its CMake package under lib/cmake/mojolearn/ (the version file from its template),
    refused by name when one is missing (a checkout whose C++ headers are not generated)."""
    headers = sorted(CPP_HEADER_DIR.glob("*.hpp"))
    if not any(h.name == "mojolearn.hpp" for h in headers):
        raise SystemExit("native_archive archive: no C++ headers in %s (python3 tools/ops/gen_adapters.py --lang cpp)"
                         % CPP_HEADER_DIR)
    files = [("include/mojolearn/" + h.name, h.read_bytes()) for h in headers]
    for name in CPP_CMAKE_FILES:
        if not (CPP_CMAKE_DIR / name).is_file():
            raise SystemExit("native_archive archive: %s is missing" % (CPP_CMAKE_DIR / name))
        files.append((CPP_CMAKE_PLACE + "/" + name, (CPP_CMAKE_DIR / name).read_bytes()))
    template = CPP_CMAKE_DIR / (CPP_CMAKE_VERSION + ".in")
    if not template.is_file():
        raise SystemExit("native_archive archive: %s is missing" % template)
    text = template.read_text()
    if "@VERSION@" not in text:
        raise SystemExit("native_archive archive: %s has no @VERSION@" % template)
    files.append((CPP_CMAKE_PLACE + "/" + CPP_CMAKE_VERSION, text.replace("@VERSION@", version).encode()))
    return files


def archive_one(wheel, out, mojo_package=None):
    """THE NATIVE ARCHIVE of one wheel: OUT/<project>-<version>-<tag>.tar.gz, or None for a wheel with no library (the
    Linux file-free mojolearn). Every file of the wheel's mojolearn/lib/ (the libraries, their family units, the runtime
    closure, libMojolearnMath, libmojolearn_select and its program mojolearn_select, columns.json, units.json) with the
    EXACT bytes the wheel holds, read from the wheel, under mojolearn-<version>/lib/; the wheel's licence files;
    VERSION; for the core archive the C headers under include/, the C++ adapter (cpp_files: its headers under
    include/mojolearn/, its CMake package under lib/cmake/mojolearn/) and the Mojo package (MOJO_PACKAGE, when given)
    under lib/mojo/; then SHA256SUMS (a vendor's: SHA256SUMS-<vendor>, so a vendor archive unpacked over the core
    one keeps both) naming every other member. Deterministic: members in a fixed order, fixed time, owner and modes,
    gzip without a name or time. The libraries already look for what they load in their own directory (capi_wheel.py
    pack's `relocate`: RUNPATH $ORIGIN, LC_RPATH @loader_path and install name @rpath/<file> on macOS), so lib/ loads
    wherever it is moved; columns.json there lets the library choice (adapters/select/mojolearn_select.c) find the
    vendor libraries a vendor archive puts beside the core one, and skip the ones not unpacked: the adapters that link
    when they are built run lib/mojolearn_select, so unpacking the NVIDIA or AMD archive into the same directory is all
    a GPU needs."""
    m = CW.WHEEL_NAME.match(wheel.name)
    if not m or m.group("dist") not in ARCHIVE_PROJECT:
        raise SystemExit("native_archive archive: %s is not a wheel of %s"
                         % (wheel.name, ", ".join(sorted(ARCHIVE_PROJECT))))
    project, version = ARCHIVE_PROJECT[m.group("dist")], m.group("version")
    core = project == "mojolearn"
    with zipfile.ZipFile(wheel) as z:
        libs = sorted(n for n in z.namelist() if n.startswith(CW.LIBDIR + "/") and not n.endswith("/"))
        if not libs:
            return None
        licences = sorted(n for n in z.namelist() if re.match(r"^[^/]+\.dist-info/licenses/[^/]+$", n))
        if not licences:
            raise SystemExit("native_archive archive: %s carries no licence (dist-info/licenses/)" % wheel.name)
        top = "mojolearn-%s" % version
        name = "%s-%s-%s.tar.gz" % (project, version, m.group("plat"))
        dest = out / name
        part = out / (name + ".part")
        sums = []
        extra = []   # the core archive's files from the commit (the C++ adapter) and the Mojo package: (member, bytes)
        if core:
            extra = cpp_files(version)
            if mojo_package is not None:
                extra.append((MOJO_PLACE + "/" + MOJO_PACKAGE, Path(mojo_package).read_bytes()))
        with open(part, "wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz, \
                tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            dirs = {"lib"} | ({"include"} if core else set())
            dirs |= {str(Path("lib", n[len(CW.LIBDIR) + 1:]).parent) for n in libs}
            for rel, _data in extra:   # every directory of an extra member, its parents included
                dirs |= {str(p) for p in Path(rel).parents if str(p) != "."}
            tar.addfile(_member(top, 0, 0o755, tarfile.DIRTYPE))
            for d in sorted(dirs):
                tar.addfile(_member(top + "/" + d, 0, 0o755, tarfile.DIRTYPE))

            def add_bytes(rel, data, mode=0o644):
                tar.addfile(_member(top + "/" + rel, len(data), mode), io.BytesIO(data))
                sums.append((CW.sha256_bytes(data), rel))

            if core:
                for h in HEADERS:
                    if not h.is_file():
                        raise SystemExit("native_archive archive: %s is missing" % h)
                    add_bytes("include/" + h.name, h.read_bytes())
                for rel, data in extra:
                    add_bytes(rel, data)
            for n in libs:
                rel = "lib/" + n[len(CW.LIBDIR) + 1:]
                if CW.PS.ARCHIVE_RE.match(n.rsplit("/", 1)[-1]):
                    # a PACKED SET (tools/ops/packed_sets.py): the other languages get plain libraries, the archive's
                    # members with the bytes it holds (the bytes columns.json names), each a member of its own
                    try:
                        members = CW.PS.read_archive(z.read(n))
                    except ValueError as e:
                        raise SystemExit("native_archive archive: %s in %s: %s" % (n, wheel.name, e))
                    for member, data in members:
                        add_bytes("lib/" + member, data, 0o755)
                    continue
                with z.open(n) as f:
                    reader = _Hashing(f)
                    tar.addfile(_member(top + "/" + rel, z.getinfo(n).file_size,
                                        0o755 if CW.executable(n) else 0o644), reader)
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
    """`archive --wheels DIR --out DIR [--mojo-package FILE]`: the native archive of every wheel in DIR that carries
    libraries (archive_one; the Mojo package, when given, in the core archive), each checked first against
    DIR/SHA256SUMS (the bytes repackaged are the release's), and OUT/NATIVE-SHA256SUMS naming them. PARALLEL: one
    archive per wheel, at once (workers = min(wheels, cores))."""
    wheels_dir = Path(args.wheels).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wheels = sorted(wheels_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit("native_archive archive: no wheel in %s" % wheels_dir)
    sums = wheels_dir / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit("native_archive archive: no SHA256SUMS in %s (the archives repackage the release's wheels)"
                         % wheels_dir)
    listed = {}
    for line in sums.read_text().splitlines():
        if line.strip():
            h, n = line.split(None, 1)
            listed[n.strip()] = h

    mojo_package = Path(args.mojo_package).resolve() if args.mojo_package else None
    if mojo_package is not None and (mojo_package.name != MOJO_PACKAGE or not mojo_package.is_file()):
        raise SystemExit("native_archive archive: --mojo-package is the file %s that `native_archive.py mojo` writes, "
                         "not %s" % (MOJO_PACKAGE, mojo_package))

    def one(wheel):
        if listed.get(wheel.name) != CW.sha256_file(wheel):
            raise SystemExit("native_archive archive: %s does not match %s" % (wheel, sums))
        return archive_one(wheel, out, mojo_package)

    with concurrent.futures.ThreadPoolExecutor(max_workers=CW.workers(len(wheels))) as pool:
        made = [p for p in pool.map(one, wheels) if p is not None]
    if not any(NATIVE_NAME.match(p.name).group("project") == "mojolearn" for p in made):
        raise SystemExit("native_archive archive: no core wheel (mojolearn-core, or mojolearn on macOS) in %s"
                         % wheels_dir)
    (out / NATIVE_SUMS).write_text("".join("%s  %s\n" % (CW.sha256_file(p), p.name) for p in sorted(made)))
    for p in sorted(made):
        print("native_archive archive: %s (%d bytes)" % (p.name, p.stat().st_size))
    return 0


# ---------------------------------------------------------------- mojo (the Mojo API's precompiled package)

def mojo_modules():
    """The modules of the Mojo API's package: the .mojo files directly in src/mojo_api (the adapter: the generated
    estimators, functions, words and C declarations, and the hand-written runtime), never its subdirectories (tests/
    and install_check/ hold programs with main(), which a package refuses)."""
    modules = sorted(p for p in MOJO_API.glob("*.mojo") if p.is_file())
    if not any(p.name == "estimators_generated.mojo" for p in modules):
        raise SystemExit("native_archive mojo: no estimators_generated.mojo in %s (python3 tools/ops/gen_adapters.py "
                         "--lang mojo)" % MOJO_API)
    mains = [p.name for p in modules if re.search(r"^def main\(", p.read_text(), re.M)]
    if mains:
        raise SystemExit("native_archive mojo: %s define main(), which a precompiled package refuses"
                         % ", ".join(mains))
    return modules


def mojo_package(args):
    """`mojo --out DIR [--mojo MOJO]`: OUT/mojo_api.mojoc, the Mojo API precompiled. The modules (mojo_modules) are
    copied into a stage of their own as the package mojo_api (with MOJO_INIT as its __init__.mojo), so the package is
    the adapter and nothing else of the checkout, and compiled by the pinned toolchain: `mojo precompile -I <stage>
    <stage>/mojo_api -o OUT/mojo_api.mojoc` (the stage on the import path: the modules import each other as
    `mojo_api.<module>`, as they do from the checkout), through `pixi run --frozen` of this checkout (its locked Mojo;
    nothing rewritten) unless --mojo names the compiler. Serial by nature: one compile of one package."""
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dest = out / MOJO_PACKAGE
    modules = mojo_modules()
    with tempfile.TemporaryDirectory(prefix="mojo-api-stage-", dir=str(out)) as stage:
        package = Path(stage) / "mojo_api"
        package.mkdir()
        for p in modules:
            shutil.copyfile(p, package / p.name)
        if not (package / "__init__.mojo").exists():
            (package / "__init__.mojo").write_text(MOJO_INIT)
        compiler = [args.mojo] if args.mojo else ["pixi", "run", "--frozen", "--manifest-path",
                                                  str(ROOT / "pixi.toml"), "mojo"]
        cmd = compiler + ["precompile", "-I", stage, str(package), "-o", str(dest)]
        print("native_archive mojo: " + " ".join(cmd), flush=True)
        if dest.exists():
            dest.unlink()
        r = subprocess.run(cmd)
        if r.returncode != 0 or not dest.is_file():
            raise SystemExit("native_archive mojo: `mojo precompile` of src/mojo_api failed (rc %d; its output is above)"
                             % r.returncode)
    print("native_archive mojo: %s (%d bytes, %d modules)" % (dest, dest.stat().st_size, len(modules)))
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
                raise SystemExit("native_archive formula: %s names an unknown platform %s"
                                 % (FORMULA_TEMPLATE, b.group(2)))
            block = b.group(2) if b.group(1) == "begin" else None
            keep = block is None or block in platforms
            continue
        if keep:
            lines.append(line)
    text = "".join(lines).replace("@VERSION@", version)
    for plat in platforms:
        if plat not in archives:
            raise SystemExit("native_archive formula: no core archive for %s (the archives: %s)"
                             % (plat, ", ".join(sorted(archives)) or "none"))
        name, digest, tag = archives[plat]
        key = plat.upper().replace("-", "_")
        text = text.replace("@%s_URL@" % key, url_base.rstrip("/") + "/" + name).replace("@%s_SHA256@" % key, digest)
        if plat == "macos-arm64":
            major = int(FORMULA_PLATFORMS[plat].match(tag).group(1))
            if major not in MACOS_NAMES:
                raise SystemExit("native_archive formula: macOS %d (the archive's floor, %s) has no Homebrew name here "
                                 "(MACOS_NAMES)" % (major, tag))
            text = text.replace("@MACOS_FLOOR@", MACOS_NAMES[major])
    left = sorted(set(re.findall(r"@[A-Z][A-Z0-9_]*@", text)))
    if left:
        raise SystemExit("native_archive formula: placeholders left in the formula: %s" % ", ".join(left))
    return text


def listed_archives(dirs, what):
    """{(project, platform): (file, sha256, tag, version)} of the archives named in each DIR/NATIVE-SHA256SUMS whose
    tag is a platform of FORMULA_PLATFORMS, every one checked against its line first (WHAT names the caller in the
    refusals). Read once by `formula` (the core archives) and `r` (the core and the vendor archives)."""
    found = {}
    for d in dirs:
        d = Path(d).resolve()
        sums = d / NATIVE_SUMS
        if not sums.is_file():
            raise SystemExit("native_archive %s: no %s in %s" % (what, NATIVE_SUMS, d))
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            h, n = line.split(None, 1)
            n = n.strip()
            m = NATIVE_NAME.match(n)
            if not m:
                continue
            plat = next((p for p, rx in FORMULA_PLATFORMS.items() if rx.match(m.group("tag"))), None)
            if plat is None:
                continue
            if not (d / n).is_file() or CW.sha256_file(d / n) != h:
                raise SystemExit("native_archive %s: %s does not match %s" % (what, d / n, sums))
            key = (m.group("project"), plat)
            if key in found:
                raise SystemExit("native_archive %s: two %s archives for %s (%s, %s)"
                                 % (what, key[0], plat, found[key][0], n))
            found[key] = (n, h, m.group("tag"), m.group("version"))
    return found


def formula(args):
    """`formula --native DIR... --url-base URL --out FILE [--platforms a,b]`: the Homebrew formula of the core archives
    named in each DIR/NATIVE-SHA256SUMS (formula_text over packaging/homebrew/mojolearn.rb.in), every archive checked
    against its line first. The release writes it with the candidate's download URL (tools/release_capi.py candidate;
    docs/release/HOMEBREW.md); the install check with a file:// URL to the archive it installs."""
    listed = listed_archives(args.native, "formula")
    archives = {plat: (n, h, tag) for (project, plat), (n, h, tag, _v) in listed.items() if project == "mojolearn"}
    versions = {v for (project, _p), (_n, _h, _t, v) in listed.items() if project == "mojolearn"}
    if len(versions) != 1:
        raise SystemExit("native_archive formula: the core archives carry %s, not one version"
                         % (", ".join(sorted(versions)) or "no version"))
    platforms = [p for p in args.platforms.split(",") if p]
    if not platforms or set(platforms) - set(FORMULA_PLATFORMS):
        raise SystemExit("native_archive formula: --platforms is a comma list of %s" % ", ".join(FORMULA_PLATFORMS))
    text = formula_text(FORMULA_TEMPLATE.read_text(), versions.pop(), archives, args.url_base, platforms)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print("native_archive formula: %s (%s)" % (out, ", ".join("%s %s" % (p, archives[p][0]) for p in platforms)))
    return 0


# ---------------------------------------------------------------- r (the R package's record of the release's archives)

#: the R package's record (install_mojolearn() reads it: r/mojolearn/R/library.R)
R_RECORD = ROOT / "r" / "mojolearn" / "R" / "native_archives.R"
#: the key of each archive in the record: the core archive by its platform, a vendor's as "<vendor>-<platform>"
R_PROJECTS = {"mojolearn": "", "mojolearn-nvidia": "nvidia-", "mojolearn-amd": "amd-"}
R_HEAD = ("# SPDX-License-Identifier: Apache-2.0\n"
          "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors\n"
          "# GENERATED by tools/ops/native_archive.py r from the release's NATIVE-SHA256SUMS; do not edit.\n"
          "#\n"
          "# The release archives of the Mojolearn library of this package's version: where install_mojolearn()\n"
          "# (R/library.R) downloads them, the file of each platform (the core library: linux-x86_64, macos-arm64; the GPU\n"
          "# libraries, unpacked over the core one: nvidia-linux-x86_64, amd-linux-x86_64) and its sha256, checked before\n"
          "# anything is unpacked. Empty in a development checkout (written at the release, docs/release/R.md).\n")


def r_record_text(version, url_base, archives):
    """The text of r/mojolearn/R/native_archives.R: VERSION, URL_BASE and ARCHIVES {key: (file, sha256)}."""
    def vec(index):
        if not archives:
            return "character(0)"
        return "c(\n%s\n  )" % ",\n".join('    "%s" = "%s"' % (k, archives[k][index]) for k in sorted(archives))
    return (R_HEAD + ".ml_native_archives <- list(\n"
            '  version = "%s",\n  url = "%s",\n  files = %s,\n  sha256 = %s\n)\n'
            % (version, url_base, vec(0), vec(1)))


def r_record(args):
    """`r --native DIR... --url-base URL [--out FILE]`: the R package's record of every archive named in each
    DIR/NATIVE-SHA256SUMS (the core archive of each platform and the vendor archives), each checked against its line
    first; its version must be the package's (r/mojolearn/DESCRIPTION). The release writes it with the release's
    download URL (docs/release/R.md); the install check into its copy of the package with the archives' directory."""
    listed = listed_archives(args.native, "r")
    versions = {v for (_n, _h, _t, v) in listed.values()}
    if len(versions) != 1:
        raise SystemExit("native_archive r: the archives carry %s, not one version"
                         % (", ".join(sorted(versions)) or "no version"))
    version = versions.pop()
    description = (ROOT / "r" / "mojolearn" / "DESCRIPTION").read_text()
    m = re.search(r"^Version:\s*(\S+)\s*$", description, re.M)
    if not m or m.group(1) != version:
        raise SystemExit("native_archive r: the archives are of version %s, r/mojolearn/DESCRIPTION of %s"
                         % (version, m.group(1) if m else "none"))
    archives = {R_PROJECTS[project] + plat: (n, h) for (project, plat), (n, h, _t, _v) in listed.items()
                if project in R_PROJECTS}
    if not any(k in archives for k in FORMULA_PLATFORMS):
        raise SystemExit("native_archive r: no core archive (mojolearn-%s-<tag>.tar.gz) in %s"
                         % (version, ", ".join(args.native)))
    if not re.match(r"^(https|file)://", args.url_base):
        raise SystemExit("native_archive r: --url-base is an https:// (or file://) address, not %s" % args.url_base)
    out = Path(args.out) if args.out else R_RECORD
    out.write_text(r_record_text(version, args.url_base.rstrip("/") + "/", archives))
    print("native_archive r: %s (%s)" % (out, ", ".join("%s %s" % (k, archives[k][0]) for k in sorted(archives))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("archive", help="the native archive of every wheel of DIR that carries libraries")
    n.add_argument("--wheels", required=True, help="the wheels and their SHA256SUMS (capi_wheel.py pack's --out)")
    n.add_argument("--out", required=True)
    n.add_argument("--mojo-package", default=None, help="the Mojo API's package (native_archive.py mojo's "
                                                         "mojo_api.mojoc), carried by the core archive at lib/mojo/")
    m = sub.add_parser("mojo", help="the Mojo API (src/mojo_api) precompiled into OUT/mojo_api.mojoc")
    m.add_argument("--out", required=True)
    m.add_argument("--mojo", default=None, help="the Mojo compiler to run (default: `pixi run --frozen mojo` of this "
                                                "checkout, the pinned toolchain)")
    f = sub.add_parser("formula", help="the Homebrew formula of the core archives")
    f.add_argument("--native", action="append", required=True, help="a directory of archives and NATIVE-SHA256SUMS; "
                                                                    "repeatable (one per platform)")
    f.add_argument("--url-base", required=True, help="where the archives are downloaded from (the file name is added)")
    f.add_argument("--out", required=True)
    f.add_argument("--platforms", default=",".join(FORMULA_PLATFORMS))
    r = sub.add_parser("r", help="the R package's record of the archives (r/mojolearn/R/native_archives.R)")
    r.add_argument("--native", action="append", required=True, help="a directory of archives and NATIVE-SHA256SUMS; "
                                                                    "repeatable (one per platform)")
    r.add_argument("--url-base", required=True, help="where install_mojolearn() downloads the archives from")
    r.add_argument("--out", default=None, help="default: r/mojolearn/R/native_archives.R of this checkout")
    args = ap.parse_args(argv)
    return {"archive": archive, "mojo": mojo_package, "formula": formula, "r": r_record}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

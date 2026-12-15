#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE ARCHIVES AND THE HOMEBREW FORMULA (2026-12-15; docs/release/HOMEBREW.md): the release's library files,
repackaged from its wheels (never rebuilt), for C, C++, Rust, Go, Julia, R, Lean 4 and Mojo users without Python, the
Homebrew formula that installs them, and the Lean 4 package's own repository.

    native_archive.py archive --wheels DIR --out DIR
        every wheel of DIR that carries libraries, checked against DIR/SHA256SUMS and repackaged as
        <project>-<version>-<wheel tag>.tar.gz: the wheel's mojolearn/lib/ byte for byte under mojolearn-<version>/lib/,
        the commit's headers under include/ (the core archive), the licence, VERSION and SHA256SUMS;
        NATIVE-SHA256SUMS beside them.
    native_archive.py formula --native DIR... --url-base URL --out FILE [--platforms macos-arm64,linux-x86_64]
        the Homebrew formula (packaging/homebrew/mojolearn.rb.in filled with the version and each platform's core
        archive URL and sha256).
    native_archive.py r --native DIR... --url-base URL [--out FILE]
        the R package's record of the archives (r/mojolearn/R/native_archives.R: the file and sha256 of each platform's
        core and vendor archive), which install_mojolearn() checks a download against (docs/release/R.md).
    native_archive.py lean4 --commit REV --version V --out DIR
        the Lean 4 package as its own repository (mojolearn/mojolearn-lean4) holds it: the committed lean/ of REV
        without the forms test and the install-check program, the licence at its top (docs/release/LEAN4.md).

WHY A FILE OF ITS OWN: tools/ops/capi_wheel.py is an input of every verify key (tools/ops/capi_split.py KEY_BUILD:
its `relocate` rewrites every shipped library). The archive and the formula change no shipped byte, so they live here,
outside that key: an edit of the formula or of the archive layout re-verifies nothing. The install rows that use them
key this file (tools/ops/verdict_table.py INSTALL_TOOL). The wheel helpers (the wheel name, the library directory, the
file modes, the hashes) are read from capi_wheel.py, never copied.

PARALLEL PLAN (AGENTS.md hard rules): `archive` writes the archive of every wheel at once (one thread per wheel,
workers = min(wheels, cores); gzip and the hashing run in C without the interpreter lock); `formula` is one small
file, serial by nature; `lean4` is one `git archive` of one directory (about two hundred small files), serial by nature.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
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


def archive_one(wheel, out):
    """THE NATIVE ARCHIVE of one wheel: OUT/<project>-<version>-<tag>.tar.gz, or None for a wheel with no library (the
    Linux file-free mojolearn). Every file of the wheel's mojolearn/lib/ (the libraries, their family units, the runtime
    closure, libMojolearnMath, libmojolearn_select, columns.json, units.json) with the EXACT bytes the wheel holds, read
    from the wheel, under mojolearn-<version>/lib/; the wheel's licence files; VERSION; for the core archive the headers
    under include/; then SHA256SUMS (a vendor's: SHA256SUMS-<vendor>, so a vendor archive unpacked over the core one
    keeps both) naming every other member. Deterministic: members in a fixed order, fixed time, owner and modes, gzip
    without a name or time. The libraries already look for what they load in their own directory (capi_wheel.py pack's
    `relocate`: RUNPATH $ORIGIN, LC_RPATH @loader_path and install name @rpath/<file> on macOS), so lib/ loads wherever
    it is moved; columns.json there lets the library choice (adapters/select/mojolearn_select.c) find the vendor
    libraries a vendor archive puts beside the core one, and skip the ones not unpacked."""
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
        with open(part, "wb") as raw, \
                gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz, \
                tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            dirs = {"lib"} | ({"include"} if core else set())
            dirs |= {str(Path("lib", n[len(CW.LIBDIR) + 1:]).parent) for n in libs}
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
            for n in libs:
                rel = "lib/" + n[len(CW.LIBDIR) + 1:]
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
    """`archive --wheels DIR --out DIR`: the native archive of every wheel in DIR that carries libraries (archive_one),
    each checked first against DIR/SHA256SUMS (the bytes repackaged are the release's), and OUT/NATIVE-SHA256SUMS
    naming them. PARALLEL: one archive per wheel, at once (workers = min(wheels, cores))."""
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

    def one(wheel):
        if listed.get(wheel.name) != CW.sha256_file(wheel):
            raise SystemExit("native_archive archive: %s does not match %s" % (wheel, sums))
        return archive_one(wheel, out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=CW.workers(len(wheels))) as pool:
        made = [p for p in pool.map(one, wheels) if p is not None]
    if not any(NATIVE_NAME.match(p.name).group("project") == "mojolearn" for p in made):
        raise SystemExit("native_archive archive: no core wheel (mojolearn-core, or mojolearn on macOS) in %s"
                         % wheels_dir)
    (out / NATIVE_SUMS).write_text("".join("%s  %s\n" % (CW.sha256_file(p), p.name) for p in sorted(made)))
    for p in sorted(made):
        print("native_archive archive: %s (%d bytes)" % (p.name, p.stat().st_size))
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


# ---------------------------------------------------------------- lean4 (the Lean 4 package's own repository)

#: the package's directory in this repository (its lakefile, sources, generated files and the C file with its headers)
LEAN4_DIR = "lean"
#: what the package's own repository leaves out: the forms test's sources (run from this repository by
#: tools/ops/adapter_forms.sh, over the stand-in library built here) and the release's install-check program
LEAN4_LEFT_OUT = ("StubForms.lean", "StubFormsTyped.lean", "install_check/")
#: the files the package needs to build alone and to be indexed by Reservoir (a lake-manifest.json at the top)
LEAN4_REQUIRED = ("lakefile.lean", "lean-toolchain", "lake-manifest.json", "README.md", "Mojolearn.lean",
                  "c/mojolearn_lean.c", "c/mojolearn_core.h", "c/mojolearn_lean_words.h",
                  "Mojolearn/Generated/Constants.lean")
#: the repository's licence files and citation file, at the top of the package's repository (GitHub reads the licence
#: from LICENSE; the README's citation names CITATION.cff "at the top of the repository")
LEAN4_LICENCES = ("LICENSE", "NOTICE", "CITATION.cff")


def lean4_files(commit, version):
    """{path: (mode, bytes)} of the Lean 4 package's own repository at COMMIT (docs/release/LEAN4.md): the COMMITTED tree
    of lean/ (git archive: nothing untracked, no .lake build directory), less LEAN4_LEFT_OUT, with the repository's
    licence files at its top. Refused: a required file missing, a lake-manifest.json naming a dependency (the package
    has none: a dependency would be cloned from its own repository at the user's), or a package version (the generated
    Constants.lean `packageVersion`) other than VERSION."""
    try:
        raw = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", commit, LEAN4_DIR, *LEAN4_LICENCES],
                             capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise SystemExit("native_archive lean4: git archive %s failed: %s" % (commit, e.stderr.decode(errors="replace")))
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue  # (directories are made as their files are written; the tree holds no symbolic link)
            if m.name in LEAN4_LICENCES:
                rel = m.name
            elif m.name.startswith(LEAN4_DIR + "/"):
                rel = m.name[len(LEAN4_DIR) + 1:]
                if rel in LEAN4_LEFT_OUT or any(rel.startswith(d) for d in LEAN4_LEFT_OUT if d.endswith("/")):
                    continue
            else:
                continue
            files[rel] = (0o755 if m.mode & 0o111 else 0o644, tar.extractfile(m).read())
    missing = [p for p in LEAN4_REQUIRED + LEAN4_LICENCES if p not in files]
    if missing:
        raise SystemExit("native_archive lean4: %s at %s has no %s (the generated files: python3 tools/ops/"
                         "gen_adapters.py --lang lean)" % (LEAN4_DIR, commit, ", ".join(missing)))
    manifest = json.loads(files["lake-manifest.json"][1])
    if manifest.get("packages"):
        raise SystemExit("native_archive lean4: %s/lake-manifest.json names dependencies (%s); the package has none"
                         % (LEAN4_DIR, ", ".join(str(p.get("name")) for p in manifest["packages"])))
    m = re.search(r'^def packageVersion : String := "([^"]*)"$', files["Mojolearn/Generated/Constants.lean"][1].decode(),
                  re.M)
    if not m or m.group(1) != version:
        raise SystemExit("native_archive lean4: %s/Mojolearn/Generated/Constants.lean at %s is of version %s, not %s"
                         % (LEAN4_DIR, commit, m.group(1) if m else "none", version))
    return files


def lean4(args):
    """`lean4 --commit REV --version V --out DIR`: the Lean 4 package as its own repository holds it (lean4_files),
    written whole into DIR (new or empty; nothing else is touched). The release writes it at the frozen commit
    (tools/release_capi.py record: the release directory's lean4/); the orchestrator copies it into the repository
    mojolearn/mojolearn-lean4, commits and tags it v<version> (docs/release/LEAN4.md). The install check writes it, makes
    a local git repository of it tagged the same way, and requires the package from there."""
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit("native_archive lean4: %s is not a new or empty directory" % out)
    files = lean4_files(args.commit, args.version)
    for rel, (mode, data) in sorted(files.items()):
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)
    print("native_archive lean4: %s (%d files of %s/ at %s, version %s)" % (out, len(files), LEAN4_DIR, args.commit,
                                                                          args.version))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("archive", help="the native archive of every wheel of DIR that carries libraries")
    n.add_argument("--wheels", required=True, help="the wheels and their SHA256SUMS (capi_wheel.py pack's --out)")
    n.add_argument("--out", required=True)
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
    le = sub.add_parser("lean4", help="the Lean 4 package as its own repository holds it (docs/release/LEAN4.md)")
    le.add_argument("--commit", required=True, help="the commit whose lean/ is written (the release's frozen commit)")
    le.add_argument("--version", required=True, help="the release's version (the generated packageVersion must say it)")
    le.add_argument("--out", required=True, help="a new or empty directory")
    args = ap.parse_args(argv)
    return {"archive": archive, "formula": formula, "r": r_record, "lean4": lean4}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

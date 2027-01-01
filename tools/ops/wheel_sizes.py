#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A WHEEL'S BYTES ARE: the size table of wheels that are already packed, written by every build that packs wheels.

    wheel_sizes.py WHEEL... --out DIR [--previous DIR] [--limit-mib N]

It reads each wheel's zip directory, which holds every member's compressed and uncompressed size, and one small member
(mojolearn/lib/columns.json, which lists what each archive of GPU libraries holds). It unpacks nothing to disk, packs
nothing, and removes or changes nothing in a wheel. What to do about a size is a separate study, run by hand:
tools/ops/wheel_sizes_adhoc.md.

DIR/wheel_sizes.tsv, one header line, tab-separated: wheel, class, name, compressed, uncompressed, change (bytes):
  - one row per wheel, class `wheel`, name `file`: the file's size on disk, and its members' uncompressed sum;
  - one row per member, its class from CLASSES below. Their compressed sizes and the zip's own headers make up the file;
  - one row per library inside an archive of GPU libraries, class `packed-library`. Its bytes are already in the
    archive's own row, so these rows are never added to the others; the archive is one compressed stream, so a library in
    it has an uncompressed size only (compressed is `-`).
`change` is the difference from the table in --previous DIR, for the wheel of the same project and platform (the version,
the glibc of a manylinux tag and the macOS number are left out, so the next release is compared with the last one): of
the compressed size, or for a `packed-library` the uncompressed one. `-` where there is nothing to compare with.
DIR/wheel_sizes.txt, also printed: a line per wheel, a line per class, the ten largest members, the largest changes.

--previous may be a directory with no table yet (the first build) and may be DIR itself: it is read before DIR is written.
--limit-mib N: a wheel file larger than N MiB is named (`WHEELSIZE OVER <wheel> <MiB> of <N>`) and the exit is 1. The
limit is the caller's: none is written here.
Exit: 0 written; 1 a wheel over --limit-mib (the table is written); 2 a file that is no readable wheel (nothing written).

PARALLEL PLAN (AGENTS.md hard rules): each wheel is one unit, read by a process pool of min(wheels, cores) workers; a
worker holds one zip directory and columns.json, a few MB. Joining the rows and writing two files is serial.
"""
import argparse
import concurrent.futures
import csv
import json
import os
import re
import sys
import zipfile
import zlib
from pathlib import Path

LIB= r"^mojolearn/lib/"
#: THE ONE TABLE of classes: (class, pattern of the member's path, what it is). The first row that matches decides. A
#: member that no row matches is `other`, which the summary always names, so a new kind of file is seen.
#: Libraries we build and libraries we bundle are never in one class (docs/RELEASE_CHECKLIST.md "Modular release checks"),
#: and a bundled library no row names is `runtime-unnamed`, not `other`: it is one those checks have to identify.
CLASSES = (
    ("libraries", LIB + r"(?:libmojolearn_(?:core|unit_|select|sets_)|libMojolearnMath\.|mojolearn(?:_select)?$"
                        r"|metal_probe\.metallib$)",
     "what we build: the fronts, the units, the archives of GPU libraries, the library choice, the owned host math, the "
     "command line, the Metal probe"),
    ("runtime-modular", LIB + r"lib(?:KGENCompilerRTShared|AsyncRTMojoBindings|AsyncRTRuntimeGlobals)\.",
     "Modular's runtime libraries"),
    ("runtime-codecs", LIB + r"lib(?:z|bz2|lzma|zstd)\.", "the archive codecs (zlib, bzip2, xz, zstd)"),
    ("runtime-unnamed", LIB + r".*\.(?:so|dylib)(?:\.[0-9.]+)?$", "a bundled library no row above names"),
    ("metadata", LIB + r"[^/]+\.json$", "the lists of the libraries"),
    ("metadata", r"^[^/]+\.dist-info/", "the wheel's metadata, file list and licence texts"),
    ("verification", r"^mojolearn/models/verify_", "verify's fixtures, references and tables"),
    ("models-and-data", r"^mojolearn/(?:models|catalog)/",
     "the pretrained networks (verify runs them too), number tables, the catalog"),
    ("verification", r"^mojolearn/(?:.*/)?_?verify[^/]*\.pyi?$", "verify modules"),
    ("python", r"^(?:mojolearn/.*\.pyi?|mojolearn/(?:.*/)?py\.typed|mojolearn_diagnostics\.py)$",
     "the Python package's sources and type stubs"),
)
OTHER = "other"
WHEEL = "wheel"              # the class of the row of the file itself
PACKED = "packed-library"    # the class of a library inside an archive: never summed with the members
ORDER = tuple(dict.fromkeys(c for c, _p, _w in CLASSES)) + (OTHER,)
_RULES = tuple((c, re.compile(p)) for c, p, _w in CLASSES)

COLUMNS = ("wheel", "class", "name", "compressed", "uncompressed", "change")
TABLE, SUMMARY = "wheel_sizes.tsv", "wheel_sizes.txt"
COLUMNS_JSON = "mojolearn/lib/columns.json"
LARGEST, CHANGES = 10, 5
MIB = 1 << 20

WHEEL_NAME = re.compile(r"^(?P<project>[A-Za-z0-9_.]+)-(?P<version>[^-]+)(?:-\d[^-]*)?-[^-]+-[^-]+-(?P<platform>[^-]+)\.whl$")
LIBRARY = re.compile(r"^libmojolearn_(core|unit_[a-z0-9]+|sets)(?:_(.+?))?\.(?:so|dylib|tar\.xz)$")


def class_of(member):
    """The class of a wheel's member, by CLASSES."""
    return next((c for c, rule in _RULES if rule.search(member)), OTHER)


def library_name(file):
    """`front cpu`, `unit linear sm_80_identical`, `sets cuda` of one of our library files; another file's own name."""
    m = LIBRARY.match(file)
    if not m:
        return file
    kind, column = m.group(1), m.group(2) or "cpu"
    return "%s %s" % ("front" if kind == "core" else kind.replace("_", " ", 1), column)


def name_of(member):
    """A member's name in the table: short, and the same in the next version (the metadata directory names a version)."""
    if member.startswith("mojolearn/lib/"):
        return library_name(member[len("mojolearn/lib/"):])
    return re.sub(r"^[^/]+\.dist-info/", "dist-info/", member)


def wheel_key(file):
    """(project, platform) of a wheel's file name, without the version, the glibc or the macOS number; None if the name is
    no wheel's."""
    m = WHEEL_NAME.match(file)
    if not m:
        return None
    platform = re.sub(r"^(?:many|musl)?linux(?:_\d+_\d+|\d+)?_", "linux_", m.group("platform"))
    return m.group("project"), re.sub(r"^macosx_\d+_\d+_", "macos_", platform)


def read_wheel(path):
    """One wheel's sizes from its zip directory: {file, size, members: [(class, name, compressed, uncompressed)],
    archives: {file: size}, packs: columns.json's rows of the archives}; {"error": words} when it cannot be read."""
    path = Path(path)
    if wheel_key(path.name) is None:
        return {"error": "%s: not a wheel's file name" % path}
    try:
        size = path.stat().st_size
        with zipfile.ZipFile(path) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            packs = (json.loads(z.read(COLUMNS_JSON)).get("packs") or []
                     if any(i.filename == COLUMNS_JSON for i in infos) else [])
    except (OSError, ValueError, AttributeError, zlib.error, zipfile.BadZipFile) as e:
        return {"error": "%s: %s: %s" % (path, type(e).__name__, e)}
    return {"file": path.name, "size": size, "packs": packs,
            "members": [(class_of(i.filename), name_of(i.filename), i.compress_size, i.file_size) for i in infos],
            "archives": {i.filename.rsplit("/", 1)[-1]: i.file_size for i in infos if i.filename.endswith(".tar.xz")}}


def read_wheels(paths):
    """`read_wheel` of every path, in order, on a process pool (one worker per wheel, at most one per core)."""
    workers = max(1, min(len(paths), os.cpu_count() or 1))
    if workers == 1:
        return [read_wheel(p) for p in paths]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(read_wheel, paths))


def packed_rows(wheel, wheels):
    """([(PACKED, name, None, size)], notes) of the libraries inside the archives of `wheel`. On Linux the list of a
    vendor's archive is in the core wheel, so it is looked for in every wheel given; a list whose size is not the
    archive's is of other bytes and is not used."""
    rows, notes = [], []
    lists = [p for w in wheels for p in w["packs"]]
    for archive, size in sorted(wheel["archives"].items()):
        row = next((p for p in lists if p.get("archive") == archive and p.get("size") == size), None)
        if row is None:
            notes.append("%s: no wheel given lists its libraries (the core wheel's columns.json does)" % archive)
            continue
        rows += [(PACKED, library_name(m["file"]), None, m["size"]) for m in row.get("members") or []]
    return rows, notes


def compared(cls, compressed, uncompressed):
    """The size `change` is about: the compressed one, or for a library inside an archive the uncompressed one."""
    return uncompressed if cls == PACKED else compressed


def read_previous(directory):
    """({(project, platform): {(class, name): bytes}}, note) of an earlier table; ({}, why) when there is none to use."""
    path = Path(directory) / TABLE
    found = {}
    try:
        with open(path, newline="") as fh:
            table = csv.DictReader(fh, delimiter="\t")
            if tuple(table.fieldnames or ()) != COLUMNS:
                return {}, "%s is no table of this tool: nothing compared" % path
            for r in table:
                cls = r["class"]
                size = int(compared(cls, r["compressed"], r["uncompressed"]))
                found.setdefault(wheel_key(r["wheel"]), {})[cls, r["name"]] = size
    except FileNotFoundError:
        return {}, "%s does not exist yet: nothing compared" % path
    except (OSError, ValueError, TypeError) as e:
        return {}, "%s could not be read (%s): nothing compared" % (path, e)
    return found, "compared with %s" % path


def mib(size):
    return "%.2f MiB" % (size / MIB)


def signed(size):
    return "%s%s" % ("+" if size >= 0 else "-", mib(abs(size)))


def report(wheel, packed, notes, before):
    """(table rows, summary lines) of one wheel. `before`: {(class, name): bytes} of the earlier table, or None."""
    members = wheel["members"]
    compressed, uncompressed = sum(m[2] for m in members), sum(m[3] for m in members)
    entries = [(WHEEL, "file", wheel["size"], uncompressed)] + sorted(
        members, key=lambda m: (ORDER.index(m[0]), -m[2], m[1])) + sorted(packed, key=lambda m: m[1])
    now = {(c, n): compared(c, a, b) for c, n, a, b in entries}
    change = {} if before is None else {k: now.get(k, 0) - before.get(k, 0) for k in now.keys() | before.keys()}

    def moved(cls):
        return "" if before is None else "  change %s" % signed(sum(d for (c, _n), d in change.items() if c == cls))

    rows = [(wheel["file"], c, n, "-" if a is None else a, b, "-" if before is None else change[c, n])
            for c, n, a, b in entries]
    lines = ["WHEELSIZE %s: %s on disk%s; %d members, %s compressed, %s uncompressed; zip headers %s" % (
        wheel["file"], mib(wheel["size"]), moved(WHEEL), len(members), mib(compressed), mib(uncompressed),
        mib(wheel["size"] - compressed))]
    for cls in ORDER:
        mine = [m for m in members if m[0] == cls]
        # (`other` is said even when it is empty; a class that is gone since the earlier table is said too)
        if mine or cls == OTHER or any(c == cls for c, _n in change):
            lines.append("  %-16s %12s compressed %12s uncompressed %5d members%s" % (
                cls, mib(sum(m[2] for m in mine)), mib(sum(m[3] for m in mine)), len(mine), moved(cls)))
    sets = {}
    for _c, name, _a, size in packed:
        column = name.rsplit(" ", 1)[-1]
        count, total = sets.get(column, (0, 0))
        sets[column] = (count + 1, total + size)
    lines += ["  inside an archive: %s: %d libraries, %s uncompressed" % (s, n, mib(t)) for s, (n, t) in sorted(sets.items())]
    lines += ["  largest: %12s compressed %12s uncompressed  %s: %s" % (mib(a), mib(b), c, n)
              for c, n, a, b in sorted(members, key=lambda m: (-m[2], m[1]))[:LARGEST]]
    most = sorted((k for k, d in change.items() if d and k[0] != WHEEL), key=lambda k: (-abs(change[k]), k))[:CHANGES]
    lines += ["  changed: %s  %s: %s%s" % (signed(change[k]), k[0], k[1],
                                            " (new)" if k not in before else " (gone)" if k not in now else "") for k in most]
    return rows, lines + ["  note: " + n for n in notes]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wheels", nargs="+", metavar="WHEEL")
    ap.add_argument("--out", required=True, help="the directory the table and the summary are written to")
    ap.add_argument("--previous", default="", help="the directory of an earlier table: fills the change column")
    ap.add_argument("--limit-mib", type=float, default=None, help="exit 1 when a wheel file is larger than this")
    args = ap.parse_args(argv)
    wheels = read_wheels(args.wheels)
    errors = [w["error"] for w in wheels if "error" in w]
    keys = [wheel_key(w["file"]) for w in wheels if "error" not in w]
    # (two wheels of one project and platform could not be told apart by the next build's --previous)
    errors += ["two wheels of %s for %s: give one" % k for k in sorted(set(keys)) if keys.count(k) > 1]
    if errors:
        for e in errors:
            print("WHEELSIZE ERROR " + e, file=sys.stderr)
        return 2
    previous, note = read_previous(args.previous) if args.previous else ({}, "")
    rows, lines = [], []
    for wheel, key in zip(wheels, keys):
        packed, notes = packed_rows(wheel, wheels)
        if previous and key not in previous:
            notes.append("the earlier table has no wheel of %s for %s" % key)
        mine, said = report(wheel, packed, notes, previous.get(key))
        rows += mine
        lines += said
    lines += ["WHEELSIZE " + note] if note else []
    over = [w for w in wheels if args.limit_mib is not None and w["size"] > args.limit_mib * MIB]
    lines += ["WHEELSIZE OVER %s %.2f of %g" % (w["file"], w["size"] / MIB, args.limit_mib) for w in over]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / TABLE, "w", newline="") as fh:
        table = csv.writer(fh, delimiter="\t", lineterminator="\n")
        table.writerow(COLUMNS)
        table.writerows(rows)
    (out / SUMMARY).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())

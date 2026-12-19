#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE BUILT BYTES OF A LIBRARY, as a key (2026-12-16): the digest of a built library's bytes that is equal for two
builds of the same code on one box, and the record of a library directory's digests that the evidence table reads
(tools/ops/verdict_table.py CARRIED BY BUILT BYTES).

Why: an evidence row was carried only while the SOURCE closure of the unit it runs was unchanged. A `fast`-only edit
of two files the `identical` units also import (src/autograd/amp_half.mojo, model.mojo) made 451 of 946 rows stale and
run again (job cpc1-0020), although the `identical` libraries compiled to the same code. A row that exercises only the
built library is decided by that library's bytes: rebuilt from changed source into the bytes the row last passed
against, it keeps its row.

IS A UNIT'S .so BYTE-REPRODUCIBLE across two builds of unchanged code on the same box? NOT as a raw file. Established
by reading the build, not by a run:
  1. THE RUNTIME DIRECTORY. The Mojo compiler writes the absolute directory of its environment's runtime libraries
     into every library it links (DT_RUNPATH `<worktree>/.pixi/envs/default/lib`; tools/ops/check_tiers.py `_REPOINT`,
     box job cpc1-0007), and every box job builds in its own worktree ($CPU_CHECKS_HOME/wt/<job tag>): two jobs' raw
     bytes differ there, always. NORMALISED: every occurrence of the checkout's path and of the toolchain
     environment's path is read as a fixed word.
  2. THE STAGING DIRECTORY. tools/ops/capi_split.py compiles in a temporary directory with a random name
     (tempfile.mkdtemp) through relative paths (`cd <stage> && mojo build -I . <root>`). Whether the compiler writes
     that absolute path into the library (a debug line table's compilation directory, a source location) is NOT
     established by reading. NORMALISED the same way, so the digest does not depend on the answer.
  3. THE LINKER'S BUILD ID. A `.note.gnu.build-id`, when the linker writes one, is a hash of the file (or a random
     id) and moves with 1 and 2. NORMALISED: its descriptor bytes are read as zeros. It is an identifier, never code.
  4. No timestamp is written by the build's own steps (the PTX .rn pin, the pinned ptxas fatbin, the owned host math
     rename are functions of their input bytes and pinned tools).
  5. AMD: Mojo's gfx942 code generation varies from run to run on a cold compiler cache (tools/dev_pod.sh: register
     numbers, swapped instructions; NVIDIA and CPU do not). NOT normalised: two such builds have different digests and
     the rows run. That is the safe side.
What is NOT normalised makes two digests differ, never equal: when the two builds' paths have different LENGTHS the
string tables and every offset after them move, the digests differ and the rows run. A digest can be equal for
different code only if the two libraries are equal byte for byte outside a build id and outside the places where each
holds its own build's paths; nothing else is dropped, no section is skipped, and the build id is zeroed only inside
a note section whose notes parse to its end. A macOS library is signed after it is written (the signature hashes its
pages), so its digest moves with 1 and 2: on macOS the rows run.

THE READING IS EXACT (audit of 2026-12-16; DIGEST_FORM v2). The first form replaced each path by the text `<label>` in
the bytes, one path after another, and hashed the result. Two different libraries could then have one digest: one
holding its build's path where the other holds the literal text `<checkout>` as data, and a replacement could make a
later path appear across its edges. Now nothing is replaced. The bytes are read ONCE, left to right (`path_spans`: at
each place the first build path that starts there, the longest when two start together; only the exact path strings
the build recorded, never a pattern), and the hash takes a framed sequence: each stretch of the library's own bytes
with its length before it, each path occurrence as its label with its length before it, under different tags. A
stretch of data can therefore never read as a path occurrence, and two libraries of one build's paths have one digest
only when they are the same bytes outside a build id. The device code (PTX text, the cubin fatbin, an AMD GPU ELF, the
Metal AIR) and the constant data are bytes of the file like any other: all of them are in the hash.
THE BUILD ID is zeroed only where it is certainly an identifier (`build_id_spans`): a GNU note of type 3 of at most
MAX_BUILD_ID bytes, in a note section that is neither writable nor executable, parses exactly to its end and shares no
byte of the file with any other section. A note that fails one of these stays in the hash (the rows run).

    code_digest(data, paths)          "v2:<sha256>" of the bytes read as above; `paths`: {label: absolute path}
    build_paths(stage, checkout)      the paths of one build (the staging directory, the checkout, the toolchain's
                                      environment, each also resolved)
    directory_record(dir, ...)        {"libraries": {"front" and each unit: its digest, "-" when its file is not the
                                      bytes its units.json row recorded or the row holds no digest}, "helpers": {...}}
    merge_units(docs)                 the units.json of several fronts built into their own directories, as one

Pure functions and small file reads; the directory's files are hashed side by side on a thread pool from the cores.
No key hashes this file (it changes no compiled byte): a change of the reading changes DIGEST_FORM, so no digest of
one reading is ever compared with another's.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

#: the reading above; a digest of another form never equals one of this form
DIGEST_FORM = "v2"
#: no digest: never equal to anything, itself included (`same`)
NO_DIGEST = "-"
RECORD_SCHEMA = "mojolearn.built-bytes.v1"
RECORD_NAME = "built-bytes.json"
UNITS_SCHEMA = "mojolearn.capi-units-built.v1"  # tools/ops/capi_split.py build's units.json
#: a path shorter than this is not read as a build path (a path like "/" or "/tmp" is in every library)
MIN_PATH = 8
SHT_NOTE, SHT_NOBITS, NT_GNU_BUILD_ID = 7, 8, 3
SHF_WRITE, SHF_EXECINSTR = 0x1, 0x4
#: the longest build id read as one (the linkers write 8 to 32 bytes: a fast hash, md5 or uuid, sha1, sha256)
MAX_BUILD_ID = 64


def build_id_spans(data: bytes) -> list[tuple[int, int]]:
    """[(start, end)] of the descriptor bytes of every GNU build id of an ELF64 little-endian image; [] for any other
    file. Read through the section headers (module note THE BUILD ID): only SHT_NOTE sections that are neither writable
    nor executable, whose notes parse exactly to their end and that share no byte of the file with another section; a
    descriptor longer than MAX_BUILD_ID is no build id. Whatever fails one of these is left as it is: its bytes stay
    in the digest."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return []
    try:
        e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
        sections = []
        for i in range(e_shnum):
            (_name, sh_type, flags, _addr, off, size, _link, _info, _align, _entsize) = struct.unpack_from(
                "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
            sections.append((sh_type, flags, off, size))
        spans = []
        for i, (sh_type, flags, off, size) in enumerate(sections):
            if sh_type != SHT_NOTE or size == 0 or off + size > len(data) or flags & (SHF_WRITE | SHF_EXECINSTR):
                continue
            # no other section holds a byte of this one in the file (a section with no file bytes aside)
            if any(j != i and t != SHT_NOBITS and s > 0 and o < off + size and off < o + s
                   for j, (t, _f, o, s) in enumerate(sections)):
                continue
            at, end, found = off, off + size, []
            while at + 12 <= end:
                namesz, descsz, ntype = struct.unpack_from("<III", data, at)
                desc = at + 12 + ((namesz + 3) & ~3)
                nxt = desc + ((descsz + 3) & ~3)
                if nxt > end:
                    break
                if (ntype == NT_GNU_BUILD_ID and data[at + 12:at + 12 + namesz] == b"GNU\0"
                        and 0 < descsz <= MAX_BUILD_ID):
                    found.append((desc, desc + descsz))
                at = nxt
            if at == end:
                spans += found
        return spans
    except struct.error:
        return []


def clean_paths(paths) -> list[tuple[str, bytes]]:
    """[(label, path bytes)] of `paths` ({label: path}) that are read as build paths: absolute, at least MIN_PATH
    characters, no trailing slash; the longest first (a path inside another is read before the outer one), then by
    label, each path once."""
    seen, out = set(), []
    for label, path in sorted((paths or {}).items()):
        text = str(path or "").rstrip("/")
        if len(text) < MIN_PATH or not text.startswith("/") or text in seen:
            continue
        seen.add(text)
        out.append((str(label), text.encode()))
    return sorted(out, key=lambda lp: (-len(lp[1]), lp[0]))


def path_spans(data: bytes, table) -> list[tuple[int, int, str]]:
    """[(start, end, label)] of the occurrences of the build paths of `table` (clean_paths: longest first) in `data`,
    left to right and never overlapping: at each place the path that starts first, the longest when two start at one
    byte (a path inside another is read as the outer one's occurrence). Exact byte strings only; `bytes.find` per path,
    so a library is scanned once per path."""
    nxt = [data.find(raw) for _label, raw in table]
    out, at = [], 0
    while True:
        best = -1
        for i, (_label, raw) in enumerate(table):
            if nxt[i] < 0:
                continue
            if nxt[i] < at:
                nxt[i] = data.find(raw, at)
                if nxt[i] < 0:
                    continue
            if best < 0 or nxt[i] < nxt[best]:  # (a tie keeps the earlier entry of the table: the longer path)
                best = i
        if best < 0:
            return out
        label, raw = table[best]
        out.append((nxt[best], nxt[best] + len(raw), label))
        at = nxt[best] + len(raw)


def code_digest(data: bytes, paths=None) -> str:
    """The digest of a built library's bytes (module note THE READING IS EXACT): its GNU build id read as zeros, then
    sha256 over the framed sequence of its own bytes and the labels of the build paths of `paths` where they occur,
    behind DIGEST_FORM. Nothing else is left out of the hash."""
    spans = build_id_spans(data)
    if spans:
        buf = bytearray(data)
        for a, b in spans:
            buf[a:b] = bytes(b - a)
        data = bytes(buf)
    h = hashlib.sha256()
    h.update(b"mojolearn built bytes " + DIGEST_FORM.encode() + b"\0")
    view, at = memoryview(data), 0

    def piece(tag: bytes, body) -> None:
        h.update(tag + struct.pack("<Q", len(body)))
        h.update(body)
    for start, end, label in path_spans(data, clean_paths(paths)):
        piece(b"B", view[at:start])
        piece(b"P", label.encode())
        at = end
    piece(b"B", view[at:])
    return "%s:%s" % (DIGEST_FORM, h.hexdigest())


def file_code_digest(path, paths=None) -> str:
    """code_digest of a file; NO_DIGEST when it cannot be read."""
    try:
        return code_digest(Path(path).read_bytes(), paths)
    except OSError:
        return NO_DIGEST


#: the form of a library's CONTENT IDENTITY (tools/ops/content_identity.py FORM; lane w506, 2026-12-19): what ships
#: beside a SHIPPED library as its code digest. A built library in a job's worktree keeps this file's own reading
#: (DIGEST_FORM: its build's paths read as fixed words), because two jobs build one code under two paths; a shipped
#: library holds no build path (the pack writes one fixed run path), so its identity needs no path reading.
CONTENT_FORM = "c1"


def usable(digest) -> bool:
    """A digest of this reading, or a content identity (never NO_DIGEST, never another form's, never empty). Two
    digests of different forms are never equal, so the two never meet in one comparison as a match."""
    return isinstance(digest, str) and any(
        digest.startswith(form + ":") and len(digest) > len(form) + 1 for form in (DIGEST_FORM, CONTENT_FORM))


def same(a, b) -> bool:
    """Two digests that are both of this reading and equal. An absent digest equals nothing."""
    return usable(a) and usable(b) and a == b


def build_paths(stage, checkout, mojo=None) -> dict:
    """The paths one build can write into its libraries: the staging directory, the checkout and the toolchain's
    environment (the directory two above the `mojo` on PATH, else the checkout's `.pixi/envs/default`), each as given
    and resolved (macOS's /var is /private/var; a pixi environment may be a link to another disk)."""
    out = {}

    def add(label, path):
        if not path:
            return
        out[label] = str(path)
        try:
            real = str(Path(path).resolve())
        except OSError:
            return
        if real != str(path):
            out[label + "@"] = real
    add("stage", stage)
    add("checkout", checkout)
    mojo = mojo if mojo is not None else shutil.which("mojo")
    env = Path(mojo).parent.parent if mojo else (Path(checkout) / ".pixi" / "envs" / "default" if checkout else None)
    add("toolchain", env)
    return out


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _workers(n: int) -> int:
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    return max(1, min(n or 1, cores))


#: the files beside the libraries that every row loads and no unit row describes: the owned host math and the library
#: choice (C, built by the box's C compiler: no path of the build is written into them; held by their raw bytes)
HELPER_PREFIXES = ("libMojolearnMath.", "libmojolearn_select.")


def directory_record(directory, front_file: str, names, target: str = "", mode: str = "") -> dict:
    """THE RECORD of a split library directory's built bytes (module note): for "front" and each unit of `names`
    (every library the column must hold: a library missing here has NO_DIGEST, so a row over the whole library is never
    carried on fewer libraries than it runs in), the `code_sha256` its units.json row recorded at its build
    (tools/ops/capi_split.py build), taken ONLY while the file in the directory still has the row's raw sha256; and the
    raw sha256 of the helper files. Read the directory BEFORE anything rewrites its files (a copy's runtime directory
    repointed: tools/ops/check_tiers.py repoint_runtime), or every digest is NO_DIGEST."""
    directory = Path(directory)
    try:
        doc = json.loads((directory / "units.json").read_text())
    except (OSError, ValueError):
        doc = {}
    doc = doc if isinstance(doc, dict) else {}
    rows = {r.get("unit"): r for r in doc.get("units") or [] if isinstance(r, dict) and r.get("front") == front_file}
    front = (doc.get("fronts") or {}).get(front_file) or {}
    front = front if isinstance(front, dict) else {}
    want = {"front": (front_file, front.get("sha256"), front.get("code_sha256"))}
    for name in names:
        if name == "front":
            continue
        row = rows.get(name) or {}
        want[name] = (row.get("file") or "", row.get("sha256"), row.get("code_sha256"))
    helpers = sorted(p.name for p in directory.iterdir() if p.is_file() and p.name.startswith(HELPER_PREFIXES)
                     and not p.name.endswith(".json")) if directory.is_dir() else []

    def one(item):
        kind, name, file = item
        path = directory / file if file else None
        return kind, name, (sha256_file(path) if path is not None and path.is_file() else None)
    jobs = [("lib", n, f) for n, (f, _s, _c) in want.items()] + [("helper", h, h) for h in helpers]
    with concurrent.futures.ThreadPoolExecutor(max_workers=_workers(len(jobs))) as pool:
        got = list(pool.map(one, jobs))
    libraries, helper_sha = {}, {}
    for kind, name, sha in got:
        if kind == "helper":
            helper_sha[name] = sha or NO_DIGEST
            continue
        _file, row_sha, code = want[name]
        libraries[name] = code if sha is not None and sha == row_sha and usable(code) else NO_DIGEST
    return {"schema": RECORD_SCHEMA, "target": target, "mode": mode, "front": front_file,
            "libraries": dict(sorted(libraries.items())), "helpers": dict(sorted(helper_sha.items()))}


def write_record(directory, record: dict) -> Path:
    path = Path(directory) / RECORD_NAME
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(record, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)
    return path


def read_record(path) -> dict | None:
    """A record `write_record` wrote (a file, or the directory holding it); None when absent, unreadable or of another
    schema: then no row has a bytes key and every row whose source key moved runs."""
    path = Path(path)
    if path.is_dir():
        path = path / RECORD_NAME
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != RECORD_SCHEMA or not isinstance(doc.get("libraries"), dict):
        return None
    return doc


def digests_of(record: dict | None, libraries) -> dict | None:
    """{library: digest} of `libraries` ("*": every library of the record; "*units": every one but the front; else the
    names) plus the helpers, as one mapping for a key; None when the record is absent, names no library of the set, or
    any digest of the set (a helper's included) is not usable. None means: no bytes key, the row runs."""
    if not record:
        return None
    have = record.get("libraries") or {}
    if libraries == "*":
        names = sorted(have)
    elif libraries == "*units":
        names = sorted(n for n in have if n != "front")
    else:
        names = sorted(set(libraries))
    if not names or any(not usable(have.get(n)) for n in names):
        return None
    helpers = record.get("helpers") or {}
    if any(not h or h == NO_DIGEST for h in helpers.values()):
        return None
    return {"libraries": {n: have[n] for n in names}, "helpers": dict(sorted(helpers.items())),
            "target": record.get("target") or "", "mode": record.get("mode") or ""}


def merge_units(docs) -> dict:
    """ONE units.json of several (tools/ops/capi_release_build_job.sh: each library of a release build is built into
    its own directory, side by side, and the wheels' pack reads one units.json): every document's unit rows and fronts,
    a later document's row of the same (front, unit) and its record of the same front replacing an earlier one's.
    Documents that are not a units.json are left out."""
    rows, fronts = {}, {}
    for doc in docs:
        if not isinstance(doc, dict) or doc.get("schema") != UNITS_SCHEMA:
            continue
        for front, rec in (doc.get("fronts") or {}).items():
            fronts[front] = rec
        for row in doc.get("units") or []:
            if isinstance(row, dict):
                rows[(row.get("front"), row.get("unit"))] = row
    return {"schema": UNITS_SCHEMA, "fronts": fronts, "units": [rows[k] for k in sorted(rows, key=lambda k: (str(k[0]), str(k[1])))]}


def units_text(doc: dict) -> str:
    """A units.json document in tools/ops/capi_split.py build's own form (one row a line, sorted)."""
    lines = sorted(json.dumps(r, sort_keys=True) for r in doc.get("units") or [])
    return '{"schema": "%s", "fronts": %s, "units": [\n%s\n]}\n' % (
        UNITS_SCHEMA, json.dumps(doc.get("fronts") or {}, sort_keys=True), ",\n".join(" " + x for x in lines))


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("merge-units", help="one units.json of several directories' (a release build's libraries)")
    s.add_argument("--out", required=True)
    s.add_argument("dirs", nargs="+", help="directories holding a units.json (a missing one is named and left out)")
    a = p.parse_args(argv)
    docs = []
    for d in a.dirs:
        try:
            docs.append(json.loads((Path(d) / "units.json").read_text()))
        except (OSError, ValueError) as exc:
            print("built_bytes: no units.json read in %s (%s): left out" % (d, exc))
    doc = merge_units(docs)
    Path(a.out).write_text(units_text(doc))
    print("built_bytes: %s: %d unit rows of %d fronts from %d directories" % (
        a.out, len(doc["units"]), len(doc["fronts"]), len(docs)))
    return 0 if doc["fronts"] else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE PACKED SETS (Andrew, 2026-12-17: "lets pack fast better"; 2026-12-20: "how can we [support more devices] without
our wheel size exploding? ... I think we should do this now"): every GPU library set travels in its wheel inside ONE xz
archive per vendor, in place of one zip member per library, and every reader of that archive on the tools side.

Why one archive a VENDOR. A wheel's zip compresses each library alone. Measured on the 0.9.1 libraries
(docs/plans/WHEEL_SIZE_AND_DEVICES_2026-12-20.md): the 29 libraries of the NVIDIA sm_80 `identical` set are 428 MB, of
which 255 MB is PTX text and 173 MB host code; the sm_89 `identical` set is the SAME host code, file for file the same
size (the five libraries with no device code are the same bytes), with machine code written over the PTX. So in one
LZMA2 stream, with the libraries of one unit next to each other, the second and every later set of a vendor costs its
device code and little else: a new architecture adds megabytes, not a set. One archive per (target, mode), the form of
0.9.1's two `fast` sets, would pay the host code again in every set.

    groups(platform)          [(vendor, [(target, mode), ...])]: the archives of a platform, from THE ONE LIST of
                              targets (tools/ops/release_targets.py). Every GPU set is packed; the CPU library is not
                              (it is what a machine with no GPU imports, and what every GPU library loads beside it).
    archive_name(vendor)      lib/libmojolearn_sets_<vendor>.tar.xz, beside the libraries in mojolearn/lib/
    set_of(file)              the set a library file belongs to: "<target>_<mode>" (None: the CPU column, or no library)
    write_archive(members)    the archive's bytes from {file name: shipped bytes}: deterministic (below)
    read_archive(data)        [(file name, bytes)] of an archive's members, each checked (below)
    manifest(name, data, members)   the archive's row of columns.json "packs": the archive's sha256 and size; its sets
                              (each with the sets it needs beside it); each member's file, set, sha256, size and
                              content identity. The adapter checks every unpacked file against it.
    expand(files)             {name: bytes} with every archive of lib/ replaced by its members (the audit, the unpack of
                              tools/release_core_columns.py, the native archives: they read the libraries, not the pack)
    packed_sets.py measure WHEEL... [--clone-ptx sm_80=sm_75]    what each set costs: the size of each vendor's archive
                              over the wheels' GPU libraries, with every set, each set alone, and without each set

THE ARCHIVE: a tar (GNU format) of the vendor's fronts and units, by name in sorted order (so the libraries of one unit,
one per set, lie next to each other: libmojolearn_unit_linear_sm_80_fast.so, ..._sm_80_identical.so,
..._sm_89_identical.so), every member a regular file of mode 0755, time 1980-01-01 (the wheels' fixed time), owner and
group 0 with no names, then xz (LZMA2 preset 6, dictionary 256 MiB, CRC64): the same input gives the same bytes. It
holds the FINAL bytes: capi_wheel.py pack writes it after strip, relocation, the owned host math, cubin placement and
the macOS signature, from the bytes the wheel would otherwise have carried, and every digest that ships (columns.json,
units.json, the shipped keys) is of those bytes. Unpacking gives those bytes back, each checked against its sha256: the
bytes that RUN are the bytes that were verified.

A SET NEEDS OTHER SETS BESIDE IT: a `fast` front forwards an `identical` request to the same target's `identical`
library in its own directory (src/core/column_forward.mojo), so the fast set's row names that set under "needs" and the
adapter unpacks both.

The adapter unpacks only the chosen library's set, and what it needs, at the first use (python_capi/mojolearn_capi/
_packed.py); the native archives (tools/ops/native_archive.py) carry the members unpacked, so the other languages see
plain libraries.

WHY A FILE OF ITS OWN: tools/ops/capi_wheel.py is an input of every verify key (tools/ops/capi_split.py KEY_BUILD: its
`relocate` rewrites every shipped library). Packing changes no library byte (the members ARE the shipped bytes), so the
archive's layout lives here, outside that key, as tools/ops/native_archive.py's does.

PARALLEL PLAN (AGENTS.md hard rules): one archive per vendor; capi_wheel.py pack writes the archives at once (one
thread each: lzma compresses without the interpreter lock). Inside an archive the compression is serial by nature: ONE
LZMA2 stream is what finds the sets' shared code (xz's multi-threaded mode cuts the input into independent blocks,
each with its own dictionary, which loses exactly that). Memory: about 11 x the dictionary to compress (2.9 GB; the
build box and the GitHub runner hold it) plus the members themselves; the dictionary plus a little to decompress
(about 260 MB). The tar is written into and read out of the xz stream as it goes: no second copy of a vendor's
libraries is held.
"""
import hashlib
import io
import lzma
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import content_identity as CI  # noqa: E402  (what a verification is bound to: each member's content identity)
import release_targets as RT  # noqa: E402  (THE ONE LIST of GPU targets: which sets exist, and whose they are)

#: the archive's suffix (no library pattern matches it: LIB_RE / UNIT_RE end in .so or .dylib)
SUFFIX = ".tar.xz"
#: the archive of a vendor's sets: libmojolearn_sets_<vendor word>.tar.xz
ARCHIVE_RE = re.compile(r"^libmojolearn_sets_(%s)\.tar\.xz$" % "|".join(sorted(set(RT.CODES.values()))))
#: target and mode of a GPU front or unit, from its file name (the CPU column's files carry neither)
SET_RE = re.compile(r"^libmojolearn_(?:core|unit_[a-z]+)_(metal|sm_[0-9]+|gfx[0-9a-f]+)_(identical|fast)\.(?:so|dylib)$")
#: the members' fixed time (1980-01-01, the wheels' and the native archives'), mode and owner
MEMBER_TIME = 315532800
MEMBER_MODE = 0o755
#: xz: LZMA2 preset 6 with a 256 MiB dictionary (reaches from a library back to the same unit of the other sets and to
#: the units before it: the measured gain), CRC64 per block. A smaller input gets a dictionary of its own size (at least
#: 1 MiB), as the xz program does: the same output size, a fraction of the memory (the compressor's match finder is
#: about 11 x the dictionary)
XZ_DICT = 256 << 20
XZ_PRESET = 6
XZ_CHECK = lzma.CHECK_CRC64
CHUNK = 1 << 20


def xz_filters(size):
    """The LZMA2 filter chain for an input of `size` bytes (XZ_DICT, or the input's size when smaller)."""
    return [{"id": lzma.FILTER_LZMA2, "preset": XZ_PRESET, "dict_size": min(XZ_DICT, max(1 << 20, size))}]


def groups(platform):
    """[(vendor word, [(target, mode), ...])] of the archives of `platform`: one per GPU vendor, holding every set the
    release builds for it (tools/ops/release_targets.py)."""
    return [(vendor, [(t, m) for t, m in RT.release_libraries(platform) if RT.vendor_of(t) == vendor])
            for vendor in RT.vendors(platform)]


def archive_name(vendor):
    """The archive of a vendor's sets: libmojolearn_sets_<vendor>.tar.xz."""
    return "libmojolearn_sets_%s%s" % (vendor, SUFFIX)


def archive_of(target):
    """The archive that holds the sets of `target` (its vendor's)."""
    return archive_name(RT.vendor_of(target))


def set_name(target, mode):
    """The name of the set (target, mode): <target>_<mode>, the part of its files' names after the unit."""
    return "%s_%s" % (target, mode)


def set_suffix(target, mode, ext):
    """The file-name suffix every member of the set carries: _<target>_<mode><ext> (the front libmojolearn_core<suffix>,
    each unit libmojolearn_unit_<unit><suffix>)."""
    return "_%s_%s%s" % (target, mode, ext)


def set_of(file):
    """The set a library file belongs to, "<target>_<mode>"; None for the CPU column's files and for anything that is
    no front or unit."""
    m = SET_RE.match(file)
    return set_name(m.group(1), m.group(2)) if m else None


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _info(name, size):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime, info.type = size, MEMBER_MODE, MEMBER_TIME, tarfile.REGTYPE
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def write_archive(members):
    """The archive's bytes from {file name: bytes}: a GNU tar of the members in sorted order (fixed time, mode and
    owner), compressed as one xz stream (xz_filters) while it is written. Deterministic: the same members give the
    same bytes."""
    for name in members:
        if "/" in name or name in ("", ".", "..") or name.startswith("."):
            raise ValueError("packed_sets: %r is not a plain file name" % name)
    # the tar's size, for the dictionary: a 512-byte header and the data padded to 512 per member, the end blocks
    size = sum(512 + -(-len(data) // 512) * 512 for data in members.values()) + 1024
    out = io.BytesIO()
    with lzma.LZMAFile(out, "wb", format=lzma.FORMAT_XZ, check=XZ_CHECK, filters=xz_filters(size)) as xz:
        with tarfile.open(fileobj=xz, mode="w|", format=tarfile.GNU_FORMAT) as tar:
            for name in sorted(members):
                data = members[name]
                tar.addfile(_info(name, len(data)), io.BytesIO(data))
    return out.getvalue()


def read_archive(data):
    """[(file name, bytes)] of an archive's members, in archive order, read out of the xz stream as it is decompressed.
    Refused (ValueError, in words): data that is no complete xz stream, a member that is not a regular file, a name
    with a directory part or a leading dot, a name twice, members out of sorted order, and a member's time, mode or
    owner that is not the writer's (an archive made by another tool is not the release's)."""
    out, seen = [], set()
    try:
        with lzma.LZMAFile(io.BytesIO(data), "rb", format=lzma.FORMAT_XZ) as xz:
            with tarfile.open(fileobj=xz, mode="r|") as tar:
                for info in tar:
                    name = info.name
                    if not info.isreg():
                        raise ValueError("the member %s is not a regular file" % name)
                    if "/" in name or name.startswith(".") or not name:
                        raise ValueError("the member %r is not a plain file name" % name)
                    if name in seen:
                        raise ValueError("the member %s is held twice" % name)
                    if out and name < out[-1][0]:
                        raise ValueError("the member %s is out of sorted order" % name)
                    if (info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname) != (
                            MEMBER_TIME, MEMBER_MODE, 0, 0, "", ""):
                        raise ValueError("the member %s has a time, mode or owner the writer never gives" % name)
                    seen.add(name)
                    out.append((name, tar.extractfile(info).read()))
            # to the end of the stream: the tar ends before the stream's check, index and footer do, and a stream cut
            # short there is not the release's archive
            while xz.read(CHUNK):
                pass
    except (lzma.LZMAError, EOFError) as e:
        raise ValueError("not a complete xz stream (%s)" % e) from None
    except tarfile.TarError as e:
        raise ValueError("not a tar archive (%s)" % e) from None
    return out


def manifest(name, data, members):
    """The archive's row of columns.json "packs": its file, sha256 and size, the vendor whose sets it holds, each set
    (its target and mode, its unpacked size, and under "needs" the sets of this archive that must be unpacked beside it:
    a fast set needs its target's identical set, the module note), and each member's file, set, sha256, size and content
    identity (tools/ops/content_identity.py: what a verification is bound to), sorted by file."""
    m = ARCHIVE_RE.match(name)
    rows, sizes, order = [], {}, []
    for f in sorted(members):
        s = set_of(f)
        if s is None:
            raise ValueError("packed_sets: %s is no front or unit of a GPU set" % f)
        if s not in sizes:
            order.append(s)
        sizes[s] = sizes.get(s, 0) + len(members[f])
        rows.append({"file": f, "set": s, "sha256": sha256_bytes(members[f]), "size": len(members[f]),
                     "identity": CI.identity(members[f])})
    sets = []
    for s in sorted(order):
        target, mode = s.rsplit("_", 1)
        needs = [set_name(target, "identical")] if mode == "fast" and set_name(target, "identical") in sizes else []
        sets.append({"set": s, "target": target, "numeric_mode": mode, "needs": needs, "size": sizes[s]})
    return {"archive": name, "sha256": sha256_bytes(data), "size": len(data), "vendor": m.group(1) if m else "?",
            "unpacked_size": sum(len(b) for b in members.values()), "sets": sets, "members": rows}


def expand(files):
    """{name: bytes} of a lib/ directory with every archive (ARCHIVE_RE) replaced by its members (read_archive: a
    damaged archive raises ValueError naming it). A member whose name is also a plain file of `files` is refused."""
    out = {n: b for n, b in files.items() if not ARCHIVE_RE.match(n)}
    for n in sorted(files):
        if not ARCHIVE_RE.match(n):
            continue
        try:
            members = read_archive(files[n])
        except ValueError as e:
            raise ValueError("%s: %s" % (n, e)) from None
        for member, data in members:
            if member in out:
                raise ValueError("%s: the member %s is also a plain file beside it" % (n, member))
            out[member] = data
    return out


# ---------------------------------------------------------------- measure (what a set costs in its vendor's archive)

def _wheel_libraries(paths):
    """{file: bytes} of every GPU front and unit the wheels `paths` carry in mojolearn/lib/, a plain member or a member
    of an archive (any *.tar.xz of lib/: this release's per-vendor archives and 0.9.1's per-set ones)."""
    import zipfile
    out = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                base = n.rsplit("/", 1)[-1]
                if not n.startswith("mojolearn/lib/") or n.endswith("/"):
                    continue
                if base.endswith(SUFFIX):
                    out.update({f: b for f, b in read_archive(z.read(n)) if set_of(f)})
                elif set_of(base):
                    out[base] = z.read(n)
    return out


def _clone_ptx(libraries, source, target):
    """The sets of the PTX target `source` again as the target `target`: the same bytes with the PTX `.target
    <source>` directive rewritten (the two names have one length), under the target's file names. What a PTX library of
    another compute capability costs in the archive IF its PTX is the source's but for that directive (measured so for
    sm_89 against sm_80 on 2026-12-16); the build of the real library is what proves it."""
    if len(source) != len(target):
        raise SystemExit("packed_sets measure: --clone-ptx %s=%s: the two names must have one length" % (source, target))
    out = {}
    for f, b in libraries.items():
        m = SET_RE.match(f)
        if m and m.group(1) == source:
            out[f.replace("_%s_" % source, "_%s_" % target)] = b.replace(b".target " + source.encode(),
                                                                         b".target " + target.encode())
    if not out:
        raise SystemExit("packed_sets measure: --clone-ptx: the wheels hold no %s library" % source)
    return out


def measure(wheels, clone=(), workers=None, out=None):
    """WHAT EACH SET COSTS: for every vendor whose GPU libraries the wheels `wheels` carry, the size of the vendor's
    archive holding every set, of each set alone, and of the archive without each set (so `all - without` is what that
    set adds to its vendor's wheel: its device code and whatever host code no other set shares). Prints one line a
    variant and returns the rows. PARALLEL: the variants are independent compressions, at once on a thread pool (lzma
    compresses without the interpreter lock), as many as the cores and the memory hold (one compression of a vendor's
    libraries takes about 11 x the dictionary, 2.9 GB, beside the libraries read once)."""
    import concurrent.futures
    import os
    import time
    libraries = _wheel_libraries(wheels)
    for pair in clone:
        source, _eq, target = pair.partition("=")
        libraries.update(_clone_ptx(libraries, source, target))
    by_vendor = {}
    for f in libraries:
        target = SET_RE.match(f).group(1)
        vendor = "metal" if target == "metal" else "cuda" if target.startswith("sm_") else "hip"
        by_vendor.setdefault(vendor, {}).setdefault(set_of(f), []).append(f)
    jobs = []
    for vendor, sets in sorted(by_vendor.items()):
        names = sorted(sets)
        jobs.append((vendor, "every set", names))
        if len(names) > 1:
            jobs += [(vendor, "only " + s, [s]) for s in names]
            jobs += [(vendor, "without " + s, [x for x in names if x != s]) for s in names]
    if workers is None:
        try:
            memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            memory = 8 << 30
        held = sum(len(b) for b in libraries.values())
        workers = max(1, min(len(jobs), os.cpu_count() or 1, int((memory - held) // (7 << 29))))

    def one(job):
        vendor, what, names = job
        members = {f: libraries[f] for s in names for f in by_vendor[vendor][s]}
        data = write_archive(members)
        # WHAT A USER'S FIRST LOAD PAYS (audit w521a): the seconds to decompress this archive whole, on this machine.
        # The members are in name order, so the last library of every set lies in the last group of the stream: the
        # adapter reads the vendor's archive nearly to its end whichever set it wants (the other sets' bytes are
        # decompressed and dropped). "every set" is therefore what one archive per vendor costs at a first load and
        # "only <set>" what one archive per set would; its memory is the dictionary (xz_filters) and little else
        began = time.monotonic()
        with lzma.LZMAFile(io.BytesIO(data), "rb", format=lzma.FORMAT_XZ) as xz:
            while xz.read(CHUNK):
                pass
        read_s[(vendor, what)] = time.monotonic() - began
        return vendor, what, len(names), sum(len(b) for b in members.values()), len(data)

    rows, read_s = [], {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            print("%-6s %-28s sets=%d unpacked=%d packed=%d read_s=%.1f" % (row + (read_s[row[:2]],)),
                  file=out or sys.stdout, flush=True)
    full = {v: packed for v, what, _n, _raw, packed in rows if what == "every set"}
    for vendor, what, _n, _raw, packed in rows:
        if what.startswith("without "):
            print("%-6s %-28s adds %d bytes to its vendor's archive" % (vendor, what[len("without "):],
                                                                       full[vendor] - packed),
                  file=out or sys.stdout)
    # ONE ARCHIVE PER VENDOR AGAINST ONE PER SET (audit w521a): the wheel's bytes, and the seconds of a first load of
    # the largest set (with --workers 1 the seconds are of this machine alone; side by side they share its cores)
    for vendor in sorted(full):
        alone = {what[len("only "):]: (packed, read_s[(v, what)]) for v, what, _n, _raw, packed in rows
                 if v == vendor and what.startswith("only ")}
        if alone:
            print("%-6s one archive: %d bytes, a first load reads %.1f s; one archive per set: %d bytes in all (%+d), "
                  "a first load reads at most %.1f s"
                  % (vendor, full[vendor], read_s[(vendor, "every set")], sum(p for p, _s in alone.values()),
                     sum(p for p, _s in alone.values()) - full[vendor], max(s for _p, s in alone.values())),
                  file=out or sys.stdout)
    return rows


def main(argv=None):
    """packed_sets.py measure WHEEL... [--clone-ptx SOURCE=TARGET]... [--workers N]: the size of each vendor's archive
    over the GPU libraries of the wheels named, with each set alone and without each set (`measure`). Builds nothing and
    changes nothing: it reads wheels and compresses in memory."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("wheels", nargs="+")
    m.add_argument("--clone-ptx", action="append", default=[], metavar="SOURCE=TARGET",
                   help="add the PTX target SOURCE's sets again as TARGET (e.g. sm_80=sm_75), to price a PTX target "
                        "that is not built yet")
    m.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    measure(args.wheels, args.clone_ptx, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE PACKED SETS (Andrew, 2026-12-17: "lets pack fast better"): the `fast` library sets that travel in their wheel as
ONE xz archive in place of one zip member per library, and every reader of that archive on the tools side.

Why: PyPI takes 262,144,000 bytes a file. Zip compresses each library alone; the units of one set share most of their
code, so one LZMA2 stream with a dictionary that spans them all (256 MiB) finds what the members have in common.
Measured on the 0.9.1 build: the NVIDIA wheel 281 MB -> 235 MB (the sm_80 fast set 79.7 -> 33.7 MB, unpacked in
1.0 s); the macOS wheel about 271 -> 220 MB (the Metal fast set 99.8 -> 49.3 MB, 1.9 s).

    PACKED                    THE ONE LIST of the packed sets: (platform, target, mode). AMD joins by a line here.
    archive_name(t, m)        lib/libmojolearn_core_<target>_<mode>.tar.xz, beside the libraries in mojolearn/lib/
    write_archive(members)    the archive's bytes from {file name: shipped bytes}: deterministic (below)
    read_archive(data)        [(file name, bytes)] of an archive's members, each checked (below)
    manifest(name, data, members)   the archive's row of columns.json "packs" (the archive's sha256 and size; each
                              member's file, sha256 and size), which the adapter checks every unpacked file against
    expand(files)             {name: bytes} with every archive of lib/ replaced by its members (the audit, the unpack of
                              tools/release_core_columns.py, the native archives: they read the libraries, not the pack)

THE ARCHIVE: a tar (GNU format) of the set's front and units, by name in sorted order, every member a regular file of
mode 0755, time 1980-01-01 (the wheels' fixed time), owner and group 0 with no names, then xz (LZMA2 preset 6,
dictionary 256 MiB, CRC64): the same input gives the same bytes. It holds the FINAL bytes: capi_wheel.py pack writes it
after strip, relocation, the owned host math, cubin placement and the macOS signature, from the bytes the wheel would
otherwise have carried, and every digest that ships (columns.json, units.json, the shipped keys) is of those bytes.

The adapter unpacks it at the first use of a packed library (python_capi/mojolearn_capi/_packed.py); the native archives
(tools/ops/native_archive.py) carry the members unpacked, so the other languages see plain libraries.

WHY A FILE OF ITS OWN: tools/ops/capi_wheel.py is an input of every verify key (tools/ops/capi_split.py KEY_BUILD: its
`relocate` rewrites every shipped library). Packing changes no library byte (the members ARE the shipped bytes), so the
archive's layout lives here, outside that key, as tools/ops/native_archive.py's does.

PARALLEL PLAN (AGENTS.md hard rules): one archive per packed set; capi_wheel.py pack writes the sets at once (one
thread each: lzma compresses without the interpreter lock). Inside a set the compression is serial by nature: ONE
LZMA2 stream is what finds the members' shared code (xz's multi-threaded mode cuts the input into independent blocks,
each with its own dictionary, which loses exactly that). Memory: about 11 x the dictionary to compress (2.9 GB; the
build box and the GitHub runner hold it), the dictionary plus a little to decompress (about 260 MB).
"""
import hashlib
import io
import lzma
import re
import tarfile

#: THE ONE LIST of the packed sets: (platform, target, mode). Linux's NVIDIA `fast` set (sm_80: the one `fast` library of
#: every NVIDIA card, tools/ops/capi_wheel.py MODES_OF) and the macOS Metal `fast` set. `identical`, the CPU library and
#: the AMD wheel stay as they are; AMD joins by adding ("linux", "gfx942", "fast").
PACKED = (("linux", "sm_80", "fast"), ("macos", "metal", "fast"))
#: the archive's suffix (no library pattern matches it: LIB_RE / UNIT_RE end in .so or .dylib)
SUFFIX = ".tar.xz"
ARCHIVE_RE = re.compile(r"^libmojolearn_core_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast)\.tar\.xz$")
#: the members' fixed time (1980-01-01, the wheels' and the native archives'), mode and owner
MEMBER_TIME = 315532800
MEMBER_MODE = 0o755
#: xz: LZMA2 preset 6 with a 256 MiB dictionary (spans a whole set: the measured gain), CRC64 per block. A smaller input
#: gets a dictionary of its own size (at least 1 MiB), as the xz program does: the same output size, a fraction of the
#: memory (the compressor's match finder is about 11 x the dictionary)
XZ_DICT = 256 << 20
XZ_PRESET = 6
XZ_CHECK = lzma.CHECK_CRC64


def xz_filters(size):
    """The LZMA2 filter chain for an input of `size` bytes (XZ_DICT, or the input's size when smaller)."""
    return [{"id": lzma.FILTER_LZMA2, "preset": XZ_PRESET, "dict_size": min(XZ_DICT, max(1 << 20, size))}]


def packed(platform):
    """[(target, mode)] of the packed sets of `platform`."""
    return [(t, m) for p, t, m in PACKED if p == platform]


def is_packed(platform, target, mode):
    return (platform, target, mode) in PACKED


def archive_name(target, mode):
    """The archive of the set (target, mode): libmojolearn_core_<target>_<mode>.tar.xz (the front's name, .tar.xz)."""
    return "libmojolearn_core_%s_%s%s" % (target, mode, SUFFIX)


def set_suffix(target, mode, ext):
    """The file-name suffix every member of the set carries: _<target>_<mode><ext> (the front libmojolearn_core<suffix>,
    each unit libmojolearn_unit_<unit><suffix>)."""
    return "_%s_%s%s" % (target, mode, ext)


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
    owner), compressed as one xz stream (xz_filters). Deterministic: the same members give the same bytes."""
    for name in members:
        if "/" in name or name in ("", ".", "..") or name.startswith("."):
            raise ValueError("packed_sets: %r is not a plain file name" % name)
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name in sorted(members):
            data = members[name]
            tar.addfile(_info(name, len(data)), io.BytesIO(data))
    tar_bytes = raw.getvalue()
    return lzma.compress(tar_bytes, format=lzma.FORMAT_XZ, check=XZ_CHECK, filters=xz_filters(len(tar_bytes)))


def read_archive(data):
    """[(file name, bytes)] of an archive's members, in archive order. Refused (ValueError, in words): data that is no
    complete xz stream, a member that is not a regular file, a name with a directory part or a leading dot, a name
    twice, members out of sorted order, and a member's time, mode or owner that is not the writer's (an archive made by
    another tool is not the release's)."""
    try:
        tar_bytes = lzma.decompress(data, format=lzma.FORMAT_XZ)
    except (lzma.LZMAError, EOFError) as e:
        raise ValueError("not a complete xz stream (%s)" % e) from None
    out, seen = [], set()
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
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
    except tarfile.TarError as e:
        raise ValueError("not a tar archive (%s)" % e) from None
    return out


def manifest(name, data, members):
    """The archive's row of columns.json "packs": its file, sha256 and size, the set it holds, and each member's file,
    sha256 and size (sorted by file)."""
    m = ARCHIVE_RE.match(name)
    return {"archive": name, "sha256": sha256_bytes(data), "size": len(data),
            "target": m.group(1) if m else "?", "numeric_mode": m.group(2) if m else "?",
            "unpacked_size": sum(len(b) for b in members.values()),
            "members": [{"file": f, "sha256": sha256_bytes(members[f]), "size": len(members[f])}
                        for f in sorted(members)]}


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

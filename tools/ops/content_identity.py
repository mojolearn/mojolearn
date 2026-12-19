#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CONTENT IDENTITY OF A LIBRARY: what a verification is bound to, one rule on every platform (Andrew, 2026-12-19:
"why keyed differently on macos than elsewhere? shouldn't it just be the library everywhere? ... do what is best").

Two layers, the same everywhere:
  WHAT SHIPS            the whole-file sha256 of every shipped file: the seal, every upload, the re-hash at admit and
                        at publish. Not this file's business; nothing here changes it.
  WHAT A VERIFICATION   the library's content identity: the sha256 of the library FILE with the fields of EXCLUDED
  IS BOUND TO           read as zeros, and everything else as it is: code, data, symbol and string tables, load
                        commands and program headers, run paths, the names of the libraries it depends on.

EXCLUDED is the whole list, one table for all formats. A field is in it only with a proof, written beside it, that it
cannot change what the library computes. There is no analysis of what a loader maps and no per-platform design: one
function reads a file, zeros the listed fields where it is certain where they are, and hashes the file.

WHEN IN DOUBT, THE WHOLE FILE. A file this reader does not fully understand keeps every byte: its identity is then its
whole-file sha256, under another word (`file:`), and `identity_and_why` says why. That is: a file that is neither a
64-bit little-endian ELF nor a thin 64-bit little-endian Mach-O (a fat binary, a 32-bit or big-endian image); a
Mach-O whose load commands do not parse exactly to their stated size, that holds two UUIDs or two signatures, or whose
signature is not the last bytes of the file; an ELF whose build id fails the rule of tools/ops/built_bytes.py
build_id_spans (then nothing is zeroed, and the file is still hashed under the content word: every byte is in it).

The measured case (2026-12-18): two builds of libmojolearn_core_metal_identical.dylib from identical sources, both
9,219,064 bytes, differed in 133 bytes: the 16 of LC_UUID, 96 inside the code signature (three page hashes), 8 in the
text (the random name of the staging directory, in a message) and 16 in the string table (a symbol named from that
path). The first two are EXCLUDED. The last two are NOT and never will be: a string a message prints and a symbol's
name are content. The build no longer makes them differ (tools/ops/capi_split.py stage_directory: one fixed
staging directory), which is where that belonged.

    identity(data)            "c1:<sha256>" or "file:<sha256>"
    identity_and_why(data)    (identity, "" or why the whole file was taken)
    same(a, b)                both are identities (content words, or whole-file words) and equal
    content_identity.py FILE...    prints `<identity>  <file>` (and the reason of a fallback)

Pure functions over bytes; a caller hashes its files side by side. No key hashes this file: a change of the reading
changes FORM, so no identity of one form ever equals one of another.
"""
from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import built_bytes  # noqa: E402  (build_id_spans: where an ELF build id is certainly only an identifier)

FORM = "c1"
WHOLE = "file"
#: THE LIST. (format, field, the proof that it cannot change what the library computes)
EXCLUDED = (
    ("ELF", "the descriptor bytes of the GNU build id note (.note.gnu.build-id)",
     "The linker writes it as a hash of the linked output or a random id. No instruction and no datum of the library "
     "refers to it: it sits in a note section that is neither writable nor executable and shares no byte with another "
     "section (built_bytes.build_id_spans requires exactly that, else it is not zeroed). The loader does not act on "
     "it; debuggers and crash reporters use it to find symbol files."),
    ("Mach-O", "the 16 bytes of LC_UUID",
     "The linker writes it as a hash of the output (or a random id). dyld uses it to name the image in its cache and "
     "in crash reports; no code of the library reads it and it selects no dependency, no symbol and no segment."),
    ("Mach-O", "the code signature blob (LC_CODE_SIGNATURE's dataoff .. dataoff+datasize, the last bytes of the file)",
     "It is derived from the rest of the file (hashes of its pages and of its Info and requirements) and from the "
     "signing identifier, and is made again whenever the file is signed. It holds no code and no data the library "
     "computes with. Whether the system agrees to load the library with this signature is the install smoke's "
     "question, asked of the shipped file, whose whole-file sha256 is sealed."),
)
MH_MAGIC_64 = 0xFEEDFACF
LC_UUID, LC_CODE_SIGNATURE = 0x1B, 0x1D


def macho_spans(data: bytes):
    """([(start, end)] to read as zeros, "") for a thin 64-bit little-endian Mach-O that parses exactly; (None, why)
    for a Mach-O this reader does not fully understand (the module note)."""
    if len(data) < 32:
        return None, "shorter than a Mach-O header"
    magic, _cpu, _sub, _type, ncmds, sizeofcmds = struct.unpack_from("<IIIIII", data, 0)
    if magic != MH_MAGIC_64:
        return None, "not a thin 64-bit little-endian Mach-O"
    at, end = 32, 32 + sizeofcmds
    if end > len(data):
        return None, "its load commands run past the end of the file"
    uuids, signatures = [], []
    for _ in range(ncmds):
        if at + 8 > end:
            return None, "a load command starts past the stated size of the commands"
        cmd, size = struct.unpack_from("<II", data, at)
        if size < 8 or size % 8 or at + size > end:
            return None, "a load command of size %d does not fit the stated size of the commands" % size
        if cmd == LC_UUID:
            if size != 24:
                return None, "an LC_UUID of size %d" % size
            uuids.append((at + 8, at + 24))
        elif cmd == LC_CODE_SIGNATURE:
            if size != 16:
                return None, "an LC_CODE_SIGNATURE of size %d" % size
            off, length = struct.unpack_from("<II", data, at + 8)
            signatures.append((off, off + length))
        at += size
    if at != end:
        return None, "its load commands do not end at their stated size"
    if len(uuids) > 1 or len(signatures) > 1:
        return None, "%d UUIDs and %d signatures" % (len(uuids), len(signatures))
    for start, stop in signatures:
        if start < end or stop != len(data) or start >= stop:
            return None, "its signature is not the last bytes of the file"
    return uuids + signatures, ""


def identity_and_why(data: bytes):
    """(the content identity of a library file's bytes, "" or why its whole file was taken)."""
    spans, why = None, ""
    if data[:4] == b"\x7fELF":
        if len(data) < 64 or data[4] != 2 or data[5] != 1:
            why = "not a 64-bit little-endian ELF"
        else:
            spans = built_bytes.build_id_spans(data)
    elif data[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
                      b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce", b"\xca\xfe\xba\xbf", b"\xbf\xba\xfe\xca"):
        spans, why = macho_spans(data)
    else:
        why = "neither ELF nor Mach-O"
    if spans is None:
        return "%s:%s" % (WHOLE, hashlib.sha256(data).hexdigest()), why
    if spans:
        buf = bytearray(data)
        for a, b in spans:
            buf[a:b] = bytes(b - a)
        data = bytes(buf)
    h = hashlib.sha256()
    h.update(b"mojolearn content identity " + FORM.encode() + b"\0")
    h.update(data)
    return "%s:%s" % (FORM, h.hexdigest()), ""


def identity(data: bytes) -> str:
    return identity_and_why(data)[0]


def is_content(word) -> bool:
    """A content identity of this form (a library this reader understood)."""
    return isinstance(word, str) and word.startswith(FORM + ":") and len(word) > len(FORM) + 1


def same(a, b) -> bool:
    """Two libraries of one content: both identities are of this form, or both are whole-file words, and equal. An
    absent word equals nothing."""
    ok = lambda w: is_content(w) or (isinstance(w, str) and w.startswith(WHOLE + ":") and len(w) > len(WHOLE) + 1)  # noqa: E731
    return ok(a) and ok(b) and a == b


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        print(__doc__.split("\n\n")[0])
        return 2
    for name in argv:
        word, why = identity_and_why(Path(name).read_bytes())
        print("%s  %s%s" % (word, name, ("  (the whole file: %s)" % why) if why else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

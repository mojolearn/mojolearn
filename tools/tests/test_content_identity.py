# SPDX-License-Identifier: Apache-2.0
"""tools/ops/content_identity.py: what a verification is bound to, one rule on every platform (Andrew, 2026-12-19).
Two builds of one source that differ only in the listed identifier fields have one identity; one byte anywhere else
is another identity; a file the reader does not fully understand keeps every byte. The images are made here, byte by
byte; the measured pair of 2026-12-18 is read where this machine still holds it."""
from __future__ import annotations

import hashlib
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import content_identity as CI  # noqa: E402


def elf(build_id: bytes = b"\x11" * 20, body: bytes = b"CODE" * 16, runpath: bytes = b"$ORIGIN", flags: int = 2) -> bytes:
    """A small ELF64 little-endian image: header, a body, a dynamic string table holding RUNPATH, a GNU build-id note,
    four section headers (null, .text as bytes, .dynstr, .note.gnu.build-id with FLAGS; 2 is SHF_ALLOC)."""
    strtab = b"\0" + runpath + b"\0"
    note = struct.pack("<III", 4, len(build_id), 3) + b"GNU\0" + build_id + bytes(-len(build_id) % 4)
    body_off = 64
    str_off = body_off + len(body)
    note_off = str_off + len(strtab) + (-len(strtab) % 4)
    sh_off = note_off + len(note)

    def sh(kind, sflags, off, size):
        return struct.pack("<IIQQQQIIQQ", 0, kind, sflags, 0, off, size, 0, 0, 1, 0)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, sh_off)
    struct.pack_into("<HH", header, 0x3A, 64, 4)
    image = bytes(header) + body + strtab + bytes(-len(strtab) % 4) + note
    return image + sh(0, 0, 0, 0) + sh(1, 6, body_off, len(body)) + sh(3, 2, str_off, len(strtab)) + sh(
        7, flags, note_off, len(note))


def macho(uuid: bytes = b"\x22" * 16, signature: bytes = b"SIGN" * 8, text: bytes = b"TEXT" * 16,
          rpath: bytes = b"@loader_path" + b"\0" * 8, extra: bytes = b"", uuids: int = 1) -> bytes:
    """A small thin 64-bit Mach-O: header, an LC_RPATH, LC_UUID (UUIDS times), LC_CODE_SIGNATURE, then the text, then
    the signature blob as the last bytes of the file (EXTRA after it breaks that)."""
    rp = struct.pack("<III", 0x8000001C, 12 + len(rpath), 12) + rpath
    uu = b"".join(struct.pack("<II", 0x1B, 24) + uuid for _ in range(uuids))
    sizeofcmds = len(rp) + len(uu) + 16
    data_off = 32 + sizeofcmds
    sig_off = data_off + len(text)
    cs = struct.pack("<IIII", 0x1D, 16, sig_off, len(signature))
    header = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 1 + uuids + 1, sizeofcmds, 0, 0)
    return header + rp + uu + cs + text + signature + extra


def test_the_list_is_one_table_with_a_proof_for_every_field():
    assert [(fmt, field.split(" ")[0:3]) for fmt, field, _proof in CI.EXCLUDED] == [
        ("ELF", ["the", "descriptor", "bytes"]), ("Mach-O", ["the", "16", "bytes"]),
        ("Mach-O", ["the", "code", "signature"])]
    assert all(len(proof) > 120 for _f, _n, proof in CI.EXCLUDED)          # a written proof, not a word
    assert CI.FORM == "c1"


def test_two_builds_that_differ_only_in_the_listed_fields_have_one_identity():
    a, b = elf(build_id=b"\x11" * 20), elf(build_id=b"\x99" * 20)
    assert a != b and CI.identity(a) == CI.identity(b) and CI.identity(a).startswith("c1:")
    assert CI.same(CI.identity(a), CI.identity(b))
    m, n = macho(uuid=b"\x22" * 16, signature=b"SIGN" * 8), macho(uuid=b"\x77" * 16, signature=b"sign" * 8)
    assert m != n and CI.identity(m) == CI.identity(n) and CI.identity(m).startswith("c1:")
    assert CI.identity_and_why(m)[1] == "" and CI.identity_and_why(a)[1] == ""


@pytest.mark.parametrize("other", [
    elf(body=b"CODF" + b"CODE" * 15),                  # one byte of code
    elf(runpath=b"$ORIGIM"),                           # one byte of the run path: it is content
])
def test_one_byte_anywhere_else_in_an_elf_is_another_identity(other):
    assert CI.identity(other) != CI.identity(elf()) and not CI.same(CI.identity(other), CI.identity(elf()))


@pytest.mark.parametrize("other", [
    macho(text=b"TEXU" + b"TEXT" * 15),                # one byte of code
    macho(rpath=b"@loader_pati" + b"\0" * 8),          # one byte of a load command (an rpath)
    macho(signature=b"SIGN" * 9),                      # a signature of another LENGTH: the load command differs
])
def test_one_byte_anywhere_else_in_a_macho_is_another_identity(other):
    assert CI.identity(other) != CI.identity(macho())


def test_every_byte_outside_the_listed_fields_is_in_the_identity():
    """Exhaustive over the small images: flipping any one byte changes the identity, except inside the fields of the
    list (and there it never does)."""
    for image, spans in ((elf(), None), (macho(), None)):
        base = CI.identity(image)
        zeroed = set()
        if image[:4] == b"\x7fELF":
            import built_bytes
            for s, e in built_bytes.build_id_spans(image):
                zeroed.update(range(s, e))
        else:
            for s, e in CI.macho_spans(image)[0]:
                zeroed.update(range(s, e))
        assert zeroed
        for i in range(len(image)):
            flipped = bytearray(image)
            flipped[i] ^= 0x01
            word = CI.identity(bytes(flipped))
            if i in zeroed:
                assert word == base, i
            else:
                assert word != base, i


def test_a_file_the_reader_does_not_fully_understand_keeps_every_byte():
    whole = lambda data: "file:" + hashlib.sha256(data).hexdigest()   # noqa: E731
    cases = {
        "a fat binary": b"\xca\xfe\xba\xbe" + b"\0" * 60,
        "two UUIDs": macho(uuids=2),
        "a signature that is not the last bytes": macho(extra=b"TAIL"),
        "a 32-bit Mach-O": b"\xce\xfa\xed\xfe" + b"\0" * 60,
        "a 32-bit ELF": b"\x7fELF\x01\x01" + b"\0" * 60,
        "a text file": b"not a library\n",
    }
    for name, data in cases.items():
        word, why = CI.identity_and_why(data)
        assert word == whole(data) and why, name
        assert CI.identity(data + b"x") != word, name
    truncated = macho()[:40]
    assert CI.identity_and_why(truncated)[0].startswith("file:")
    # an ELF whose build id is not certainly an identifier (a writable note section) is hashed with it: every byte in
    a, b = elf(build_id=b"\x11" * 20, flags=3), elf(build_id=b"\x99" * 20, flags=3)
    assert CI.identity(a).startswith("c1:") and CI.identity(a) != CI.identity(b)
    # a whole-file word equals only the same whole file; a content word never equals a whole-file word
    assert CI.same(whole(b"x"), whole(b"x")) and not CI.same(whole(b"x"), CI.identity(elf()))
    assert not CI.same("", "") and not CI.same(None, None) and not CI.same("c1:", "c1:")


def test_the_carry_and_the_shipped_keys_use_this_one_function():
    from release_tool.carry import library_identity
    import built_bytes
    assert library_identity(elf()) == CI.identity(elf()) and library_identity(macho()) == CI.identity(macho())
    assert built_bytes.usable(CI.identity(elf())) and built_bytes.same(CI.identity(macho()), CI.identity(macho()))
    assert not built_bytes.same(CI.identity(elf()), "v2:" + CI.identity(elf()).split(":")[1])
    assert not built_bytes.usable("file:" + "a" * 64)                      # an unread file is never "the same code"
    pack = (ROOT / "tools" / "ops" / "capi_wheel.py").read_text()
    assert "shipped_code[name] = content_identity.identity(bytes(data))" in pack


def test_the_measured_pair_of_2026_12_18_differs_only_in_the_list_and_in_the_staging_path():
    """The two Mac front libraries built from identical sources (9,219,064 bytes each, 133 bytes apart). Read where
    this machine still holds them: with the 24 bytes of the staging directory's name (8 in the text, 16 in a symbol
    named from it) made equal, the two have ONE content identity, so everything else that differed is LC_UUID and the
    code signature. Those 24 bytes are content and are not in the list; the build no longer makes them differ
    (tools/ops/capi_split.py stage_directory)."""
    home = Path.home() / "mojolearn-evidence"
    first = home / "release/0.9.1/apple/libs-a63afc61a6/libmojolearn_core_metal_identical.dylib"
    second = home / "release/0.9.1/apple/libs/libmojolearn_core_metal_identical.dylib"
    if not (first.is_file() and second.is_file()):
        pytest.skip("the two measured libraries are not on this machine")
    a, b = first.read_bytes(), bytearray(second.read_bytes())
    assert len(a) == len(b) == 9219064
    differing = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(differing) == 133
    spans, why = CI.macho_spans(a)
    assert why == "" and len(spans) == 2
    outside = [i for i in differing if not any(s <= i < e for s, e in spans)]
    # (at most 8 bytes in the text and 16 in the string table: the random name and the symbol made from it)
    assert 0 < len(outside) <= 24 and CI.identity(a) != CI.identity(bytes(b))   # the path bytes are content
    for i in outside:
        b[i] = a[i]
    assert CI.identity(a) == CI.identity(bytes(b)) and bytes(b) != a

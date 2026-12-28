# SPDX-License-Identifier: Apache-2.0
"""File fixtures of the parity_a_* suites (lane checks-a run 4, 2026-12-09; helper module, no `main`): a scratch
directory per check (made under TMPDIR, removed by the check), byte and text files written into it, and MODEL FILE
EDITS: a model file (a zip of stored .npy members, np.savez's form) read into its members and written back, so an
edited file is a well-formed archive (CRCs and headers right) whose ONE changed member is what a loader is asked about.

The directory helpers are the forms of lane checks-c's checks/native_tests/parity_c_common2.mojo (`scratch_dir`,
`drop_dir`, `write_bytes`, `write_text`, `read_bytes`), copied here (this lane does not import that lane's files).
Nothing is committed as a binary: every fixture file is written by the check that reads it.

THE CODEC IS THE CHECK'S OWN (lane parity-link, 2026-12-11; was the core's: core/archive_member_common.mojo
`archive_members_of` / `archive_zip_bytes`, core/native_archive_write.mojo, core/native_archive_npy_header.mojo). The
suites that use this module link the built C library through the Mojo API and compile no core module (two copies of
the core's process state in one process: its zlib slot is one). The forms written are the ones the core writes (the
zip records of core/native_archive_write.mojo `archive_local` / `archive_central` / `archive_footer`, the npy v1 header
of `archive_prepare_member`), with the CRC-32 computed here (IEEE, reflected 0xEDB88320); the reader takes STORED
members only (what every Mojolearn writer and np.savez write) and refuses another method in words. So a model file the
core wrote is read by an independent reader, and an edited file is written by an independent writer: the loader under
test is checked against the zip and npy formats, not against its own codec. `gzip_stored` (a .gz of stored deflate
blocks, RFC 1951 / 1952) uses the same CRC.
"""
from std.os import getenv, mkdir, rmdir, remove, listdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from std.memory import unsafe_memcpy, bitcast


def scratch_dir(word: String) raises -> String:
    """A scratch directory of this process for check `word` (TMPDIR, the pid, the word), made when absent; the check
    removes it with `drop_dir`."""
    var raw = getenv("TMPDIR", "/tmp")
    var end = raw.byte_length()
    var raw_bytes = raw.as_bytes()
    while end > 1 and raw_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing slashes of one path)
        end -= 1
    var base = String(raw[byte=0:end])
    var directory = base + "/mojolearn-parity-a4-" + String(Int(external_call["getpid", c_int]())) + "-" + word
    if not isdir(directory):
        mkdir(directory, 0o700)
    return directory^


def drop_dir(directory: String):
    """Remove a scratch directory's files, then the directory (one level; a refusal is dropped: cleanup never hides
    the check's own error)."""
    try:
        var names = listdir(directory)
        for i in range(len(names)):  # small-loop(a fixture's files: a handful)
            try:
                remove(directory + "/" + names[i])
            except:
                pass
        rmdir(directory)
    except:
        pass


def write_bytes(path: String, data: List[UInt8]) raises:
    with open(path, "w") as fh:
        fh.write_bytes(Span(data))


def write_text(path: String, text: String) raises:
    write_bytes(path, text_bytes(text))


def read_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


# ---- the byte words, the CRC-32, the npy header


def put_le(mut dst: List[UInt8], value: UInt64, width: Int):
    """`value`'s low `width` bytes appended, little-endian."""
    for k in range(width):  # small-loop(one word's bytes)
        dst.append(UInt8((value >> UInt64(8 * k)) & 255))


def set_le(mut dst: List[UInt8], at: Int, value: Int, width: Int):
    """`value`'s low `width` bytes written little-endian at `at` (a header field of a fixture file)."""
    for k in range(width):  # small-loop(one word's bytes)
        dst[at + k] = UInt8((value >> (8 * k)) & 255)


def set_f32_le(mut dst: List[UInt8], at: Int, value: Float64):
    """`value` as a little-endian float32 at `at`."""
    set_le(dst, at, Int(bitcast[DType.uint32](Float32(value))), 4)


# ---- the protobuf wire writers (an ONNX fixture's fields; moved here from parity_a_graphs.mojo by lane w22-core so
# parity_c_common2.mojo writes its ONNX files with the same bodies; the buffer parameter is `dst`, never `out`)


def pb_varint_put(mut dst: List[UInt8], v: Int):
    var u = UInt64(v)
    while u >= UInt64(0x80):  # small-loop(a varint's bytes: at most ten)
        dst.append(UInt8(Int(u & UInt64(0x7F))) | UInt8(0x80))
        u = u >> 7
    dst.append(UInt8(Int(u)))


def pb_key(mut dst: List[UInt8], num: Int, wire: Int):
    pb_varint_put(dst, num * 8 + wire)


def pb_int(mut dst: List[UInt8], num: Int, v: Int):
    pb_key(dst, num, 0)
    pb_varint_put(dst, v)


def pb_bytes(mut dst: List[UInt8], num: Int, b: List[UInt8]):
    pb_key(dst, num, 2)
    pb_varint_put(dst, len(b))
    dst.extend(b.copy())


def pb_str(mut dst: List[UInt8], num: Int, s: String):
    pb_bytes(dst, num, text_bytes(s))


def pb_float(mut dst: List[UInt8], num: Int, x: Float32):
    pb_key(dst, num, 5)
    put_le(dst, UInt64(bitcast[DType.uint32](x)), 4)


def pb_packed(mut dst: List[UInt8], num: Int, values: List[Int]):
    var inner = List[UInt8]()
    for i in range(len(values)):  # small-loop(a few ints)
        pb_varint_put(inner, values[i])
    pb_bytes(dst, num, inner)


def pb_packed_floats(mut dst: List[UInt8], num: Int, values: List[Float32]):
    var inner = List[UInt8](capacity=4 * len(values))
    for i in range(len(values)):  # small-loop(a few floats)
        put_le(inner, UInt64(bitcast[DType.uint32](values[i])), 4)
    pb_bytes(dst, num, inner)


def get_le(src: List[UInt8], at: Int, width: Int) raises -> Int:
    """The little-endian word of `width` bytes at `at` (the extent checked)."""
    if at < 0 or at + width > len(src):
        raise Error("model file: a header word at " + String(at) + " runs past the file's " + String(len(src))
                    + " bytes")
    var v = 0
    for k in range(width):  # small-loop(one word's bytes)
        v |= Int(src[at + k]) << (8 * k)
    return v


def crc32(data: List[UInt8]) -> UInt32:
    """CRC-32 (IEEE 802.3, reflected polynomial 0xEDB88320, initial and final xor 0xFFFFFFFF), as zip and gzip store it.
    One dependent chain over the bytes (serial by nature; a fixture file's few kilobytes). Known vector (the CRC
    catalogue's check value): crc32("123456789") = 0xCBF43926, asserted by `codec_self_check`."""
    var c = UInt32(0xFFFFFFFF)
    for i in range(len(data)):  # small-loop(a fixture file's bytes: a dependent chain)
        c ^= UInt32(data[i])
        for _ in range(8):  # small-loop(one byte's bits)
            c = (c >> 1) ^ (UInt32(0xEDB88320) if (c & 1) != 0 else UInt32(0))
    return c ^ UInt32(0xFFFFFFFF)


@always_inline
def _rotr(x: UInt32, n: UInt32) -> UInt32:
    return (x >> n) | (x << (UInt32(32) - n))


def sha256_hex(data: List[UInt8]) -> String:
    """SHA-256 (FIPS 180-4) of `data`, 64 lowercase hex digits: the check's own reference for a digest the library
    answers (lane parity-link; was core/sha256.mojo, the library's own code, which this linked program cannot compile
    in and which as the reference would have checked the library against itself). One-shot over a fixture's bytes;
    the blocks are a dependent chain (serial by nature). Known vectors (FIPS 180-4 appendix B): SHA-256("abc") =
    ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad; SHA-256("") =
    e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855; both asserted by `codec_self_check`."""
    var k: List[UInt32] = [
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    ]
    var h: List[UInt32] = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
                           0x5BE0CD19]
    var msg = data.copy()
    msg.append(0x80)
    while len(msg) % 64 != 56:  # small-loop(the padding bytes)
        msg.append(0)
    var bits = UInt64(len(data)) * 8
    for i in range(8):  # small-loop(the length's eight big-endian bytes)
        msg.append(UInt8((bits >> UInt64(56 - 8 * i)) & 255))
    var w = List[UInt32](length=64, fill=UInt32(0))
    for off in range(0, len(msg), 64):  # small-loop(the blocks: a dependent chain)
        for t in range(16):  # small-loop(the block's message words)
            var o = off + 4 * t
            w[t] = (UInt32(msg[o]) << 24) | (UInt32(msg[o + 1]) << 16) | (UInt32(msg[o + 2]) << 8) | UInt32(msg[o + 3])
        for t in range(16, 64):  # small-loop(the message schedule)
            var s0 = _rotr(w[t - 15], 7) ^ _rotr(w[t - 15], 18) ^ (w[t - 15] >> 3)
            var s1 = _rotr(w[t - 2], 17) ^ _rotr(w[t - 2], 19) ^ (w[t - 2] >> 10)
            w[t] = w[t - 16] + s0 + w[t - 7] + s1
        var v = h.copy()
        for t in range(64):  # small-loop(the compression rounds)
            var big1 = _rotr(v[4], 6) ^ _rotr(v[4], 11) ^ _rotr(v[4], 25)
            var t1 = v[7] + big1 + ((v[4] & v[5]) ^ ((~v[4]) & v[6])) + k[t] + w[t]
            var big0 = _rotr(v[0], 2) ^ _rotr(v[0], 13) ^ _rotr(v[0], 22)
            var t2 = big0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]))
            v[7] = v[6]
            v[6] = v[5]
            v[5] = v[4]
            v[4] = v[3] + t1
            v[3] = v[2]
            v[2] = v[1]
            v[1] = v[0]
            v[0] = t1 + t2
        for i in range(8):  # small-loop(the state words)
            h[i] = h[i] + v[i]
    comptime DIGITS = "0123456789abcdef"
    var out = String("")
    for i in range(8):  # small-loop(the state words)
        for j in range(8):  # small-loop(a word's hex digits)
            out += String(DIGITS[byte=Int((h[i] >> UInt32(28 - 4 * j)) & 15)])
    return out^


def text_bytes(text: String) -> List[UInt8]:
    """`text`'s UTF-8 bytes (a header, a member name, a fixture file's content): the one copy for every writer of the
    kit (was also parity_a_public.mojo `text_bytes` and a byte loop in `write_text` and in parity_a_graphs `pb_str`)."""
    var raw = text.as_bytes()
    var bytes = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):  # small-loop(a header or fixture text)
        bytes.append(raw[i])
    return bytes^


def codec_self_check() raises:
    """The check's own codec against its definitions' published vectors, so a wrong test-side CRC-32 or SHA-256 fails
    here in words and never makes a loader check fail for the wrong reason or pass vacuously: CRC-32 "123456789" =
    0xCBF43926; SHA-256 "abc" and ""; and a stored zip written by `saved_bytes` read back whole by `saved_members`."""
    var crc = crc32(text_bytes("123456789"))
    if crc != UInt32(0xCBF43926):
        raise Error("check codec: crc32('123456789') = " + String(crc) + ", not 0xCBF43926 (3421780262)")
    var abc = sha256_hex(text_bytes("abc"))
    if abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad":
        raise Error("check codec: sha256('abc') = " + abc)
    var empty = sha256_hex(List[UInt8]())
    if empty != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855":
        raise Error("check codec: sha256('') = " + empty)
    var back = saved_members(tag_file(String("mojolearn-model"), String("KMeans")))
    if len(back) != 2 or back[0].name != "estimator" or back[1].name != "format" or back[0].dtype != "<U6":
        raise Error("check codec: a written model file does not read back as its two sorted text members")


def npy_header_v1(descr: String, shape: List[Int]) -> List[UInt8]:
    """An npy format 1.0 header (C order), padded as core/native_archive_write.mojo `archive_prepare_member` and NumPy
    pad it: magic, version 1.0, the header length, the dict text, spaces and a newline to a multiple of 64 bytes."""
    var dims = String("(")
    for i in range(len(shape)):  # small-loop(a rank)
        if i > 0:
            dims += ", "
        dims += String(shape[i])
    if len(shape) == 1:
        dims += ","
    dims += ")"
    var body = text_bytes("{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + dims + ", }")
    var padding = 64 - ((10 + len(body) + 1) % 64)
    var out: List[UInt8] = [147, 78, 85, 77, 80, 89, 1, 0]  # \x93NUMPY 1.0
    put_le(out, UInt64(len(body) + padding + 1), 2)
    out.extend(body^)
    for _ in range(padding):  # small-loop(the header's padding)
        out.append(32)
    out.append(10)
    return out^


def _quoted(text: String, key: String) raises -> String:
    """The quoted value after `'key': '` in an npy dict text."""
    var at = text.find("'" + key + "': '")
    if at < 0:
        raise Error("model file: an npy header without " + key)
    var start = at + key.byte_length() + 5
    var end = text.find("'", start)
    return String(text[byte=start:end])


def _shape_of(text: String) raises -> List[Int]:
    """The `'shape': (a, b, ...)` tuple of an npy dict text."""
    var at = text.find("'shape': (")
    if at < 0:
        raise Error("model file: an npy header without shape")
    var start = at + 10
    var end = text.find(")", start)
    var out = List[Int]()
    var inside = String(text[byte=start:end])
    for tok in inside.split(","):  # small-loop(a rank)
        var d = String(String(tok).strip())
        if d.byte_length() > 0:
            out.append(Int(atol(d)))
    return out^


# ---- model file edits (the check's own codec: module note)


struct SavedMember(Movable):
    """One member of a model file as saved: its npy dtype, shape, element width and payload bytes."""

    var name: String
    var dtype: String
    var shape: List[Int]
    var width: Int
    var payload: List[UInt8]

    def __init__(out self, var name: String, var dtype: String, var shape: List[Int], width: Int,
                 var payload: List[UInt8]):
        self.name = name^
        self.dtype = dtype^
        self.shape = shape^
        self.width = width
        self.payload = payload^


def _slice(src: List[UInt8], start: Int, count: Int) raises -> List[UInt8]:
    if start < 0 or count < 0 or start + count > len(src):
        raise Error("model file: " + String(count) + " bytes at " + String(start) + " run past the file's "
                    + String(len(src)))
    var out = List[UInt8](length=count, fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=src.unsafe_ptr() + start, count=count)
    return out^


def saved_members(bytes: List[UInt8]) raises -> List[SavedMember]:
    """Every member of the model file `bytes` (its central directory, in its order), each a stored .npy whose header is
    read for dtype and shape and whose payload is copied out; the member name without its `.npy`. A member that is not
    stored, or whose CRC-32 is not its bytes', is refused in words."""
    var end = len(bytes) - 22
    while end >= 0 and get_le(bytes, end, 4) != 0x06054B50:  # small-loop(a zip comment's bytes, none written)
        end -= 1
    if end < 0:
        raise Error("model file: no zip end-of-directory record")
    var count = get_le(bytes, end + 10, 2)
    var at = get_le(bytes, end + 16, 4)
    var out = List[SavedMember]()
    for _ in range(count):  # small-loop(the file's members: a handful)
        if get_le(bytes, at, 4) != 0x02014B50:
            raise Error("model file: a central directory entry at " + String(at) + " has no signature")
        var method = get_le(bytes, at + 10, 2)
        var crc = get_le(bytes, at + 16, 4)
        var size = get_le(bytes, at + 20, 4)
        var name_len = get_le(bytes, at + 28, 2)
        var next = at + 46 + name_len + get_le(bytes, at + 30, 2) + get_le(bytes, at + 32, 2)
        var local = get_le(bytes, at + 42, 4)
        var name_bytes = _slice(bytes, at + 46, name_len)
        var name = String(StringSlice(unsafe_from_utf8=Span(name_bytes)))
        if method != 0:
            raise Error("model file: member " + name + " is compressed (method " + String(method)
                        + "); this reader takes stored members")
        var data_at = local + 30 + get_le(bytes, local + 26, 2) + get_le(bytes, local + 28, 2)
        var data = _slice(bytes, data_at, size)
        if Int(crc32(data)) != crc:
            raise Error("model file: member " + name + "'s CRC-32 is not its bytes'")
        if size < 10 or data[0] != 147:
            raise Error("model file: member " + name + " is not an .npy")
        var header_len = get_le(data, 8, 2)
        var header_bytes = _slice(data, 10, header_len)
        var header = String(StringSlice(unsafe_from_utf8=Span(header_bytes)))
        var dtype = _quoted(header, "descr")
        var digits = String(dtype[byte=2:])
        var width = Int(atol(digits)) * (4 if dtype.startswith("<U") or dtype.startswith(">U") else 1)
        var stem = name.copy()
        if name.endswith(".npy"):
            stem = String(name[byte=0:name.byte_length() - 4])
        out.append(SavedMember(stem^, dtype^, _shape_of(header), width, _slice(data, 10 + header_len,
                                                                                size - 10 - header_len)))
        at = next
    return out^


def saved_index(members: List[SavedMember], name: String) raises -> Int:
    for i in range(len(members)):  # small-loop(the file's members)
        if members[i].name == name:
            return i
    raise Error("the model file holds no member '" + name + "'")


def saved_bytes(members: List[SavedMember]) raises -> List[UInt8]:
    """The model file of `members` (each as given, sorted by name as the core's writers order them), written with the
    core's records (module note): per member its local header, its npy header and payload; the central directory;
    the end record."""
    var order = List[Int](capacity=len(members))
    for i in range(len(members)):  # small-loop(the file's members: insertion by name)
        var j = len(order)
        order.append(i)
        # String `<` as core/archive_member_module.mojo's insertion compiles it (no compiled `>` on String found)
        while j > 0 and members[i].name < members[order[j - 1]].name:  # small-loop(the members placed so far)
            order[j] = order[j - 1]
            j -= 1
        order[j] = i
    var out = List[UInt8]()
    var directory = List[UInt8]()
    for k in range(len(order)):  # driver-loop: over the members, dependent offsets
        ref m = members[order[k]]
        var name = text_bytes(m.name + ".npy")
        var data = npy_header_v1(m.dtype, m.shape)
        data.extend(m.payload.copy())
        var crc = UInt64(crc32(data))
        var offset = len(out)
        put_le(out, 0x04034B50, 4)
        var local: List[UInt64] = [20, 0, 0, 0, 33]
        for w in local:  # small-loop(five header words)
            put_le(out, w, 2)
        put_le(out, crc, 4)
        put_le(out, UInt64(len(data)), 4)
        put_le(out, UInt64(len(data)), 4)
        put_le(out, UInt64(len(name)), 2)
        put_le(out, 0, 2)
        out.extend(name.copy())
        out.extend(data.copy())
        put_le(directory, 0x02014B50, 4)
        var central: List[UInt64] = [(3 << 8) | 20, 20, 0, 0, 0, 33]
        for w in central:  # small-loop(six header words)
            put_le(directory, w, 2)
        put_le(directory, crc, 4)
        put_le(directory, UInt64(len(data)), 4)
        put_le(directory, UInt64(len(data)), 4)
        put_le(directory, UInt64(len(name)), 2)
        put_le(directory, 0, 8)  # extra, comment, disk, internal attributes: four zero words of two bytes
        put_le(directory, UInt64(0o644 << 16), 4)
        put_le(directory, UInt64(offset), 4)
        directory.extend(name^)
    var at = len(out)
    out.extend(directory.copy())
    put_le(out, 0x06054B50, 4)
    put_le(out, 0, 4)
    put_le(out, UInt64(len(order)), 2)
    put_le(out, UInt64(len(order)), 2)
    put_le(out, UInt64(len(directory)), 4)
    put_le(out, UInt64(at), 4)
    put_le(out, 0, 2)
    return out^


def text_member(name: String, text: String) -> SavedMember:
    """A text member as np.savez writes a str (core/native_archive_write.mojo `archive_string`): '<U<n>' of shape (1,),
    one UTF-32 little-endian code point per character (one NUL for an empty text)."""
    var payload = List[UInt8]()
    var count = 0
    for point in text.codepoints():  # small-loop(a short text's characters)
        put_le(payload, UInt64(Int(point)), 4)
        count += 1
    if count == 0:
        put_le(payload, 0, 4)
        count = 1
    var shape: List[Int] = [1]
    return SavedMember(name.copy(), "<U" + String(count), shape^, 4 * count, payload^)


def tag_file(format_tag: String, estimator: String) raises -> List[UInt8]:
    """A model file of two text members, `format` and `estimator` (what np.savez wrote in the old test)."""
    var members = List[SavedMember]()
    members.append(text_member("format", format_tag))
    members.append(text_member("estimator", estimator))
    return saved_bytes(members)


def npy_f32(shape: List[Int], values: List[Float32]) raises -> List[UInt8]:
    """A float32 .npy file's bytes (version 1 header, C order)."""
    var out = npy_header_v1(String("<f4"), shape)
    var at = len(out)
    out.resize(at + 4 * len(values), UInt8(0))
    if len(values) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr().unsafe_bitcast[UInt8](), count=4 * len(values))
    return out^


def npy_i64(shape: List[Int], values: List[Int64]) raises -> List[UInt8]:
    """An int64 .npy file's bytes."""
    var out = npy_header_v1(String("<i8"), shape)
    var at = len(out)
    out.resize(at + 8 * len(values), UInt8(0))
    if len(values) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr().unsafe_bitcast[UInt8](), count=8 * len(values))
    return out^


def gzip_stored(data: List[UInt8]) -> List[UInt8]:
    """`data` as one gzip member (RFC 1952) of STORED deflate blocks (RFC 1951 BTYPE 00, at most 65535 bytes each):
    the header (no name, no time), the blocks, the CRC-32 and the length. Every inflater reads it (a `.nii.gz` file of
    the medimage suite; was the core's zlib deflate, formats/formats_io.mojo `mi_gzip`, which this program cannot
    compile in)."""
    var out: List[UInt8] = [0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255]
    var at = 0
    while True:  # small-loop(the 64 KiB blocks of a small file)
        var n = min(len(data) - at, 65535)
        out.append(UInt8(1) if at + n == len(data) else UInt8(0))  # BFINAL on the last block; BTYPE 00
        put_le(out, UInt64(n), 2)
        put_le(out, UInt64(n ^ 0xFFFF), 2)
        for i in range(n):  # small-loop(one block's bytes)
            out.append(data[at + i])
        at += n
        if at >= len(data):
            break
    put_le(out, UInt64(crc32(data)), 4)
    put_le(out, UInt64(len(data) & 0xFFFFFFFF), 4)
    return out^


def i32_words(payload: List[UInt8]) -> List[Int32]:
    """A little-endian int32 payload as Int32 words."""
    var n = len(payload) // 4
    var out = List[Int32](length=n, fill=0)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr().unsafe_bitcast[UInt8](), src=payload.unsafe_ptr(), count=4 * n)
    return out^


def i32_payload(words: List[Int32]) -> List[UInt8]:
    var out = List[UInt8](length=4 * len(words), fill=UInt8(0))
    if len(words) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=words.unsafe_ptr().unsafe_bitcast[UInt8](), count=4 * len(words))
    return out^


def i64_payload_of_i32(words: List[Int32]) -> List[UInt8]:
    """int32 words widened to a little-endian int64 payload (a cast the loader must refuse)."""
    var wide = List[Int64](capacity=len(words))
    for i in range(len(words)):  # small-loop(a small index's rows)
        wide.append(Int64(words[i]))
    var out = List[UInt8](length=8 * len(wide), fill=UInt8(0))
    if len(wide) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=wide.unsafe_ptr().unsafe_bitcast[UInt8](), count=8 * len(wide))
    _ = len(wide)  # read by the copy above; its last named use was inside the call's arguments (AGENTS.md part 6)
    return out^

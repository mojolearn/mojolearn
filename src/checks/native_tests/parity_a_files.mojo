# SPDX-License-Identifier: Apache-2.0
"""File fixtures of the parity_a_* suites (lane checks-a run 4, 2026-12-09; helper module, no `main`): a scratch
directory per check (made under TMPDIR, removed by the check), byte and text files written into it, and MODEL FILE
EDITS done through the core's own archive codec, so an edited file is a well-formed archive (CRCs and headers written
by core/archive_member_common.mojo `archive_zip_bytes`) whose ONE changed member is what a loader is asked about.

The directory helpers are the forms of lane checks-c's checks/native_tests/parity_c_common2.mojo (`scratch_dir`,
`drop_dir`, `write_bytes`, `write_text`, `read_bytes`), copied here (this lane does not import that lane's files).
Nothing is committed as a binary: every fixture file is written by the check that reads it.
"""
from std.os import getenv, mkdir, rmdir, remove, listdir
from std.os.path import isdir
from std.ffi import c_int, external_call
from std.memory import unsafe_memcpy
from core.archive_member_common import archive_members_of, archive_zip_bytes
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_string
from core.native_archive_writer import archive_add_named
from core.native_archive_npy_header import npy_header_v1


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
    var b = List[UInt8](capacity=text.byte_length())
    for c in text.as_bytes():  # small-loop(a fixture file's bytes: at most a few kilobytes)
        b.append(c)
    write_bytes(path, b)


def read_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


# ---- model file edits (the core's codec reads the file, the core's writer writes it back)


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


def saved_members(bytes: List[UInt8]) raises -> List[SavedMember]:
    """Every member of the model file `bytes`, decoded by the core (core/archive_member_common.mojo
    `archive_members_of`, the loader's own read), each payload copied out."""
    var decoded = archive_members_of(Int(bytes.unsafe_ptr()), len(bytes))
    var out = List[SavedMember]()
    for i in range(len(decoded)):  # small-loop(the file's members: a handful)
        ref lay = decoded[i].layout
        var payload = List[UInt8](length=lay.payload.size, fill=UInt8(0))
        if lay.payload.size > 0:
            unsafe_memcpy(dest=payload.unsafe_ptr(),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=lay.payload.address),
                          count=lay.payload.size)
        out.append(SavedMember(decoded[i].name.copy(), lay.dtype.copy(), lay.shape.copy(), lay.width, payload^))
    _ = len(bytes)  # (the stored payloads are views of these bytes: alive past the copies)
    return out^


def saved_index(members: List[SavedMember], name: String) raises -> Int:
    for i in range(len(members)):  # small-loop(the file's members)
        if members[i].name == name:
            return i
    raise Error("the model file holds no member '" + name + "'")


def saved_bytes(members: List[SavedMember]) raises -> List[UInt8]:
    """The model file of `members` (each as given), written by the core's writer in name order."""
    var out = List[NativeArchiveMember]()
    for i in range(len(members)):  # small-loop(the file's members)
        archive_add_named(out, archive_owned(members[i].name.copy(), members[i].dtype.copy(), members[i].shape.copy(),
                                             members[i].width, members[i].payload.copy()))
    return archive_zip_bytes(out)


def tag_file(format_tag: String, estimator: String) raises -> List[UInt8]:
    """A model file of two text members, `format` and `estimator` (what np.savez wrote in the old test)."""
    var out = List[NativeArchiveMember]()
    archive_add_named(out, archive_string("format", format_tag))
    archive_add_named(out, archive_string("estimator", estimator))
    return archive_zip_bytes(out)


def npy_f32(shape: List[Int], values: List[Float32]) raises -> List[UInt8]:
    """A float32 .npy file's bytes (version 1 header from the core's writer, C order)."""
    var out = npy_header_v1(String("<f4"), False, shape)
    var at = len(out)
    out.resize(at + 4 * len(values), UInt8(0))
    if len(values) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr() + at, src=values.unsafe_ptr().bitcast[UInt8](), count=4 * len(values))
    return out^


def npy_i64(shape: List[Int], values: List[Int64]) raises -> List[UInt8]:
    """An int64 .npy file's bytes."""
    var out = npy_header_v1(String("<i8"), False, shape)
    var at = len(out)
    out.resize(at + 8 * len(values), UInt8(0))
    if len(values) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr() + at, src=values.unsafe_ptr().bitcast[UInt8](), count=8 * len(values))
    return out^


def i32_words(payload: List[UInt8]) -> List[Int32]:
    """A little-endian int32 payload as Int32 words."""
    var n = len(payload) // 4
    var out = List[Int32](length=n, fill=0)
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr().bitcast[UInt8](), src=payload.unsafe_ptr(), count=4 * n)
    return out^


def i32_payload(words: List[Int32]) -> List[UInt8]:
    var out = List[UInt8](length=4 * len(words), fill=UInt8(0))
    if len(words) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=words.unsafe_ptr().bitcast[UInt8](), count=4 * len(words))
    return out^


def i64_payload_of_i32(words: List[Int32]) -> List[UInt8]:
    """int32 words widened to a little-endian int64 payload (a cast the loader must refuse)."""
    var wide = List[Int64](capacity=len(words))
    for i in range(len(words)):  # small-loop(a small index's rows)
        wide.append(Int64(words[i]))
    var out = List[UInt8](length=8 * len(wide), fill=UInt8(0))
    if len(wide) > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=wide.unsafe_ptr().bitcast[UInt8](), count=8 * len(wide))
    return out^

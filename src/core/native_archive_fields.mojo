# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A model file's field readers: the index of a named member, its text, its dtype words and the exact-dtype refusal.
Moved unchanged out of glm/native_archive_linear.mojo by lane untangle-front (2026-12-09): core/native_archive_reader.mojo
and the archive readers of preprocessing/, cholesky/ and autograd/ read them as well as the linear one, and shared code
never imports family code. Same statements: no bit moves."""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_unicode import archive_text_string
from core.native_archive_scalar_text import archive_scalar_text, archive_bytes_repr


def native_archive_field_index(members: List[NativeArchiveDecoded], name: String) -> Int:
    for i in range(len(members)):
        if members[i].name == name:
            return i
    return -1


def native_archive_field(members: List[NativeArchiveDecoded], name: String) raises -> Int:
    var index = native_archive_field_index(members, name)
    if index >= 0:
        return index
    raise Error("mojolearn: model file is missing field '" + name + "'")


def native_archive_string(members: List[NativeArchiveDecoded], name: String,
                          numpy: Bool, print_mode: Int) raises -> String:
    var index = native_archive_field(members, name)
    if members[index].layout.kind == 0 and not numpy:
        raise Error("model string field " + name + " is not text")
    if members[index].layout.count == 0:
        raise Error("model string field is empty")
    if members[index].layout.kind == 1:
        return archive_text_string(members[index].texts[0].points)
    if members[index].layout.kind == 2:
        return archive_bytes_repr(members[index].texts[0].bytes)
    return archive_scalar_text(members[index].layout.payload, members[index].layout.dtype, print_mode)


def native_archive_dtype(member: NativeArchiveDecoded, numpy: Bool) -> String:
    if member.layout.kind:
        if member.layout.count == 0:
            return "list"
        return "<U" if member.layout.kind == 1 else "|S"
    if numpy and member.layout.dtype == "<u1":
        return "|u1"
    return member.layout.dtype


def native_archive_exact(members: List[NativeArchiveDecoded], name: String,
                         dtype: String, numpy: Bool) raises -> Int:
    var index = native_archive_field(members, name)
    if members[index].layout.kind != 0 or members[index].layout.dtype != dtype:
        raise Error("mojolearn: model field '" + name + "' has dtype " + native_archive_dtype(members[index], numpy)
                    + ", the format stores " + dtype + "; refusing to cast a model file")
    return index


def native_archive_needs_float_text(members: List[NativeArchiveDecoded]) -> Bool:
    for i in range(len(members)):
        if members[i].name == "format" or members[i].name == "estimator" or members[i].name == "numeric_mode":
            if members[i].layout.kind == 0 and members[i].layout.count > 0 and members[i].layout.dtype.startswith("<f"):
                return True
    return False


def native_archive_ancestry_matches(saved_as: String, ancestry: List[String]) -> Bool:
    for name in ancestry:
        if name == saved_as:
            return True
    return False

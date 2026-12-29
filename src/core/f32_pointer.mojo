# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The float32 word pointer shared by the input casts (core/cast_in.mojo,
core/label_cast.mojo) and the sequence ops (sequence/ops.mojo, which defined
it until lane thin-edges-1, 2026-11-28, and still exports it). It lives here
so that a family that only casts its input does not import the sequence ops."""
comptime FP = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def floats_of(values: List[Float32]) -> FP:
    """A host list as the words a unit takes: the one place its address is taken. The caller names the list again after the
    last unit that reads it (tools/pointer_lifetime_lint.py follows this name and the next)."""
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def ids_of(values: List[Int32]) -> FP:
    """The same of int32 words, which a unit reads by their bits."""
    return FP(unsafe_from_address=Int(values.unsafe_ptr()))

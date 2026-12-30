# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One call of an x_cnn entry, shared by the CNN layers' runs (lane
doorsplit-cnn-xseq, 2026-11-11): the entry as an `EntryRef`, plain address and
handle words, shape words and scalars.
"""
from core.entry_table import EntryRef, entry_ref_call
from x_cnn.xcnn_entry_table import XC_RES_UPLOAD

comptime XcnnF32P = MutPointer[Float32, MutUntrackedOrigin]


def xcnn_run_call_f(entry: EntryRef, op: Int, addrs: List[Int], ints: List[Int],
                    floats: List[Float64]) raises -> Int:
    """One x_cnn operation (`XC_*`) through the image's resolved native
    entry: one indirect call. Plain words only; the caller keeps every
    addressed buffer alive and has released the GIL."""
    return entry_ref_call(entry, op, addrs, ints, floats)


def xcnn_run_call(entry: EntryRef, op: Int, addrs: List[Int], ints: List[Int]) raises -> Int:
    """`xcnn_run_call_f` for the operations that read no Float64 scalar (no
    empty float List is built)."""
    var result = entry_ref_call(entry, op, Int(addrs.unsafe_ptr()), len(addrs), Int(ints.unsafe_ptr()), len(ints), 0, 0)
    # Raw span addresses do not themselves retain their List owners.
    _ = addrs
    _ = ints
    return result


def xcnn_run_fixed[NA: Int](entry: EntryRef, op: Int, addrs: Array[Int, NA], ints: List[Int]) raises -> Int:
    """`xcnn_run_call` with the operation's fixed address words in an inline
    envelope on the caller's frame (no heap per layer op per batch); `ints`
    is a word List the caller already built (a parameter plan)."""
    var result = entry_ref_call(entry, op, Int(addrs.unsafe_ptr()), NA, Int(ints.unsafe_ptr()), len(ints), 0, 0)
    # Integer addresses carry no lifetime: keep the request past the call.
    _ = addrs
    _ = ints
    return result


def xcnn_run_fixed2[NA: Int, NP: Int](entry: EntryRef, op: Int, addrs: Array[Int, NA],
                                      ints: Array[Int, NP]) raises -> Int:
    """`xcnn_run_call` with both fixed request envelopes inline: no heap."""
    var floats: Array[Float64, 0] = []
    return entry_ref_call(entry, op, addrs, ints, floats)


def xcnn_run_upload(entry: EntryRef, h: Int, src: Int, count: Int) raises:
    """`_Dev.upload(name, a)`'s transfer (bindings/xcnn_common_door.mojo `xcnn_dev_upload`: the same operation and
    words): `count` float32 words from host `src` into resident array `h`, which the caller allocated through the
    layer's resident-array table. For a RUN that uploads a host operand as its first step (lane FW-CNN, wave 6)."""
    var req_addrs: Array[Int, 2] = [h, src]
    var req_words: Array[Int, 1] = [count]
    _ = xcnn_run_fixed2(entry, XC_RES_UPLOAD, req_addrs, req_words)


# ---------------------------------------------------------------- shape words

def xcnn_size(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):  # driver-loop: over shape words
        n *= shape[i]
    return n


# ---------------------------------------------------------------- host words

def xcnn_run_fill_f32(dst: Int, count: Int, value: Float32):
    """`count` float32 words at address `dst` set to `value`."""
    var words = XcnnF32P(unsafe_from_address=dst)
    for i in range(count):  # driver-loop: over a small per-channel parameter block
        words[unsafe_offset=i] = value

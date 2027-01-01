# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A freed resident tensor is closed (sequence/seq_tensor.mojo `seq_tensor_free`, which an optimizer's step on device
parameters runs for every host gradient it uploaded, sequence/opt_public_device.mojo `_free`, and a verify test for every
array it lent, sequence/verify_lend_run.mojo): its handle is refused by the next read and by a second free, and its slot
is the next tensor's. No verify test can see it: a tensor kept open changes no answer. The fault arm
sequence/checks/sabotage/coverage_seq_tensor_free.patch is caught here (tools/identity_lanes/native_faults.checks).

Expected values from the pool's own rule: handles count from 1, and a new tensor takes the lowest closed slot. This process
opens no other resident tensor."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from sequence.seq_tensor import (
    seq_tensor_alloc, seq_tensor_alloc_many, seq_tensor_download, seq_tensor_free, seq_tensor_span, seq_tensor_upload,
)


def _read_is_refused(handle: Int) raises -> Bool:
    """Whether a read of the first of `handle`'s floats is refused because the handle is not open."""
    var words = List[Float32](length=1, fill=Float32(0))
    var refused = False
    try:
        _ = seq_tensor_download(handle, Int(words.unsafe_ptr()), 1)
    except error:
        refused = String(error).find("is not open") >= 0
    _ = len(words)  # written through its address above
    return refused


def test_a_freed_handle_is_closed_and_its_slot_is_the_next_tensors() raises:
    var kept = seq_tensor_alloc(3, True)
    var handle = seq_tensor_alloc(4, True)
    var words = List[Float32](length=4, fill=Float32(-1))
    _ = seq_tensor_download(handle, Int(words.unsafe_ptr()), 4)
    require(words[0] == Float32(0) and words[3] == Float32(0), "a tensor made of zeros")
    _ = seq_tensor_free(handle)
    require(_read_is_refused(handle), "a freed handle is not open")
    require(not _read_is_refused(kept), "the tensor beside it stays open")
    var twice = False
    try:
        _ = seq_tensor_free(handle)
    except error:
        twice = String(error).find("is not open") >= 0
    require(twice, "a second free is refused")
    var again = seq_tensor_alloc(2, True)
    require(again == handle, "the freed slot is the next tensor's")
    _ = seq_tensor_free(again)
    _ = seq_tensor_free(kept)


def test_slices_of_one_allocation_close_apart_and_the_allocation_goes_with_the_last() raises:
    """Lane w1439 (the pool's V4): three tensors made together are slices of one allocation, one behind another; the middle
    one closed, the other two read back the words they held; the allocation's place is the next one's only after the
    third is closed. By the pool's own rule: slices at floats 0, 2 and 5 of 7."""
    var sizes: List[Int] = [2, 3, 2]
    var hs = seq_tensor_alloc_many(sizes, True)
    require(len(hs) == 3, "a handle a size")
    var left: List[Float32] = [1.0, 2.0]
    var right: List[Float32] = [5.0, 6.0]
    _ = seq_tensor_upload(hs[0], Int(left.unsafe_ptr()), 2)
    _ = seq_tensor_upload(hs[2], Int(right.unsafe_ptr()), 2)
    _ = len(left)  # read through their addresses above
    _ = len(right)
    var span = seq_tensor_span(hs)
    require(span[0] >= 0 and span[1] == 0 and span[2] == 7, "three slices of one allocation, one behind another")
    _ = seq_tensor_free(hs[1])
    require(_read_is_refused(hs[1]), "the middle slice is closed")
    var got = List[Float32](length=4, fill=Float32(-1))
    _ = seq_tensor_download(hs[0], Int(got.unsafe_ptr()), 2)
    _ = seq_tensor_download(hs[2], Int(got.unsafe_ptr()) + 8, 2)
    require(got[0] == Float32(1) and got[1] == Float32(2) and got[2] == Float32(5) and got[3] == Float32(6),
            "the slices beside a closed one hold their words")
    var ends: List[Int] = [hs[0], hs[2]]
    require(seq_tensor_span(ends)[0] == -1, "two slices with a gap between them are no run")
    _ = seq_tensor_free(hs[0])
    var other = seq_tensor_alloc(1, True)
    var one: List[Int] = [other]
    require(seq_tensor_span(one)[0] != span[0], "an allocation with an open slice keeps its place")
    _ = seq_tensor_free(hs[2])
    _ = seq_tensor_free(other)
    var again = seq_tensor_alloc(1, True)
    var last: List[Int] = [again]
    require(seq_tensor_span(last)[0] == span[0], "the allocation's place is free after its last slice is closed")
    _ = seq_tensor_free(again)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

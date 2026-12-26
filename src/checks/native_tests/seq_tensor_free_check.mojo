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
from sequence.seq_tensor import seq_tensor_alloc, seq_tensor_download, seq_tensor_free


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

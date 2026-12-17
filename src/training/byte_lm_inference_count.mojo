# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""How many times this process uploaded an inference model's parameters to a GPU (2026-12-17): one count per
`ByteInferenceSession` built (training/byte_lm_inference.mojo), read by the native check that shows the parameters
are uploaded once per model and kept, not once per call (tests/native/byte_lm_inference_device_check.mojo).

A process-wide named slot (core/shared_slot.mojo), so the check reads the count the GPU library wrote: every module of
the process finds the one slot by its name. One atomic add per upload (once per model, never per call); nothing else
reads it. No other state.
"""
from std.atomic import Atomic, Ordering
from core.shared_slot import SharedSlot


struct ByteInferenceCounts(Defaultable, Movable):
    """The upload count, one Int64 word."""
    var words: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.words = List[Int64](length=1, fill=Int64(0))


comptime _COUNTS = SharedSlot[ByteInferenceCounts, "MojolearnByteInferenceCountsV1", 1]


def byte_inference_upload_counted():
    """One upload of a model's parameters (quiet: a count is never a reason to refuse an upload)."""
    try:
        var slot = _COUNTS.get_or_create_ptr()
        _ = Atomic.fetch_add[ordering=Ordering.RELAXED](
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr())), Int64(1))
    except:
        pass


def byte_inference_uploads() raises -> Int:
    """The uploads counted in this process so far."""
    var slot = _COUNTS.get_or_create_ptr()
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(slot[].words.unsafe_ptr()))))

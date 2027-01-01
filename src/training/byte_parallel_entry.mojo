# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRAINING CELL OF LanguageModelTrainer(devices=), ASKED BY THE LmByte MEMBER (lane w540-p4, NO_DUPLICATES P4,
2026-12-20). The class the retired multi-device byte LM trainer class is gone: its training cell (training/
cross_vendor_trainer_member.mojo `CrossTrainerCell`: the cooperative session over the listed devices, the schedule
session, the kept buffers) is now held by a LanguageModelTrainer made with `devices`, built ONCE from the trainer's own
state at its construction and kept until the trainer is freed (training/byte_lm_member.mojo `LmTrainerCell.parallel`).

This module is the meta unit's (the cell's code is there: capi/split/unit_meta.mojo answers
core/seam_ids_w57.mojo SEAM_BYTE_PARALLEL with `byte_parallel_run`). The single library publishes
`byte_parallel_v1` under core/byte_parallel_words.mojo BYTE_PARALLEL_LATE_KEY (core/seam_meta_state.mojo
`seam_meta_publish_late`, before an LmByte construction), which training/seam_byte_parallel.mojo calls: the LmByte
member never imports this module (this module imports it back through the state copy's seam), so no module cycle.

The operations and their words: core/byte_parallel_words.mojo. Every operation is one direct call of the cell's own
function; nothing is copied here but the device list of NEW.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.abi.abi_core import MemberCall
from core.byte_parallel_words import BP_NEW, BP_FREE, BP_STEP, BP_STATE, BP_GRADIENTS, BP_QUERY, BP_INFO, BP_GATHER
from training.cross_vendor_trainer_member import (
    cross_lm_state_copy, cross_trainer_new, cross_trainer_free, cross_trainer_step_into, cross_trainer_state_into,
    cross_trainer_gradients_into, cross_trainer_query, cross_trainer_info, cross_trainer_gather,
)

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _word(words: Int, count: Int, at: Int) raises -> Int:
    if at >= count:
        raise Error("RuntimeError: mojolearn core: a devices training request has " + String(count) + " words; word "
                    + String(at) + " is missing")
    return _IntP(unsafe_from_address=words)[unsafe_offset=at]


def byte_parallel_run(words: Int, count: Int) raises -> Int:
    """One operation (module note) over the int words at `words` (`count` of them; the operation first)."""
    var op = _word(words, count, 0)
    if op == BP_NEW:
        var n = _word(words, count, 6)
        var devices = List[Int](capacity=max(n, 0))
        for i in range(n):  # small-loop(the trainer's device indices, once per construction)
            devices.append(_word(words, count, 7 + i))
        return cross_trainer_new(cross_lm_state_copy(_word(words, count, 1)), devices, _word(words, count, 2),
                                 _word(words, count, 3) != 0, _word(words, count, 4) != 0, _word(words, count, 5))
    if op == BP_FREE:
        cross_trainer_free(_word(words, count, 1))
        return 0
    if op == BP_STEP:
        return cross_trainer_step_into(_word(words, count, 1), _word(words, count, 2), _word(words, count, 3))
    if op == BP_STATE:
        var text = cross_trainer_state_into(_word(words, count, 1), _word(words, count, 2), _word(words, count, 3),
                                            _word(words, count, 4), _word(words, count, 5))
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=_word(words, count, 6))[] = text^
        return 0
    if op == BP_GRADIENTS:
        cross_trainer_gradients_into(_word(words, count, 1), _word(words, count, 2))
        return 0
    if op == BP_QUERY:
        cross_trainer_query(_word(words, count, 1),
                            MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=_word(words, count, 2)),
                            _word(words, count, 3))
        return 0
    if op == BP_INFO:
        return cross_trainer_info(_word(words, count, 1), _word(words, count, 2))
    if op == BP_GATHER:
        return cross_trainer_gather(_word(words, count, 1),
                                    MutPointer[MemberCall, MutUntrackedOrigin](unsafe_from_address=_word(words, count, 2)))
    raise Error("RuntimeError: mojolearn core: unknown devices training operation " + String(op))


def byte_parallel_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                     result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry published under BYTE_PARALLEL_LATE_KEY (module note): the int words are the request, the result word
    the operation's answer. No addresses or floats are read."""
    _ = operation
    _ = aa
    _ = na
    _ = ff
    _ = nf
    try:
        var answer = byte_parallel_run(pp, np)
        if result != 0:
            _IntP(unsafe_from_address=result)[] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

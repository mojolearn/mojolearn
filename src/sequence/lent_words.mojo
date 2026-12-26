# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXECUTOR'S FORM OF core/lent_io.mojo (lane w923, 2026-12-25): the arrays of a layer function that runs on an
executor (sequence/exec_trait.mojo), each given as a host address or, where the array was lent on the device, as a
hand-off word (negative: core/fold_x_word.mojo). The device executor runs on the session's context
(core/session_context.mojo), whose queue wrote the lent words, so its launches read and write them where they lie: they
are named as a buffer of the executor for the call (DeviceExec.adopt) and forgotten after its wait (`exec_free`), and
nothing is copied or allocated for one. An ordinary call pays one compare an array; the CPU executor, which is lent
nothing, compiles none. State: none."""
from core.lent_io import is_lent_word, lent_ptr
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP


@always_inline
def exec_lent[E: Exec](address: Int) -> Bool:
    """Whether `address` is a hand-off word of this executor's call."""
    comptime if E.IS_DEVICE:
        return is_lent_word(address)
    else:
        return False


def _adopted[E: Exec](mut ex: E, address: Int, count: Int) raises -> FP:
    var words = FP(unsafe_from_address=lent_ptr(address, count))
    comptime if E.IS_DEVICE:
        rebind[DeviceExec](ex).adopt(words, count)
    return words


def exec_in[E: Exec](mut ex: E, address: Int, count: Int) raises -> FP:
    """The executor-side words of an input of `count` 4-byte elements: the lent ones, or a new buffer they are uploaded
    into."""
    if exec_lent[E](address):
        return _adopted(ex, address, count)
    var words = ex.alloc(count)
    ex.upload(words, FP(unsafe_from_address=address), count)
    return words


def exec_out[E: Exec](mut ex: E, address: Int, count: Int) raises -> FP:
    """Where the launches write an answer of `count` elements: its own device words (not cleared), or a new buffer."""
    if exec_lent[E](address):
        return _adopted(ex, address, count)
    return ex.alloc(count)


def exec_land[E: Exec](mut ex: E, address: Int, words: FP, count: Int) raises:
    """The end of `exec_out`'s answer: its download, queued (written at the next sync); nothing for one that stays."""
    if not exec_lent[E](address):
        ex.download_async(FP(unsafe_from_address=address), words, count)


def exec_put[E: Exec](mut ex: E, words: FP, value: FP, count: Int) raises:
    """`count` words of the executor's own at `value` copied into the lent answer `words` (`exec_out`), queued: for an
    answer a graph made in storage of its own."""
    comptime if E.IS_DEVICE:
        rebind[DeviceExec](ex).copy(words, value, count)


def exec_free[E: Exec](mut ex: E, address: Int, words: FP) raises:
    """The end of `exec_in` / `exec_out` after the executor's wait: `ex.free` of a buffer made here, the lent words
    forgotten (they stay their owner's)."""
    comptime if E.IS_DEVICE:
        if is_lent_word(address):
            rebind[DeviceExec](ex).disown(words)
            return
    ex.free(words)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The device image's sequence operations of the whole-model descriptor
# (sequence/neural_model_ops.mojo SEQ_LAYER_NORM .. SEQ_MOE_WEIGHTS_FREE).
# RUN only: typed words in, typed words out, no Python object and no Python
# import (lane dw-autograd-seq, 2026-11-21). The operations both images serve go
# to sequence/sequence_ops_dispatch.mojo; the resident MoE weights exist in this
# image only. (33 .. 41, resident tensors and the layers over them, were the old
# Python package's; nothing called them, lane w1083.)
#
# Per operation (aa = addresses, pp = ints, ff = floats; `result` is the one
# word the descriptor returns):
#   SEQ_MOE_FORWARD / SEQ_MOE_BACKWARD with a seventh int word > 0: that word
#       is a SEQ_MOE_WEIGHTS_PUT handle whose device copies are read instead
#       of aa[1..3] (the branch the Python entries of the same name held).
#       SEQ_MOE_BACKWARD may carry three more words (pp 7..9): resident x, dy
#       and dx handles read and written in place (aa[0], aa[4], aa[5] unread).
#   SEQ_MOE_WEIGHTS_PUT   aa [router, gate_up, down]  pp [E, D, F]
#                         result = the weights' handle (> 0)
#   SEQ_MOE_WEIGHTS_FREE  pp [handle]
#
# OWNERSHIP. A SEQ_MOE_WEIGHTS_PUT handle belongs to the caller until its one
# SEQ_MOE_WEIGHTS_FREE. The registries are not locked: the door calls every
# one of these with the GIL held (as the Python entries ran).
#
# Not split across cores here: each operation is one registry step or one
# kernel call on the device queue.
from core.native_descriptor_call import native_descriptor_words
from autograd.arg_words import fptr_word
from autograd.route_ops import moe_backward_addrs, moe_backward_io
from sequence.exec_device import DeviceExec
from sequence.layer_ops_impl import moe_forward_run_impl
from sequence.seq_tensor import seq_tensor_ptr
from sequence.moe_weights import moe_weights_put, moe_weights_ptrs, moe_weights_free
from sequence.sequence_ops_dispatch import sequence_ops_execute, sequence_ops_floats
from sequence.neural_model_ops import SEQ_CROSS_ENTROPY, SEQ_CLIP_NORM
from sequence.neural_model_ops import (  # the leaf (audit w981a): no fit is read here
    SEQ_LAYER_NORM, SEQ_MOE_FORWARD, SEQ_MOE_BACKWARD,
    SEQ_MOE_WEIGHTS_PUT, SEQ_MOE_WEIGHTS_FREE,
)


def _seq_slice(words: List[Int], start: Int, count: Int) raises -> List[Int]:
    if start < 0 or count < 0 or start + count > len(words):
        raise Error("native sequence: a word list runs past the descriptor")
    var result = List[Int](capacity=count)
    for i in range(count):  # driver-loop: over one layer call's handle / option words
        result.append(words[start + i])
    return result^


def sequence_ops_device_execute(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises -> Int:
    if op == SEQ_LAYER_NORM or op == SEQ_CROSS_ENTROPY or op == SEQ_CLIP_NORM:
        var norm_ex = DeviceExec()
        return sequence_ops_execute(norm_ex, op, aa, na, pp, np, ff, nf)
    var addresses = native_descriptor_words(aa, na)
    var ints = native_descriptor_words(pp, np)
    if op == SEQ_MOE_FORWARD or op == SEQ_MOE_BACKWARD:
        var ex = DeviceExec()
        if (np != 7 and not (np == 10 and op == SEQ_MOE_BACKWARD)) or ints[6] <= 0:
            return sequence_ops_execute(ex, op, aa, na, pp, np, ff, nf)
        if nf != 0:
            raise Error("native sequence: the MoE operations take no scalar descriptors")
        var w = moe_weights_ptrs(ints[6])
        if op == SEQ_MOE_BACKWARD:
            var resident: List[Int] = [Int(w[0]), Int(w[1]), Int(w[2])]
            if np == 10:
                # lane vdf-seq (2026-11-24): resident x, dy and dx (words 7..9,
                # seq_tensor handles of T x D floats) are read and written in
                # place; nothing crosses the bus for them.
                var td = ints[0] * ints[1]
                var io: List[Int] = [Int(seq_tensor_ptr(ints[7], td, "x")), Int(seq_tensor_ptr(ints[8], td, "dy")),
                    Int(seq_tensor_ptr(ints[9], td, "dx"))]
                var head = _seq_slice(ints, 0, 7)
                return moe_backward_io(ex, addresses, head, resident, io)
            return moe_backward_addrs(ex, addresses, ints, resident)
        # `moe_forward`'s argument checks, in its words.
        if na != 8:
            raise Error("moe_forward: requires 8 addresses and 7 integer parameters")
        var T = ints[0]
        var D = ints[1]
        var F = ints[2]
        var En = ints[3]
        var k = ints[4]
        if T < 1 or D < 1 or F < 1 or En < 1 or k < 1 or k > En:
            raise Error("moe_forward: T, D, F, E >= 1 and 1 <= k <= E")
        return moe_forward_run_impl(ex, addresses, T, D, F, En, k, ints[5], w[0], w[1], w[2])
    # (the MoE forward over resident sequence tensors stood here, over sequence/moe_dev.mojo, whose marker this is:)
    # TOMBSTONE: MOJOLEARN_IDN_MOE_RESIDENT (LOSER 4.64x moe synthetic) deleted 2026-10-11 by 978e7f43b; code recoverable at 978e7f43b^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_MOE_RESIDENT.patch
    if op == SEQ_MOE_WEIGHTS_PUT:
        if na != 3 or np != 3 or nf != 0:
            raise Error("moe_weights_put: requires 3 addresses and [E, D, F]")
        return moe_weights_put(fptr_word(addresses[0], "router"), fptr_word(addresses[1], "gate_up_proj"),
                               fptr_word(addresses[2], "down_proj"), ints[0], ints[1], ints[2])
    if op == SEQ_MOE_WEIGHTS_FREE:
        if na != 0 or np != 1 or nf != 0:
            raise Error("native sequence: invalid MoE weight release descriptor")
        moe_weights_free(ints[0])
        return 0
    raise Error("native sequence: unknown operation")

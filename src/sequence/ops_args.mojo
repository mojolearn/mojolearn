# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence model table's argument readers (buffer addresses, integer and float words, the recurrent shape and the
lengths word), moved UNCHANGED out of sequence/ops_impl.mojo (which imports them back) by sub-lane split-stack-nn
(round 3 untangle, 2026-12-08): the recurrent estimators' admission (sequence/xseq_neural_run.mojo, once per fit or
predict call) reads its words with the same bodies without compiling the kernels. A LEAF."""
from sequence.ops import FP
from sequence.lengths import check_recurrent_lengths
from sequence.rnn_net import Net


def fptr(addr: Int, what: String) raises -> FP:
    if addr == 0:
        raise Error("sequence: null float32 buffer for " + what)
    return FP(unsafe_from_address=addr)


def iptr(addr: Int, what: String) raises -> MutPointer[Int32, MutUntrackedOrigin]:
    if addr == 0:
        raise Error("sequence: null int32 buffer for " + what)
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)


def ival(p: List[Int], i: Int) raises -> Int:
    if i < 0 or i >= len(p):
        raise Error("sequence: missing integer parameter " + String(i))
    return p[i]


def fval(p: List[Float64], i: Int) raises -> Float32:
    if i < 0 or i >= len(p):
        raise Error("sequence: missing float parameter " + String(i))
    return Float32(p[i])


def net_of(ip: List[Int]) raises -> Net:
    """ip[0:5] = cell, D, H, L, O."""
    var net = Net(ival(ip, 0), ival(ip, 1), ival(ip, 2), ival(ip, 3), ival(ip, 4))
    if net.cell < 0 or net.cell > 3:
        raise Error("sequence: cell must be 0 (rnn tanh), 1 (rnn relu), 2 (lstm) or 3 (gru)")
    if net.D < 1 or net.H < 1 or net.L < 1 or net.O < 1:
        raise Error("sequence: input size, hidden size, layers and outputs must be >= 1")
    return net


def rnn_lengths_of(addr: Int, N: Int, T: Int, operation: String) raises -> Optional[FP]:
    """The sequence lengths word (lane seq-blocks-2): 0 for none, else the
    address of N float32 row lengths, each a whole number in [1, T], or
    (lane w1183) below 0 THE FOLD X WORD of the slot that holds them, which
    the member checked there (core/member_lengths_there.mojo) and
    `Exec.take` reads: no host word is read by it."""
    if addr == 0:
        return None
    var lens = fptr(addr, "lengths")
    if addr > 0:
        check_recurrent_lengths(lens, N, T, operation)
    return lens

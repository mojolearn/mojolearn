# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence optimizer entry of the CPU column. ABI in
`sequence/opt_entry_abi.mojo` (a `HostExec`, nothing resident; `handles` is
unused on the host)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from sequence.exec import HostExec
from sequence.opt_entry_abi import (
    SO_OP_COUNT, SO_INIT, SO_STEP, SO_STEP_MAXIMIZE, SO_LAMB_STEP, SO_ADAFACTOR_STEP, SO_STATE, SO_EXPORT,
    SO_IMPORT, SO_CLOSE, SO_STEP2, SO_STEP2_MAXIMIZE, SO_LAMB_CLIP, seq_opt_rest,
)
from sequence.opt_public import (
    seq_adafactor_step_on,
    seq_lamb_clip_on,
    seq_lamb_step_on,
    seq_optimizer_close_on,
    seq_optimizer_export_on,
    seq_optimizer_import_on,
    seq_optimizer_init,
    seq_optimizer_state_on,
    seq_optimizer_step_on,
)


def seq_opt_host_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == SO_INIT:
        return seq_optimizer_init(p[0], seq_opt_rest(p, 1))
    if len(p) < 2:
        raise Error("sequence optimizer entry: missing state and handle words")
    if op == SO_STEP:
        var ex = HostExec()
        return seq_optimizer_step_on(ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_LAMB_STEP:
        var ex = HostExec()
        return seq_lamb_step_on(ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_ADAFACTOR_STEP:
        var ex = HostExec()
        return seq_adafactor_step_on(ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_STATE:
        return seq_optimizer_state_on(p[0])
    if op == SO_EXPORT:
        return seq_optimizer_export_on(p[0], a, seq_opt_rest(p, 2))
    if op == SO_IMPORT:
        return seq_optimizer_import_on(p[0], a, seq_opt_rest(p, 2))
    if op == SO_CLOSE:
        return seq_optimizer_close_on(p[0])
    if op == SO_STEP_MAXIMIZE:
        # lane w661 (task O): maximize=True (the member chose this code at construction; SO_STEP above is unchanged)
        var ex = HostExec()
        return seq_optimizer_step_on[HostExec, True](ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_STEP2:  # lane w703a: RAdam and Adadelta (after every older operation's test)
        var ex = HostExec()
        return seq_optimizer_step_on[HostExec, False, True](ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_STEP2_MAXIMIZE:
        var ex = HostExec()
        return seq_optimizer_step_on[HostExec, True, True](ex, p[0], a, seq_opt_rest(p, 2), f)
    if op == SO_LAMB_CLIP:
        var ex = HostExec()
        return seq_lamb_clip_on(ex, a, seq_opt_rest(p, 2), f)
    raise Error("sequence optimizer entry: unknown operation " + String(op))


def seq_opt_host_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The CPU column's sequence optimizer entry (sequence/opt_entry_abi.mojo)."""
    try:
        if op < 0 or op >= SO_OP_COUNT:
            raise Error("sequence optimizer entry: unknown operation " + String(op))
        if result == 0 or np < 1 or (nf > 0 and ff == 0):
            raise Error("sequence optimizer entry: invalid request spans")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64](capacity=nf)
        var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(the optimizer's floating-point configuration words)
            f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = seq_opt_host_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

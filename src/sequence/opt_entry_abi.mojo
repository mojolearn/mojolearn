# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sequence optimizer entry ABI shared by its publishers and its native
caller (lane calltable-byte-lm, 2026-11-11).

Entry 0 of the sequence optimizer table (`core/byte_lm_entry_table.mojo`,
family `BYTE_LM_TABLE_SEQ_OPT`) runs the operations below; publishers are
`sequence/opt_entry_device.mojo` (`_mojolearn_x_sequence`) and
`sequence/opt_entry_host.mojo` (`_mojolearn_x_sequence_host`). Each
operation is the former Python entry of the same name with the same
arguments as plain words (sequence/opt_public.mojo documents them):

    SO_INIT            seq_optimizer_init     p = [words, ip...]
    SO_STEP            seq_optimizer_step     a = addrs, p = [words, handles, ip...], f = fp
    SO_LAMB_STEP       seq_lamb_step          (as SO_STEP)
    SO_ADAFACTOR_STEP  seq_adafactor_step     (as SO_STEP)
    SO_STATE           seq_optimizer_state    a = addrs, p = [words, handles]
    SO_EXPORT          seq_optimizer_export   a = addrs, p = [words, handles, ip...]
    SO_IMPORT          seq_optimizer_import   (as SO_EXPORT)
    SO_CLOSE           seq_optimizer_close    p = [words, handles, nh]
    SO_STEP_MAXIMIZE   seq_optimizer_step     (as SO_STEP; maximize=True, the gradient negated in the kernel)

The result is the entry's count. The caller owns every buffer until the
synchronous call returns; nothing is retained and no Python object crosses.
"""
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from training.byte_lm_entry_table import ByteLmEntryKey, byte_lm_table_entry, BYTE_LM_TABLE_SEQ_OPT

comptime SEQ_OPT_ABI = "mojolearn.sequence.optimizer.v1"

comptime SO_INIT = 0
comptime SO_STEP = 1
comptime SO_LAMB_STEP = 2
comptime SO_ADAFACTOR_STEP = 3
comptime SO_STATE = 4
comptime SO_EXPORT = 5
comptime SO_IMPORT = 6
comptime SO_CLOSE = 7
#: lane w661 (task O, item 1): SO_STEP for an optimizer built with maximize=True (RMSprop, Adagrad, Adamax, NAdam):
#: the same words, the step's op_opt launches its compile-time variant OP_OPT_NEG (the gradient negated in the
#: kernel's register, on every column). The member picks the code once, at construction, so a minimizing step's
#: dispatch is SO_STEP's as before and pays nothing.
comptime SO_STEP_MAXIMIZE = 8
comptime SO_OP_COUNT = 9
#: lane w701b: a step's `dev` word (p[3]; 0 host arrays, 1 resident tensors by handle): the parameters and gradients are
#: DEVICE ADDRESSES of the caller's own CUDA / ROCm tensors, in order; the state stays the optimizer's
comptime SO_DEV_CALLER = 2


def seq_opt_rest(p: List[Int], first: Int) raises -> List[Int]:
    """Publisher side: the words p[first:], the former `ip` list."""
    if len(p) < first:
        raise Error("sequence optimizer entry: missing request words")
    var rest = List[Int](capacity=len(p) - first)
    for i in range(first, len(p)):  # driver-loop: over the admitted request words
        rest.append(p[i])
    return rest^


def seq_opt_ref(key: ByteLmEntryKey) raises -> EntryRef:
    """Caller side: the optimizer entry of the x_sequence image `key` names,
    resolved once (lane entry-table-zero-alloc); the table refusals raise
    here."""
    return EntryRef(byte_lm_table_entry[BYTE_LM_TABLE_SEQ_OPT](key, 0, String(SEQ_OPT_ABI), SO_OP_COUNT),
                    entry_ref_word(key.mode, key.vendor, SO_OP_COUNT))


def seq_opt_call(entry: EntryRef, op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Caller side: one optimizer operation through the resolved entry: one
    indirect call."""
    return entry_ref_call(entry, op, a, p, f)

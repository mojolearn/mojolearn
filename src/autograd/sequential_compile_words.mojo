# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL.COMPILE'S WORDS (lane untangle3, 2026-12-09: SPLIT out of autograd/sequential_compile_admit.mojo with
their statements unchanged; that module imports them back; untangle-nn-AUDIT.md H "sequential_compile_admit"). The
compile words' positions, the loss codes, the param-group and language-model word layouts, and the two readers the
Sequential member (sequence/sequential_member.mojo) runs once per compile or fit on its stored words
(`seq_compile_amp_at`, `seq_compile_groups_decode`). The admission itself (the schema hooks, 977 lines, once per
compile call) stays in sequential_compile_admit.mojo and is reached through the generated schema table only.

A leaf of the autograd stack: words and two decoders; imports only the floor and autograd/amp_words.mojo (a leaf).
Nothing here runs inside a fit's loop.
"""
from autograd.amp_words import NN_AMP_MARK, NN_AMP_WORDS

# ---- the compile words (module note)
comptime SEQ_C_LOSS = 0
comptime SEQ_C_REDUCTION = 1
comptime SEQ_C_OPT = 2
comptime SEQ_C_FLAGS = 3
comptime SEQ_C_SCHED = 4
comptime SEQ_C_STEP_SIZE = 5
comptime SEQ_C_NO_CHANGE = 6
comptime SEQ_C_LR = 7
comptime SEQ_C_F1 = 8
comptime SEQ_C_F2 = 9
comptime SEQ_C_EPS = 10
comptime SEQ_C_WD = 11
comptime SEQ_C_F7 = 12
comptime SEQ_C_TOL = 13
comptime SEQ_C_GAMMA = 14
comptime SEQ_C_SCALAR = 15
comptime SEQ_C_SCHED_ARGS = 16
comptime SEQ_C_TRAIN = 24
comptime SEQ_C_LOSS_WORDS = 28
comptime SEQ_COMPILE_WORDS = 32

# ---- the loss codes (_x_sequence_model.py _LOSS; autograd/model.mojo LOSS_*)
comptime SEQ_LOSS_MSE = 0
comptime SEQ_LOSS_CROSS_ENTROPY = 1
comptime SEQ_LOSS_BCE_WITH_LOGITS = 2
comptime SEQ_LOSS_HUBER = 3
comptime SEQ_LOSS_TOKEN_CROSS_ENTROPY = 4
comptime SEQ_LOSS_L1 = 5
comptime SEQ_LOSS_SMOOTH_L1 = 6
comptime SEQ_LOSS_NLL = 7
comptime SEQ_LOSS_KL_DIV = 8
comptime SEQ_LOSS_CTC = 9
comptime SEQ_LOSS_DICE = 10
comptime SEQ_LOSS_DICE_CE = 11
comptime SEQ_LOSS_BCE = 12
comptime SEQ_LOSS_POISSON_NLL = 13
comptime SEQ_LOSS_SOFT_MARGIN = 14
comptime SEQ_LOSS_MULTILABEL_SOFT_MARGIN = 15
comptime SEQ_LOSS_HINGE_EMBEDDING = 16
comptime SEQ_LOSS_MULTI_MARGIN = 17

#: the param groups' mark (the layout: autograd/sequential_compile_admit.mojo, above `seq_compile_groups_encode`)
comptime SEQ_PG_MARK = 1.0
#: THE LANGUAGE MODEL WORDS' form and sizes (the layout: autograd/sequential_compile_admit.mojo, above `sequential_language_model_hook`)
comptime SEQ_LM_FORM = 2
comptime SEQ_LM_DIMS = 9
comptime SEQ_LM_WORDS = 1 + SEQ_LM_DIMS + SEQ_COMPILE_WORDS


def seq_compile_amp_at(words: List[Float64]) -> Int:
    """The position of the mixed-precision words in compile's stored words (SEQ_COMPILE_WORDS, before any group
    words), or -1 (lane mixed-precision)."""
    if len(words) >= SEQ_COMPILE_WORDS + NN_AMP_WORDS and words[SEQ_COMPILE_WORDS] == Float64(NN_AMP_MARK):
        return SEQ_COMPILE_WORDS
    return -1


#: THE PER-CLASS WEIGHTS of compile(weight=) (lane w600a, S2): [SEQ_CW_MARK, C, w_0 .. w_{C-1}] after the
#: mixed-precision words and before any group words, in compile's stored words and in the fit's float words alike
#: (autograd/model_execution.mojo model_fit_setup), absent when weight is None. A group block starts with SEQ_PG_MARK
#: (1.0) in compile's words and with its group count in the fit's, never with this mark ("NNCW").
comptime SEQ_CW_MARK = 0x4E4E4357


def seq_compile_cw_at(words: List[Float64], start: Int) -> Int:
    """The position of the per-class weights' block in `words` when it starts at `start` (after the mixed-precision
    words), or -1. Once per compile, fit or save."""
    if len(words) >= start + 2 and words[start] == Float64(SEQ_CW_MARK):
        var n = Int(words[start + 1])
        if n >= 1 and len(words) >= start + 2 + n:
            return start
    return -1


def seq_compile_cw_words(words: List[Float64], start: Int) -> Int:
    """The words of the per-class weights' block at `start` (2 + C), 0 when there is none."""
    if seq_compile_cw_at(words, start) < 0:
        return 0
    return 2 + Int(words[start + 1])


#: MULTISTEPLR'S MILESTONES PAST THE EIGHTH (lane w854): [SEQ_MS_MARK, n, m_8 .. m_{7+n}] after the per-class weights
#: and before any group words, in compile's stored words and in the fit's float words alike; absent when the schedule's
#: eight argument words (SEQ_C_SCHED_ARGS) hold them all. ("NNMS": never a group block's first word, as SEQ_CW_MARK.)
comptime SEQ_MS_MARK = 0x4E4E4D53


def seq_compile_ms_words(words: List[Float64], start: Int) -> Int:
    """The words of the further milestones' block when it starts at `start` (after the per-class weights), 0 when
    there is none. Once per compile, fit, save or load."""
    if len(words) >= start + 2 and words[start] == Float64(SEQ_MS_MARK):
        var n = Int(words[start + 1])
        if n >= 1 and n <= len(words) - start - 2:
            return 2 + n
    return 0


def seq_compile_tail_end(words: List[Float64]) -> Int:
    """The end of compile's stored words: SEQ_COMPILE_WORDS, the mixed-precision words, the per-class weights and the
    milestones past the eighth (the group words follow)."""
    var at = SEQ_COMPILE_WORDS + (NN_AMP_WORDS if seq_compile_amp_at(words) >= 0 else 0)
    at += seq_compile_cw_words(words, at)
    return at + seq_compile_ms_words(words, at)


def _take_text(words: List[Float64], mut at: Int) raises -> String:
    var n = Int(words[at])
    at += 1
    var bytes = List[UInt8](capacity=n)
    for j in range(n):  # small-loop(one name's bytes, once per compile)
        bytes.append(UInt8(Int(words[at + j])))
    at += n
    return String(from_utf8=Span(bytes))


def seq_compile_groups_decode(words: List[Float64], mut layers: List[List[Int]], mut names: List[List[String]],
                              mut no_decay: List[String], mut pg_words: List[Float64]) raises:
    """The member's side of `seq_compile_groups_encode`: the groups after the compile words (empty lists: none)."""
    layers = List[List[Int]]()
    names = List[List[String]]()
    no_decay = List[String]()
    pg_words = List[Float64]()
    # lane mixed-precision: the mixed-precision words, when present, come first (compile refuses them with groups);
    # lane w600a: then the per-class weights
    var base = seq_compile_tail_end(words)
    if len(words) <= base or words[base] != SEQ_PG_MARK:
        return
    var at = base + 1
    var U = Int(words[at])
    at += 1
    for g in range(U):  # driver-loop: over parameter groups (compile, once)
        var ls = List[Int]()
        var nl = Int(words[at])
        at += 1
        for i in range(nl):  # driver-loop: over the group's layers
            ls.append(Int(words[at + i]))
        at += nl
        var ns = List[String]()
        var nn = Int(words[at])
        at += 1
        for i in range(nn):  # driver-loop: over the group's names
            ns.append(_take_text(words, at))
        layers.append(ls^)
        names.append(ns^)
    var S = Int(words[at])
    at += 1
    for j in range(S):  # driver-loop: over the no_decay suffixes
        no_decay.append(_take_text(words, at))
    var W = Int(words[at])
    at += 1
    for k in range(W):  # driver-loop: over the PGSEQ words
        pg_words.append(words[at + k])

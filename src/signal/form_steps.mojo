# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEQUENCES OF A LINEAR SYSTEM'S STEPS that one launch takes (lane w1308, 2026-12-31): the steps are signal/form_cells.mojo's and
signal/system_cells.mojo's, their order is here, once for both columns, as signal/design_steps.mojo has the designs'
(`DesignSteps`: a team of threads shares a step's elements and meets at a barrier, or the host's cores share them).

  FQ_HESSENBERG  a matrix in Hessenberg form by elimination with the largest pivot, B's column and C's row with it: for each state
                 the pivot, then a row a thread, then an entry of the column a thread
  FQ_TRANSFER    ss2tf: the matrix in that form, the coefficients of det(s I - A) by the recurrence of its leading blocks, a
                 coefficient a thread, then the numerators, an output and a state a thread
  FQ_ORDER       place_poles' order: a pole a thread counts the ones before it

What a sequence decides on the way every thread of a team reads between the barrier after the step that made it and the next one,
and no sequence writes such a word in the step that follows. No state, no allocation, no launch."""
from core.d64_words import D64_ONE, deq
from signal.design_cells import DC_COPY, StepArgs
from signal.design_steps import DesignSteps
from signal.design_words import DW
from signal.form_cells import (
    FC_BLOCK_ACROSS, FC_BLOCK_BELOW, FC_BLOCK_COEFFICIENT, FC_BLOCK_PIVOT, FC_NUMERATOR_NEXT, FC_NUMERATOR_START, FC_NUMERATOR_TERM,
    FC_SYSTEM_SCALED, FC_WITHIN, FH_BY,
)
from signal.system_cells import SC_ORDER_FACTS, SC_ORDER_KIND, SC_ORDER_PLACE

comptime FQ_FIRST = 32
comptime FQ_HESSENBERG = 32
comptime FQ_TRANSFER = 33
comptime FQ_ORDER = 34


@always_inline
def _hessenberg[S: DesignSteps](s: S, w: DW, h: Int, n: Int, b: Int, c: Int):
    """The n x n words at h become P^-1 h P, zero below its first subdiagonal (the words there are the multiples that made the zeros: no
    reader reads them). Where b is not 0, the n words at b become P^-1 b and those at c become c P, so C (s I - A)^-1 B is what it
    was."""
    for m in range(1, n - 1):  # the states, each after the one before
        var a = StepArgs(h, n, b, c, m)
        s.step[FC_BLOCK_PIVOT](w, 1, 4 * n, a)
        s.step[FC_BLOCK_BELOW](w, n - 1 - m, 2 * (n - 1 - m) * (n - m), a)
        s.step[FC_BLOCK_ACROSS](w, n + (1 if b != 0 else 0), 2 * n * (n - m), a)


@always_inline
def _transfer[S: DesignSteps](s: S, w: DW, a: StepArgs):
    """i0 the words of A (n x n), B (n x inputs), C (outputs x n) and D (outputs x inputs) one after another, i1 n, i2 inputs, i3 outputs
    (0: the denominator alone), i4 the input, i5 the numerators, n + 1 words an output, then the denominator's n + 1; i6 the room
    (signal/form_cells.mojo `form_transfer_words`). i7: where a coefficient is too large for the search for its roots, the system with
    its time scaled by a power of two, FH_BY (a product of many large eigenvalues leaves the range): H(s) = by (C (by s I - by A)^-1 B +
    D / by), B as it is, so the numerator keeps the size its leading zeros are told by."""
    var n = a.i1
    var outputs = a.i3
    var line = n + 1
    var bm = a.i0 + n * n
    var cm = bm + n * a.i2
    var dm = cm + outputs * n
    var den = a.i5 + outputs * line
    var h = a.i6
    var through = h + n * n
    var polys = through + outputs
    var v = polys + line * (n + 2) // 2
    var after = v + n
    var by = D64_ONE
    for turn in range(2):  # as it is, then slowed
        s.step[FC_SYSTEM_SCALED](w, n * n + outputs, n * n + outputs, StepArgs(a.i0, n, h, 0, dm + a.i4, a.i2, d0=by))
        _hessenberg(s, w, h, n, 0, 0)
        for k in range(line):  # the leading blocks, each after the smaller ones
            s.step[FC_BLOCK_COEFFICIENT](w, k + 1, 3 * (k + 1) * (k + 1), StepArgs(h, n, polys, k))
        s.step[DC_COPY](w, line, line, StepArgs(polys + n * line // 2, den))
        # c adj(s I - A) b has the coefficients c v_1, c v_2, .., v_1 = b and v_(j + 1) = A v_j + den_j b (Leverrier's). SciPy takes
        # det(s I - A + b c) less the denominator, which loses a small b c, as a fast sampling's, beside A (lane w831)
        if outputs > 0:
            var now = v
            var then = after
            s.step[FC_NUMERATOR_START](w, n + outputs, n + outputs, StepArgs(bm + a.i4, a.i2, now, n, through, a.i5, line))
            for j in range(1, line):  # the coefficients, each vector after the one before
                s.step[FC_NUMERATOR_TERM](w, outputs, 2 * n * outputs, StepArgs(cm, n, now, through, a.i5 + j, line, den + j))
                s.step[FC_NUMERATOR_NEXT](w, n, 3 * n * n, StepArgs(a.i0, n, now, then, bm + a.i4, a.i2, den + j, d0=by))
                swap(now, then)
        if turn == 1 or a.i7 == 0:
            break
        s.step[FC_WITHIN](w, 1, (outputs + 1) * line, StepArgs(a.i5, (outputs + 1) * line, a.i0, n))
        by = w[unsafe_offset=FH_BY]
        if deq(by, D64_ONE):
            break


@always_inline
def _ordered[S: DesignSteps](s: S, w: DW, a: StepArgs):
    """The i1 poles at i0 in place_poles' order at i2 (signal/system_cells.mojo SC_ORDER_PLACE), what the host decides by at i3 and,
    behind its three words, a word a pole of its own."""
    var n = a.i1
    s.step[SC_ORDER_KIND](w, n, 4 * n * n, a)
    s.step[SC_ORDER_PLACE](w, n, 6 * n * n, a)
    s.step[SC_ORDER_FACTS](w, 1, 4 * n, a)


@always_inline
def form_sequence[SEQUENCE: Int, S: DesignSteps](s: S, w: DW, a: StepArgs):
    """The sequence SEQUENCE (module note). FQ_HESSENBERG: i0 the matrix, i1 its size, i2 B's column (0: none), i3 C's row."""
    comptime if SEQUENCE == FQ_HESSENBERG:
        _hessenberg(s, w, a.i0, a.i1, a.i2, a.i3)
    elif SEQUENCE == FQ_TRANSFER:
        _transfer(s, w, a)
    else:
        comptime assert SEQUENCE == FQ_ORDER, "signal/form_steps.mojo: no such sequence"
        _ordered(s, w, a)

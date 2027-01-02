# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE CONTINUATION behind one door: `ContinuationCells.cell[CELL, KIND]` is called alike by the host's loop and by the kernel
(core/cell_call.mojo), so every column makes the same words. continuation/words.mojo numbers the steps; the mathematics stands in
cells_system.mojo, cells_border.mojo, cells_step.mojo, cells_point.mojo, cells_form.mojo and cells_large.mojo. No step makes two sweeps of a program where
one will do: a kernel holds each call it makes written out.

No state, no allocation, no launch."""
from continuation.cells_border import ct_along, ct_border, ct_bordered, ct_edge_start, ct_pull, ct_third
from continuation.cells_form import ct_doubled, ct_gather, ct_moves, ct_normal, ct_nulls, ct_response, ct_switch, ct_vectors
from continuation.cells_large import (
    ct_answer, ct_bracket_large, ct_chord, ct_chord_met, ct_cut_line, ct_decide, ct_join, ct_join_meet, ct_join_sums, ct_limit, ct_load, ct_meet, ct_move,
    ct_narrow, ct_seen, ct_slope, ct_stage, ct_terms, ct_test,
)
from continuation.cells_point import ct_bound, ct_count, ct_event, ct_flow, ct_guess, ct_part_of, ct_spectrum, ct_stack, ct_take
from continuation.cells_step import (
    ct_begin, ct_begin_at, ct_bracket, ct_left, ct_locate, ct_newton, ct_refine, ct_rows_in, ct_squares, ct_step,
)
from continuation.cells_system import ct_column, ct_orbit, ct_orbit_in, ct_phase
from continuation.words import (
    CT_ALONG, CT_ANSWER, CT_BEGIN, CT_BEGIN_AT, CT_BORDER, CT_BORDERED, CT_BOUND, CT_BRACKET, CT_CHORD, CT_COLUMN, CT_COUNT, CT_DECIDE, CT_DOUBLED, CT_EDGE,
    CT_EVENT, CT_FLOW, CT_GATHER, CT_GUESS, CT_JOIN, CT_JOIN_MEET, CT_JOIN_SUMS, CT_LAY, CT_LEFT, CT_LIMIT, CT_LINE, CT_LOAD, CT_LOCATE, CT_MEET, CT_MOVE,
    CT_MOVES, CT_NARROW, CT_NEWTON, CT_NORMAL, CT_NULLS, CT_ORBIT, CT_ORBIT_IN, CT_PART, CT_PHASE, CT_PULL, CT_REFINE, CT_RESPONSE, CT_ROWS_IN, CT_SEEN,
    CT_SLOPE, CT_SPAN, CT_SPECTRUM, CT_SQUARES, CT_STACK, CT_STAGE, CT_STEP, CT_SWITCH, CT_TAKE, CT_TERMS, CT_TEST, CT_THIRD, CT_VECTORS,
)
from core.cell_call import CellBody
from core.words_up import TailsP

#: two float32 that are no numbers, one word (CT_LAY, KIND 1): eigenvalues that are not known
comptime _UNKNOWN = UInt64(0x7FC000007FC00000)


struct ContinuationCells(CellBody):
    """The body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        """Unit i of a step."""
        comptime if CELL == CT_BEGIN:
            ct_begin[KIND == 1](i, p, a, d0)
        elif CELL == CT_BEGIN_AT:
            ct_begin_at[KIND == 1](i, p, d0)
        elif CELL == CT_SQUARES:
            ct_squares(i, p, a, d0)
        elif CELL == CT_COLUMN:
            ct_column(i, p, a, c, d0, d1)
        elif CELL == CT_EDGE:
            ct_edge_start(i, p, d1)
        elif CELL == CT_BORDER:
            ct_border[KIND](i, p, a, d0, d1)
        elif CELL == CT_BORDERED:
            ct_bordered[KIND](i, p, d0, d1)
        elif CELL == CT_PULL:
            ct_pull(i, p, b, c, d1)
        elif CELL == CT_ALONG:
            ct_along(i, p, b, c, d1)
        elif CELL == CT_THIRD:
            ct_third(i, p, b, c, d1)
        elif CELL == CT_ORBIT_IN:
            ct_orbit_in(i, p, a, d0)
        elif CELL == CT_ORBIT:
            ct_orbit(i, p, a, b, c, d0)
        elif CELL == CT_PHASE:
            ct_phase(i, p, a, c, d0, d1)
        elif CELL == CT_STEP:
            ct_step(i, p, a, d0, d1)
        elif CELL == CT_LEFT:
            ct_left(i, p, a, d0)
        elif CELL == CT_FLOW:
            ct_flow(i, p, a, b, d0, d1)
        elif CELL == CT_BOUND:
            ct_bound(i, p, a, b, d0)
        elif CELL == CT_STACK:
            ct_stack[KIND](i, p, a, b, c, d0)
        elif CELL == CT_COUNT:
            ct_count[KIND == 1](i, p, a, b, c, d0, d1)
        elif CELL == CT_EVENT:
            ct_event[KIND == 1](i, p, a, b, c, d0, d1)
        elif CELL == CT_PART:
            ct_part_of[KIND](i, p, a, b, c, d0)
        elif CELL == CT_SPECTRUM:
            ct_spectrum[KIND == 1](i, p, a, b, c, d0, d1)
        elif CELL == CT_BRACKET:
            comptime if KIND == 1:
                ct_bracket_large(p, a, b, c, d0, d1)
            else:
                ct_bracket(i, p, a, b, c, d0)
        elif CELL == CT_LOCATE:
            ct_locate(i, p, a, d0)
        elif CELL == CT_REFINE:
            ct_refine(i, p, a, b, c, d0)
        elif CELL == CT_NEWTON:
            ct_newton(i, p, a, d0)
        elif CELL == CT_VECTORS:
            ct_vectors[KIND](i, p, b, d1)
        elif CELL == CT_RESPONSE:
            ct_response(i, p, a, b, d1)
        elif CELL == CT_NORMAL:
            ct_normal[KIND](i, p, b, d0, d1)
        elif CELL == CT_NULLS:
            ct_nulls(i, p, a, b, d1)
        elif CELL == CT_SWITCH:
            ct_switch(i, p, b, d0, d1)
        elif CELL == CT_DOUBLED:
            ct_doubled(i, p, a, b, d0, d1)
        elif CELL == CT_MOVES:
            ct_moves(i, p, a, b, d0, d1)
        elif CELL == CT_GATHER:
            ct_gather[KIND](i, p, a, b, c, d0)
        elif CELL == CT_TAKE:
            ct_take[KIND](i, p, a, d0)
        elif CELL == CT_GUESS:
            ct_guess(i, p, b, d0)
        elif CELL == CT_LAY:
            d0[unsafe_offset=Int(p[unsafe_offset=0]) + i] = _UNKNOWN if KIND == 1 else a[unsafe_offset=i]
        elif CELL == CT_LOAD:
            ct_load[KIND](i, p, a, b, c, d0)
        elif CELL == CT_STAGE:
            ct_stage[KIND == 1](i, p, a, c, d0)
        elif CELL == CT_TERMS:
            ct_terms[KIND == 1](i, p, a, b, c, d0)
        elif CELL == CT_MEET:
            ct_meet(i, p, a, d0)
        elif CELL == CT_ANSWER:
            ct_answer[KIND == 1](i, p, a, c, d0)
        elif CELL == CT_NARROW:
            ct_narrow[KIND](i, p, a, b, c, d0)
        elif CELL == CT_JOIN_SUMS:
            ct_join_sums(i, p, a, b, c, d0)
        elif CELL == CT_JOIN_MEET:
            ct_join_meet(p, a, b, d0)
        elif CELL == CT_JOIN:
            ct_join(i, p, b, c, d0)
        elif CELL == CT_SEEN:
            ct_seen(i, p, a, b, d0)
        elif CELL == CT_DECIDE:
            ct_decide[KIND == 1](p, a, b, d0, d1)
        elif CELL == CT_MOVE:
            ct_move(i, p, a, d0, d1)
        elif CELL == CT_TEST:
            ct_test(p, a, d0)
        elif CELL == CT_CHORD:
            ct_chord(i, p, a, c, d0)
        elif CELL == CT_SPAN:
            ct_chord_met(p, a, d0)
        elif CELL == CT_LINE:
            ct_cut_line(i, p, a, c, d0)
        elif CELL == CT_SLOPE:
            ct_slope(i, p, a, c, d0)
        elif CELL == CT_LIMIT:
            ct_limit(p, a, c, d0)
        else:
            comptime assert CELL == CT_ROWS_IN, "continuation/cells.mojo: unknown step"
            ct_rows_in[KIND](i, p, a, d0)

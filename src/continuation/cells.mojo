# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE CONTINUATION behind one door: `ContinuationCells.cell[CELL, KIND]` is called alike by the host's loop and by the kernel
(core/cell_call.mojo), so every column makes the same words. continuation/words.mojo numbers the steps; the mathematics stands in
cells_system.mojo, cells_border.mojo, cells_step.mojo, cells_point.mojo and cells_form.mojo. No step makes two sweeps of a program where one will do: a
kernel holds each call it makes written out.

No state, no allocation, no launch."""
from continuation.cells_border import ct_along, ct_border, ct_bordered, ct_edge_start, ct_pull, ct_third
from continuation.cells_form import ct_doubled, ct_gather, ct_moves, ct_normal, ct_nulls, ct_response, ct_switch, ct_vectors
from continuation.cells_point import (
    ct_count, ct_event, ct_guess, ct_join, ct_large, ct_narrow, ct_part, ct_spectrum, ct_stack, ct_take,
)
from continuation.cells_step import ct_begin, ct_bracket, ct_left, ct_locate, ct_newton, ct_refine, ct_rows_in, ct_step
from continuation.cells_system import ct_column, ct_orbit, ct_orbit_in, ct_phase
from continuation.words import (
    CT_ALONG, CT_BEGIN, CT_BORDER, CT_BORDERED, CT_BRACKET, CT_COLUMN, CT_COUNT, CT_DOUBLED, CT_EDGE, CT_EVENT, CT_GATHER, CT_GUESS, CT_JOIN, CT_LARGE, CT_LAY, CT_LEFT,
    CT_LOCATE, CT_MOVES, CT_NARROW, CT_NEWTON, CT_NORMAL, CT_NULLS, CT_ORBIT, CT_ORBIT_IN, CT_PART, CT_PHASE, CT_PULL, CT_REFINE, CT_RESPONSE,
    CT_ROWS_IN, CT_SPECTRUM, CT_STACK, CT_STEP, CT_SWITCH, CT_TAKE, CT_THIRD, CT_VECTORS,
)
from core.cell_call import CellBody
from core.words_up import TailsP


struct ContinuationCells(CellBody):
    """The body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        """Unit i of a step."""
        comptime if CELL == CT_BEGIN:
            ct_begin[KIND == 1](i, p, d0)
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
            ct_step[KIND == 1](i, p, a, b, d0, d1)
        elif CELL == CT_LEFT:
            ct_left(p, a, d0)
        elif CELL == CT_STACK:
            ct_stack[KIND](i, p, a, b, d0)
        elif CELL == CT_COUNT:
            ct_count[KIND == 1](i, p, b, c, d0)
        elif CELL == CT_EVENT:
            ct_event[KIND == 1](i, p, a, b, c, d0)
        elif CELL == CT_PART:
            ct_part[KIND](i, p, a, b, c, d0)
        elif CELL == CT_SPECTRUM:
            ct_spectrum(i, p, a, b, d0, d1)
        elif CELL == CT_BRACKET:
            ct_bracket(i, p, a, b, c, d0, d1)
        elif CELL == CT_LOCATE:
            ct_locate[KIND == 1](i, p, a, b, c, d0)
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
        elif CELL == CT_LARGE:
            ct_large(p, a, c, d0, d1)
        elif CELL == CT_JOIN:
            ct_join(p, a, b, c, d0)
        elif CELL == CT_NARROW:
            ct_narrow[KIND](i, p, a, b, c, d0)
        elif CELL == CT_LAY:
            d0[unsafe_offset=Int(p[unsafe_offset=0]) + i] = a[unsafe_offset=i]
        else:
            comptime assert CELL == CT_ROWS_IN, "continuation/cells.mojo: unknown step"
            ct_rows_in[KIND](i, p, a, d0)

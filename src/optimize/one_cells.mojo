# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A PROGRAM OF ONE VARIABLE OVER ITS DATA, A THREAD A WORD (lane w996, 2026-12-28; docs/plans/OPEN_WORK_0.9.2.md
section E, w750 (6): the searches over one number, fminbound, brent, golden, bracket, minimize_scalar, root_scalar,
brentq, bisect, brenth, ridder, toms748 and newton from one start, evaluated a program that holds an array of data in
ONE host thread at every point they tried, in a GPU library too, and said so in a notice).

The units of one evaluation at one point (optimize/search_cells.mojo SU_ONE_*; optimize/one_device.mojo launches
them): the program's instructions run in their order, each over all the words it makes at once, a thread a word, by
usermodel/eval.mojo's own element (`um_forward_element`) and, for the slope, optimize/lsq_whole.mojo's
(`whole_tangent_cell`): the words of `um_value` and of `um_jacobian_product` along 1, which a CPU library computes
in one thread (optimize/open_root_body.mojo). A sum is one word, folded by its own thread in the sum's own order.

THE WORDS. `a`: the plans, one behind another. `q`: OQ_HELD, then OQ_WORDS words a program (its plan's first
word in `a`, its values' first word in `s`, its table's first word in `q`), then each program's table: the first
unit of each of its instructions, and the unit after its last. The units of a call are numbered through its
programs, the first program's from 0, so a unit's number says whose instruction and which word of it. `s`: ONE_X
the point; ONE_UNIT the direction 1; ONE_OUT a program's value and slope (two words a program); then each program's
values and tangents (UH_SLOTS words each). No launch, no allocation, no state."""
from optimize.linalg_body import PF, PI
from optimize.lsq_whole import whole_tangent_cell
from usermodel.eval import um_forward_element, um_header, um_load_inputs, um_ref
from usermodel.words import UH_NINST, UH_OUT, UH_SLOTS

#: the most programs of one call: the function, its slope's and its second derivative's
comptime ONE_MOST = 3
comptime OQ_HELD = 0  # the place of the word that says how many programs the call holds
comptime OQ_HEAD = 1
comptime OQ_PLAN = 0
comptime OQ_SCR = 1
comptime OQ_TABLE = 2
comptime OQ_WORDS = 3
comptime ONE_X = 0
comptime ONE_UNIT = 1
comptime ONE_OUT = 2
comptime ONE_LEN = ONE_OUT + 2 * ONE_MOST


@always_inline
def _one_owner(q: PI, t: Int) -> Int:
    """The program whose units hold unit t: the last one whose first unit is not above t."""
    var p = 0
    for k in range(1, Int(q[unsafe_offset=OQ_HELD])):  # small-loop(at most three programs)
        if t >= Int(q[unsafe_offset=Int(q[unsafe_offset=OQ_HEAD + k * OQ_WORDS + OQ_TABLE])]):
            p = k
    return p


@always_inline
def _one_step(q: PI, table: Int, count: Int, t: Int) -> Int:
    """The instruction whose words hold unit t: the last one whose first unit is not above t. The table ascends, so it is
    halved: a unit reads the logarithm of the program's instructions, not each of them."""
    var k = 0
    var behind = count
    while behind - k > 1:  # small-loop(over the halvings)
        var middle = (k + behind) // 2
        if t >= Int(q[unsafe_offset=table + middle]):
            k = middle
        else:
            behind = middle
    return k


@always_inline
def one_load_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Program t: the point into its variable's word."""
    var at = OQ_HEAD + t * OQ_WORDS
    um_load_inputs(a.unsafe_offset(Int(q[unsafe_offset=at + OQ_PLAN])), s.unsafe_offset(Int(q[unsafe_offset=at + OQ_SCR])),
                   s.unsafe_offset(ONE_X))


@always_inline
def one_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Unit t: one word of one instruction's value, from the values every earlier instruction wrote."""
    var at = OQ_HEAD + _one_owner(q, t) * OQ_WORDS
    var plan = a.unsafe_offset(Int(q[unsafe_offset=at + OQ_PLAN]))
    var table = Int(q[unsafe_offset=at + OQ_TABLE])
    var k = _one_step(q, table, um_header(plan, UH_NINST), t)
    um_forward_element(plan, s.unsafe_offset(Int(q[unsafe_offset=at + OQ_SCR])), k, t - Int(q[unsafe_offset=table + k]))


@always_inline
def one_seed_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Program t: its variable's tangent is 1 (one program a launch: the direction's word is written here)."""
    var at = OQ_HEAD + t * OQ_WORDS
    var plan = a.unsafe_offset(Int(q[unsafe_offset=at + OQ_PLAN]))
    var scr = s.unsafe_offset(Int(q[unsafe_offset=at + OQ_SCR]))
    s[unsafe_offset=ONE_UNIT] = Float32(1)
    um_load_inputs(plan, scr.unsafe_offset(um_header(plan, UH_SLOTS)), s.unsafe_offset(ONE_UNIT))


@always_inline
def one_tangent_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Unit t: one word of one instruction's tangent along the variable, from the values and the earlier tangents."""
    var at = OQ_HEAD + _one_owner(q, t) * OQ_WORDS
    var plan = a.unsafe_offset(Int(q[unsafe_offset=at + OQ_PLAN]))
    var table = Int(q[unsafe_offset=at + OQ_TABLE])
    var k = _one_step(q, table, um_header(plan, UH_NINST), t)
    var scr = s.unsafe_offset(Int(q[unsafe_offset=at + OQ_SCR]))
    whole_tangent_cell(plan, scr, scr.unsafe_offset(um_header(plan, UH_SLOTS)), k, t - Int(q[unsafe_offset=table + k]))


@always_inline
def one_out_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Unit 2 p: program p's value (`um_value`'s word); unit 2 p + 1: its slope (`um_jacobian_product`'s word: 0 for
    an output that is a constant)."""
    var p = t // 2
    var at = OQ_HEAD + p * OQ_WORDS
    var plan = a.unsafe_offset(Int(q[unsafe_offset=at + OQ_PLAN]))
    var scr = s.unsafe_offset(Int(q[unsafe_offset=at + OQ_SCR]))
    var o = um_header(plan, UH_OUT)
    if t == 2 * p:
        s[unsafe_offset=ONE_OUT + t] = um_ref(plan, scr, o)[unsafe_offset=0]
    elif o >= 0:
        s[unsafe_offset=ONE_OUT + t] = scr[unsafe_offset=um_header(plan, UH_SLOTS) + o]
    else:
        s[unsafe_offset=ONE_OUT + t] = Float32(0)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S PROGRAM AT THE QUADRATURE POINTS (lane w1234, 2026-12-31): the coefficient of a form given as a saved
mojolearn.ops program c(x, *args) of a point's coordinates, evaluated by the evaluator every solver over a caller's function
runs (usermodel/eval.mojo), a thread a cell with a scratch of its own, each of the cell's points in turn. One body for the host
and every GPU, so the values are the same float32 words everywhere.

Every word it reads and writes is the arena's (fem/run.mojo): the plan, the other inputs' numbers, the points' coordinates
(float32, written by FE_QPOINTS), the values, and for the way back what reached each value and where the two gradients go. The
launch hands the arena over once, as float32 words; the places are whole numbers of it (a buffer is never passed twice to one
launch).

THE WAY BACK (BACK): at each point the program's reverse sweep from 1 at its value gives dc/dx and dc/dargs; both are
multiplied by what reached the value. The place's part is taken to the cell's vertices and the numbers' part added over all
points by steps of fem/cells.mojo, in their fixed order.

No allocation, no state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.step_run import StepInts
from usermodel.arith import UF32P, umul
from usermodel.eval import um_backward, um_forward, um_header, um_ref
from usermodel.words import UH_NIN, UH_OUT, uh_in_size, uh_in_slot


@always_inline
def _load(plan: UF32P, scr: UF32P, x: UF32P, d: Int, args: UF32P):
    """A point's d coordinates, then the other inputs' numbers, into the program's inputs in the program's order."""
    var at = 0
    for k in range(um_header(plan, UH_NIN)):  # the program's inputs
        var n = um_header(plan, uh_in_size(k))
        var slot = um_header(plan, uh_in_slot(k))
        for e in range(n):  # the input's words
            if at + e < d:
                scr[unsafe_offset=slot + e] = x[unsafe_offset=at + e]
            else:
                scr[unsafe_offset=slot + e] = args[unsafe_offset=at + e - d]
        at += n


@always_inline
def fem_program_item[BACK: Bool](t: Int, rows: Int, d: Int, slots: Int, q: StepInts, w: UF32P):
    """Cell t with its `rows` points (module note). Of the arena's words: q.a0 the plan, q.a1 the scratches (2 `slots` a cell),
    q.a2 the points' coordinates, q.a3 the other inputs' numbers, q.a4 of them, q.a5 the values (BACK: what reached them), and
    for BACK q.a6 where the gradient in the place goes (d a point), q.a7 where the gradient in the numbers goes (q.a4 a
    point)."""
    var plan = w.unsafe_offset(q.a0)
    var scr = w.unsafe_offset(q.a1 + t * 2 * slots)
    var args = w.unsafe_offset(q.a3)
    var answer = um_header(plan, UH_OUT)
    for r in range(rows):
        var point = t * rows + r
        _load(plan, scr, w.unsafe_offset(q.a2 + point * d), d, args)
        um_forward(plan, scr)
        comptime if not BACK:
            w[unsafe_offset=q.a5 + point] = um_ref(plan, scr, answer)[unsafe_offset=0]
        else:
            var reached = w[unsafe_offset=q.a5 + point]
            var adjoint = scr.unsafe_offset(slots)
            for e in range(slots):  # every adjoint starts at zero
                adjoint[unsafe_offset=e] = Float32(0)
            if answer >= 0:
                adjoint[unsafe_offset=answer] = Float32(1)
                um_backward(plan, scr)
            var at = 0
            for k in range(um_header(plan, UH_NIN)):  # the program's inputs: the place first, then the numbers
                var n = um_header(plan, uh_in_size(k))
                var slot = um_header(plan, uh_in_slot(k))
                for e in range(n):  # the input's words
                    var part = umul(adjoint[unsafe_offset=slot + e], reached)
                    if at + e < d:
                        w[unsafe_offset=q.a6 + point * d + at + e] = part
                    else:
                        w[unsafe_offset=q.a7 + point * q.a4 + at + e - d] = part
                at += n


def fem_program_kernel[BACK: Bool](
    cells: Int64, rows: Int64, d: Int64, slots: Int64, a0: Int64, a1: Int64, a2: Int64, a3: Int64, a4: Int64, a5: Int64,
    a6: Int64, a7: Int64, w: UF32P,
):
    """Cell t on thread t."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cells):
        fem_program_item[BACK](t, Int(rows), Int(d), Int(slots),
                               StepInts(Int(a0), Int(a1), Int(a2), Int(a3), Int(a4), Int(a5), Int(a6), Int(a7)), w)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FORM'S PROGRAM AT THE POINTS OF EVERY ITEM (lane S12, 2027-01-01): the saved mojolearn.ops program of fem/form_words.mojo's order, run by
the evaluator every solver over a caller's function runs (usermodel/eval.mojo), a thread an item with a scratch of its own, its points in
turn. Nothing of the program's derivatives is written here: they are that evaluator's sweeps.

  PV_VALUES   the answers at the point's inputs
  PV_ALONG    their derivative along a direction of the inputs (one tangent sweep)
  PV_SLOPES   their derivative in every number of u and grad u (one tangent sweep a number): the slopes the matrix is made of
  PV_BACK     of what reached the answers, what reaches the point's inputs and args (one reverse sweep)
  PV_BACK_ALONG  of what reached PV_ALONG's answers J d (J the slopes, d the direction), with c it: what reaches the direction, J^T c, in the
              direction's own place, and what reaches the inputs and args, (sum over the answers o of c_o H_o) d, H_o the second derivatives of answer
              o, ADDED to what PV_BACK left there: that evaluator's reverse sweep, its tangent sweep along d, and its reverse sweep differentiated along d
              (seeded with every answer). An item's scratch is 4 S words in this mode

Every word is the arena's (fem/form_run.mojo), handed over once as words of the call's numbers, W (float32, or a float64 as its 64 bits:
pkpd/width_steps.mojo); the places are whole numbers of it, a buffer being no two arguments of one launch. No allocation, no state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.step_run import StepInts
from pkpd.width_steps import WPtr
from usermodel.arith import uadd
from usermodel.eval import (
    um_adjoints_zeroed, um_backward, um_backward_tangent, um_forward, um_header, um_jacobian_column, um_load_three, um_ref, um_tangent,
)
from usermodel.words import UH_NIN, UH_OUT, UH_SLOTS, uh_in_size, uh_in_slot

comptime PV_VALUES = 0
comptime PV_ALONG = 1
comptime PV_SLOPES = 2
comptime PV_BACK = 3
comptime PV_BACK_ALONG = 4


struct FormAsk(ImplicitlyCopyable, Movable):
    """The sizes of a launch: the points of an item, a point's inputs before args, args' numbers, the answers, the first input that is u (PV_SLOPES alone
    reads it; of PV_BACK_ALONG a place: where what reaches the inputs is added) and how many are u or grad u."""
    var nq: Int
    var width: Int
    var args: Int
    var outs: Int
    var first: Int
    var slopes: Int

    @always_inline
    def __init__(out self, nq: Int, width: Int, args: Int, outs: Int, first: Int, slopes: Int):
        self.nq = nq
        self.width = width
        self.args = args
        self.outs = outs
        self.first = first
        self.slopes = slopes


@always_inline
def _point_in[W: DType](plan: WPtr[W], to: WPtr[W], src: WPtr[W], width: Int):
    """A point's `width` numbers to the places of the program's first inputs in `to`; args behind them stand from the item's first point on: an
    instruction never writes an input."""
    var at = 0
    for k in range(um_header[W](plan, UH_NIN)):  # the program's inputs
        if at >= width:
            return
        var slot = um_header[W](plan, uh_in_slot(k))
        var n = um_header[W](plan, uh_in_size(k))
        for e in range(min(n, width - at)):  # the input's words
            to[unsafe_offset=slot + e] = src[unsafe_offset=at + e]
        at += n


@always_inline
def form_program_item[MODE: Int, W: DType](t: Int, ask: FormAsk, q: StepInts, w: WPtr[W]):
    """Item t. Of the arena's words: q.a0 the plan, q.a1 the scratches (2 S an item, 4 S of PV_BACK_ALONG), q.a2 the inputs, q.a3 args, q.a4 where the
    answers go (of PV_BACK and PV_BACK_ALONG: what reached them), q.a5 the direction (PV_ALONG, PV_BACK_ALONG, which writes what reaches it in its place)
    or where what reaches the inputs goes (PV_BACK), q.a6 where what reaches args goes (PV_BACK; PV_BACK_ALONG adds to it), args' numbers an item, its
    points' added in their order."""
    var plan = w.unsafe_offset(q.a0)
    var slots = um_header[W](plan, UH_SLOTS)
    comptime EACH = 4 if MODE == PV_BACK_ALONG else 2
    var scr = w.unsafe_offset(q.a1 + t * EACH * slots)
    var more = scr.unsafe_offset(slots)
    var args = w.unsafe_offset(q.a3)
    var answer = um_header[W](plan, UH_OUT)
    for p in range(ask.nq):
        var point = t * ask.nq + p
        var inputs = w.unsafe_offset(q.a2 + point * ask.width)
        if p == 0:
            um_load_three[W](plan, scr, inputs, ask.width, args, ask.args, args)
        else:
            _point_in[W](plan, scr, inputs, ask.width)
        um_forward[W](plan, scr)
        comptime if MODE == PV_VALUES:
            var found = um_ref[W](plan, scr, answer)
            for o in range(ask.outs):
                w[unsafe_offset=q.a4 + point * ask.outs + o] = found[unsafe_offset=o]
        elif MODE == PV_ALONG:
            for e in range(slots if p == 0 else 0):  # (args do not move; the sweep writes every word of its own before it reads it)
                more[unsafe_offset=e] = Scalar[W](0)
            _point_in[W](plan, more, w.unsafe_offset(q.a5 + point * ask.width), ask.width)
            um_tangent[W](plan, scr, more)
            for o in range(ask.outs):
                w[unsafe_offset=q.a4 + point * ask.outs + o] = more[unsafe_offset=answer + o] if answer >= 0 else Scalar[W](0)
        elif MODE == PV_SLOPES:
            for k in range(ask.slopes):  # the numbers of u and grad u
                um_jacobian_column[W](plan, scr, more, ask.first + k, w.unsafe_offset(q.a4 + (point * ask.slopes + k) * ask.outs))
        elif MODE == PV_BACK_ALONG:
            var tan = more.unsafe_offset(slots)
            var turn = tan.unsafe_offset(slots)
            var adjoint = um_adjoints_zeroed[W](plan, scr)
            for e in range(slots):  # (args do not move: their tangents stay 0)
                turn[unsafe_offset=e] = Scalar[W](0)
                if p == 0:
                    tan[unsafe_offset=e] = Scalar[W](0)
            _point_in[W](plan, tan, w.unsafe_offset(q.a5 + point * ask.width), ask.width)
            if answer >= 0:
                for o in range(ask.outs):
                    adjoint[unsafe_offset=answer + o] = w[unsafe_offset=q.a4 + point * ask.outs + o]
                um_backward[W](plan, scr)
                um_tangent[W](plan, scr, tan)
                um_backward_tangent[W](plan, scr, tan, turn)
            var at = 0
            for k in range(um_header[W](plan, UH_NIN)):  # the program's inputs: the point's numbers, then args
                var slot = um_header[W](plan, uh_in_slot(k))
                var n = um_header[W](plan, uh_in_size(k))
                for e in range(n):  # the input's words
                    var to = q.a6 + t * ask.args + at + e - ask.width
                    if at + e < ask.width:
                        w[unsafe_offset=q.a5 + point * ask.width + at + e] = adjoint[unsafe_offset=slot + e]
                        to = ask.first + point * ask.width + at + e
                    w[unsafe_offset=to] = uadd[W](w[unsafe_offset=to], turn[unsafe_offset=slot + e])
                at += n
        else:
            comptime assert MODE == PV_BACK, "fem/form_program.mojo: a way to run a form's program"
            if p == 0:
                for e in range(ask.args):
                    w[unsafe_offset=q.a6 + t * ask.args + e] = Scalar[W](0)
            var adjoint = um_adjoints_zeroed[W](plan, scr)
            if answer >= 0:
                for o in range(ask.outs):
                    adjoint[unsafe_offset=answer + o] = w[unsafe_offset=q.a4 + point * ask.outs + o]
                um_backward[W](plan, scr)
            var at = 0
            for k in range(um_header[W](plan, UH_NIN)):  # the program's inputs: the point's numbers, then args
                var slot = um_header[W](plan, uh_in_slot(k))
                var n = um_header[W](plan, uh_in_size(k))
                for e in range(n):  # the input's words
                    if at + e < ask.width:
                        w[unsafe_offset=q.a5 + point * ask.width + at + e] = adjoint[unsafe_offset=slot + e]
                    else:
                        var to = q.a6 + t * ask.args + at + e - ask.width
                        w[unsafe_offset=to] = uadd[W](w[unsafe_offset=to], adjoint[unsafe_offset=slot + e])
                at += n


def form_program_kernel[MODE: Int, W: DType](
    items: Int64, nq: Int64, width: Int64, args: Int64, outs: Int64, first: Int64, slopes: Int64, a0: Int64, a1: Int64, a2: Int64,
    a3: Int64, a4: Int64, a5: Int64, a6: Int64, w: WPtr[W],
):
    """Item t on thread t."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(items):
        form_program_item[MODE, W](t, FormAsk(Int(nq), Int(width), Int(args), Int(outs), Int(first), Int(slopes)),
                                   StepInts(Int(a0), Int(a1), Int(a2), Int(a3), Int(a4), Int(a5), Int(a6)), w)

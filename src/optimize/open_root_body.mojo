# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""optimize.newton from many starts (lane w759, 2026-12-23): one start as one unit on both columns
(optimize/search_cells.mojo), by the bodies of optimize/root_body.mojo (`root_newton`, `root_secant`), and the program of
one variable as the function they take (`OptProgramFn`, `OptProgramSlope`: optimize/scalar_fn_entry.mojo's scalar solves
use the same two). Float32. No launch, no allocation, no state: the scratch is the caller's (`open_scratch`)."""
from optimize.linalg_body import PF, PI
from optimize.root_body import OptSlopeFn, ROOT_HALLEY, ROOT_SECANT, RR_LEN, root_newton, root_secant
from optimize.scalar_body import OptScalarFn
from usermodel.eval import um_header, um_jacobian_product, um_value
from usermodel.words import UH_SLOTS

comptime _U = MutPointer[Float32, MutUntrackedOrigin]

# ---- the ints
comptime NQ_PLAN = 0      # the function's program, the slope's and the second derivative's, in `a`
comptime NQ_SLOPE = 1
comptime NQ_SECOND = 2
comptime NQ_X0 = 3        # the starts, in `a`
comptime NQ_SLOTS = 4     # the largest program's
comptime NQ_OWN = 5       # 1: the slope is the function's own reverse sweep
comptime NQ_OWN2 = 6      # 1: the second derivative is the slope program's
comptime NQ_HAS2 = 7      # 1: the second derivative is a program of its own
comptime NQ_HAS_X1 = 8
comptime NQ_MAXITER = 9
comptime NQ_LEN = 10
# ---- its floats, the first words of `a`
comptime NF_TOL = 0
comptime NF_RTOL = 1
comptime NF_X1 = 2
comptime NF_LEN = 3
# ---- `s`: a start's result words (root_body.mojo RR_*, RR_LEN of them)


@fieldwise_init
struct OptProgramFn(Copyable, Movable, OptScalarFn):
    """A lowered program of one variable. (A struct field cannot expose AnyOrigin: the pointers are held untracked;
    the caller's words outlive every call.)"""

    var plan: _U
    var scr: _U
    var x: _U

    @always_inline
    def at(self, t: Float32) -> Float32:
        self.x[unsafe_offset=0] = t
        return um_value(self.plan.unsafe_origin_cast[MutAnyOrigin](), self.scr.unsafe_origin_cast[MutAnyOrigin](),
                        self.x.unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _slope_into(plan: PF, scr: PF, dst: PF):
    """d value / d x of a program of one variable at the point `scr` holds (`um_value` left its values there), into
    dst[0]: one forward sweep along the direction 1 (usermodel/eval.mojo `um_jacobian_product`), its tangents in
    the scratch's second half (the words the reverse sweep's adjoints took). The direction's one word stands in dst[0]
    itself: the sweep reads it before it writes the answer there."""
    dst[unsafe_offset=0] = Float32(1)
    um_jacobian_product(plan, scr, scr.unsafe_offset(um_header(plan, UH_SLOTS)), dst, dst)


@fieldwise_init
struct OptProgramSlope(Copyable, Movable, OptSlopeFn):
    """A lowered program with its derivatives: `d` the slope's program, or none (`own`: the function's own reverse
    sweep); `d2` the second derivative's, or none (`own2`: the slope program's reverse sweep)."""

    var f: OptProgramFn
    var d: _U
    var d2: _U
    var own: Bool
    var own2: Bool
    var has2: Bool

    @always_inline
    def at(self, t: Float32) -> Float32:
        return self.f.at(t)

    @always_inline
    def eval(self, t: Float32, dst: PF):
        var scr = self.f.scr.unsafe_origin_cast[MutAnyOrigin]()
        var x = self.f.x.unsafe_origin_cast[MutAnyOrigin]()
        x[unsafe_offset=0] = t
        # lane w996: a program's own slope is ONE FORWARD SWEEP along the variable (`_slope_into`), where it was the
        # reverse sweep (`um_value_grad`): for one variable the two cost the same, and the forward one is what a
        # thread a word of the data computes (optimize/one_cells.mojo), so the two columns write the same words.
        # BITS CHANGE for newton and halley with a slope that is the program's own, on every column together
        dst[unsafe_offset=0] = um_value(self.f.plan.unsafe_origin_cast[MutAnyOrigin](), scr, x)
        if self.own:
            _slope_into(self.f.plan.unsafe_origin_cast[MutAnyOrigin](), scr, dst.unsafe_offset(1))
        else:
            dst[unsafe_offset=1] = um_value(self.d.unsafe_origin_cast[MutAnyOrigin](), scr, x)
            if self.own2:
                _slope_into(self.d.unsafe_origin_cast[MutAnyOrigin](), scr, dst.unsafe_offset(2))
        if self.has2:
            dst[unsafe_offset=2] = um_value(self.d2.unsafe_origin_cast[MutAnyOrigin](), scr, x)


@always_inline
def open_scratch(slots: Int) -> Int:
    """One start's scratch: the largest program's values and adjoints, the variable, the three words of one point."""
    return 2 * slots + 1 + 3


@always_inline
def open_unit[METHOD: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t by ROOT_NEWTON, ROOT_SECANT or ROOT_HALLEY."""
    var slots = Int(q[unsafe_offset=NQ_SLOTS])
    var x = ws.unsafe_offset(2 * slots)
    var plan = a.unsafe_offset(Int(q[unsafe_offset=NQ_PLAN]))
    var start = a[unsafe_offset=Int(q[unsafe_offset=NQ_X0]) + t]
    var maxiter = Int(q[unsafe_offset=NQ_MAXITER])
    var fun = OptProgramFn(plan.unsafe_origin_cast[MutUntrackedOrigin](), ws.unsafe_origin_cast[MutUntrackedOrigin](),
                           x.unsafe_origin_cast[MutUntrackedOrigin]())
    comptime if METHOD == ROOT_SECANT:
        root_secant(fun, start, a[unsafe_offset=NF_X1], q[unsafe_offset=NQ_HAS_X1] != Int32(0), a[unsafe_offset=NF_TOL], a[unsafe_offset=NF_RTOL], maxiter, s.unsafe_offset(t * RR_LEN))
    else:
        var d = a.unsafe_offset(Int(q[unsafe_offset=NQ_SLOPE]))
        var d2 = a.unsafe_offset(Int(q[unsafe_offset=NQ_SECOND]))
        var slope = OptProgramSlope(fun^, d.unsafe_origin_cast[MutUntrackedOrigin](),
                                    d2.unsafe_origin_cast[MutUntrackedOrigin](), q[unsafe_offset=NQ_OWN] != Int32(0),
                                    q[unsafe_offset=NQ_OWN2] != Int32(0), q[unsafe_offset=NQ_HAS2] != Int32(0))
        root_newton[OptProgramSlope, METHOD == ROOT_HALLEY](slope, start, a[unsafe_offset=NF_TOL], a[unsafe_offset=NF_RTOL], maxiter, x.unsafe_offset(1),
                                                            s.unsafe_offset(t * RR_LEN))

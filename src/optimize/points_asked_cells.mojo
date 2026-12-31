# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE EVALUATION OF A PROGRAM IN A LAUNCH THAT MAKES MANY (lane w1256, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part
(g)), for the families that take a program at many points at once: optimize.elementwise, the quadratures, differentiate, odr.
`pa_forward` stands where `um_forward` stood. WHICH EVALUATOR is a compile-time word of the body, EV:

  EV_PLAN   the point evaluator, usermodel/eval.mojo `um_forward`: what every existing kernel holds, and nothing else
  EV_ASK    the program calls functions of the library, so it has no instructions: the evaluation's inputs are kept in the unit's own
            words, and the body leaves (a statement under `comptime if EV == EV_ASK`) before it writes anything of its answer
  EV_TAKE   the same body run again: the evaluation's answer is read from where the replay left it

So a launch of such a program is the same body launched twice, a replay between (optimize/points_asked_run.mojo). A unit makes the
same evaluations in both, because it reads nothing the first pass wrote.

THE UNIT'S WORDS (the scratch of one evaluation, then a BLOCK for each evaluation a unit may make; D the program's inputs in
numbers, M its values):
    0 .. D - 1        the inputs, as the body loads them
    D .. D + M - 1    the values, as the body reads them (the plan's output reference is D: optimize/points_asked_plan.mojo)
    D + M + k (1 + 2 D + M)     block k: [1 where evaluation k is asked | its D inputs | its M values | its gradient, D numbers]

THE REPLAY'S NUMBERS ARE float32 (a session's tensors): a point of a float64 body is rounded once on its way out, and an answer is
widened exactly. The four functions below that cross between the two are the only place it happens.

CARE: with EV_PLAN every function here is the statement it replaced. No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS:
pointer offsets inside a unit's own words, the family's form."""
from core.d64_words import dfrom_f32, dto_f32
from core.width_words import uflush
from usermodel.eval import um_forward, um_header
from usermodel.words import UH_D, UH_OUTN

comptime EV_PLAN = 0
comptime EV_ASK = 1
comptime EV_TAKE = 2

comptime PF32 = MutPointer[Float32, MutAnyOrigin]
comptime PI32 = MutPointer[Int32, MutAnyOrigin]


@always_inline
def pa_block_words(d: Int, m: Int) -> Int:
    """The words of one evaluation's block."""
    return 1 + 2 * d + m


@always_inline
def pa_unit_words(d: Int, m: Int, evaluations: Int) -> Int:
    """A unit's words of a body that makes at most `evaluations` of them."""
    return d + m + evaluations * pa_block_words(d, m)


@always_inline
def _block[W: DType](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                     which: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    var d = um_header[W](plan, UH_D)
    var m = um_header[W](plan, UH_OUTN)
    return scr.unsafe_offset(d + m + which * pa_block_words(d, m))


@always_inline
def pa_begin[W: DType](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin], evaluations: Int):
    """A unit of the asking pass begins: none of its evaluations is asked."""
    for k in range(evaluations):  # small-loop(a unit's evaluations)
        _block[W](plan, scr, k)[unsafe_offset=0] = Scalar[W](0)


@always_inline
def pa_forward[EV: Int, W: DType](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                                  which: Int):
    """Evaluation `which` of the unit, at the inputs in its first words (module note)."""
    comptime if EV == EV_PLAN:
        um_forward[W](plan, scr)
    else:
        var d = um_header[W](plan, UH_D)
        var own = _block[W](plan, scr, which)
        comptime if EV == EV_ASK:
            own[unsafe_offset=0] = Scalar[W](1)
            for k in range(d):  # small-loop(the program's inputs)
                own[unsafe_offset=1 + k] = scr[unsafe_offset=k]
        else:
            for e in range(um_header[W](plan, UH_OUTN)):  # small-loop(the program's values)
                scr[unsafe_offset=d + e] = own[unsafe_offset=1 + d + e]


@always_inline
def pa_gradient[W: DType](plan: MutPointer[Scalar[W], MutAnyOrigin], scr: MutPointer[Scalar[W], MutAnyOrigin],
                          which: Int) -> MutPointer[Scalar[W], MutAnyOrigin]:
    """EV_TAKE, of a launch that asked for gradients: evaluation `which`'s, a number an input of the program."""
    return _block[W](plan, scr, which).unsafe_offset(1 + um_header[W](plan, UH_D) + um_header[W](plan, UH_OUTN))


# ---------------------------------------------------------------- between a unit's words and the replay's


@always_inline
def _narrow[W: DType](x: Scalar[W]) -> Float32:
    comptime if W == DType.uint64:
        return uflush[DType.float32](dto_f32(rebind[UInt64](x)))
    else:
        return rebind[Float32](x)


@always_inline
def _widen[W: DType](x: Float32) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfrom_f32(x))
    else:
        return rebind[Scalar[W]](x)


@always_inline
def pa_out[W: DType](v: Int, units: Int, evaluations: Int, stride: Int, d: Int, m: Int, width: Int,
                     scr: MutPointer[Scalar[W], MutAnyOrigin], points: PF32, asked: PI32):
    """Point v = unit * `evaluations` + k of the replay, `stride` words from a unit's to the next's. `width` > 0: one replay takes the
    `width` points together, input i's numbers side by side from i `width` on; 0: a point's D numbers side by side. A place no
    evaluation asked holds zeros, and `asked` says so."""
    var u = v // evaluations
    var own = scr.unsafe_offset(u * stride + d + m + (v - u * evaluations) * pa_block_words(d, m))
    var live = False
    if u < units:
        live = own[unsafe_offset=0] != Scalar[W](0)
    asked[unsafe_offset=v] = Int32(1) if live else Int32(0)
    for i in range(d):  # small-loop(the program's inputs)
        var x = Float32(0.0)
        if live:
            x = _narrow[W](own[unsafe_offset=1 + i])
        points[unsafe_offset=i * width + v if width > 0 else v * d + i] = x


@always_inline
def pa_in[W: DType](v: Int, evaluations: Int, stride: Int, d: Int, m: Int, width: Int, graded: Bool,
                    scr: MutPointer[Scalar[W], MutAnyOrigin], values: PF32, slopes: PF32, asked: PI32):
    """Point v's answer back into its block; `graded`: its gradient too, which lies as the points do."""
    if asked[unsafe_offset=v] == Int32(0):
        return
    var u = v // evaluations
    var own = scr.unsafe_offset(u * stride + d + m + (v - u * evaluations) * pa_block_words(d, m) + 1 + d)
    for e in range(m):  # small-loop(the program's values)
        own[unsafe_offset=e] = _widen[W](values[unsafe_offset=v * m + e])
    if graded:
        for i in range(d):  # small-loop(the program's inputs)
            own[unsafe_offset=m + i] = _widen[W](slopes[unsafe_offset=i * width + v if width > 0 else v * d + i])

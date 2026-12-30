# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of MaxAbsScaler: every decision of its fit and transform as typed Mojo (docs/plans/TYPED_CORE.md; the
template family of lane typed-core-pilot, 2026-12-04). Imports no Python.

The native member (x_prep/prep_member.mojo `_fit_maxabs`, `_transform_maxabs`; the public door's adapter
providers/python/prep_maxabs_public_door.mojo runs it, lane pyout-w4-L6), and through it the oracle check
(checks/native_tests/oracle_prep.mojo) and the native check (checks/native_tests/prep_scalers_sklearn.mojo), build
the SAME plan: one definition of the route, the arena layout, the program and the refusals, where the door and the
member each wrote their own copy before.

    maxabs_fit_plan(n, d, work, project, route_scratch) -> MaxAbsFitPlan
                                            the fit's arena layout and, with `project` (fit_transform), whether the
                                            affine stage is fused into the fit's program
    maxabs_fit_program(program, plan)       the fit's x_prep stages for that layout
    maxabs_fit_refuse(maximum, d)           the refusal of an infinite input from the column maxima
    maxabs_check_features(fitted, d)        the transform's feature-count refusal (`fitted` -1: not an exact int)
    maxabs_apply_plan(n, d, has_scale, route_out) -> MaxAbsApplyPlan
                                            the transform's arena layout
    maxabs_apply_program(program, plan)     its one affine stage
    maxabs_apply_large(n, d)                whether the output is large enough for the image's output region
"""
from x_prep.preprocessing_program import prep_program_stage as _stage
from preprocessing.scaler_fit_impl import scaler_refuse_infinite

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: x_prep op ids (x_prep/units.mojo): affine, and affine held to [-1, 1] (clip; one op per stage, chosen once)
comptime _OP_AFFINE = 3
comptime _OP_AFFINE_CLIP = 92

#: Rows per column-maximum block: a fixed fold width (a block of rows per task), independent of any dataset shape.
comptime MAXABS_BLOCK_ROWS = 2048
#: n*d words at or above which the scaled X is not fused into the fit's host words and a transform's output comes back
#: through the image's output region (when it has one): the host arena stays under 2^27 words (512 MiB of float32).
comptime MAXABS_FUSED_LIMIT = 134217728
#: The x_prep program's word offsets are Int32.
comptime MAXABS_INT32_BOUND = 2147483647

# `maxabs_fit_route` / MAXABS_ROUTE_* (the door's route word) removed by lane pyout-w4-L6: the route is the member's
# PREP_ROUTE_MAXABS_DIRECT flag (x_prep/prep_x_record.mojo), set where the image ships the direct fit.


@fieldwise_init
struct MaxAbsFitPlan(ImplicitlyCopyable, Movable):
    """The fit's x_prep layout. Host words: X at 0 (n*d), the scale at `sc` (d), the column maxima at `ma` (d), the
    block partials (5*blocks*d) at `part`: in the host words or, with `work`, in `scratch` words after them; with
    `fused` the scaled X at `dest` (n*d). `arena` is the host arena's size: `host` plus the scratch words the image
    cannot hold in its own device scratch (`device_scratch` False)."""
    var n: Int
    var d: Int
    var work: Bool
    var blocks: Int
    var host: Int
    var scratch: Int
    var arena: Int
    var device_scratch: Bool
    var fused: Bool
    var sc: Int
    var part: Int
    var ma: Int
    var dest: Int


def maxabs_fit_plan(n: Int, d: Int, work: Bool, project: Bool, route_scratch: Bool) raises -> MaxAbsFitPlan:
    """The fit of an n x d X. `work`: the image keeps the block partials in a work region (x_prep `work`);
    `project`: fit_transform (the affine stage joins the fit's program while n*d is under MAXABS_FUSED_LIMIT);
    `route_scratch`: the image runs with its own output or scratch region (the partials then stay on the device)."""
    var blocks = (n + MAXABS_BLOCK_ROWS - 1) // MAXABS_BLOCK_ROWS
    var scratch = 5 * blocks * d if work else 0
    var host = n * d + 2 * d + (0 if work else 5 * blocks * d)
    var fused = project and n * d < MAXABS_FUSED_LIMIT
    var dest = host
    if fused:
        host += n * d
    if host + scratch > MAXABS_INT32_BOUND:
        raise Error("x_prep: the program exceeds the native Int32 indexing bound")
    var device_scratch = scratch > 0 and route_scratch
    var sc = n * d
    var part = host if work else sc + d
    var ma = sc + d if work else part + 5 * blocks * d
    return MaxAbsFitPlan(n, d, work, blocks, host, scratch, host + (0 if device_scratch else scratch), device_scratch,
                         fused, sc, part, ma, dest)


def maxabs_fit_program(mut program: List[Int32], plan: MaxAbsFitPlan, clip: Bool = False):
    """The column maxima of |X| in MAXABS_BLOCK_ROWS-row blocks, the scale and, with `plan.fused` (fit_transform),
    the affine stage into `plan.dest` (op 92, held to [-1, 1], with `clip`: MaxAbsScaler(clip=True), lane w520-s5)."""
    # TOMBSTONE: the unblocked order (one thread per column, stages 1 + 4; kept only for the native checks after
    # MOJOLEARN_XPREP_BLOCKED went) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    var n = plan.n
    var d = plan.d
    _stage(program, 124, plan.blocks * d, 0, n, d, plan.part, plan.blocks)
    _stage(program, 128, d, plan.part, plan.blocks, d, plan.ma, plan.sc)
    if plan.fused:
        _stage(program, _OP_AFFINE_CLIP if clip else _OP_AFFINE, n * d, 0, n * d, d, -1, plan.sc, plan.dest)


def maxabs_fit_refuse(maximum: _F32P, d: Int) raises:
    """scikit-learn refuses an infinite input (NaN alone is allowed); the column maxima of |X| are infinite exactly
    for those columns."""
    scaler_refuse_infinite(maximum, d, "ValueError: Input X contains infinity or a value too large for dtype('float64').")


def maxabs_check_features(fitted: Int, d: Int) raises:
    """The transform's refusal of an X whose width is not the fitted one (`fitted` -1 when the fitted count is not an
    exact int)."""
    if fitted != d:
        raise Error("MaxAbsScaler input feature count differs from fit")


@fieldwise_init
struct MaxAbsApplyPlan(ImplicitlyCopyable, Movable):
    """The transform's x_prep layout. Host words: X at 0 (n*d), scale_ at n*d (d, when `has_scale`), the scaled X at
    `dest` in the host words or, with `dev_out`, in the image's output region (`host` then ends at `dest`)."""
    var n: Int
    var d: Int
    var has_scale: Bool
    var dest: Int
    var host: Int
    var dev_out: Bool


def maxabs_apply_large(n: Int, d: Int) -> Bool:
    """An output large enough (n*d at or above MAXABS_FUSED_LIMIT) to come back through the image's output region,
    where it has one; the transport is told its logical size then."""
    return n * d >= MAXABS_FUSED_LIMIT


def maxabs_apply_plan(n: Int, d: Int, has_scale: Bool, route_out: Bool) raises -> MaxAbsApplyPlan:
    """The transform of an n x d X by the fitted scale_ (`has_scale`; an archive may hold None: X passes unscaled).
    `route_out`: the image has an output region, which a large output (n*d at or above MAXABS_FUSED_LIMIT) uses."""
    var dest = n * d + (d if has_scale else 0)
    if dest + n * d > MAXABS_INT32_BOUND:
        raise Error("x_prep: the program exceeds the native Int32 indexing bound")
    # TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
    var dev_out = maxabs_apply_large(n, d) and route_out
    return MaxAbsApplyPlan(n, d, has_scale, dest, dest + (0 if dev_out else n * d), dev_out)


def maxabs_apply_program(mut program: List[Int32], plan: MaxAbsApplyPlan, clip: Bool = False):
    """The one affine stage: X times the reciprocal of scale_ (at n*d) into `plan.dest`, held to [-1, 1] with `clip`."""
    var nd = plan.n * plan.d
    _stage(program, _OP_AFFINE_CLIP if clip else _OP_AFFINE, nd, 0, nd, plan.d, -1, nd if plan.has_scale else -1, plan.dest)

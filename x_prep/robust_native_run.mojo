# SPDX-License-Identifier: Apache-2.0
"""RUN of RobustScaler: every decision of its fit and transform as typed Mojo (docs/plans/TYPED_CORE.md, lane
typed-core-L1, 2026-12-04, on the MaxAbsScaler template). Imports no Python.

The door (bindings/robust_native_pack.mojo) is UNPACK (the fields, the image's entries and capability bits, X as an
x_prep record, the quantile_range pair as two Float64), then the plan built here, the transport run of the plan's
program, then PACK (the fitted arrays). The native member (core/prep_member.mojo `_fit_robust`, `_transform_robust`)
and the native checks (checks/native_tests/prep_robust_scaler_native_lifecycle.mojo, prep_scalers_sklearn.mojo) build
the SAME plan: one definition of the route, the arena layout, the program and the refusals, where the door, the
member and the two checks each wrote their own copy of the layout before.

    robust_select_route(fast, qselect, host_column, metal)
                                            whether the radix quantile selection replaces the column sort
    robust_range_valid(lo, hi)              0 <= q_min <= q_max <= 100 (the door words its refusal: it may name the
                                            caller's own tuple)
    robust_unit_refuse(unit, lo, hi)        unit_variance's open-interval refusal
    robust_fill_fractions(dst, lo, hi)      the three quantile fractions the program reads
    robust_fit_plan(n, d, work, select, project, route_scratch) -> RobustFitPlan
                                            the fit's arena layout and, with `project` (fit_transform), whether the
                                            affine stage is fused into the fit's program
    robust_fit_program(program, plan, unit, centering, scaling)
                                            the fit's x_prep stages for that layout
    robust_check_features(fitted, d)        the transform's feature-count refusal (`fitted` -1: not an exact int)
    robust_apply_large(n, d)                whether the output is large enough for the image's output region
    robust_apply_plan(n, d, has_center, has_scale, route_out) -> RobustApplyPlan
                                            the transform's arena layout
    robust_apply_program(program, plan)     its one affine stage
"""
from core.preprocessing_program import prep_program_stage as _stage

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: Rows per column-statistics block: a fixed fold width (a block of rows per task), independent of any dataset shape.
comptime ROBUST_BLOCK_ROWS = 2048
#: n*d words at or above which the scaled X is not fused into the fit's host words and a transform's output comes back
#: through the image's output region (when it has one): the host arena stays under 2^27 words (512 MiB of float32).
comptime ROBUST_FUSED_LIMIT = 134217728
#: The x_prep program's word offsets are Int32.
comptime ROBUST_INT32_BOUND = 2147483647


def robust_select_route(fast: Bool, qselect: Bool, host_column: Bool, metal: Bool) -> Bool:
    """The radix quantile selection (stage 2 reading X in place of the sorted columns): the fast mode, the process's
    `robust_qselect` switch, an image that is not the host column, and the Metal vendor. UNPACK reads the four
    words lazily in this order (each only when the ones before it hold), as the door always did."""
    return fast and qselect and not host_column and metal


def robust_range_valid(lo: Float64, hi: Float64) -> Bool:
    """quantile_range's admitted interval: 0 <= q_min <= q_max <= 100 (a NaN fails)."""
    return 0.0 <= lo and lo <= hi and hi <= 100.0


def robust_unit_refuse(unit: Bool, lo: Float64, hi: Float64) raises:
    """unit_variance divides by the normal quantile spread, infinite at 0 or 100."""
    if unit and not (0.0 < lo and lo < hi and hi < 100.0):
        raise Error("mojolearn: RobustScaler(unit_variance=True) needs 0 < q_min < q_max < 100 (norm.ppf of 0 or 1 is infinite)")


def robust_fill_fractions(dst: _F32P, lo: Float64, hi: Float64):
    """The three fractions stage 2 reads: q_min/100, the median, q_max/100."""
    dst[0] = Float32(lo / 100.0)
    dst[1] = 0.5
    dst[2] = Float32(hi / 100.0)


@fieldwise_init
struct RobustFitPlan(ImplicitlyCopyable, Movable):
    """The fit's x_prep layout. Host words: X at 0 (n*d); without `work` the sorted columns (n*d, absent with
    `select`) and the block partials (5*blocks*d) are host words, with `work` they are `scratch` words after the host
    words; the column statistics at `stats` (6*d), the fractions at `fractions` (3), the quantiles at `q` (3*d),
    center_ at `center` (d), scale_ at `scale` (d); with `fused` the scaled X at `dest` (n*d). `arena` is the host
    arena's size: `host` plus the scratch words the image cannot hold in its own device scratch."""
    var n: Int
    var d: Int
    var work: Bool
    var select: Bool
    var blocks: Int
    var host: Int
    var scratch: Int
    var arena: Int
    var device_scratch: Bool
    var fused: Bool
    var sorted: Int
    var part: Int
    var stats: Int
    var fractions: Int
    var q: Int
    var center: Int
    var scale: Int
    var dest: Int


def robust_fit_plan(n: Int, d: Int, work: Bool, select: Bool, project: Bool,
                    route_scratch: Bool) raises -> RobustFitPlan:
    """The fit of an n x d X. `work`: the image keeps the sorted columns and the block partials in a work region
    (x_prep `work`); `select`: robust_select_route; `project`: fit_transform (the affine stage joins the fit's
    program while n*d is under ROBUST_FUSED_LIMIT); `route_scratch`: the image runs with its own output or scratch
    region (the scratch words then stay on the device)."""
    var blocks = (n + ROBUST_BLOCK_ROWS - 1) // ROBUST_BLOCK_ROWS
    var sort_words = 0 if select else n * d
    var part_words = 5 * blocks * d
    var scratch = sort_words + part_words if work else 0
    var sorted = n * d
    var stats = n * d + (0 if work else sort_words)
    var fractions = stats + 6 * d
    var q = fractions + 3
    var center = q + 3 * d
    var scale = center + d
    var host = scale + d + (0 if work else part_words)
    var fused = project and n * d < ROBUST_FUSED_LIMIT
    var dest = host
    if fused:
        host += n * d
    var part = scale + d
    if work:
        sorted = host
        part = host + sort_words
    if host + scratch > ROBUST_INT32_BOUND:
        raise Error("x_prep: the program exceeds the native Int32 indexing bound")
    var device_scratch = scratch > 0 and route_scratch
    return RobustFitPlan(n, d, work, select, blocks, host, scratch, host + (0 if device_scratch else scratch),
                         device_scratch, fused, sorted, part, stats, fractions, q, center, scale, dest)


def robust_fit_device_scratch(mut plan: RobustFitPlan):
    """A plan built with `route_scratch` False whose image does run with its own output or scratch region: the
    scratch words stay on the device. The door reads the capability bits only after the plan's Int32 bound refusal
    and only when the plan has scratch words (its order before the conversion); this is the same layout
    `robust_fit_plan(..., route_scratch=True)` builds."""
    if plan.scratch > 0:
        plan.device_scratch = True
        plan.arena = plan.host


def robust_fit_program(mut program: List[Int32], plan: RobustFitPlan, unit: Bool, centering: Bool, scaling: Bool):
    """sort_cols (unless the radix quantile `select`), the column statistics (ROBUST_BLOCK_ROWS-row blocks), the three
    quantiles, center and scale, the unit-variance rescale and, with `plan.fused` (fit_transform), the affine stage
    into `plan.dest`."""
    var n = plan.n
    var d = plan.d
    var select = plan.select
    if not select:
        _stage(program,0,d,0,n,d,plan.sorted,0)
    # TOMBSTONE: the unblocked column statistics (stage 1; kept only for the native checks after
    # MOJOLEARN_XPREP_BLOCKED went) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    _stage(program,124,plan.blocks*d,0,n,d,plan.part,plan.blocks)
    _stage(program,125,d,plan.part,plan.blocks,d,plan.stats)
    _stage(program,2,3*d,0 if select else plan.sorted,n,d,plan.fractions,3,plan.q,plan.stats,1 if select else 0)
    _stage(program,4,d,plan.q,3,d,plan.center,plan.scale,0,0,2,1)
    if unit:
        _stage(program,73,d,plan.scale,plan.fractions)
    if plan.fused:
        _stage(program,3,n*d,0,n*d,d,plan.center if centering else -1,plan.scale if scaling else -1,plan.dest)


def robust_check_features(fitted: Int, d: Int) raises:
    """The transform's refusal of an X whose width is not the fitted one (`fitted` -1 when the fitted count is not an
    exact int)."""
    if fitted != d:
        raise Error("RobustScaler input feature count differs from fit")


def robust_apply_large(n: Int, d: Int) -> Bool:
    """An output large enough (n*d at or above ROBUST_FUSED_LIMIT) to come back through the image's output region,
    where it has one; the transport is told its logical size then."""
    return n * d >= ROBUST_FUSED_LIMIT


@fieldwise_init
struct RobustApplyPlan(ImplicitlyCopyable, Movable):
    """The transform's x_prep layout. Host words: X at 0 (n*d), center_ at `center_at` (d, else -1), scale_ at
    `scale_at` (d, else -1), the scaled X at `dest` in the host words or, with `dev_out`, in the image's output region
    (`host` then ends at `dest`)."""
    var n: Int
    var d: Int
    var center_at: Int
    var scale_at: Int
    var dest: Int
    var host: Int
    var dev_out: Bool


def robust_apply_plan(n: Int, d: Int, has_center: Bool, has_scale: Bool, route_out: Bool) raises -> RobustApplyPlan:
    """The transform of an n x d X by the fitted center_ and scale_ (either may be None). `route_out`: the image has
    an output region, which a large output (robust_apply_large) uses."""
    var center_at = n * d if has_center else -1
    var scale_at = n * d + (d if has_center else 0) if has_scale else -1
    var dest = n * d + (d if has_center else 0) + (d if has_scale else 0)
    if dest + n * d > ROBUST_INT32_BOUND:
        raise Error("x_prep: the program exceeds the native Int32 indexing bound")
    # TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
    var dev_out = robust_apply_large(n, d) and route_out
    return RobustApplyPlan(n, d, center_at, scale_at, dest, dest + (0 if dev_out else n * d), dev_out)


def robust_apply_program(mut program: List[Int32], plan: RobustApplyPlan):
    """The one affine stage: (X - center_) / scale_ into `plan.dest`."""
    var nd = plan.n * plan.d
    _stage(program, 3, nd, 0, nd, plan.d, plan.center_at, plan.scale_at, plan.dest)

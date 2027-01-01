# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GP target normalization using the existing StandardScaler stages.

The provider and x_prep descriptors belong to their original images. This
plan replaces the temporary Python StandardScaler, its fitted fields and
prepared-row cache. The direct switch, missing-value programs and separate
fit/transform kernels are unchanged. Callers own the input/output spans.
"""
from std.memory import unsafe_memcpy, bitcast
from core.host_parallel import host_parallelize
from core.scaler_native_api import ScalerDriver, PrepProgramDriver, ScalerFitRequest, ScalerTransformRequest, PrepProgramRequest
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.abi.abi_core import MemberMatrix
from core.io.io_core import MemberHandoff, member_handoff_new, member_word_view, member_x_word
from core.io.io_columns import member_handoff_columns
from core.member_predict_dst import MemberLeft
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.scaler_native_api import SCALER_OP_FIT_SLOT, SCALER_OP_TRANSFORM_SLOT
from preprocessing.scaler_slot_runs import scaler_prep_drop, scaler_xprep_to_prep
from x_prep.preprocessing_program import prep_program_stage as _stage
from preprocessing.scaler_fit_impl import scaler_all_finite, scaler_check_stats, scaler_check_missing, scaler_feature_indices, scaler_refuse_infinite_columns

comptime GPNormF32P = MutPointer[Float32, MutUntrackedOrigin]


@fieldwise_init
struct GPRNormalizeRequest(Copyable, Movable):
    var source: Int
    var dst: Int
    var rows: Int
    var direct: Bool


@fieldwise_init
struct GPRNormalizeResult(Copyable, Movable):
    var mean: Float64
    var stddev: Float64


def _gp_prep_run(driver: PrepProgramDriver, mut arena: List[Float32], mut program: List[Int32]) raises:
    driver.run(PrepProgramRequest(Int(arena.unsafe_ptr()), len(arena), Int(program.unsafe_ptr()), len(program) // 16))
    _ = arena
    _ = program


def _gp_nan_fill(source: GPNormF32P, n: Int, program_driver: PrepProgramDriver) raises -> List[Float32]:
    # The original scaler _nan_fill offsets and exact program, d=1.
    var st = n
    var keep = st + 6
    var stat = keep + 1
    var dest = stat + 1
    var arena = List[Float32](length=dest+n, fill=0)
    var ap = GPNormF32P(unsafe_from_address=Int(arena.unsafe_ptr()))
    unsafe_memcpy(dest=ap, src=source, count=n)
    scaler_feature_indices(ap.unsafe_offset(keep), 1)
    var program = List[Int32]()
    _stage(program, 1, 1, 0, n, 1, st)
    _stage(program, 24, n, 0, n, 1, stat, dest, keep, 1)
    _gp_prep_run(program_driver, arena, program)
    scaler_refuse_infinite_columns(ap, st, 1)
    var values = List[Float32](unsafe_uninit_length=n)
    unsafe_memcpy(dest=values.unsafe_ptr(), src=ap.unsafe_offset(dest), count=n)
    _ = arena
    return values^


def gp_normalize_target_columns(scaler: ScalerDriver, program_driver: PrepProgramDriver, source: Int, dst: Int,
                                rows: Int, targets: Int, direct: Bool, scales: Int) raises:
    """`gp_normalize_targets` of each column of a rows x targets row-major y (scikit-learn's mean and std over axis 0;
    lane w708a) into the like-shaped `dst`; `scales` receives 2 targets float32, the deviations, then the means. Two
    transposes over the host's cores around one scaler request per target. Once per fit of several targets."""
    var xp = GPNormF32P(unsafe_from_address=source)
    var yp = GPNormF32P(unsafe_from_address=dst)
    var sp = GPNormF32P(unsafe_from_address=scales)
    var columns = List[Float32](unsafe_uninit_length=rows * targets)  # written whole by _gather
    var normalized = List[Float32](length=rows * targets, fill=Float32(0))
    var cp = GPNormF32P(unsafe_from_address=Int(columns.unsafe_ptr()))
    var np = GPNormF32P(unsafe_from_address=Int(normalized.unsafe_ptr()))

    def _gather(t: Int) {imm xp, imm cp, imm rows, imm targets}:
        for i in range(rows):
            cp.unsafe_store(t * rows + i, xp.unsafe_load(i * targets + t))

    def _scatter(t: Int) {imm np, imm yp, imm rows, imm targets}:
        for i in range(rows):
            yp.unsafe_store(i * targets + t, np.unsafe_load(t * rows + i))

    host_parallelize(_gather, targets, rows * targets)
    for t in range(targets):  # driver-loop: over the targets, one scaler request each (the device runs one at a time)
        var answer = gp_normalize_targets(scaler, program_driver,
            GPRNormalizeRequest(Int(cp.unsafe_offset(t * rows)), Int(np.unsafe_offset(t * rows)), rows, direct))
        sp.unsafe_store(t, Float32(answer.stddev))
        sp.unsafe_store(targets + t, Float32(answer.mean))
    host_parallelize(_scatter, targets, rows * targets)
    _ = columns^
    _ = normalized^


def _gp_transform_rows(program_driver: PrepProgramDriver, mean: Float32, scale: Float32) raises -> List[Float32]:
    """The transform's statistics of one fitted column, checked by the scaler's own program: words 2 and 3 the mean and the
    scale it subtracts and divides by, word 7 whether the column was never seen."""
    # Same transform-statistic preparation and validation program. The old
    # one-use prepared Python cache has no consumer after this private call.
    var rows = List[Float32](length=12, fill=0)
    rows[0] = mean
    rows[1] = scale
    rows[11] = 1
    var row_program = List[Int32]()
    _stage(row_program, 264, 1, 0, 1, 1, 1, 10, 11, 2, 3, 4, 5, 6)
    _stage(row_program, 248, 1, 4, 1, 7)
    _stage(row_program, 248, 1, 5, 1, 8)
    _stage(row_program, 248, 1, 6, 1, 9)
    _gp_prep_run(program_driver, rows, row_program)
    if bitcast[DType.int32](rows[8]) != 0:
        raise Error("StandardScaler mean_ and scale_ must remain finite (NaN: a feature never seen)")
    if bitcast[DType.int32](rows[9]) != 0:
        raise Error("StandardScaler scale_ must remain positive")
    return rows^


def _gp_normalized_there(scaler: ScalerDriver, program_driver: PrepProgramDriver, source: Int, dst_word: Int,
                         n: Int) raises -> GPRNormalizeResult:
    """`gp_normalize_targets` of the n finite targets in the hand-off slot `source`, by the scaler's direct slot fit and
    transform (the bodies its host words go through on a direct route): the answer into the slot `dst_word` names. Two
    launches' waits; three statistics come home, which the queries read."""
    var stats = List[Float32](length=3, fill=0)
    var sp = GPNormF32P(unsafe_from_address=Int(stats.unsafe_ptr()))
    var held = scaler_xprep_to_prep(source, n)
    try:
        var fit_at: Array[Int, 1] = [Int(sp)]
        var fit_ints: Array[Int, 6] = [held, n, 1, 0, 1, 1]
        var bounds: Array[Float64, 2] = [0.0, 1.0]
        if native_descriptor_call_fixed(scaler.entry, SCALER_OP_FIT_SLOT, fit_at, fit_ints, bounds) == 0:
            raise Error("Input y contains NaN or infinity (GaussianProcessRegressor).")
        scaler_check_stats(sp, sp.unsafe_offset(1), sp.unsafe_offset(2), 1)
        var rows = _gp_transform_rows(program_driver, stats[0], stats[2])
        var at: Array[Int, 3] = [Int(rows.unsafe_ptr()) + 8, Int(rows.unsafe_ptr()) + 12, dst_word]  # words 2 and 3
        var ints: Array[Int, 8] = [held, n, 1, 0, 0, 1, 1, 0]
        if native_descriptor_call_fixed(scaler.entry, SCALER_OP_TRANSFORM_SLOT, at, ints, bounds) != 1:
            raise Error("StandardScaler transform overflowed in Float32")
        _ = len(rows)  # read through its address above
    finally:
        scaler_prep_drop(held)
    return GPRNormalizeResult(Float64(stats[0]), Float64(stats[2]))


def gp_normalize_targets_there(scaler: ScalerDriver, program_driver: PrepProgramDriver, route: DeviceRoute, y: MemberMatrix,
                               scales: Int, mut answer: GPRNormalizeResult) raises -> MemberHandoff:
    """`gp_normalize_targets` and `gp_normalize_target_columns` of the finite targets in a hand-off slot (`y` its word's
    view, rows x targets; lane w1132c): the normalized targets in a fresh slot of the same shape, the caller's to free.
    `answer` the first target's mean and deviation; `scales` (0: none) receives every target's deviations, then means. One
    column is normalized where it lies; each of several is taken out and put back on the device. Once per fit."""
    var whole = MemberLeft(member_handoff_new(route, y.rows, y.cols))
    if y.cols == 1:
        answer = _gp_normalized_there(scaler, program_driver, fold_x_slot(y.data), member_x_word(whole.slot.view()), y.rows)
    for t in range(y.cols if y.cols > 1 else 0):  # driver-loop: over the targets, one scaler request each
        var one = MemberLeft(member_handoff_new(route, y.rows, 1))
        var made = MemberLeft(member_handoff_new(route, y.rows, 1))
        member_handoff_columns(route, member_word_view(y.data, y.rows, y.cols), [Int32(t)], one.slot.view(), 0, 1.0)
        var said = _gp_normalized_there(scaler, program_driver, one.slot.slot, member_x_word(made.slot.view()), y.rows)
        member_handoff_columns(route, made.slot.view(), [Int32(0)], whole.slot.view(), t, 1.0)
        if t == 0:
            answer = said.copy()
        if scales != 0:
            var sp = GPNormF32P(unsafe_from_address=scales)
            sp.unsafe_store(t, Float32(said.stddev))
            sp.unsafe_store(y.cols + t, Float32(said.mean))
        _ = one.slot.given()  # both read by the launches above
        _ = made.slot.given()
    var kept = MemberHandoff()
    swap(kept, whole.slot)
    return kept^


def gp_normalize_targets(scaler: ScalerDriver, program_driver: PrepProgramDriver,
                         r: GPRNormalizeRequest) raises -> GPRNormalizeResult:
    if r.rows < 1:
        raise Error("Scaler input must contain at least one sample and feature")
    if r.source == 0 or r.dst == 0:
        raise Error("GP normalization: nonempty target spans require storage")
    var n = r.rows
    # Preserve targets -> column and transformed column -> flat copies.
    var column = List[Float32](length=n, fill=0)
    var xp = GPNormF32P(unsafe_from_address=Int(column.unsafe_ptr()))
    unsafe_memcpy(dest=xp, src=GPNormF32P(unsafe_from_address=r.source), count=n)
    var stats = List[Float32](length=3, fill=0)
    var sp = GPNormF32P(unsafe_from_address=Int(stats.unsafe_ptr()))
    var finite = True
    if r.direct:
        finite = scaler.fit(ScalerFitRequest(Int(xp), Int(sp), n, 1, True, True, True)) != 0
    else:
        finite = scaler_all_finite(xp, n)
        if finite:
            _ = scaler.fit(ScalerFitRequest(Int(xp), Int(sp), n, 1, True, True, False))
    var fitted = List[Float32](length=3, fill=0)
    var fp = GPNormF32P(unsafe_from_address=Int(fitted.unsafe_ptr()))
    if finite:
        scaler_check_stats(sp, sp.unsafe_offset(1), sp.unsafe_offset(2), 1)
        unsafe_memcpy(dest=fp, src=sp, count=1)
        unsafe_memcpy(dest=fp.unsafe_offset(1), src=sp.unsafe_offset(1), count=1)
        unsafe_memcpy(dest=fp.unsafe_offset(2), src=sp.unsafe_offset(2), count=1)
    else:
        # Original unweighted missing-value fit, d=1; no weighted branch
        # exists for the private GP StandardScaler.
        var st = n
        var dst = st + 6
        var sc = dst + 3
        var size = sc + 1
        if size > 2147483647:
            raise Error("x_prep: the program exceeds the native Int32 indexing bound")
        var arena = List[Float32](length=size, fill=0)
        var ap = GPNormF32P(unsafe_from_address=Int(arena.unsafe_ptr()))
        unsafe_memcpy(dest=ap, src=xp, count=n)
        var program = List[Int32]()
        _stage(program, 1, 1, 0, n, 1, st)
        _stage(program, 101, 1, 0, n, 1, -1, dst)
        _stage(program, 102, 1, dst+2, sc)
        _gp_prep_run(program_driver, arena, program)
        _ = scaler_check_missing(ap, st, dst, sc, 1)
        unsafe_memcpy(dest=fp, src=ap.unsafe_offset(dst).unsafe_offset(1), count=1)
        unsafe_memcpy(dest=fp.unsafe_offset(1), src=ap.unsafe_offset(dst).unsafe_offset(2), count=1)
        unsafe_memcpy(dest=fp.unsafe_offset(2), src=ap.unsafe_offset(sc), count=1)
        _ = arena
    var mean = Float64(fp[unsafe_offset=0])
    var stddev = Float64(fp[unsafe_offset=2])
    var rows = _gp_transform_rows(program_driver, fitted[0], fitted[2])
    var rp = GPNormF32P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var colnan = bitcast[DType.int32](rows[7]) != 0
    var output = List[Float32](length=n, fill=0)
    var op = GPNormF32P(unsafe_from_address=Int(output.unsafe_ptr()))
    finite = True
    if r.direct:
        var got = scaler.transform(ScalerTransformRequest(Int(xp), Int(rp.unsafe_offset(2)), Int(rp.unsafe_offset(3)), Int(op), n, 1, False, True, True, True))
        if got == 0:
            raise Error("StandardScaler transform overflowed in Float32")
        finite = got == 1
        if not finite:
            var filled = _gp_nan_fill(xp, n, program_driver)
            if scaler.transform(ScalerTransformRequest(Int(filled.unsafe_ptr()), Int(rp.unsafe_offset(2)), Int(rp.unsafe_offset(3)), Int(op), n, 1, False, True, True, True)) != 1:
                raise Error("StandardScaler transform overflowed in Float32")
            _ = filled
    else:
        finite = scaler_all_finite(xp, n)
        var filled = List[Float32]()
        var source = Int(xp)
        if not finite:
            filled = _gp_nan_fill(xp, n, program_driver)
            source = Int(filled.unsafe_ptr())
        _ = scaler.transform(ScalerTransformRequest(source, Int(rp.unsafe_offset(2)), Int(rp.unsafe_offset(3)), Int(op), n, 1, False, True, True, False))
        if not scaler_all_finite(op, n):
            raise Error("StandardScaler transform overflowed in Float32")
        _ = filled
    if not finite or colnan:
        var keep = List[Float32](length=3*n+2, fill=0)
        var kp = GPNormF32P(unsafe_from_address=Int(keep.unsafe_ptr()))
        unsafe_memcpy(dest=kp, src=xp, count=n)
        unsafe_memcpy(dest=kp.unsafe_offset(n), src=op, count=n)
        unsafe_memcpy(dest=kp.unsafe_offset(2*n), src=rp.unsafe_offset(4), count=1)
        var restore = List[Int32]()
        _stage(restore, 10, 1, 2*n, 2*n+1)
        _stage(restore, 103, n, 0, 1, n, 2*n+1, 2*n+2)
        _gp_prep_run(program_driver, keep, restore)
        unsafe_memcpy(dest=op, src=kp.unsafe_offset(2*n).unsafe_offset(2), count=n)
        _ = keep
    unsafe_memcpy(dest=GPNormF32P(unsafe_from_address=r.dst), src=op, count=n)
    _ = output
    _ = rows
    _ = fitted
    _ = stats
    _ = column
    return GPRNormalizeResult(mean, stddev)

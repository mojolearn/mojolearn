# SPDX-License-Identifier: Apache-2.0
"""RUN of StandardScaler's and MinMaxScaler's parameter decisions (lane typed-core-L1, 2026-12-04;
docs/plans/TYPED_CORE.md). Imports no Python (any `*_run.mojo` is held Python-free).

The doors (bindings/scaler_native_door.mojo, scaler_lifecycle_native_door.mojo, minmax_native_door.mojo) UNPACK the
fields as typed words and call these; the statistics, transforms and merges were already typed RUN
(core/scaler_core.mojo, bindings/scaler_lifecycle_run.mojo).

    scaler_mode_code(word)                    the numeric mode word (stripped, lower-cased by UNPACK): fast 0,
                                              identical 1 (also the mode probe's expected answer), else the refusal
    scaler_host_refuse(explicit_host, mode, words)
                                              an explicit Host* scaler runs identical only
    scaler_check_features(fitted, d, words)   a transform's or a batch's feature-count refusal (`fitted` -1: not an
                                              exact int)
    scaler_direct_overflow(got, words)        the combined fit + transform entry's overflow refusal (got < 0)
    minmax_range_plan(low, high) -> MinMaxRange
                                              feature_range as the two Float32 bounds, with its refusals
    scaler_seen_source(dtype)                 a per-feature n_samples_seen_ row's source kind from its dtype word
"""
from std.memory import bitcast
from bindings.scaler_lifecycle_run import SCALER_SEEN_SOURCE_I64, SCALER_SEEN_SOURCE_F32

comptime SCALER_MODE_FAST = 0
comptime SCALER_MODE_IDENTICAL = 1


def scaler_mode_code(word: String) raises -> Int:
    """The numeric mode of a scaler: SCALER_MODE_IDENTICAL (1, the answer the image's mode probe must give) or
    SCALER_MODE_FAST (0)."""
    if word == "identical":
        return SCALER_MODE_IDENTICAL
    if word == "fast":
        return SCALER_MODE_FAST
    raise Error("numeric_mode must be fast, identical or None")


def scaler_host_refuse(explicit_host: Bool, mode: Int, words: StaticString) raises:
    """An explicit Host* scaler (its context's `scaler_explicit_host`) runs the identical mode only."""
    if explicit_host and mode != SCALER_MODE_IDENTICAL:
        raise Error(words)


def scaler_check_features(fitted: Int, d: Int, words: StaticString) raises:
    """The refusal of an X whose width is not the fitted one."""
    if d != fitted:
        raise Error(words)


def scaler_direct_overflow(got: Int, words: StaticString) raises:
    """The combined fit + transform entry answers 1 (done), 0 (this route cannot run: the caller runs fit then
    transform) or a negative word (the transform overflowed Float32), refused here after the fitted fields are
    published, as before."""
    if got < 0:
        raise Error(words)


@fieldwise_init
struct MinMaxRange(ImplicitlyCopyable, Movable):
    """feature_range as the Float32 bounds the kernels use (the fitted field holds their Float64 widenings)."""
    var lower: Float32
    var upper: Float32


def minmax_range_plan(low: Float64, high: Float64) raises -> MinMaxRange:
    """feature_range's endpoints: finite and inside Float32 range, then lower < upper after the Float32 conversion."""
    comptime _EXP = UInt64(0x7ff0000000000000)
    if ((bitcast[DType.uint64](low) & _EXP) == _EXP or (bitcast[DType.uint64](high) & _EXP) == _EXP
            or abs(low) > Float64(3.4028234663852886e38) or abs(high) > Float64(3.4028234663852886e38)):
        raise Error("feature_range endpoints must be finite Float32 values")
    var lower = Float32(low)
    var upper = Float32(high)
    if not lower < upper:
        raise Error("feature_range must have lower < upper after Float32 conversion")
    return MinMaxRange(lower, upper)


def scaler_seen_source(dtype: String) raises -> Int:
    """A per-feature n_samples_seen_ row: int64 counts or float32 weights."""
    if dtype != "<i8" and dtype != "<f4":
        raise Error("StandardScaler n_samples_seen_ must remain int64 counts or float32 weights")
    return SCALER_SEEN_SOURCE_I64 if dtype == "<i8" else SCALER_SEEN_SOURCE_F32

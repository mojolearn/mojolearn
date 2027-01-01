# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CASES OF core/tests/core_member_smoke.mojo (lane w48-finish, 2026-12-12: split from that driver so a registered
entry, checks/native_tests/core_member_smoke_cases.mojo, runs them in the CPU plan; before, only a full
tools/ops/core_only_build.sh run and the release fault arms ran them). `run_checks()` runs every case; the driver's
main calls it. The original note follows.

THE CORE WITH NO PYTHON (lane w7-MOVE-PREP, 2026-12-05): one Mojo-only executable that calls core member entries
directly, the way the public boundary's member owner does on the host column, with no binding image, no Python
module and no Python library in the process.

    StandardScaler   preprocessing/scaler_member.mojo `scaler_member_v2`: NEW, FIT, OUTPUTS, TRANSFORM, FREE over the host
                     scaler kernels (`scaler_native_v1[ScalerHostKernels]`) and the host x_prep transport; the
                     transform is checked against a float64 oracle computed here (mean, population std).
    KMeans           core/kmeans_member.mojo `kmeans_member_v2`: NEW, FIT (labels by fit_predict), PREDICT, EXPORT
                     (the centers), FREE over the host KMeans entry (`kmeans_host_native_v1`); two well-separated
                     groups: the fit labels split the groups, predict of two new points follows them, and the
                     centers are the group means.

The route words and call forms are copied from the native checks that drive the same entries
(checks/native_tests/py2mojo_host_members.mojo `host_route` / `HostMember`; checks/native_tests/
kmeans_member_scope.mojo `_route` / `_new` / `_arm`, its plain arm). Nothing here computes what the member computes
except the oracle. Build and run (from the repository root, the CPU column's defines):

    pixi run mojo build -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I . \
        -o build/core-only/core_member_smoke core/tests/core_member_smoke.mojo
    env -i PATH=/usr/bin:/bin build/core-only/core_member_smoke

It prints `core_member_smoke: PASS` and exits 0, or raises with the failed claim. With no Python adapter present
(the closure staged alone, compiled and run there, a libpython link refused): `pixi run core-only-build`
(tools/ops/core_only_build.sh, lane SPLIT 2026-12-05).
"""
from std.math import sqrt
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_word
from core.device_route import DeviceRoute, DEVICE_CPU
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberRef, member_call, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY,
)
from core.member_dtypes import MEMBER_I32
from preprocessing.scaler_member import scaler_member_v2
from core.scaler_native_api import scaler_native_v1, SCALER_OP_COUNT
from x_prep.scaler_native_host import ScalerHostKernels
from x_prep.transport_host import x_prep_transport_host_v1
from core.transport_abi import XP_OP_COUNT
from cluster.kmeans_member import kmeans_member_v2
from cluster.kmeans_native_api import KMeansNativeDriver, KMEANS_CAPABILITIES, KMEANS_NATIVE_COUNT
from core.member_route_rows import scaler_route_row, kmeans_route_row
from cluster.kmeans_native_host import kmeans_host_native_v1
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.tests.schema_reader_suite import run_checks as schema_reader_checks
from core.tests.schema_reader3_suite import run_checks as schema_reader3_checks
from core.tests.sparse_admit_suite import run_checks as sparse_admit_checks
from core.tests.labels_out_suite import run_checks as labels_out_checks  # lane core-labels-out

comptime _N = 8
comptime _D = 3
comptime _K = 2
comptime _GROUP = 6


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("core_member_smoke: " + message)


# ---- StandardScaler


def _scaler_route() raises -> DeviceRoute:
    """The host images' route: the family's one route row (core/member_route_rows.mojo; lane AUDIT-CAPIDEV), the
    words the Python door and the C library fill."""
    var mode = Int(GLOBAL_NUMERIC_MODE)
    var transport = EntryRef(x_prep_transport_host_v1, entry_ref_word(mode, 0, XP_OP_COUNT))
    return scaler_route_row(mode, 0, EntryRef(scaler_native_v1[ScalerHostKernels], entry_ref_word(mode, 0, SCALER_OP_COUNT)),
                            transport, ScalerHostKernels.direct() == 1, transport, False)


def _scaler_x() -> List[Float32]:
    """8 x 3, every column with a nonzero variance; dyadic values (exact in float32)."""
    var x = List[Float32](length=_N * _D, fill=0.0)
    for i in range(_N):  # small-loop(fixture rows)
        x[i * _D] = Float32(i) * Float32(0.5)
        x[i * _D + 1] = Float32((i * 3) % 5) - Float32(2.0)
        x[i * _D + 2] = Float32(10.0) + Float32((i % 2) * 4)
    return x^


def scaler_case() raises:
    var route = _scaler_route()
    var member = MemberRef(EntryRef(scaler_member_v2, 0), 0)
    # kind 0 StandardScaler, with_mean 1, with_std 1, range unused, identical mode (prep_scaler_options `std_params`)
    var params: List[Float64] = [0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    var new = MemberCall(route)
    new.params = Int(params.unsafe_ptr())
    new.param_count = len(params)
    _ = member_call(member, MEMBER_OP_NEW, new)
    var state = new.state
    _ = len(params)
    var x = _scaler_x()
    var failure = String("")
    try:
        var fit = MemberCall(route, state)
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), _N, _D)
        _ = member_call(member, MEMBER_OP_FIT, fit)
        var outputs = MemberCall(route, state)
        outputs.flags = MEMBER_OP_TRANSFORM
        outputs.x.cols = _D
        _ = member_call(member, MEMBER_OP_OUTPUTS, outputs)
        _require(outputs.out_cols == _D, "StandardScaler transform width " + String(outputs.out_cols))
        var dst = List[Float32](length=_N * _D, fill=0.0)
        var tr = MemberCall(route, state)
        tr.x = MemberMatrix(Int(x.unsafe_ptr()), _N, _D)
        tr.dst = MemberMatrix(Int(dst.unsafe_ptr()), _N, _D)
        _ = member_call(member, MEMBER_OP_TRANSFORM, tr)
        # the oracle: (x - mean) / std, population std, in float64
        for j in range(_D):  # small-loop(oracle columns)
            var mean = 0.0
            for i in range(_N):  # small-loop(oracle rows)
                mean += Float64(x[i * _D + j])
            mean /= Float64(_N)
            var var_ = 0.0
            for i in range(_N):  # small-loop(oracle rows)
                var t = Float64(x[i * _D + j]) - mean
                var_ += t * t
            var std = sqrt(var_ / Float64(_N))
            for i in range(_N):  # small-loop(oracle rows)
                var want = (Float64(x[i * _D + j]) - mean) / std
                var got = Float64(dst[i * _D + j])
                _require(abs(got - want) <= 1e-5 + 1e-5 * abs(want),
                         "StandardScaler transform [" + String(i) + "," + String(j) + "] " + String(got)
                         + " expected " + String(want))
        _ = len(dst)
    except error:
        failure = String(error)
    var free = MemberCall(route, state)
    _ = member_call(member, MEMBER_OP_FREE, free)
    _ = len(x)
    if failure.byte_length() > 0:
        raise Error(failure)


# ---- KMeans


def _kmeans_route() raises -> DeviceRoute:
    """The host KMeans route: the family's one route row (core/member_route_rows.mojo; lane AUDIT-CAPIDEV)."""
    var mode = Int(GLOBAL_NUMERIC_MODE)
    var entry = EntryRef(kmeans_host_native_v1, entry_ref_word(mode, 0, KMEANS_NATIVE_COUNT))
    return kmeans_route_row(mode, 0, entry, KMeansNativeDriver(entry.call).metadata(KMEANS_CAPABILITIES))


def _kmeans_x() -> List[Float32]:
    """Two groups of 6 rows, around (0, 0, 0) and (10, 10, 10), offsets in {-0.25, 0, 0.25}."""
    var x = List[Float32](length=2 * _GROUP * _D, fill=0.0)
    for g in range(2):  # small-loop(fixture groups)
        for i in range(_GROUP):  # small-loop(fixture rows)
            for j in range(_D):  # small-loop(fixture columns)
                var offset = Float32(((i + j) % 3) - 1) * Float32(0.25)
                x[(g * _GROUP + i) * _D + j] = Float32(g * 10) + offset
    return x^


def kmeans_case() raises:
    var route = _kmeans_route()
    var member = MemberRef(EntryRef(kmeans_member_v2, 0), 0)
    # n_clusters 2, k-means++, n_init 1, max_iter 300, tol 1e-4, seed 7, euclidean, oversampling 2 (`_new`)
    var params: List[Float64] = [Float64(_K), 0.0, 1.0, 300.0, 1e-4, bitcast[DType.float64](Int64(7)), 0.0, 2.0]
    var new = MemberCall(route)
    new.params = Int(params.unsafe_ptr())
    new.param_count = len(params)
    _ = member_call(member, MEMBER_OP_NEW, new)
    var state = new.state
    _ = len(params)
    var rows = 2 * _GROUP
    var x = _kmeans_x()
    var labels = List[Int32](length=rows, fill=-1)
    var query: List[Float32] = [9.5, 10.25, 10.0, 0.25, -0.5, 0.0]
    var predicted = List[Int32](length=2, fill=-1)
    var failure = String("")
    try:
        var fit = MemberCall(route)
        fit.state = state
        fit.scope = -1
        fit.pin = 0
        fit.x = MemberMatrix(Int(x.unsafe_ptr()), rows, _D)
        fit.fit_output = MEMBER_OP_PREDICT
        fit.dst = MemberMatrix(Int(labels.unsafe_ptr()), rows, 1, MEMBER_I32)
        _ = member_call(member, MEMBER_OP_FIT, fit)
        var first = labels[0]
        var second = labels[_GROUP]
        _require(first != second and (first == 0 or first == 1) and (second == 0 or second == 1),
                 "KMeans fit labels of the two groups: " + String(first) + ", " + String(second))
        for i in range(rows):  # small-loop(fixture rows)
            _require(labels[i] == (first if i < _GROUP else second), "KMeans fit label of row " + String(i))
        var pr = MemberCall(route)
        pr.state = state
        pr.scope = -1
        pr.pin = 0
        pr.x = MemberMatrix(Int(query.unsafe_ptr()), 2, _D)
        pr.dst = MemberMatrix(Int(predicted.unsafe_ptr()), 2, 1, MEMBER_I32)
        _ = member_call(member, MEMBER_OP_PREDICT, pr)
        _require(predicted[0] == second and predicted[1] == first,
                 "KMeans predict: " + String(predicted[0]) + ", " + String(predicted[1]))
        var export = MemberCall(route)
        export.state = state
        export.block = MEMBER_BLOCK_FAMILY
        _ = member_call(member, MEMBER_OP_EXPORT, export)
        var view = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=export.dst.data)
        for g in range(2):  # small-loop(oracle groups)
            var label = Int(first if g == 0 else second)
            for j in range(_D):  # small-loop(oracle columns)
                var mean = 0.0
                for i in range(_GROUP):  # small-loop(oracle rows)
                    mean += Float64(x[(g * _GROUP + i) * _D + j])
                mean /= Float64(_GROUP)
                var got = Float64(view[label * _D + j])
                _require(abs(got - mean) <= 1e-5, "KMeans center " + String(label) + " column " + String(j)
                         + ": " + String(got) + " expected " + String(mean))
    except error:
        failure = String(error)
    var free = MemberCall(route)
    free.state = state
    _ = member_call(member, MEMBER_OP_FREE, free)
    _ = len(x) + len(labels) + len(query) + len(predicted)
    if failure.byte_length() > 0:
        raise Error(failure)


def run_checks() raises:  # lane w48-finish: was core_member_smoke's main(); the driver main is core_member_smoke.mojo
    scaler_case()
    kmeans_case()
    # the schema reader's cases (lane SCHEMA-READER: docs/plans/SCHEMA_READER_SPEC.md 3.3 step 7)
    schema_reader_checks()
    # the reader's ABI 9 cases (lane R1 READER-3: docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row R1)
    schema_reader3_checks()
    # the core's one sparse admission (lane sparse: docs/plans/C_LIBRARY_SPARSE_INPUT.md 6 row SP1)
    sparse_admit_checks()
    # the presented form decided in core (lane core-labels-out: docs/plans/NOT_IN_CORE_2026-12-07.md rows 4-9, 24, 25)
    labels_out_checks()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The same batch-determinism measurement on the DEVICE path.

lane/umap-batch-determinism, 2026-09-16. `umap/checks/batch_determinism_check.mojo`
measures the CPU host route; this file measures the shipped device route
(`umap/transform.mojo::transform`, which reaches `neighbors/estimator.mojo::
knn_search` through a `DeviceContext`) on the same fixture, with the same
bitwise comparison and the same fail-first ULP ladder.

ONE METAL JOB AT A TIME. On Apple this must go through the slot helper; a
Metal-only cell taken under contention is not evidence.
"""
from std.math import isfinite
from std.memory import bitcast

from max.gpu.host import DeviceContext
from umap.checks.batch_determinism_check import (
    C, D, K, NQ, N_TRAIN, _gather, _mix, _queries, _report_row, _row_differs, _training,
)
from umap.params import UMAPParams
from umap.transform import transform


def _run(
    ctx: DeviceContext, training: List[Float32], embedding: List[Float32],
    queries: List[Float32], order: List[Int], negatives: Int,
) raises -> List[Float32]:
    var batch = _gather(queries, order)
    var params = UMAPParams(
        n_neighbors=K, n_components=C, n_epochs=0, random_seed=UInt64(7),
        negative_sample_rate=negatives,
    )
    return transform(ctx, training, embedding, batch, N_TRAIN, len(order), D, params)


def _arms(ctx: DeviceContext, negatives: Int) raises:
    var tr = _training()
    var training = tr[0].copy()
    var embedding = tr[1].copy()
    var queries = _queries()
    var suffix = String("device.nsr") + String(negatives)

    var full = List[Int]()
    for i in range(NQ):
        full.append(i)

    var whole = _run(ctx, training, embedding, queries, full, negatives)
    for value in whole:
        if not isfinite(value):
            raise Error("device transform produced a non-finite coordinate")

    var again = _run(ctx, training, embedding, queries, full, negatives)
    var repeat_moved = False
    for i in range(NQ):
        if _row_differs(whole, i, again, i):
            repeat_moved = True
            _ = _report_row(String("REPEAT.") + suffix, i, whole, i, again, i)
    if repeat_moved:
        raise Error("the same batch twice was not bitwise equal on the device")
    print("ARM REPEAT", suffix, "bitwise equal on all", NQ, "queries")

    # The fail-first ladder, exactly as on the host.
    var fired = False
    var steps = UInt32(1)
    while steps <= UInt32(1048576):
        var nudged = queries.copy()
        nudged[0] = bitcast[DType.float32](bitcast[DType.uint32](queries[0]) + steps)
        var perturbed = _run(ctx, training, embedding, nudged, full, negatives)
        for i in range(NQ):
            if _row_differs(whole, i, perturbed, i):
                fired = True
                _ = _report_row(
                    String("ULP") + String(steps) + "." + suffix, i, whole, i, perturbed, i
                )
        if fired:
            print("ARM ULP", suffix, "fired at", steps, "ulps")
            break
        print("ARM ULP", suffix, "inert at", steps, "ulps")
        steps = steps * UInt32(2)
    if not fired:
        raise Error("no input perturbation moved the device output; this comparison cannot fail")

    var solo_moved = False
    for i in range(NQ):
        var alone: List[Int] = [i]
        var one = _run(ctx, training, embedding, queries, alone, negatives)
        if _row_differs(whole, i, one, 0):
            solo_moved = True
        _ = _report_row(String("SOLO.") + suffix, i, whole, i, one, 0)
    print("ARM SOLO", suffix, "batch-of-one differs from the batch of eight:", solo_moved)

    var reversed = List[Int]()
    for i in range(NQ):
        reversed.append(NQ - 1 - i)
    var flipped = _run(ctx, training, embedding, queries, reversed, negatives)
    var order_moved = False
    for i in range(NQ):
        if _row_differs(whole, i, flipped, NQ - 1 - i):
            order_moved = True
        _ = _report_row(String("ORDER.") + suffix, i, whole, i, flipped, NQ - 1 - i)
    print("ARM ORDER", suffix, "reordering the same batch moves a row:", order_moved)

    var group_a: List[Int] = [0, 1, 2, 3]
    var group_b: List[Int] = [4, 5, 6, 3]
    var left = _run(ctx, training, embedding, queries, group_a, negatives)
    var right = _run(ctx, training, embedding, queries, group_b, negatives)
    var company_moved = _report_row(String("COMPANY.") + suffix, 3, left, 3, right, 3)
    print("ARM COMPANY", suffix, "same position, different company, moves the row:", company_moved)

    print(
        "SUMMARY", suffix,
        "solo", solo_moved, "order", order_moved, "company", company_moved,
    )

    # THE GATE, the same three raises the host route carries. The device is
    # not a second opinion here: it is the shipped path, and before
    # lane/umap-batch-fix all three reported True on it.
    if solo_moved:
        raise Error(
            "UMAP device transform is batch dependent at " + suffix
            + ": a query alone does not match the same query in a batch"
        )
    if order_moved:
        raise Error(
            "UMAP device transform is batch dependent at " + suffix
            + ": reordering the same queries moves a row"
        )
    if company_moved:
        raise Error(
            "UMAP device transform is batch dependent at " + suffix
            + ": a query at the same position with different company moves"
        )


comptime N_WIDE = 300


def _wide_queries() raises -> List[Float32]:
    """The eight arms' queries, then 292 more on the same four clusters, so
    row 0 is the same query every other arm in this file uses."""
    var base = _queries()
    var out = base.copy()
    var centers: List[Float32] = [
        0.0, 0.0, 0.0,
        10.0, 0.0, 3.0,
        0.0, 9.0, -4.0,
        7.0, 8.0, 6.0,
    ]
    for i in range(NQ, N_WIDE):
        var cluster = i % 4
        for c in range(D):
            var bits = Int(_mix(UInt64(i * 29 + c + 31337)) >> 40)
            var jitter = (Float32(bits) / Float32(8388608.0) - Float32(1.0)) * Float32(1.3)
            out.append(centers[cluster * D + c] + jitter)
    return out^


def _tile_arm(ctx: DeviceContext, negatives: Int) raises:
    """THE ONE PLACE A BATCH COUPLING COULD STILL HIDE ON THE DEVICE ROUTE.

    Everything above runs batches of eight, and on the device the k-NN is a
    tiled kernel whose tile `neighbors/estimator.mojo::plan_query_tile` clamps
    to the query count. A batch of eight therefore runs tile 8 in a single
    pass, and no arm in this file ever reaches the default tile or the loop
    over several tiles. If a query's neighbors depended on the tile it landed
    in, the transform would still be batch dependent above the tile size and
    every null above would have missed it, because the couplings this lane
    repaired are not the only way a request size can reach a row.

    Row 0 alone, at tile 1, against row 0 inside 300 queries, at tile 256 with
    the loop running twice. Bitwise, as everywhere else.
    """
    var suffix = String("device.tile.nsr") + String(negatives)
    var tr = _training()
    var training = tr[0].copy()
    var embedding = tr[1].copy()
    var wide = _wide_queries()

    var all_rows = List[Int]()
    for i in range(N_WIDE):
        all_rows.append(i)
    var alone: List[Int] = [0]

    var big = _run(ctx, training, embedding, wide, all_rows, negatives)
    var one = _run(ctx, training, embedding, wide, alone, negatives)
    var moved = _report_row(suffix, 0, big, 0, one, 0)
    print(
        "ARM TILE", suffix, "row 0 alone against row 0 inside", N_WIDE,
        "queries moves it:", moved,
    )
    if moved:
        raise Error(
            "UMAP device transform is batch dependent at " + suffix
            + ": the k-NN query tile reaches the row"
        )


def run_checks() raises:  # lane w47-orphans: was main(); its TestSuite entry is checks/native_tests/umap_device_checks.mojo
    print("UMAP transform batch-determinism measurement, device route")
    with DeviceContext() as ctx:
        _arms(ctx, 5)
        _arms(ctx, 0)
        _tile_arm(ctx, 5)
    print("UMAP batch determinism device measurement COMPLETE")

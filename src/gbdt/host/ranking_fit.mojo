# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Feed the grouped ranking derivatives into the existing symmetric tree search."""

from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr
from gbdt.host.gbdt_oracle import GBDT_MSE_BLOCK, _gbdt_units, _halving_fold
from gbdt.host.lightgbm_ranking import HostLightGBMRank
from gbdt.targets.ranking_options import check_rank_grade, OBJECTIVE_LAMBDARANK, OBJECTIVE_QUERY_SOFTMAX
from std.math import isfinite


def check_host_rank_targets[softmax: Bool](
    targets: List[Float32], weights: List[Float32] = List[Float32](),
) raises:
    var n = len(targets)
    var weighted = len(weights) != 0
    if weighted and len(weights) != n:
        raise Error("ranking weights must have one entry per row")
    var units = _gbdt_units(n, n)
    var chunk = (n + units - 1) // units
    var yp = rebind[HostF32Ptr](targets.unsafe_ptr())
    var wp = rebind[HostF32Ptr](weights.unsafe_ptr())
    var states = List[Int](length=units, fill=0)
    var state = rebind[MutPointer[Int, MutUntrackedOrigin]](states.unsafe_ptr())

    def check(unit: Int) {imm n, imm chunk, imm yp, imm wp, imm weighted, imm state}:
        for i in range(unit * chunk, min(n, (unit + 1) * chunk)):
            var y = yp[unsafe_offset=i]
            comptime if softmax:
                var w = wp[unsafe_offset=i] if weighted else Float32(1)
                if y >= 0 and isfinite(y) and w >= 0 and isfinite(w):
                    if y > 0 and w > 0:
                        state[unsafe_offset=unit] = -1
                    continue
            else:
                if y >= 0 and y <= 30 and Float32(Int(y)) == y:
                    continue
            state[unsafe_offset=unit] = 1
            return

    host_parallelize(check, units)
    var positive = False
    for unit in range(units):
        comptime if softmax:
            if states[unit] > 0:
                raise Error("QuerySoftMax requires finite nonnegative targets and weights")
            positive = positive or states[unit] < 0
        else:
            check_rank_grade(states[unit] == 0)
    comptime if softmax:
        if not positive:
            raise Error("QuerySoftMax requires positive total weighted relevance")


struct HostRankingFit(Movable):
    var workspace: HostLightGBMRank
    var directions: List[Float32]
    var hessians: List[Float32]

    def __init__(out self, group_sizes: List[Int], targets: List[Float32], objective: Int = OBJECTIVE_LAMBDARANK, weights: List[Float32] = List[Float32]()) raises:
        var n = len(targets)
        if objective == OBJECTIVE_QUERY_SOFTMAX:
            check_host_rank_targets[True](targets, weights)
        else:
            check_host_rank_targets[False](targets, weights)
        self.workspace = HostLightGBMRank(group_sizes, n)
        self.directions = List[Float32](length=n, fill=Float32(0))
        self.hessians = List[Float32](length=n, fill=Float32(0))

    def __init__(out self, group_sizes: List[Int], n: Int) raises:
        """(lane w1089f) The workspace of one prefix of a permutation of the Ordered fit over query groups: the pool's
        targets were checked whole, and a prefix may hold no relevant row (its derivatives are 0)."""
        self.workspace = HostLightGBMRank(group_sizes, n)
        self.directions = List[Float32](length=n, fill=Float32(0))
        self.hessians = List[Float32](length=n, fill=Float32(0))

    def derivatives(mut self, objective: Int, targets: List[Float32], cursor: List[Float32], weights: List[Float32]) raises:
        """(lane w1089f) The two planes alone, for a loss that draws nothing (the device's `derivatives`)."""
        self.workspace.derivatives(objective, targets, cursor, weights, 0, 0, self.directions, self.hessians)

    def fold_planes(mut self, objective: Int, targets: List[Float32], cursor: List[Float32],
                    weights: List[Float32], second_order: Bool, mut stats: List[Float32]) raises:
        """(lane w1089f) `derivatives`, then the search's two planes at stride `n`, one statement a row in `_gbdt_units`
        ranges (the device's `fold_planes`)."""
        self.derivatives(objective, targets, cursor, weights)
        var n = len(targets)
        var units = _gbdt_units(n, 4 * n)
        var chunk = (n + units - 1) // units
        var has_weights = len(weights) != 0
        var d = rebind[HostF32Ptr](self.directions.unsafe_ptr())
        var h = rebind[HostF32Ptr](self.hessians.unsafe_ptr())
        var w = rebind[HostF32Ptr](weights.unsafe_ptr())
        var s = rebind[HostF32Ptr](stats.unsafe_ptr())

        def lay(unit: Int) {imm n, imm chunk, imm d, imm h, imm w, imm s, imm has_weights, imm second_order}:
            for row in range(unit * chunk, min(n, (unit + 1) * chunk)):
                s[unsafe_offset=row] = h[unsafe_offset=row] if second_order else (
                    w[unsafe_offset=row] if has_weights else Float32(1))
                s[unsafe_offset=n + row] = d[unsafe_offset=row]

        host_parallelize(lay, units)
        _ = len(weights)
        _ = len(stats)

    def search(mut self, objective: Int, targets: List[Float32], cursor: List[Float32],
               weights: List[Float32], seed: Int, iteration: Int, second_order: Bool,
               mut stats: List[Float32], mut fv: List[Float32], mut mags: List[Float32]) raises:
        self.workspace.derivatives(objective, targets, cursor, weights, seed, iteration,
                                   self.directions, self.hessians)
        fv[0] = self.workspace.training_metric[True](objective, targets, cursor, weights)
        var n = len(targets)
        var blocks = (n + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
        var units = _gbdt_units(blocks, 8 * n)
        var has_weights = len(weights) != 0
        var d = rebind[HostF32Ptr](self.directions.unsafe_ptr())
        var h = rebind[HostF32Ptr](self.hessians.unsafe_ptr())
        var w = rebind[HostF32Ptr](weights.unsafe_ptr())
        var s = rebind[HostF32Ptr](stats.unsafe_ptr())
        var m = rebind[HostF32Ptr](mags.unsafe_ptr())

        def pack(unit: Int) {imm n, imm blocks, imm units, imm d, imm h, imm w,
                            imm s, imm m, imm has_weights, imm second_order}:
            var w_abs = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0))
            var g_abs = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0))
            var b = unit
            while b < blocks:
                for t in range(GBDT_MSE_BLOCK):
                    var row = b * GBDT_MSE_BLOCK + t
                    w_abs[t] = 0
                    g_abs[t] = 0
                    if row < n:
                        var plane0 = h[unsafe_offset=row] if second_order else (
                            w[unsafe_offset=row] if has_weights else Float32(1))
                        s[unsafe_offset=row] = plane0
                        s[unsafe_offset=n + row] = d[unsafe_offset=row]
                        w_abs[t] = abs(plane0)
                        g_abs[t] = abs(d[unsafe_offset=row])
                m[unsafe_offset=2 * b] = _halving_fold(w_abs)
                m[unsafe_offset=2 * b + 1] = _halving_fold(g_abs)
                b += units

        host_parallelize(pack, units)

# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""StratifiedGroupKFold's group-fold plan under its explicit FP64 policy,
moved from test_stratified_group_fp64_identity.py (2026-11-14; the whole
file). The policy is scikit-learn 1.9.1's arithmetic since oracle-1
(2026-12-05): each square rounded on its own and then summed (np.std), and
`_find_best_fold`'s np.isclose tie; the fused fma it pinned before picked
other folds than scikit-learn (oracle_model_selection g20_k4).

The split door (bindings/msel_split_door.mojo msel_strat_group_split, no
shuffle) encodes the classes by first appearance, counts the group x class
table (group_class_counts_i32: core/hotpath_impl_rows.mojo on the host
column; core/hotpath_device.mojo device_group_class_counts_on over the
device codes on a GPU; was bincount2_i32, deleted 2026-11-24) and plans the folds
on the host (strat_group_plan_i32). The independent oracle is the former
test's `_reference_group_plan`, written here on its own: groups ordered by
descending class-count deviation (stable), each placed in the fold whose
mean per-class deviation of the normalized fold distribution is smallest,
a score within np.isclose of the best (rtol 1e-5, atol 1e-8) taken when its
fold is smaller, then the lower fold; every deviation sums squares rounded
on their own (`pinned_mul_f64`, never fused) in binary64, summed along the class axis in NumPy's pairwise order
and along the fold axis ascending (audit-o1, 2026-12-05).

Cases (fixture, rows, groups, folds): (base, 600, 23, 3), (wide, 600, 23,
3), (ties, 600, 23, 3), (hashed, 600, 23, 3), (base, 577, 17, 4), (base,
631, 29, 3); groups = (row // 7) % groups. The labels are the identity
harness's metrics labels of those fixtures, stored by
checks/native_tests/fixtures/stratified_group/generate.py. Each group's fold
must equal the oracle's, so every row is tested exactly once and train and
test never share a row. The per-fold row lists themselves stay the door's.
"""
from checks.native_tests.kit import upload
from std.sys.compile import is_defined
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from std.math import sqrt
from checks.numerics import pinned_mul_f64
from std.memory import bitcast
from core.hotpath_impl_rows import group_class_counts_i32, strat_group_plan_i32
from max.gpu.host import DeviceContext
from core.hotpath_device import device_group_class_counts_on


# The column this binary was built for (`-D MOJOLEARN_COLUMN_CPU=1` builds the host column).


comptime STRATIFIED_GROUP_FIXTURES = 6
comptime _DIR = "src/checks/native_tests/fixtures/stratified_group/"


@fieldwise_init
struct StratCase(Copyable, Movable):
    var name: String
    var rows: Int
    var groups: Int
    var folds: Int


def strat_case(unit: Int) -> StratCase:
    if unit == 0:
        return StratCase("base", 600, 23, 3)
    if unit == 1:
        return StratCase("wide", 600, 23, 3)
    if unit == 2:
        return StratCase("ties", 600, 23, 3)
    if unit == 3:
        return StratCase("hashed", 600, 23, 3)
    if unit == 4:
        return StratCase("base", 577, 17, 4)
    return StratCase("base", 631, 29, 3)


def load_labels(c: StratCase) raises -> List[Int32]:
    var name = c.name + "-" + String(c.rows) + ".i32"
    var out = List[Int32](length=c.rows, fill=0)
    with open(_DIR + name, "r") as file:
        var bytes = file.read_bytes()
        require(len(bytes) == 4 * c.rows, "stratified label fixture extent changed: " + name)
        for i in range(c.rows):
            var w = UInt32(bytes[4 * i]) | (UInt32(bytes[4 * i + 1]) << 8) | (UInt32(bytes[4 * i + 2]) << 16) | (UInt32(bytes[4 * i + 3]) << 24)
            out[i] = bitcast[DType.int32](w)
    return out^


def group_codes(c: StratCase) -> List[Int32]:
    """(row // 7) % groups; the first appearances ascend, so these are the
    door's first-seen group codes too."""
    var out = List[Int32](length=c.rows, fill=0)
    for i in range(c.rows):
        out[i] = Int32((i // 7) % c.groups)
    return out^


def first_seen(labels: List[Int32]) -> Tuple[List[Int32], Int]:
    """Class codes renumbered by first appearance (the oracle's own
    `dict.fromkeys` order)."""
    var rank = Dict[Int, Int]()
    var out = List[Int32](length=len(labels), fill=0)
    for i in range(len(labels)):
        var v = Int(labels[i])
        if v not in rank:
            rank[v] = len(rank)
        out[i] = Int32(rank.get(v, 0))
    return (out^, len(rank))


def _np_sum(values: List[Float64]) -> Float64:
    """NumPy's contiguous float64 sum (its pairwise order, written here on its own): an ascending chain below 8
    values, eight running sums over blocks of 8 up to 128 then the tail, halves at a multiple of 8 above."""
    var n = len(values)
    if n < 8:
        var res = Float64(-0.0)
        for v in values:
            res += v
        return res
    if n <= 128:
        var r = List[Float64](length=8, fill=0)
        for j in range(8):
            r[j] = values[j]
        var i = 8
        while i < n - (n % 8):
            for j in range(8):
                r[j] += values[i + j]
            i += 8
        var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n:
            res += values[i]
            i += 1
        return res
    var half = n // 2
    half -= half % 8
    var left = List[Float64]()
    var right = List[Float64]()
    for i in range(n):
        if i < half:
            left.append(values[i])
        else:
            right.append(values[i])
    return _np_sum(left) + _np_sum(right)


def _deviation(values: List[Float64], contiguous: Bool) -> Float64:
    """np.std of `values`: along a contiguous axis (a row over the classes) NumPy's pairwise sums, along a
    strided one (a column over the folds) the ascending chain."""
    var mean = Float64(0)
    if contiguous:
        mean = _np_sum(values)
    else:
        for v in values:
            mean += v
    mean = mean / Float64(len(values))
    var squares = List[Float64]()
    for v in values:
        var delta = v - mean
        squares.append(pinned_mul_f64(delta, delta))
    var total = Float64(0)
    if contiguous:
        total = _np_sum(squares)
    else:
        for q in squares:
            total = total + q
    return sqrt(total / Float64(len(values)))


def oracle_plan(enc: List[Int32], k: Int, groups: List[Int32], m: Int, folds: Int) -> List[Int]:
    """The former `_reference_group_plan`: the fold of each group."""
    var table = List[Int](length=m * k, fill=0)
    for i in range(len(enc)):
        table[Int(groups[i]) * k + Int(enc[i])] += 1
    var counts = List[Int](length=k, fill=0)
    for g in range(m):
        for c in range(k):
            counts[c] += table[g * k + c]
    var dev = List[Float64](length=m, fill=0)
    for g in range(m):
        var row = List[Float64](length=k, fill=0)
        for c in range(k):
            row[c] = Float64(table[g * k + c])
        dev[g] = _deviation(row, True)
    # stable sort by -deviation (insertion sort keeps equal keys in order)
    var order = List[Int](length=m, fill=0)
    for g in range(m):
        order[g] = g
    for i in range(1, m):
        var g = order[i]
        var j = i - 1
        while j >= 0 and -dev[order[j]] > -dev[g]:
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = g
    var distribution = List[Int](length=folds * k, fill=0)
    var sizes = List[Int](length=folds, fill=0)
    var assignment = List[Int](length=m, fill=-1)
    for t in range(m):
        var g = order[t]
        var best = -1
        var best_score = Float64(0)
        for f in range(folds):
            var per_class = List[Float64](length=k, fill=0)
            for c in range(k):
                var col = List[Float64](length=folds, fill=0)
                for j in range(folds):
                    var v = distribution[j * k + c] + (table[g * k + c] if j == f else 0)
                    col[j] = Float64(v) / Float64(counts[c])
                per_class[c] = _deviation(col, False)
            var score = _np_sum(per_class) / Float64(k)
            var close = best >= 0 and abs(score - best_score) <= 1e-8 + 1e-5 * abs(best_score)
            if best < 0 or score < best_score or (close and sizes[f] < sizes[best]):
                best = f
                best_score = score
        assignment[g] = best
        for c in range(k):
            distribution[best * k + c] += table[g * k + c]
            sizes[best] += table[g * k + c]
    return assignment^


def check_plan(c: StratCase, enc: List[Int32], k: Int, groups: List[Int32], native: List[Int32]) raises:
    var tag = c.name + " rows " + String(c.rows) + " groups " + String(c.groups) + " folds " + String(c.folds)
    var want = oracle_plan(enc, k, groups, c.groups, c.folds)
    require(len(native) == c.groups, tag + ": plan extent")
    for g in range(c.groups):
        require(Int(native[g]) == want[g], tag + ": group " + String(g) + " fold " + String(native[g])
                + ", the FP64 oracle says " + String(want[g]))
    var seen = List[Int](length=c.rows, fill=0)
    for f in range(c.folds):
        for i in range(c.rows):
            if Int(native[Int(groups[i])]) == f:
                seen[i] += 1
    for i in range(c.rows):
        require(seen[i] == 1, tag + ": row " + String(i) + " is tested " + String(seen[i]) + " times")


# ---- The host column (was core_stratified_group_fp64_cpu_suite.mojo) ----
# The host column's stratified group-fold plan; the six independent cases
# run across host cores, each with its own buffers and failure slot.
def check_unit(unit: Int) raises:
    var c = strat_case(unit)
    var labels = load_labels(c)
    var groups = group_codes(c)
    var fs = first_seen(labels)
    var enc = fs[0].copy()
    var k = fs[1]
    var dist = List[Int64](length=c.groups * k, fill=-1)
    # The codes are in first-seen order already: no rank table (null address).
    _ = group_class_counts_i32(Int(enc.unsafe_ptr()), c.rows, k, Int(groups.unsafe_ptr()), c.groups, 0, k,
                               Int(dist.unsafe_ptr()))
    var folds = List[Int32](length=c.groups, fill=-1)
    var sizes = List[Int64](length=c.folds, fill=-1)
    var bad = strat_group_plan_i32(Int(dist.unsafe_ptr()), 0, Int(folds.unsafe_ptr()), Int(sizes.unsafe_ptr()), k, c.groups, c.folds)
    require(bad == 0, "every class has at least n_folds members")
    check_plan(c, enc, k, groups, folds)
    _ = dist
    _ = sizes


def test_plan() raises:
    comptime if CPU_COLUMN_BUILD:
        check_cases("plan", STRATIFIED_GROUP_FIXTURES, check_unit)
    else:
        # The group x class table on the device (device_group_class_counts_on over the codes put on the device
        # once, as the door's stored-code route reads them), the plan on the host as the door runs it;
        # the cases run in order on one DeviceContext (each table is one kernel over all rows).
        var ctx = DeviceContext()
        for unit in range(STRATIFIED_GROUP_FIXTURES):  # driver-loop: ordered on one DeviceContext
            try:
                var c = strat_case(unit)
                var labels = load_labels(c)
                var groups = group_codes(c)
                var fs = first_seen(labels)
                var enc = fs[0].copy()
                var k = fs[1]
                var dist = List[Int64](length=c.groups * k, fill=-1)
                var d_enc = upload[DType.int32](ctx, enc)  # the kit's one upload (it keeps `enc` alive)
                require(device_group_class_counts_on(ctx, Int(d_enc.unsafe_ptr()), c.rows, k, Int(groups.unsafe_ptr()),
                                                     c.groups, 0, k, Int(dist.unsafe_ptr())),
                        "the device table declined in-range codes")
                _ = d_enc^  # the kernel read it; the call synchronized
                var folds = List[Int32](length=c.groups, fill=-1)
                var sizes = List[Int64](length=c.folds, fill=-1)
                var bad = strat_group_plan_i32(Int(dist.unsafe_ptr()), 0, Int(folds.unsafe_ptr()), Int(sizes.unsafe_ptr()), k, c.groups, c.folds)
                require(bad == 0, "every class has at least n_folds members")
                check_plan(c, enc, k, groups, folds)
                _ = dist
                _ = sizes
            except problem:
                raise Error("plan row " + String(unit) + ": " + String(problem))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LEAVES' POISSON SUMS (lane w707a): each leaf's sum of w y and sum of w y ln y over the rows it was grown on,
which the half Poisson deviance of a node needs (scikit-learn 1.9.1 sklearn/tree/_criterion.pyx `Poisson.poisson_loss`:
sum w y ln(y / mean) / W = (sum w y ln y - sum w y ln(mean)) / W) and the trees' leaf pass does not keep: its second word
is the squared error's. Asked by a fit with criterion='poisson' (its trees' tree_.impurity, and `ccp_alpha`'s pruning;
ensemble/forest_member_run.mojo `_poisson_moments`), after the fit, over the exported trees: each row's two terms are
formed once, whatever the number of trees (the soft logarithm is the pass's costly step; lane w707c), then every row a
tree drew (its own draws regenerated, ensemble/forest_auxiliary_units.mojo `ForestOobDraws`) walks to its leaf and adds
its two integers there. No other fit reaches it.

ONE BODY FOR EVERY COLUMN: with c_y and c_w the powers of two just above the largest target and weight, u = y / c_y and
v = w / c_w are exact and below 1, so v u and -v u ln u (at most 1 / e) are quantized at 2^31 and 2^32 into words
below 2^31 (`poisson_terms`, soft binary64: the same words on every vendor and the CPU). Integer sums are the same in any
order; the device adds them as 8-bit pieces into 32-bit counters (ensemble/forest_poisson_device.mojo: no 64-bit
atomics, which Metal lacks), the host as Int64. `poisson_sums` then restores the units, once a node.

PARALLEL: the trees across the host's cores here, the rows across the device's threads there."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.philox import uniform_int_host, RNG_STRIDE
from core.soft_f64 import sf64_from_f32, sf64_log, sf64_mul, sf64_to_int
from ensemble.forest_auxiliary_units import AuxF32, AuxI32, ForestOobDraws, forest_et_oob_sampled
from ensemble.host.rf_oracle import host_sampled_rows, host_weight_qcdf
from ensemble.missing_side import MISSING_SIDE_LEFT, missing_is, missing_side  # lane w1101b
from extratrees.checks.pcg_rng import row_sample_seed
from xtrees.common.weight_compact_host import host_all_unit

#: 2^31 and 2^32 as binary64 words: the scales of the two quantized terms
comptime _TWO31 = UInt64(0x41E0000000000000)
comptime _TWO32 = UInt64(0x41F0000000000000)
#: ln 2 correctly rounded to binary64
comptime _LN2 = 0.6931471805599453


@always_inline
def poisson_exponent(bits: Int32) -> Int:
    """The power e with value < 2^e for a non-negative finite float32 of these bits (a subnormal or 0: -125)."""
    var e = Int(bits >> Int32(23))
    return e - 126 if e > 0 else -125


@always_inline
def poisson_down(e: Int) -> UInt64:
    """2^-e as a binary64 word (|e| <= 128)."""
    return UInt64(1023 - e) << UInt64(52)


struct PoissonTerms(Copyable, Movable):
    """One row's quantized v u (scale 2^31) and -v u ln u (scale 2^32), each below 2^31."""

    var sum: UInt32
    var log: UInt32

    @always_inline
    def __init__(out self, sum: UInt32, log: UInt32):
        self.sum = sum
        self.log = log


@always_inline
def poisson_terms(y: Float32, w: Float32, weighted: Bool, y_down: UInt64, w_down: UInt64) -> PoissonTerms:
    """The row's two terms (module note); 0 and 0 for y = 0 (scikit-learn's xlogy) and for no weight."""
    var u = sf64_mul(sf64_from_f32(y), y_down)
    if u == UInt64(0) or (weighted and w == Float32(0.0)):
        return PoissonTerms(UInt32(0), UInt32(0))
    var vu = u
    if weighted:
        vu = sf64_mul(sf64_mul(sf64_from_f32(w), w_down), u)
    var log_term = sf64_mul(sf64_mul(vu, sf64_log(u)), _TWO32)  # <= 0
    return PoissonTerms(UInt32(sf64_to_int(sf64_mul(vu, _TWO31))), UInt32(-sf64_to_int(log_term)))


@always_inline
def poisson_leaf_of[MISSING: Bool = False](colid: AuxI32, quesval: AuxF32, left: AuxI32, base: Int, x: AuxF32, row: Int, rows: Int, cols: Int,
                    row_major: Bool) -> Int:
    """The leaf row `row` of X reaches in the tree at node `base` (the out-of-bag walk's comparison,
    ensemble/host/oob.mojo `rf_host_oob_rows`). MISSING (lane w1101b, compile time; False: the statements as they
    were): that walk's missing form (a MISSING model's column words; a NaN goes to its node's side)."""
    var node = 0
    var child = Int(left[unsafe_offset=base])
    while child != -1:  # small-loop(the tree's levels)
        var c = Int(colid[unsafe_offset=base + node])
        comptime if MISSING:
            c = c >> 2  # the column of the node's word
        var v = x[unsafe_offset=row * cols + c] if row_major else x[unsafe_offset=c * rows + row]
        comptime if MISSING:
            if missing_is(v):
                node = child if missing_side(colid[unsafe_offset=base + node]) == Int32(MISSING_SIDE_LEFT) else child + 1
                child = Int(left[unsafe_offset=base + node])
                continue
        node = child if ftz(v) <= quesval[unsafe_offset=base + node] else child + 1
        child = Int(left[unsafe_offset=base + node])
    return node


def poisson_sums(totals: Int, cells: Int, y_exp: Int, w_exp: Int, dst: Int):
    """`cells` pairs of Int64 totals at `totals` (the terms' sums) as [sum w y, sum w y ln y] float64 pairs at `dst`:
    with c = 2^(y_exp + w_exp), c U and c (U y_exp ln 2 - T). Every product pinned. Once a node and target."""
    var t = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=totals)
    var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
    var unit = bitcast[DType.float64](UInt64(1023 + y_exp + w_exp) << UInt64(52))
    var down31 = bitcast[DType.float64](poisson_down(31))
    var down32 = bitcast[DType.float64](poisson_down(32))
    var shift = identical_mul64(Float64(y_exp), _LN2)
    for k in range(cells):  # small-loop(the trees' nodes: model structure)
        var u = identical_mul64(Float64(t[unsafe_offset=2 * k]), down31)
        var logs = identical_mul64(u, shift) - identical_mul64(Float64(t[unsafe_offset=2 * k + 1]), down32)
        p[unsafe_offset=2 * k] = identical_mul64(unit, u)
        p[unsafe_offset=2 * k + 1] = identical_mul64(unit, logs)


def _largest_bits(values: Int, n: Int) -> Int32:
    """The largest float32 bit pattern of n non-negative values: ranges across the host's cores, then their largest."""
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=values)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var best = List[Int32](length=max(tasks, 1), fill=Int32(0))
    var bp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(best.unsafe_ptr()))

    def scan(task: Int) {imm p, imm bp, imm chunk, imm n}:
        var top = Int32(0)
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's values)
            top = max(top, p[unsafe_offset=i])
        bp[unsafe_offset=task] = top

    host_parallelize(scan, tasks)
    var top = Int32(0)
    for t in range(tasks):  # small-loop(the tasks)
        top = max(top, best[t])
    return top


def forest_poisson_sums_host[MISSING: Bool = False](forest: List[Int], trees: Int, targets: Int, x: Int, y: Int, weights: Int, rows: Int,
                             cols: Int, bootstrap: Bool, draws: ForestOobDraws, row_major: Bool, dst: Int) raises:
    """The pass on the host column: [sum w y, sum w y ln y] a (node, target) of the flat forest into `dst` (float64, 2 x
    nodes x targets; a split node's 0). `weights` rows float32, 0 for none: an ExtraTrees fit's and a fit's without
    bootstrap multiply the terms; a RandomForest's under bootstrap steer the draws only (`draws.weights`). MISSING
    (lane w1101b, compile time, chosen by the glue's run from `draws.missing`): `poisson_leaf_of`'s."""
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var colid = AuxI32(unsafe_from_address=forest[1])
    var quesval = AuxF32(unsafe_from_address=forest[2])
    var left = AuxI32(unsafe_from_address=forest[3])
    var xp = AuxF32(unsafe_from_address=x)
    var yp = AuxF32(unsafe_from_address=y)
    var weighted = weights != 0
    var wp = AuxF32(unsafe_from_address=weights if weighted else y)  # read only when weighted
    var nodes = Int(offsets[unsafe_offset=trees])
    var y_exp = poisson_exponent(_largest_bits(y, rows * targets))
    var w_exp = poisson_exponent(_largest_bits(weights, rows)) if weighted else 0
    var y_down = poisson_down(y_exp)
    var w_down = poisson_down(w_exp)
    var sampled = forest_et_oob_sampled(rows, draws.max_samples) if bootstrap else rows
    var cdf = List[UInt64]()
    if bootstrap and draws.rf and draws.weights != 0:
        var given = AuxF32(unsafe_from_address=draws.weights)
        var held = List[Float32](length=rows, fill=Float32(0))
        for i in range(rows):  # native data loop (a copy of the weights)
            held[i] = given[unsafe_offset=i]
        if not host_all_unit(held):
            cdf = host_weight_qcdf(held, rows)
    # each row's two terms a target, once: the rows split over the host's cores
    var terms = List[UInt32](length=2 * rows * targets, fill=UInt32(0))
    var qp = Pointer(to=terms)
    var row_tasks = host_predict_task_count_work(rows, 64 * rows * targets)
    var row_chunk = host_predict_chunk(rows, row_tasks)

    def form(task: Int) {imm yp, imm wp, imm weighted, imm qp, imm row_chunk, imm rows, imm targets, imm y_down,
                         imm w_down}:
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (one task's rows)
            for o in range(targets):  # small-loop(the targets)
                var term = poisson_terms(yp[unsafe_offset=row * targets + o], wp[unsafe_offset=row] if weighted else Float32(1.0), weighted,
                                         y_down, w_down)
                qp[][2 * (row * targets + o)] = term.sum
                qp[][2 * (row * targets + o) + 1] = term.log

    host_parallelize(form, row_tasks)
    var totals = List[Int64](length=max(2 * nodes * targets, 1), fill=Int64(0))
    var tp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(totals.unsafe_ptr()))
    var tasks = host_predict_task_count_work(trees, trees * sampled)
    var chunk = host_predict_chunk(trees, tasks)
    var seed = draws.seed
    var tree_start = draws.tree_start
    var rf = draws.rf

    def grow(task: Int) {imm offsets, imm colid, imm quesval, imm left, imm xp, imm qp, imm tp,
                         imm chunk, imm trees, imm targets, imm rows, imm cols, imm row_major,
                         imm sampled, imm bootstrap, imm rf, imm seed, imm tree_start, imm cdf}:
        for tree in range(task * chunk, min((task + 1) * chunk, trees)):  # native data loop (trees)
            var draw = List[Int32]()
            if bootstrap:
                try:
                    if rf:
                        draw = host_sampled_rows(seed, tree_start + tree, True, rows, sampled, weight_qcdf=cdf)
                    else:
                        draw = uniform_int_host(UInt64(Int(row_sample_seed(seed, Int32(tree_start + tree)))),
                                                UInt64(0), RNG_STRIDE, sampled, Int32(0), Int32(rows))
                except:
                    continue  # the draws raise only for rows == 0, refused before the fit
            var base = Int(offsets[unsafe_offset=tree])
            for i in range(sampled):  # native data loop (the tree's drawn rows)
                var row = Int(draw[i]) if bootstrap else i
                var node = base + poisson_leaf_of[MISSING](colid, quesval, left, base, xp, row, rows, cols, row_major)
                for o in range(targets):  # small-loop(the targets)
                    var cell = 2 * (node * targets + o)
                    var at = 2 * (row * targets + o)
                    tp[unsafe_offset=cell] += Int64(Int(qp[][at]))
                    tp[unsafe_offset=cell + 1] += Int64(Int(qp[][at + 1]))

    host_parallelize(grow, tasks)
    poisson_sums(Int(totals.unsafe_ptr()), nodes * targets, y_exp, w_exp, dst)
    _ = len(terms)
    _ = len(totals)
    _ = len(cdf)

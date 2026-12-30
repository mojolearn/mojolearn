# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the native MinCovDet / EllipticEnvelope owner
(bindings/mcd_native.mojo is UNPACK and PACK): fast_mcd's one-feature
shortcut or the one XD_MCD call, correct_covariance, reweight_covariance,
`_pinvh`, `_mahal`, `_slogdet` and the offset's order statistics, over the
typed kit (bindings/decomp_kit_run.mojo). The supports are 0 / 1 matrices of
the kit, n x 1. On a GPU column the search, the correction and the reweighting
hand each other the kit's device matrices: what comes home inside a fit is the
search's log determinants, the solves' status words, the rank test's three
words (`mcd_thin`) and, for an envelope, two order statistics; the answers come down once, when the member stores them. No
Python (lane entangled-decompkit, 2026-11-12)."""
from std.math import ceil, floor, inf
from std.memory import bitcast
from checks.numerics import identical_mul64
from x_decomp.decomp_kit_run import (
    DKit, DK_SUB, DK_ADD, DK_MUL, DK_SCALE, DK_ABS, DK_RECIP, DK_SELECT, DK_LOGS, DK_ADDS, DK_LE, DK_SQRT,
)
from x_decomp.decomp_native_impl import decomp_i32_to_f32
from x_decomp.descriptor_schema import XD_MCD, XD_CONSISTENCY_FACTOR, XD_CHI2_QUANTILE

comptime MCD_F32_EPS = 1.1920928955078125e-07
comptime MCD_LOG_2PI = 1.8378770664093453
comptime MCD_TINY = 1.1754943508222875e-38
#: `mcd_thin`: the part of a column's squares about 0 added to those about its mean before it is scaled by their root,
#: 2^-18. The mean of a constant column is off by a few 2^-24 of itself, which leaves squares of 2^-48 or so of the
#: column's: 2^-30 beside this, under the solve's rounding; a column that spreads by a five hundredth of its mean or
#: more keeps its scale
comptime MCD_LIFT = 3.814697265625e-06
comptime McdI32 = MutPointer[Int32, MutUntrackedOrigin]


def mcd_scalar(kit: DKit, op: Int, floats: List[Float64]) raises -> Float64:
    # One float64 result of the x_decomp table (XD_CONSISTENCY_FACTOR or
    # XD_CHI2_QUANTILE), written to a host word.
    var word = List[Float64](length=1, fill=0.0)
    var addresses: List[Int] = [Int(word.unsafe_ptr())]
    _ = kit.xd(op, addresses, List[Int](), floats)
    var value = word[0]
    _ = word^
    return value


def mcd_f32_below(x: Float64) -> Float32:
    # `_f32_below`: the largest float32 strictly below x.
    var f = Float32(x)
    if Float64(f) < x:
        return f
    var u = bitcast[DType.uint32](f)
    if f > 0.0:
        u -= 1
    elif f == 0.0:
        u = UInt32(0x80000001)
    else:
        u += 1
    return bitcast[DType.float32](u)


def mcd_pinvh(mut kit: DKit, a: Int) raises -> Int:
    # `_pinvh`: V diag(1/w) V^T over |w| > max|w| * n * float32 eps. The cut is a
    # 1 x 1 matrix where w is (n * eps is a float32 exactly, so it is the product
    # rounded once); it was max|w| brought home, a wait of its own a solve.
    var wv = kit.eigh(a)
    var w = wv[0]
    var top = kit.reduce(w, 0)
    var cut = kit.ew(DK_SCALE, top, scalar=Float64(kit.nrows(a)) * MCD_F32_EPS)
    var absolute = kit.ew(DK_ABS, w)
    var inverse = kit.ew(DK_RECIP, w)
    var zero = kit.zeros(1, 1)
    var dropped = kit.ew(DK_LE, absolute, cut)
    var kept = kit.ew(DK_SELECT, dropped, zero, inverse, 0.5)
    var scaled = kit.ew(DK_MUL, wv[1], kept)
    return kit.mm(scaled, wv[1], tb=True)


def mcd_emp_cov(mut kit: DKit, xs: Int, assume_centered: Bool) raises -> Int:
    # `_emp_cov`: (X - mean)^T (X - mean) / n.
    var rows = kit.nrows(xs)
    if assume_centered:
        var gram = kit.mm(xs, xs, ta=True)
        return kit.ew(DK_SCALE, gram, scalar=1.0 / Float64(rows))
    var mean = kit.colmean(xs)
    var centered = kit.ew(DK_SUB, xs, mean)
    var gram = kit.mm(centered, centered, ta=True)
    return kit.ew(DK_SCALE, gram, scalar=1.0 / Float64(rows))


def mcd_mahal(mut kit: DKit, x: Int, loc: Int, precision: Int) raises -> Int:
    var centered = kit.ew(DK_SUB, x, loc)
    var product = kit.mm(centered, precision)
    var terms = kit.ew(DK_MUL, product, centered)
    return kit.rowsum(terms)


def mcd_masked_cov(mut kit: DKit, m: Int, mask: Int, assume_centered: Bool) raises -> Tuple[Int, Int]:
    # `_masked_cov`: the location and covariance of the masked rows. One over
    # their count is a 1 x 1 matrix where the mask is (the count, a sum of ones
    # below 2^24 of them, is exact); it was brought home, a wait of its own.
    var count = kit.colsum(mask)
    var share = kit.ew(DK_RECIP, count)
    var masked = kit.ew(DK_MUL, m, mask)
    var loc: Int
    var centered: Int
    if assume_centered:
        loc = kit.zeros(1, kit.ncols(m))
        centered = masked
    else:
        var sums = kit.colsum(masked)
        loc = kit.ew(DK_MUL, sums, share)
        var shifted = kit.ew(DK_SUB, m, loc)
        centered = kit.ew(DK_MUL, shifted, mask)
    # TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (the x_decomp_dev_mcd_cov final covariance arm) deleted 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
    # Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch
    var gram = kit.mm(centered, centered, ta=True)
    return (loc, kit.ew(DK_MUL, gram, share))


def mcd_slogdet(mut kit: DKit, a: Int) raises -> Tuple[Float64, Float64]:
    # `_slogdet`: (sign, log|det|) from the LU factor (sums ascending).
    var factor = kit.lu(a)
    var aux = kit.lu_aux(factor[0], factor[1])
    # The small aux vector comes down once; the three words below are then
    # host reads.
    kit.host(aux[0])
    if kit.word(aux[0], 1) > 0:
        return (Float64(0.0), -inf[DType.float64]())
    var negative = Int(kit.word(aux[0], 2)) + Int(kit.word(aux[0], 3))
    var absolute = kit.ew(DK_ABS, aux[1])
    var logs = kit.ew(DK_LOGS, absolute, scalar=MCD_TINY)
    var ld = kit.total_word(logs)
    return (Float64(-1.0) if negative % 2 != 0 else Float64(1.0), ld)


def mcd_int_support(mut kit: DKit, store: Int, n: Int) raises -> Int:
    # The host column's 0 / 1 int32 membership store (`select_smallest`) as the
    # n x 1 float32 mask the device column's selection already is.
    var support = kit.zeros(n, 1)
    decomp_i32_to_f32(McdI32(unsafe_from_address=kit.iaddr(store)), kit.ptr(support), n)
    return support


def mcd_1d(mut kit: DKit, x: Int, h: Int, whole: Bool = True) raises -> Tuple[Int, Int, Int, Int]:
    # `MinCovDet._mcd_1d_native`: (loc, cov, support, dist) for one feature. Not
    # `whole`: the location and the covariance alone, -1 for the other two (no
    # support made, no 1 x 1 eigen solve and no pass for distances nobody reads).
    var n = kit.nrows(x)
    var order = kit.order(x)
    var xs = kit.take_rows(x, order)
    var loc: Int
    var support = -1
    var chosen: Int
    if h < n:
        var upper = kit.rows_of(xs, h, n)
        var lower = kit.rows_of(xs, 0, n - h)
        var diff = kit.ew(DK_SUB, upper, lower)
        var starts = kit.argmin_all(diff)
        var ends = kit.take_rows(xs, starts, h)
        var begins = kit.take_rows(xs, starts)
        var sums = kit.ew(DK_ADD, ends, begins)
        var mids = kit.ew(DK_SCALE, sums, scalar=0.5)
        loc = kit.colmean(mids)
        var shifted = kit.ew(DK_SUB, x, loc)
        var centered = kit.ew(DK_ABS, shifted)
        var selected = kit.select_smallest(centered, h)
        chosen = kit.take_rows(x, selected[0])
        if selected[1] >= 0:
            support = selected[1]
        elif whole:
            support = mcd_int_support(kit, selected[2], n)
    else:
        loc = kit.colmean(x)
        chosen = x
        if whole:
            # every row is in the support: x <= x, made where x is
            support = kit.ew(DK_LE, x, x)
    var cov = mcd_emp_cov(kit, chosen, False)
    if not whole:
        return (loc, cov, -1, -1)
    var precision = mcd_pinvh(kit, cov)
    var dist = mcd_mahal(kit, x, loc, precision)
    return (loc, cov, support, dist)


struct McdFit(Movable):
    """The fit's results for PACK: kit matrices (the supports 0 / 1, n x 1),
    -1 where a raw fit stopped before it, and offset_."""
    var raw_loc: Int
    var raw_cov: Int
    var raw_support: Int
    var loc: Int
    var cov: Int
    var precision: Int
    var support: Int
    var dist: Int
    var raw_dist: Int  # lane w520-s3a: the raw estimate's squared Mahalanobis distances (fast_mcd's dist)
    var offset: Float64
    var rose: Int   # the search's C-step runs whose determinant went up (scikit-learn's RuntimeWarning)
    var thin: Bool  # X'X is not of full rank (`mcd_thin`; asked of a whole fit alone)

    def __init__(out self):
        self.rose = 0
        self.thin = False
        self.raw_loc = -1
        self.raw_cov = -1
        self.raw_support = -1
        self.loc = -1
        self.cov = -1
        self.precision = -1
        self.support = -1
        self.dist = -1
        self.raw_dist = -1
        self.offset = 0.0


def mcd_refuse_zero(mut kit: DKit, raw_cov: Int) raises:
    """scikit-learn's `correct_covariance` refusal of a support whose
    covariance is 0 (np.allclose: every entry within 1e-8), which it asks when rows
    were left out. The p x p raw covariance is an answer of the fit: it comes
    home here, once, and the member stores these words, so the question costs
    no read of its own. Asked after the reweighting was launched for that
    reason; a zero covariance has a zero pseudo-inverse and stops nothing."""
    var words = kit.ptr(raw_cov)
    for i in range(kit.size(raw_cov)):  # small-loop(p x p: the raw covariance's words, up to the first above the bound)
        if not (abs(words[unsafe_offset=i]) <= Float32(1e-8)):
            return  # (a NaN too is not close to 0)
    raise Error("ValueError: The covariance matrix of the support data is equal to 0, try to increase support_fraction")


def mcd_thin(mut kit: DKit, x: Int) raises -> Bool:
    """Whether X'X is not of full rank, which scikit-learn's MinCovDet.fit
    warns of: it counts the singular values above 1e-8, in float64. A float32
    X'X cannot tell a column's spread from a mean a few thousand times as
    large, so the same rank is read of a matrix that can: X'X = S + n m m'
    with S about the means m, whose rank no scaling of a column and no length
    of m changes. The columns are scaled to a like size, m to the length 1,
    and the least eigenvalue is 0 when it is within the rounding of a float32
    p x p solve (`_pinvh`'s cut). A column that is constant but for the
    rounding of its mean counts by its mean alone (MCD_LIFT). A column whose
    squares add up to 1e-8 or less has a singular value no larger. Once per
    fit: one pass over the rows, one p x p solve, one read of three words."""
    var p = kit.ncols(x)
    var mean = kit.colmean(x)
    var centered = kit.ew(DK_SUB, x, mean)
    var spread = kit.mm(centered, centered, ta=True)
    var own = kit.strided(spread, p, p + 1)
    var squares = kit.ew(DK_MUL, mean, mean)
    var about = kit.ew(DK_SCALE, squares, scalar=Float64(kit.nrows(x)))
    var whole = kit.ew(DK_ADD, own, about)
    var lifted = kit.ew(DK_SCALE, about, scalar=MCD_LIFT)
    var size = kit.ew(DK_ADD, own, lifted)
    var root = kit.ew(DK_SQRT, size)
    var scale = kit.ew(DK_RECIP, root)
    var scale_rows = kit.transpose(scale)
    var half = kit.ew(DK_MUL, spread, scale)
    var scaled = kit.ew(DK_MUL, half, scale_rows)
    var place = kit.ew(DK_MUL, mean, scale)
    var outer = kit.mm(place, place, ta=True)
    var place_squares = kit.ew(DK_MUL, place, place)
    var length = kit.rowsum(place_squares)
    var share = kit.ew(DK_RECIP, length)
    var shift = kit.ew(DK_MUL, outer, share)
    var total = kit.ew(DK_ADD, scaled, shift)
    var values = kit.eigh(total)[0]
    var least = kit.reduce(values, 2)
    var most = kit.reduce(values, 0)
    var smallest = kit.reduce(whole, 2)
    var three: List[Int] = [least, most, smallest]
    var ends = kit.hstack(three)
    kit.host(ends)  # the three words come down once; the reads below are the host's
    var low = kit.word(ends, 0)
    var high = kit.word(ends, 1)
    return low <= identical_mul64(high, Float64(p) * MCD_F32_EPS) or kit.word(ends, 2) <= 1e-8


def mcd_plan(n: Int, p: Int, h: Int, seed_word: Int) -> List[Int]:
    """The eleven plan words of XD_MCD for a run of n rows: the O(1) integers,
    with the float expressions they always used."""
    var words: List[Int] = [n, p, h, seed_word, 0, 0, 0, 0, 0, 0, 0]
    if n > 500:
        var n_sub = n // 300
        var n_ss = n // n_sub
        var n_m = min(1500, n)
        var share = Float64(h) / Float64(n)
        words = [n, p, h, seed_word, n_sub, n_ss, Int(ceil(Float64(n_ss) * share)), max(10, 500 // n_sub), n_m,
                 Int(ceil(Float64(n_m) * share)), 10 if n > 1500 else 1]
    return words^


def mcd_raw_groups_run(mut kit: DKit, x: Int, groups: Int, h: Int, seed_word: Int) raises -> McdFit:
    """The raw location and covariance of each of `groups` equal runs of x's
    rows, one run after the other: raw_loc groups x p, raw_cov groups p x p
    matrices, the words of as many raw fits. One XD_MCD call, whose searches
    share their launches and their waits; one feature has no search."""
    var p = kit.ncols(x)
    var n = kit.nrows(x) // groups
    var result = McdFit()
    if p == 1:
        if kit.resident:
            _ = kit.device(x)  # (a run of rows is then gathered where they are)
        var locs = List[Int](capacity=groups)
        var covs = List[Int](capacity=groups)
        for g in range(groups):  # driver-loop: over the runs (the shortest half of each)
            var rows = kit.rows_of(x, g * n, (g + 1) * n)
            var one = mcd_1d(kit, rows, h, whole=False)
            locs.append(one[0])
            covs.append(one[1])
        result.raw_loc = kit.vstack(locs)
        result.raw_cov = kit.vstack(covs)
        return result^
    var params = mcd_plan(n, p, h, seed_word)
    var addresses: List[Int]
    if kit.resident:
        result.raw_loc = kit.device_output(groups, p)
        result.raw_cov = kit.device_output(groups * p, p)
        params.append(kit.device(x))
        params.append(kit.device(result.raw_loc))
        params.append(kit.device(result.raw_cov))
        params.append(-1)
        params.append(-1)
        addresses = [0, 0, 0, 0, 0]
    else:
        result.raw_loc = kit.zeros(groups, p)
        result.raw_cov = kit.zeros(groups * p, p)
        for _ in range(5):  # small-loop(no pool on a host image)
            params.append(-1)
        addresses = [kit.at(x), kit.at(result.raw_loc), kit.at(result.raw_cov), 0, 0]
    params.append(groups)
    result.rose = kit.xd(XD_MCD, addresses, params, List[Float64]())
    return result^


def mcd_fit_run(mut kit: DKit, x: Int, h: Int, seed_word: Int, assume_centered: Bool, envelope: Bool,
                contamination: Float64, raw_only: Bool = False) raises -> McdFit:
    """`MinCovDet.fit` after admission (and EllipticEnvelope's offset_ when
    `envelope`). `raw_only`: scikit-learn's fast_mcd alone, the raw estimate
    with neither correction nor reweighting (nor their refusal)."""
    var n = kit.nrows(x)
    var p = kit.ncols(x)
    var result = McdFit()
    var loc: Int
    var cov: Int
    var support: Int
    var dist: Int
    # the rows of the raw support, known from the plan: nothing counts them
    var held = h
    if p == 1:
        var one = mcd_1d(kit, x, h)
        loc = one[0]
        cov = one[1]
        support = one[2]
        dist = one[3]
    else:
        # fast_mcd in ONE call
        var params = mcd_plan(n, p, h, seed_word)
        if n > 500 and n < 1500:
            held = params[9]  # the answer is the merged set's, every row of X in another order
        var addresses: List[Int]
        if kit.resident:
            # A GPU image: the search reads X's device copy, which the steps after it read too (a host X goes up once, an X
            # that is already there does not come home), and writes its answers into the kit's own device matrices, where
            # the correction and the reweighting read them (they came home and went up again).
            loc = kit.device_output(1, p)
            cov = kit.device_output(p, p)
            support = kit.device_output(n, 1)
            dist = kit.device_output(n, 1)
            var parts: List[Int] = [x, loc, cov, support, dist]
            for k in range(5):  # small-loop(X and the four answers)
                params.append(kit.device(parts[k]))
            addresses = [0, 0, 0, 0, 0]
        else:
            loc = kit.zeros(1, p)
            cov = kit.zeros(p, p)
            support = kit.zeros(n, 1)
            dist = kit.zeros(n, 1)
            for _ in range(5):  # small-loop(no pool on a host image)
                params.append(-1)
            addresses = [kit.at(x), kit.at(loc), kit.at(cov), kit.at(support), kit.at(dist)]
        params.append(0)  # one search, its support and distances asked
        result.rose = kit.xd(XD_MCD, addresses, params, List[Float64]())
    if assume_centered:
        loc = kit.zeros(1, p)
        cov = mcd_masked_cov(kit, x, support, True)[1]
        var inverse = mcd_pinvh(kit, cov)
        var product = kit.mm(x, inverse)
        var terms = kit.ew(DK_MUL, product, x)
        dist = kit.rowsum(terms)
    result.raw_loc = loc
    result.raw_cov = cov
    # lane w520-s3a: the raw distances, before correct_covariance rescales them (scikit-learn's fast_mcd returns
    # them), the same kit matrix: no extra pass
    result.raw_dist = dist
    result.raw_support = support
    if raw_only:
        return result^
    result.thin = mcd_thin(kit, x)
    # correct_covariance: consistency at the normal model (dist_ is rescaled)
    var corr = mcd_scalar(kit, XD_CONSISTENCY_FACTOR, [Float64(p), Float64(held), Float64(n)])
    dist = kit.ew(DK_SCALE, dist, scalar=1.0 / corr)
    _ = mcd_reweight(kit, x, dist, assume_centered, result)
    if held < n:
        mcd_refuse_zero(kit, cov)
    if envelope:
        result.offset = mcd_offset_run(kit, result.dist, contamination)
    return result^


def mcd_reweight(mut kit: DKit, x: Int, dist: Int, assume_centered: Bool, mut result: McdFit) raises -> Int:
    """`reweight_covariance` over the rows of x and their squared distances:
    the mask dist < thr (`le` against the float32 just below thr), the masked
    rows' location, their covariance times its consistency factor, its
    precision and the distances under it, into `result`. Returns the
    covariance before the factor (scikit-learn's answer). One body of the fit
    and the member's method."""
    var p = kit.ncols(x)
    var thr = mcd_scalar(kit, XD_CHI2_QUANTILE, [Float64(p), 0.025])
    var below = kit.const(mcd_f32_below(thr))
    var mask = kit.ew(DK_LE, dist, below)
    var moments = mcd_masked_cov(kit, x, mask, assume_centered)
    var factor = mcd_scalar(kit, XD_CONSISTENCY_FACTOR, [Float64(p), 0.975, 1.0])
    var covr = kit.ew(DK_SCALE, moments[1], scalar=factor)
    result.support = mask
    var precision = mcd_pinvh(kit, covr)
    result.loc = moments[0]
    result.cov = covr
    result.precision = precision
    result.dist = mcd_mahal(kit, x, moments[0], precision)
    return moments[1]


def mcd_correct(mut kit: DKit, raw_cov: Int, dist: Int, support: Int) raises -> Tuple[Int, Int]:
    """`correct_covariance` of a fitted state (scikit-learn's method called
    again after the fit, which made it once): the raw covariance times the
    consistency factor of the share of the rows `support` marks, and the
    distances over that factor."""
    var n = kit.nrows(dist)
    var held = kit.total_word(support)  # a sum of ones below 2^24 of them: exact
    if held < Float64(n):
        mcd_refuse_zero(kit, raw_cov)
    var corr = mcd_scalar(kit, XD_CONSISTENCY_FACTOR, [Float64(kit.nrows(raw_cov)), held, Float64(n)])
    return (kit.ew(DK_SCALE, raw_cov, scalar=corr), kit.ew(DK_SCALE, dist, scalar=1.0 / corr))


def mcd_offset_run(mut kit: DKit, dist: Int, contamination: Float64) raises -> Float64:
    # EllipticEnvelope's offset_: the contamination percentile of -dist_.
    var nv = kit.size(dist)
    # pinned products (contraction census, lane w95-census-a: mcd_fit_run 1/0 on every library): NumPy's linear
    # percentile, `q - lo` and `vlo + dv * frac` a rounded product then the add / subtract on every column
    var q = identical_mul64(100.0 * contamination / 100.0, Float64(nv - 1))
    var lo = Int(floor(q))
    var hi = min(lo + 1, nv - 1)
    var order = kit.order(dist)
    # the one or two distances at those ranks, gathered where they are and read
    # home together (were four reads, two ranks and two distances)
    var ranks = kit.rows_of(order, nv - 1 - hi, nv - lo)
    var ends = kit.take_rows(dist, ranks)
    var words = kit.ptr(ends)
    var vhi = -Float64(words[unsafe_offset=0])
    var vlo = -Float64(words[unsafe_offset=hi - lo])
    return Float64(Float32(vlo + identical_mul64(vhi - vlo, q - Float64(lo))))


def mcd_labels_run(mut kit: DKit, d: Int, offset: Float64) raises -> Int:
    # EllipticEnvelope.predict: 1 where -dist - offset_ >= 0, else -1, as a
    # float32 matrix (PACK casts it to int32); -1 for no rows.
    var rows = kit.nrows(d)
    var negated = kit.ew(DK_SCALE, d, scalar=-1.0)
    var decision = kit.ew(DK_ADDS, negated, scalar=-offset)
    if rows == 0:
        return -1
    var flipped = kit.ew(DK_SCALE, decision, scalar=-1.0)
    var zero = kit.const(0.0)
    var ge = kit.ew(DK_LE, flipped, zero)
    var plus = kit.const(1.0)
    var minus = kit.const(-1.0)
    var chosen = kit.ew(DK_SELECT, ge, plus, minus, 0.5)
    kit.host(chosen)
    return chosen


def mcd_score_run(mut kit: DKit, x: Int, loc: Int, precision: Int) raises -> Float64:
    # EmpiricalCovariance.score: X's covariance around location_ under the precision.
    var p = kit.ncols(x)
    var shifted = kit.ew(DK_SUB, x, loc)
    var cov = mcd_emp_cov(kit, shifted, True)
    var product = kit.ew(DK_MUL, cov, precision)
    var trace = kit.total_word(product)
    var logdet = mcd_slogdet(kit, precision)
    return -(Float64(p) * MCD_LOG_2PI) / 2.0 - 0.5 * trace + 0.5 * logdet[1]


# ---------------------------------------------------------------- the door's decisions (lane typed-core-L6, 2026-12-04)
# Moved out of bindings/mcd_native_door.mojo UNPACK/PACK (docs/plans/TYPED_CORE.md section 1): each is the old
# expression on typed words, so no value, refusal or word changes.

#: `support_fraction` as UNPACK reads it: None, an exact Python float (its Float64), or any other object (the door
#: keeps Python's own `int(fraction * n)` for it, so a NumPy scalar or an int multiplies as it did).
comptime MCD_FRACTION_NONE = 0
comptime MCD_FRACTION_FLOAT = 1
comptime MCD_FRACTION_OTHER = 2


def mcd_check_samples(n: Int, p: Int) raises:
    """MinCovDet needs two samples (was the door's fit, before the seed)."""
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(p)
                    + ")) while a minimum of 2 is required by MinCovDet.")


def mcd_support_size(n: Int, p: Int, kind: Int, fraction: Float64) -> Int:
    """h, the support size: `min(int(ceil(0.5 * (n + p + 1))), n)` without a fraction, `int(fraction * n)` for an
    exact float fraction (Python's float product and truncation toward zero: the same IEEE double product and the
    same truncation). -1 where RUN cannot give Python's answer itself (another object, or a product that is not a
    finite word: Python raises there) and the door evaluates the Python expression as before."""
    if kind == MCD_FRACTION_NONE:
        return min((n + p + 2) // 2, n)
    if kind == MCD_FRACTION_FLOAT:
        var product = fraction * Float64(n)
        # |product| < 2^62: the Int conversion is exact truncation, as Python's int(); outside it (inf, nan, huge)
        # Python's own conversion keeps its answer and its refusal.
        if product == product and product < 4.611686018427387904e18 and product > -4.611686018427387904e18:
            return Int(product)
    return -1


def mcd_check_contamination(c: Float64) raises:
    """EllipticEnvelope's `contamination` range, for an exact Python float (the door's `0 < c <= 0.5` by
    operator.lt / operator.le on a float compares the same doubles; NaN fails both, as there)."""
    if not (0.0 < c and c <= 0.5):
        raise Error("contamination must be in (0, 0.5]")


# TOMBSTONE-NOTE (lane typed-core-L5, wave 5, the dead-door sweep): `mcd_labels_i32` (the old door's int32 labels
# PACK) had no caller left after d38078f903 (the member writes the labels); recoverable at the parent of the sweep commit.

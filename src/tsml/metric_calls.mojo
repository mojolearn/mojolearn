# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CALLS OVER DISTANCES THAT WARP TIME: one distance and the matrix of them, an alignment, the gradient of the distances, the envelope
and the bound made of it, barycenters, clustering, neighbours (tsml/tsml_entry.mojo names the operations).

A NORMALIZED distance takes each series' distance from itself away: S(x, y) - (S(x, x) + S(y, y)) / 2, the soft-DTW divergence (Blondel,
Mensch and Vert 2021), not below 0 and 0 at y = x, and its exponential for the alignment kernel, K(x, y) / root(K(x, x) K(y, y)). Its
gradient goes through the three: S(x, x) moves with x on both of its sides, which are alike, so the second is taken twice.

CARE: once per call. No state."""
from formats.list_words import (
    OK_LEAST, OK_OUTER, OK_WITH, OM_EXP, OW_ADD, OW_DIV, OW_MUL, OW_ONE, OW_POWER, OW_SUB,
)
from tsml.center_adjoint import soft_center_pulled, weights_pulled
from tsml.centers import clustered, settled
from tsml.pairs import PairRun, Warp, center_sums, pair_distances, pair_gradients
from tsml.request import (
    Answers, KIND_EUCLID, KIND_GAK, KIND_SOFT, Request, TA_CLASSES, TA_GRAD, TA_LABELS, TA_START, TA_X, TA_Y, TF_STOP, TP_CLASSES,
    TP_COUNT, TP_FORM, TP_KIND, TP_MOST, TP_MOVES, TP_NORMALIZED, TP_RADIUS, TP_SEED, TP_SIZE, TP_TRIES, TP_WORD, as_wide, looked, one_series,
    series_set, set_weights, warp_of,
)
from tsml.run import SeriesSet, TsRun, measured
from tsml.words import (
    TF_TIED, TK_ALIGNED_BACK, TK_ENVELOPE, TK_KEOGH, TK_KEOGH_BACK, TK_KEOGH_SEND, TK_KM_LENGTH, TK_KM_SPREAD, TK_KN_NEAR, TK_KN_VOTE,
    TK_LB_CODE, TK_LB_KEY, TK_SC_RESIZE,
)


def _pair_or_sets(mut r: TsRun, q: Request, mut a: SeriesSet, mut b: SeriesSet) raises:
    """The two sides: single series (form 0), or sets, the second the first where it is not given."""
    if q.whole(TP_FORM) == 0:
        a = one_series(r, q, TA_X, String("the first series"))
        b = one_series(r, q, TA_Y, String("the second series"))
    else:
        a = series_set(r, q, TA_X, String("dataset1"))
        b = a
        if q.array(TA_Y).given():
            b = series_set(r, q, TA_Y, String("dataset2"))
    as_wide(q, a, b)
    looked(r, q)


def _with_itself(mut r: TsRun, a: SeriesSet, w: Warp, kept: Bool) raises -> PairRun:
    """Every series of a set with itself."""
    var same = r.m.take_ints(a.count)
    r.step[TK_KM_LENGTH, 2](a.count, a.count, 0, same)
    return PairRun(r, a, a, w, same, kept, a.each() if kept else 0)


def _less_halves(mut r: TsRun, a: SeriesSet, b: SeriesSet, w: Warp, costs: Int) raises -> Int:
    """S(x, y) less the mean of S(x, x) and S(y, y), from the last cells S(x, y) at `costs`."""
    var ends = List[Int]()
    for side in range(2):  # small-loop(the two sides)
        var x = a if side == 0 else b
        if side == 1 and b.at == a.at:
            ends.append(ends[0])
            continue
        var run = _with_itself(r, x, w, False)
        var own = r.m.take_words(x.count)
        pair_distances(r, run, own, True)
        ends.append(own)
    var cells = a.count * b.count
    var sums = r.m.take_words(cells)
    r.step[OK_OUTER, 1](cells, cells, ends[0], ends[1], sums, b.count)
    var half = r.number(0.5)
    var means = r.joined[OW_MUL + OW_ONE](sums, half, cells)
    return r.joined[OW_SUB](costs, means, cells)


def _kernel_of(mut r: TsRun, costs: Int, cells: Int) raises -> Int:
    """exp(-S)."""
    var minus = r.number(-1.0)
    var turned = r.joined[OW_MUL + OW_ONE](costs, minus, cells)
    return r.mapped[OM_EXP](turned, cells)


def distances(q: Request) raises -> Int:
    """dtw, soft_dtw, gak and the cdist_* functions."""
    var r = TsRun(4096, 1 << 16)
    var a = SeriesSet(0, 0, 0, 0, 0)
    var b = a
    _pair_or_sets(r, q, a, b)
    var kind = q.whole(TP_KIND)
    var w = warp_of(q, kind)
    var cells = a.count * b.count
    var made = r.m.take_words(cells)
    var run = PairRun(r, a, b, w, -1, False, 0)
    if kind == KIND_GAK or q.whole(TP_NORMALIZED) != 0:
        pair_distances(r, run, made, True)
        made = _less_halves(r, a, b, w, made)
        if kind == KIND_GAK:
            made = _kernel_of(r, made, cells)
    else:
        pair_distances(r, run, made)
    var answers = Answers(r.lent)
    if q.whole(TP_FORM) == 0:
        answers.put(r, String("distance"), List[Int](), made)
    else:
        answers.put(r, String("distances"), [a.count, b.count], made)
    return answers.mint(r)


def alignment(q: Request) raises -> Int:
    """dtw_path and soft_dtw_alignment: one pair."""
    var r = TsRun(4096, 1 << 16)
    var a = one_series(r, q, TA_X, String("the first series"))
    var b = one_series(r, q, TA_Y, String("the second series"))
    as_wide(q, a, b)
    looked(r, q)
    var kind = q.whole(TP_KIND)
    var run = PairRun(r, a, b, warp_of(q, kind), -1, True, 0)
    var made = r.m.take_words(1)
    pair_distances(r, run, made)
    var answers = Answers(r.lent)
    if kind == KIND_SOFT:
        run.alignments(r, 0, 1)
        answers.put(r, String("alignment"), [a.times, b.times], run.shares())
        answers.put(r, String("similarity"), List[Int](), made)
        return answers.mint(r)
    var room = a.times + b.times
    var steps = r.m.take_ints(2 * room)
    var count = r.m.take_ints(1)
    run.walked(r, steps, room, count)
    var taken = r.read_ints(count, 1)[0]
    answers.put_whole(r, String("path"), [taken, 2], steps + 2 * (room - taken))
    answers.put(r, String("distance"), List[Int](), made)
    if taken == 0:
        answers.warn(q, String("the band leaves no alignment of the two series: the path is empty and the distance infinite"))
    return answers.mint(r)


def distances_back(q: Request) raises -> Int:
    """cdist_vjp: what the series get of a gradient in the distances."""
    var r = TsRun(4096, 1 << 16)
    var a = SeriesSet(0, 0, 0, 0, 0)
    var b = a
    var x = q.array(TA_X)
    var y = q.array(TA_Y)
    _pair_or_sets(r, q, a, b)
    var g = q.array(TA_GRAD)
    var cells = a.count * b.count
    if not g.given() or g.count() != cells:
        raise q.refused("grad holds a number for each of the " + String(cells) + " pairs")
    var given = r.array(g)
    r.check(given, cells)
    r.checked(String(q.who), String("grad"))
    var kind = q.whole(TP_KIND)
    var w = warp_of(q, kind)
    var longer = max(a.each(), b.each())
    var grad_a = r.filled(a.count * a.each(), 0.0)
    var grad_b = r.filled(b.count * b.each(), 0.0)
    var run = PairRun(r, a, b, w, -1, True, longer)
    if kind != KIND_GAK and q.whole(TP_NORMALIZED) == 0:
        pair_gradients(r, run, given, grad_a, grad_b)
    else:
        if kind == KIND_GAK:  # K = exp(-S'): what S' gets is -g K
            var costs = r.m.take_words(cells)
            pair_distances(r, run, costs, True)
            var kernel = _kernel_of(r, _less_halves(r, a, b, w, costs), cells)
            var both = r.joined[OW_MUL](given, kernel, cells)
            var minus = r.number(-1.0)
            given = r.joined[OW_MUL + OW_ONE](both, minus, cells)
        pair_gradients(r, run, given, grad_a, grad_b, True)
        var turned = r.turned(given, a.count, b.count)
        for side in range(2):  # small-loop(the two sides)
            var own = a if side == 0 else b
            var sums = r.folded(given if side == 0 else turned, b.count if side == 0 else a.count, own.count)
            var minus = r.number(-1.0)
            var shares = r.joined[OW_MUL + OW_ONE](sums, minus, own.count)  # (-1/2, and S(x, x) has x on both sides)
            var selves = _with_itself(r, own, w, True)
            pair_gradients(r, selves, shares, -1, grad_a if side == 0 else grad_b, True)
    if not y.given():  # one set on both sides
        r.step[OK_WITH, OW_ADD](a.count * a.each(), a.count * a.each(), grad_a, grad_b, grad_a)
    var answers = Answers(r.lent)
    var second = y.dims.copy()
    if not y.given():
        second = [0]
    answers.put(r, String("grad1"), x.dims, grad_a)
    answers.put(r, String("grad2"), second, grad_b)
    return answers.mint(r)


# ---------------------------------------------------------------- the envelope


def _enveloped(mut r: TsRun, q: Request, x: SeriesSet, low: Int, high: Int) raises:
    var radius = q.at_least(TP_RADIUS, String("radius"), 0)
    var numbers = x.each()
    r.step[TK_ENVELOPE](numbers, 2 * numbers * min(2 * radius + 1, x.times), x.at, x.times, x.d, radius, low, high)


def _whole_series(mut r: TsRun, q: Request, k: Int, name: String) raises -> SeriesSet:
    """Array k, one series without padding."""
    var x = one_series(r, q, k, name)
    r.check(x.at, x.each())
    return x


def envelope(q: Request) raises -> Int:
    var r = TsRun(4096, 1 << 14)
    var x = _whole_series(r, q, TA_X, String("ts"))
    r.checked(String(q.who), String("ts"))
    var low = r.m.take_words(x.each())
    var high = r.m.take_words(x.each())
    _enveloped(r, q, x, low, high)
    var answers = Answers(r.lent)
    var shape = q.array(TA_X).dims.copy()
    answers.put(r, String("envelope_down"), shape, low)
    answers.put(r, String("envelope_up"), shape, high)
    return answers.mint(r)


def keogh(q: Request) raises -> Int:
    """lb_keogh, and with the form 1 its gradient in both series for the one number grad."""
    var r = TsRun(4096, 1 << 14)
    var x = _whole_series(r, q, TA_X, String("ts_query"))
    var y = _whole_series(r, q, TA_Y, String("ts_candidate"))
    as_wide(q, x, y)
    if x.times != y.times:
        raise q.refused("ts_query and ts_candidate have as many times, got " + String(x.times) + " and " + String(y.times))
    r.checked(String(q.who), String("the series"))
    var n = x.each()
    var low = r.m.take_words(n)
    var high = r.m.take_words(n)
    _enveloped(r, q, y, low, high)
    var gaps = r.m.take_words(n)
    r.step[TK_KEOGH](n, 6 * n, x.at, low, high, gaps)
    var total = r.folded(gaps, n)
    var half = r.number(0.5)
    var bound = r.joined[OW_POWER](total, half, 1)
    var answers = Answers(r.lent)
    if q.whole(TP_FORM) == 0:
        answers.put(r, String("distance"), List[Int](), bound)
        return answers.mint(r)
    var g = q.array(TA_GRAD)
    if g.count() != 1:
        raise q.refused("grad is one number")
    var given = r.array(g)
    # the bound is the root of the sum: a number outside the envelope by v moves it by v / bound
    var twice = r.number(2.0)
    var over = r.joined[OW_MUL](bound, twice, 1)
    var by = r.joined[OW_DIV](given, over, 1)
    var to_x = r.m.take_words(n)
    var to_y = r.m.take_words(n)
    r.step[TK_KEOGH_BACK](n, 6 * n, x.at, low, high, to_x, by)
    var radius = q.whole(TP_RADIUS)
    var window = min(2 * radius + 1, y.times)
    r.step[TK_KEOGH_SEND](n, n * window * window, y.at, y.times, y.d, radius, to_x, to_y, by)
    answers.put(r, String("grad1"), q.array(TA_X).dims, to_x)
    answers.put(r, String("grad2"), q.array(TA_Y).dims, to_y)
    return answers.mint(r)


# ---------------------------------------------------------------- barycenters


def _averaged(mut r: TsRun, x: SeriesSet, weights: Int, to: Int) raises:
    """The weighted mean of series of one length: to word `to`."""
    var turned = r.turned(x.at, x.count, x.each())
    var sums = r.product(weights, turned, 1, x.each(), x.count)
    var mass = r.folded(weights, x.count)
    r.step[OK_WITH, OW_DIV + OW_ONE](x.each(), x.each(), sums, mass, to)


def barycenter(q: Request) raises -> Int:
    """euclidean_barycenter, dtw_barycenter_averaging and softdtw_barycenter."""
    var r = TsRun(4096, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    var kind = q.whole(TP_KIND)
    if kind == KIND_EUCLID:
        r.check(x.at, x.count * x.each())
    var weights = set_weights(r, q, TA_GRAD, x.count)
    looked(r, q)
    if kind == KIND_EUCLID:
        var mean = r.m.take_words(x.each())
        _averaged(r, x, weights, mean)
        var made = Answers(r.lent)
        made.put(r, String("barycenter"), [x.times, x.d], mean)
        return made.mint(r)
    var size = q.whole(TP_SIZE)
    var start = q.array(TA_START)
    var center: SeriesSet
    if start.given():
        center = one_series(r, q, TA_START, String("the start"))
        as_wide(q, center, x)
        if size > 0 and size != center.times:
            raise q.refused("barycenter_size is " + String(size) + " and the start has " + String(center.times) + " times")
        looked(r, q)
    else:
        size = size if size > 0 else x.times
        var alike = r.m.take_words(x.count * size * x.d)
        r.step[TK_SC_RESIZE](x.count * size * x.d, 8 * x.count * size * x.d, x.at, x.times, x.d, x.lengths, size, alike)
        var whole = SeriesSet(alike, x.count, size, x.d, x.lengths)
        var at = r.m.take_words(size * x.d)
        var ones = r.filled(x.count, 1.0)
        _averaged(r, whole, ones, at)
        center = measured(r, at, 1, size, x.d)
    var labels = r.filled_ints(x.count, 0)
    var costs = r.m.take_words(x.count)
    var run = PairRun(r, center, x, warp_of(q, kind), labels, True, center.times * (x.d + 1))
    var taken = 0
    var most = q.at_least(TP_MOST, String("max_iter"), 1)
    _ = settled(r, run, weights, costs, most, q.real(TF_STOP), taken)
    var answers = Answers(r.lent)
    answers.put(r, String("barycenter"), [center.times, x.d], center.at)
    return answers.mint(r)


def barycenter_back(q: Request) raises -> Int:
    """dtw_barycenter_vjp and softdtw_barycenter_vjp: what the series and their weights get of a gradient in their barycenter. Of DTW the
    best alignments stand still between two jumps, and the barycenter is the mean of the numbers aligned with each of its times; of
    soft-DTW tsml/center_adjoint.mojo."""
    var r = TsRun(4096, 1 << 16)
    var kind = q.whole(TP_KIND)
    var x = series_set(r, q, TA_X, String("X"))
    var center = one_series(r, q, TA_START, String("barycenter"))
    var g = one_series(r, q, TA_Y, String("grad"))
    as_wide(q, x, center)
    if g.times != center.times or g.d != center.d:
        raise q.refused("grad has the barycenter's shape, (" + String(center.times) + ", " + String(center.d) + ")")
    r.check(g.at, g.each())
    var weights = set_weights(r, q, TA_GRAD, x.count)
    looked(r, q)
    var labels = r.filled_ints(x.count, 0)
    var back = r.m.take_words(x.count * x.each())
    var of_weights = r.m.take_words(x.count)
    if kind == KIND_SOFT:
        var way = r.filled(center.each(), 0.0)
        var run = PairRun(r, center, x, warp_of(q, kind), labels, True, center.times * (x.d + 1), way)
        soft_center_pulled(r, String(q.who), run, way, weights, g.at, back, of_weights)
    else:
        var costs = r.m.take_words(x.count)
        var run = PairRun(r, center, x, warp_of(q, kind), labels, True, center.times * (x.d + 1))
        var ties = q.whole(TP_WORD) != 0
        var sums = center_sums(r, run, weights, costs, ties)
        if ties and r.read_ints(TF_TIED, 1)[0] != 0:
            raise q.refused("a series has two best alignments with the barycenter, between which the barycenter jumps: it has no gradient here")
        var share = r.m.take_words(center.each())
        r.step[TK_KM_SPREAD](center.each(), 4 * center.each(), g.at, x.d, sums, share)
        var first = 0
        while first < run.total:  # driver-loop: over the ranges of pairs in flight
            var count = min(run.most, run.total - first)
            if run.most < run.total:  # (else the alignments of `center_sums` stand)
                run.fronts(r, first, count)
                run.alignments(r, first, count)
            r.step[TK_ALIGNED_BACK](count * x.each(), 2 * count * x.each() * center.times, run.s, back, share, weights, first)
            weights_pulled(r, run, share, first, count, of_weights)
            first += count
    var answers = Answers(r.lent)
    answers.put(r, String("grad1"), q.array(TA_X).dims, back)
    answers.put(r, String("grad2"), [x.count], of_weights)
    return answers.mint(r)


# ---------------------------------------------------------------- clustering


def cluster_fit(q: Request) raises -> Int:
    """TimeSeriesKMeans' fit."""
    var r = TsRun(4096, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    var kind = q.whole(TP_KIND)
    if kind == KIND_EUCLID:
        r.check(x.at, x.count * x.each())
    var k = q.at_least(TP_COUNT, String("n_clusters"), 1)
    if k > x.count:
        raise q.refused("n_clusters is at most the " + String(x.count) + " series, got " + String(k))
    var given = -1
    var given_lengths = -1
    var tries = q.at_least(TP_TRIES, String("n_init"), 1)
    if q.array(TA_START).given():
        var start = series_set(r, q, TA_START, String("init"))
        if start.count != k or start.times != x.times or start.d != x.d:
            raise q.refused("init holds n_clusters centers of X's shape, (" + String(k) + ", " + String(x.times) + ", " + String(x.d) + ")")
        given = start.at
        given_lengths = start.lengths
        tries = 1
    looked(r, q)
    var moves = 1 if kind == KIND_EUCLID else q.at_least(TP_MOVES, String("max_iter_barycenter"), 1)
    var made = clustered(r, x, warp_of(q, kind), k, given, given_lengths, q.whole(TP_WORD) == 0,
                         q.at_least(TP_MOST, String("max_iter"), 1), moves, q.real(TF_STOP), tries, q.whole(TP_SEED))
    var answers = Answers(r.lent, q)
    answers.put(r, String("cluster_centers_"), [k, x.times, x.d], made.centers.at)
    answers.put_whole(r, String("labels_"), [x.count], made.labels)
    answers.also_whole(r, x.count, made.labels)
    var inertia = r.number(made.inertia)
    answers.put(r, String("inertia_"), List[Int](), inertia)
    var rounds = r.filled_ints(1, made.rounds)
    answers.put_whole(r, String("n_iter_"), List[Int](), rounds)
    return answers.mint(r)


def _fitted(q: Request, k: Int) raises:
    if not q.array(k).given() or q.array(k).count() == 0:
        raise Error("ValueError: mojolearn." + String(q.who) + ": this object is not fitted yet: call fit first")


def cluster_apply(q: Request) raises -> Int:
    """predict (form 0) and transform (form 1)."""
    _fitted(q, TA_START)
    var r = TsRun(4096, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    var centers = series_set(r, q, TA_START, String("cluster_centers_"))
    as_wide(q, x, centers)
    var kind = q.whole(TP_KIND)
    if kind == KIND_EUCLID:
        r.check(x.at, x.count * x.each())
        if x.times != centers.times:
            raise q.refused("X has the fitted series' " + String(centers.times) + " times, got " + String(x.times))
    looked(r, q)
    var cells = x.count * centers.count
    var apart = r.m.take_words(cells)
    var run = PairRun(r, x, centers, warp_of(q, kind), -1, False, 0)
    pair_distances(r, run, apart)
    var answers = Answers(r.lent, q)
    if q.whole(TP_FORM) == 1:
        answers.put(r, String("distances"), [x.count, centers.count], apart)
        return answers.mint(r)
    var labels = r.m.take_ints(x.count)
    r.step[OK_LEAST](x.count, cells, apart, 0, labels, centers.count)
    answers.put_whole(r, String("labels"), [x.count], labels)
    return answers.mint(r)


# ---------------------------------------------------------------- neighbours


def classes_of(mut r: TsRun, q: Request, count: Int, mut codes: Int, mut classes: Int) raises -> Int:
    """The labels' distinct values ascending, and each series' number among them. Waits (for how many there are). A member's y holds
    those numbers already, and its classes are all that its caller counted: one that a fold has no series of is among them, and has no
    vote and no label to learn from."""
    var y = q.array(TA_LABELS)
    if not y.given() or y.rank() != 1 or y.count() != count:
        raise q.refused("y holds one label for each of the " + String(count) + " series")
    var labels = r.labels(y)
    var known = q.whole(TP_CLASSES)
    if known > 0:
        codes = labels
        classes = r.m.take_ints(known)
        r.step[TK_KM_LENGTH, 2](known, known, 0, classes)
        return known
    var key = r.m.take_words(count)
    r.step[TK_LB_KEY](count, count, labels, key)
    var order = r.m.order(key, count)
    var heads = r.m.heads(key, order, count)
    codes = r.m.take_ints(count)
    classes = r.m.take_ints(heads[1])
    r.step[TK_LB_CODE](count, 4 * count, labels, order, heads[0], codes, classes)
    return heads[1]


def neighbours_fit(q: Request) raises -> Int:
    """KNeighborsTimeSeriesClassifier's fit: the series, and their labels as numbers of the classes."""
    var r = TsRun(4096, 1 << 14)
    var x = series_set(r, q, TA_X, String("X"))
    looked(r, q)
    var codes = 0
    var classes = 0
    var count = classes_of(r, q, x.count, codes, classes)
    var answers = Answers(r.lent, q)
    answers.put(r, String("X_fit_"), [x.count, x.times, x.d], x.at)
    answers.put_whole(r, String("y_fit_"), [x.count], codes)
    answers.put_whole(r, String("classes_"), [count], classes)
    return answers.mint(r)


def neighbours_apply(q: Request) raises -> Int:
    """predict (form 0), predict_proba (1) and kneighbors (2)."""
    _fitted(q, TA_START)
    var r = TsRun(4096, 1 << 16)
    var x = series_set(r, q, TA_X, String("X"))
    var fitted = series_set(r, q, TA_START, String("X_fit_"))
    as_wide(q, x, fitted)
    var kind = q.whole(TP_KIND)
    if kind == KIND_EUCLID:
        r.check(x.at, x.count * x.each())
        r.check(fitted.at, fitted.count * fitted.each())
        if x.times != fitted.times:
            raise q.refused("X has the fitted series' " + String(fitted.times) + " times, got " + String(x.times))
    looked(r, q)
    var k = q.at_least(TP_COUNT, String("n_neighbors"), 1)
    if k > fitted.count:
        raise q.refused("n_neighbors is at most the " + String(fitted.count) + " fitted series, got " + String(k))
    var cells = x.count * fitted.count
    var apart = r.m.take_words(cells)
    var run = PairRun(r, x, fitted, warp_of(q, kind), -1, False, 0)
    pair_distances(r, run, apart)
    var near = r.m.take_words(x.count * k)
    var places = r.m.take_ints(x.count * k)
    r.step[TK_KN_NEAR](x.count, 2 * cells * k, apart, fitted.count, k, near, places)
    var answers = Answers(r.lent, q)
    var form = q.whole(TP_FORM)
    if form == 2:
        answers.put(r, String("distances"), [x.count, k], near)
        answers.put_whole(r, String("indices"), [x.count, k], places)
        return answers.mint(r)
    var codes = r.labels(q.array(TA_LABELS))
    var given = q.array(TA_CLASSES)
    var count = given.count()
    var shares = r.m.take_words(x.count * count)
    var best = r.m.take_ints(x.count)
    if q.whole(TP_WORD) == 1:
        r.step[TK_KN_VOTE, 1](x.count, 4 * x.count * (k + count), near, k, places, codes, count, shares, best)
    else:
        r.step[TK_KN_VOTE](x.count, 4 * x.count * (k + count), near, k, places, codes, count, shares, best)
    if form == 1:
        answers.put(r, String("probabilities"), [x.count, count], shares)
        return answers.mint(r)
    answers.put_whole(r, String("labels"), [x.count], named(r, r.labels(given), best, x.count))
    return answers.mint(r)


def named(mut r: TsRun, classes: Int, codes: Int, count: Int) raises -> Int:
    """The labels of `count` class numbers."""
    var made = r.m.take_ints(count)
    r.step[TK_KM_LENGTH](count, count, classes, made, codes)
    return made

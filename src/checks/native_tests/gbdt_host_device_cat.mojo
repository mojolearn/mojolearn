# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host GradientBoosting fit against the device fit, model text byte for
byte, on the symmetric configurations the host column trains since lane
pv-gbdt-cpu-cat (2db07105a5): numeric Logloss and RMSE, RMSE with CTR and
one-hot columns, each bootstrap, and random_strength above zero.

    pixi run check-native-gpu gbdt_host_device_cat

Lane pv-verify-gbdt-cat (2026-11-22). The host loop (`gbdt/host/
gbdt_oracle.mojo::gbdt_host_boost`) took `fma(leaf, rate, cursor)` where the
device takes `cursor + round(leaf * rate)` (fb11), and the only native
host-against-device comparison of that loop (`gbdt/checks/
tree_ctr_host_check.mojo`) fitted at learning rate 0.5, where `leaf * 0.5`
is exact and the two forms are the same bits, so it passed with the defect
live. Every fit here runs at `CAT_RATE` 0.1, not a power of two.

Both fits go through the request `GradientBoosting.fit` builds
(`gbdt_public_fits.fit`): the host image (`gbdt_fit_native_run`, the CPU
binding's fit) and the device image (`gbdt.mojolearn_gbdt_run`, the GPU
binding's fit). A difference is reported as the first differing line.

`test_rank_host_text_is_device_text` (lane verify-gbdt-rank, 2026-11-22)
does the same for the three ranking losses (QueryRMSE, PairLogit, YetiRank):
the greedy searcher deterministic, under the Bayesian bootstrap with score
noise and under Bernoulli; the pointwise searcher at Cosine and NewtonL2;
PairLogit on explicit weighted pairs on both searchers. Uneven query groups,
every fit at `RANK_RATE` 0.1. The ranking host fits
(`gbdt/host/gbdt_oracle_losses.mojo`, `gbdt_oracle_pointwise_rank.mojo`)
restate the device's `cursor + round(leaf * rate)` and its grouped
derivatives; a fused or reordered update there moves the model text.

Parallel plan: the host fits are independent and run across the host cores
first (one unit each); the device fits then run one at a time, because each
owns the one GPU for its whole graph (as `gbdt_public_fits`'s device column).
Device column only: the CPU build has no device arm.

`test_gaps_host_text_is_device_text` (lane gbdt-gaps, 2026-11-23): sample
weights on RMSE, Poisson, Tweedie, Depthwise, Lossguide, YetiRank and
generated-pair PairLogit, and eval sets (the Iter detector and
use_best_model) on the symmetric RMSE fit and on Depthwise and Lossguide,
which the CPU column refused until that lane.

`test_rest_host_text_is_device_text` (lane gbdt-cpu-rest, 2026-11-23): the
rest of what the device trained and the CPU column refused until that lane:
sample weights with QueryRMSE (greedy and pointwise searchers), YetiRank on
the pointwise searcher, Exact leaves (MAE, MAPE), MultiClass (times class
weights), one-hot and CTR columns; X carrying NaN on RMSE (symmetric and
Depthwise); Cosine under Lossguide; Quantile on Depthwise (weighted) and MAE
Exact on Lossguide with an eval set; feature_fraction 0.5 on the symmetric
RMSE and Logloss loop and on Depthwise RMSE; the pointwise searcher without
sample weights or an eval set. Every fit at `REST_RATE` 0.1.

`test_ordered_weights_host_text_is_device_text` (lane gbdt-ordered-weights,
2026-11-23): sample weights and class weights under Ordered boosting
(Logloss, RMSE and MAE with boost_from_average, CrossEntropy, every
bootstrap, both scores, zero weights with an eval set, a CTR column), the
model text, the weighted learn curve and the held-out curve compared.

`test_rest4pwl_host_text_is_device_text` (lane gbdt-cpu-rest-4-pwl,
2026-11-23): the rest of the pointwise searcher, which the CPU column
refused by name until that lane: CrossEntropy, MAE, Quantile, MAPE,
LogLinQuantile, Poisson, Lq, Expectile, Tweedie and Huber (Exact leaves
where `train` resolves them), boost_from_average unset, class weights on
Logloss, Median borders, an eval set under IncToDec, one-hot and CTR
columns; the model text, the learn curve and the held-out curve compared.

Lane gbdt-cpu-rest-4-sym (2026-11-23): the greedy SymmetricTree L2,
NewtonL2 and NewtonCosine scores (Logloss, RMSE, MAE, CrossEntropy,
MultiClass, a CTR fixture), Gradient leaves, RMSE Newton leaves at three
iterations, boost_from_average on Logloss and CrossEntropy (Plain and
Ordered) and class weights on MAE, the same three comparisons.

`test_rest4cat_ns_host_text_is_device_text` (lane gbdt-cpu-rest-4-cat-ns,
2026-11-23): Depthwise and Lossguide over CTR and one-hot columns
(cat_features and one_hot_features), Plain boosting, Logloss, RMSE and the
pointwise losses (Quantile, CrossEntropy, MAE), sample and class weights, eval
sets, each bootstrap and score noise; the model text (the `ctr_table` records,
the `split_type take_bin` nodes), the learn curve and the held-out curve.
"""
from std.math import nan
from std.memory import UnsafePointer

from checks.native_tests.gbdt_public_fits import (
    GbdtInputs,
    GbdtOpts,
    _DeviceFit,
    _HostFit,
    fit,
)
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases

comptime CAT_ROWS = 2000
comptime CAT_TREES = 12
#: NOT a power of two (see the module docstring)
comptime CAT_RATE = 0.1
comptime CAT_UNITS = 11


def _unit01(i: Int, salt: Int) -> Float32:
    """A value in [0, 1) from an integer hash of (i, salt): the same bits on
    every host."""
    var h = UInt64(i) * UInt64(0x9E3779B97F4A7C15) + UInt64(salt + 1) * UInt64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> 31)) * UInt64(0x94D049BB133111EB)
    h = h ^ (h >> 29)
    return Float32(Int(h >> 40)) / Float32(16777216.0)


def _inputs(rmse: Bool) -> GbdtInputs:
    """Column-major X: column 0 holds 40 categories (a CTR column), column 1
    two (a one-hot column), columns 2 and 3 are numeric. The target depends
    on all four."""
    var n = CAT_ROWS
    var x = List[Float32](capacity=4 * n)
    for r in range(n):  # driver-loop: over the fixture's rows (fixture construction, once per unit)
        x.append(Float32(Int(_unit01(r, 0) * Float32(40.0))))
    for r in range(n):  # driver-loop: over the fixture's rows
        x.append(Float32(1.0) if _unit01(r, 1) > Float32(0.5) else Float32(0.0))
    for r in range(n):  # driver-loop: over the fixture's rows
        x.append(_unit01(r, 2) * Float32(4.0) - Float32(2.0))
    for r in range(n):  # driver-loop: over the fixture's rows
        x.append(_unit01(r, 3) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (Float32(0.05) * x[r] + Float32(0.7) * x[n + r] + x[2 * n + r]
                 - Float32(0.5) * x[3 * n + r] + Float32(0.3) * (_unit01(r, 4) - Float32(0.5)))
        if rmse:
            y.append(v)
        else:
            y.append(Float32(1.0) if v > Float32(1.0) else Float32(0.0))
    return GbdtInputs(x^, n, 4, y^)


def _opts(unit: Int) raises -> GbdtOpts:
    """The configuration of `unit`; every bootstrap and noise option explicit."""
    var rmse = _is_rmse(unit)
    var o = GbdtOpts(String("RMSE") if rmse else String("Logloss"), CAT_TREES, 6)
    o.learning_rate = CAT_RATE
    o.l2_leaf_reg = 3.0
    o.leaf_iterations = 1
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    if unit == 0:  # numeric Logloss, deterministic
        pass
    elif unit == 1:  # numeric RMSE, deterministic
        pass
    elif unit == 2:  # numeric Logloss at the stochastic defaults
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 3:  # RMSE + CTR at the stochastic defaults
        o.cat_features = [0]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 4:  # RMSE + CTR, Bernoulli
        o.cat_features = [0]
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 5:  # RMSE + CTR, Poisson
        o.cat_features = [0]
        o.bootstrap = "Poisson"
        o.subsample = 0.66
    elif unit == 6:  # Logloss + CTR, Bayesian at temperature 2 with noise
        o.cat_features = [0]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 2.0
        o.random_strength = 1.0
    elif unit == 7:  # Logloss + one-hot at the stochastic defaults
        o.cat_features = [1]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 8:  # RMSE + one-hot, Bernoulli
        o.cat_features = [1]
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 9:  # RMSE + CTR + one-hot, deterministic, boost_from_average off
        o.cat_features = [0, 1]
        o.boost_from_average = 0
    elif unit == 10:  # Logloss + CTR, score noise alone at strength 2
        o.cat_features = [0]
        o.random_strength = 2.0
    else:
        raise Error("gbdt_host_device_cat: no unit " + String(unit))
    return o^


def _is_rmse(unit: Int) -> Bool:
    return unit == 1 or unit == 3 or unit == 4 or unit == 5 or unit == 8 or unit == 9


def _first_difference(device: String, host: String) -> String:
    var a = device.as_bytes()
    var b = host.as_bytes()
    var n = len(a) if len(a) < len(b) else len(b)
    var at = n
    for i in range(n):  # driver-loop: over the two texts' bytes (a failure report)
        if a[i] != b[i]:
            at = i
            break
    var lo = at
    while lo > 0 and a[lo - 1] != UInt8(10):
        lo -= 1
    var hi_a = lo
    while hi_a < len(a) and a[hi_a] != UInt8(10) and hi_a - lo < 200:
        hi_a += 1
    var hi_b = lo
    while hi_b < len(b) and b[hi_b] != UInt8(10) and hi_b - lo < 200:
        hi_b += 1
    var dl = String(StringSlice(unsafe_from_utf8=a[lo:hi_a]))
    var hl = String(StringSlice(unsafe_from_utf8=b[lo:hi_b]))
    return ("host " + String(len(b)) + " bytes, device " + String(len(a)) + "; first difference at byte "
            + String(at) + "\n  device: " + dl + "\n  host:   " + hl)


def test_host_text_is_device_text() raises:
    """Every host fit across the cores first, then one device graph at a time against its text."""
    var host_texts = List[String](length=CAT_UNITS, fill=String(""))
    var texts_addr = Int(host_texts.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var outcome = fit[_HostFit](_opts(unit), _inputs(_is_rmse(unit)))
        p[unit] = outcome.text.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat host", CAT_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(CAT_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_opts(unit), _inputs(_is_rmse(unit)))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat device: " + String(count) + " of " + String(CAT_UNITS) + " cases failed" + failed
                       if count > 0 else ""))


comptime RANK_ROWS = 1200
comptime RANK_TREES = 10
#: NOT a power of two (see the module docstring)
comptime RANK_RATE = 0.1
comptime RANK_UNITS = 17
#: the query sizes, cycled in row order (the old tools/identity_break.py `RANK_QUERY_SIZES`, at 838ad63a2e)
comptime RANK_SIZE_CYCLE = 10


def _rank_size(q: Int) -> Int:
    var cycle: List[Int] = [1, 2, 7, 3, 16, 1, 5, 40, 2, 9]
    return cycle[q % RANK_SIZE_CYCLE]


def _rank_inputs(unit: Int) -> GbdtInputs:
    """Column-major X of four numeric columns, graded relevance 0..4 from a
    hashed target, uneven query groups; the explicit-pair units add every two
    rows of a query with different grades whose index sum is even (higher
    grade wins) with hashed weights in [0.5, 2)."""
    var n = RANK_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 10 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r]
                 + Float32(0.8) * (_unit01(r, 20) - Float32(0.5)))
        var grade = Float32(0.0)
        if v > Float32(-1.0):
            grade = Float32(1.0)
        if v > Float32(0.0):
            grade = Float32(2.0)
        if v > Float32(0.8):
            grade = Float32(3.0)
        if v > Float32(1.6):
            grade = Float32(4.0)
        y.append(grade)
    var sizes = List[UInt32]()
    var at = 0
    var q = 0
    while at < n:  # driver-loop: over the fixture's queries
        var size = min(_rank_size(q), n - at)
        sizes.append(UInt32(size))
        at += size
        q += 1
    var inp = GbdtInputs(x^, n, 4, y^)
    if _rank_explicit(unit):
        var begin = 0
        for g in range(len(sizes)):  # driver-loop: over the fixture's queries
            var end = begin + Int(sizes[g])
            for a in range(begin, end):  # driver-loop: over one query's rows
                for b in range(a + 1, end):  # driver-loop: over one query's rows
                    if inp.y[a] != inp.y[b] and (a + b) % 2 == 0:
                        var a_wins = inp.y[a] > inp.y[b]
                        inp.pairs.append(UInt32(a if a_wins else b))
                        inp.pairs.append(UInt32(b if a_wins else a))
                        inp.pair_weights.append(Float32(0.5) + Float32(1.5) * _unit01(len(inp.pair_weights), 30))
            begin = end
    inp.group_sizes = sizes^
    return inp^


def _rank_explicit(unit: Int) -> Bool:
    return unit >= 15


def _rank_opts(unit: Int) raises -> GbdtOpts:
    """Units 0-14: loss `unit % 3` (QueryRMSE, PairLogit, YetiRank) under
    arm `unit // 3`: greedy deterministic, greedy Bayesian (temperature 1)
    with score noise 1, greedy Bernoulli 0.7, pointwise Cosine, pointwise
    NewtonL2. Units 15-16: PairLogit on explicit weighted pairs, greedy and
    pointwise Cosine. Every option explicit."""
    var loss = String("PairLogit")
    var arm = 0
    if unit < 15:
        var k = unit % 3
        loss = String("QueryRMSE") if k == 0 else (String("PairLogit") if k == 1 else String("YetiRank"))
        arm = unit // 3
    elif unit == 16:
        arm = 3
    elif unit != 15:
        raise Error("gbdt_host_device_cat rank: no unit " + String(unit))
    var o = GbdtOpts(loss, RANK_TREES, 4)
    o.learning_rate = RANK_RATE
    o.l2_leaf_reg = 3.0
    o.leaf_iterations = 1
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    if arm == 1:
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif arm == 2:
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif arm == 3:
        o.pointwise = True
        o.score_function = "Cosine"
    elif arm == 4:
        o.pointwise = True
        o.score_function = "NewtonL2"
    return o^


def test_rank_host_text_is_device_text() raises:
    """The ranking units: every host fit across the cores first, then one device graph at a time."""
    var host_texts = List[String](length=RANK_UNITS, fill=String(""))
    var texts_addr = Int(host_texts.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var outcome = fit[_HostFit](_rank_opts(unit), _rank_inputs(unit))
        p[unit] = outcome.text.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rank host", RANK_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(RANK_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rank_opts(unit), _rank_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rank unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rank device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rank device: " + String(count) + " of " + String(RANK_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


comptime GAPS_ROWS = 1500
comptime GAPS_TREES = 10
#: NOT a power of two (see the module docstring)
comptime GAPS_RATE = 0.1
comptime GAPS_UNITS = 14


def _gaps_uses_eval(unit: Int) -> Bool:
    return unit >= 11


def _gaps_inputs(unit: Int) -> GbdtInputs:
    """Units 0-8 and 11-13: four numeric columns, a regression target
    (positive for Poisson and Tweedie, 0/1 for the Logloss units); units
    9-10 the ranking fixture. Every unit but the eval units carries hashed
    sample weights in [0.25, 4); the eval units carry a held-out slice of
    the same rule with hashed target noise (every fifth label flipped for
    Logloss)."""
    if unit == 9 or unit == 10:
        var r = _rank_inputs(0)
        for i in range(r.n):  # driver-loop: over the fixture's rows (fixture construction)
            r.weights.append(Float32(0.25) + Float32(3.75) * _unit01(i, 60))
        return r^
    var logloss = _gaps_logloss(unit)
    var positive = unit == 3 or unit == 4
    var n = GAPS_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 40 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 50) - Float32(0.5)))
        if logloss:
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        elif positive:
            y.append(abs(v) + Float32(1.0))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if _gaps_uses_eval(unit):
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 70 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            var v = (inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                     + Float32(0.25) * inp.eval_x[2 * ne + r] * inp.eval_x[3 * ne + r])
            if logloss:
                var c = Float32(1.0) if v > Float32(0.0) else Float32(0.0)
                inp.eval_y.append(Float32(1.0) - c if r % 5 == 0 else c)
            else:
                inp.eval_y.append(v + Float32(6.0) * (_unit01(r, 80) - Float32(0.5)))
    else:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 60))
    return inp^


def _gaps_logloss(unit: Int) -> Bool:
    return unit == 6 or unit == 8 or unit == 12


def _gaps_opts(unit: Int) raises -> GbdtOpts:
    """Lane gbdt-gaps (2026-11-23): what the CPU column refused until then.
    Sample weights: 0 RMSE deterministic, 1 RMSE Bayesian + noise +
    boost_from_average, 2 RMSE Bernoulli, 3 Poisson, 4 Tweedie (1.5), 5
    Depthwise RMSE, 6 Depthwise Logloss Newton x10 under Bernoulli, 7 Lossguide RMSE
    NewtonL2 Bernoulli, 8 Lossguide Logloss NewtonCosine with Gradient
    leaves x2 under the Bayesian bootstrap, 9 YetiRank, 10 PairLogit on
    generated pairs. Eval sets with the Iter detector and use_best_model at rate 1.0:
    11 symmetric RMSE, 12 Depthwise Logloss, 13 Lossguide RMSE."""
    var loss = String("RMSE")
    if unit == 3:
        loss = String("Poisson")
    elif unit == 4:
        loss = String("Tweedie")
    elif _gaps_logloss(unit):
        loss = String("Logloss")
    elif unit == 9:
        loss = String("YetiRank")
    elif unit == 10:
        loss = String("PairLogit")
    elif unit < 0 or unit >= GAPS_UNITS:
        raise Error("gbdt_host_device_cat gaps: no unit " + String(unit))
    var o = GbdtOpts(loss, GAPS_TREES, 4)
    o.learning_rate = GAPS_RATE
    o.l2_leaf_reg = 3.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    if loss == String("RMSE"):
        o.boost_from_average = 0
    if unit == 1:
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
        o.boost_from_average = 1
    elif unit == 2:
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 4:
        o.loss_variance_power = 1.5
    elif unit == 5:
        o.grow_policy = "Depthwise"
        o.score_function = "Cosine"
        o.boost_from_average = 1
    elif unit == 6:
        o.grow_policy = "Depthwise"
        o.score_function = "Cosine"
        o.leaf_iterations = 10
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 7:
        o.grow_policy = "Lossguide"
        o.score_function = "NewtonL2"
        o.max_leaves = 16
        o.min_data_in_leaf = 4
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 8:
        o.grow_policy = "Lossguide"
        o.score_function = "NewtonCosine"
        o.max_leaves = 16
        o.min_data_in_leaf = 4
        o.leaf_method = "Gradient"
        o.leaf_iterations = 2
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    if _gaps_uses_eval(unit):
        o.n_estimators = 30
        o.max_depth = 6
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
        if unit == 12:
            o.grow_policy = "Depthwise"
            o.score_function = "Cosine"
        elif unit == 13:
            o.grow_policy = "Lossguide"
            o.score_function = "NewtonL2"
            o.max_leaves = 16
            o.min_data_in_leaf = 4
    return o^


def test_gaps_host_text_is_device_text() raises:
    """The weighted and held-out units (lane gbdt-gaps): every host fit across the cores first, then one device
    graph at a time."""
    var host_texts = List[String](length=GAPS_UNITS, fill=String(""))
    var texts_addr = Int(host_texts.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var outcome = fit[_HostFit](_gaps_opts(unit), _gaps_inputs(unit))
        p[unit] = outcome.text.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat gaps host", GAPS_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(GAPS_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_gaps_opts(unit), _gaps_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat gaps unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat gaps device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat gaps device: " + String(count) + " of " + String(GAPS_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


comptime REST_ROWS = 1500
comptime REST_TREES = 10
#: NOT a power of two (see the module docstring)
comptime REST_RATE = 0.1
comptime REST_UNITS = 18


def _rest_rank(unit: Int) -> Bool:
    return unit <= 2


def _rest_cat(unit: Int) -> Bool:
    return unit == 7 or unit == 8


def _rest_weighted(unit: Int) -> Bool:
    return unit <= 8 or unit == 12 or unit == 16


def _rest_loss(unit: Int) raises -> String:
    if unit == 0 or unit == 2:
        return String("QueryRMSE")
    if unit == 1:
        return String("YetiRank")
    if unit == 3 or unit == 13:
        return String("MAE")
    if unit == 4:
        return String("MAPE")
    if unit == 5:
        return String("MultiClass")
    if unit == 7 or unit == 11 or unit == 16 or unit == 17:
        return String("Logloss")
    if unit == 12:
        return String("Quantile")
    if unit < 0 or unit >= REST_UNITS:
        raise Error("gbdt_host_device_cat rest: no unit " + String(unit))
    return String("RMSE")


def _rest_inputs(unit: Int) raises -> GbdtInputs:
    """Units 0-2 the ranking fixture; 7-8 the categorical fixture of
    `_inputs` (column 0 a CTR column of 40 categories, column 1 a one-hot
    column); every other unit four numeric columns with a target of its
    loss (0/1 for Logloss, three classes for MultiClass, positive for
    MAPE). Units 9-10 put a NaN in every seventh row of column 1; unit 13
    carries a held-out slice. The weighted units carry hashed sample
    weights in [0.25, 4)."""
    var inp: GbdtInputs
    if _rest_rank(unit):
        inp = _rank_inputs(0)
    elif _rest_cat(unit):
        inp = _inputs(unit == 8)
    else:
        var loss = _rest_loss(unit)
        var n = REST_ROWS
        var x = List[Float32](capacity=4 * n)
        for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
            for r in range(n):  # driver-loop: over the fixture's rows
                x.append(_unit01(r, 90 + j) * Float32(4.0) - Float32(2.0))
        var y = List[Float32](capacity=n)
        for r in range(n):  # driver-loop: over the fixture's rows
            var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                     + Float32(0.4) * (_unit01(r, 95) - Float32(0.5)))
            if loss == String("Logloss"):
                y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
            elif loss == String("MultiClass"):
                y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
            elif loss == String("MAPE"):
                y.append(abs(v) + Float32(1.0))
            else:
                y.append(v)
        if unit == 9 or unit == 10:
            for r in range(0, n, 7):  # driver-loop: over every seventh row (fixture construction)
                x[n + r] = nan[DType.float32]()
        inp = GbdtInputs(x^, n, 4, y^)
        if unit == 13:
            var ne = n // 2
            for j in range(4):  # driver-loop: over the held-out columns
                for r in range(ne):  # driver-loop: over the held-out rows
                    inp.eval_x.append(_unit01(r, 100 + j) * Float32(4.0) - Float32(2.0))
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_y.append(inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                                  + Float32(3.0) * (_unit01(r, 105) - Float32(0.5)))
    if _rest_weighted(unit):
        for r in range(inp.n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 110))
    return inp^


def _rest_opts(unit: Int) raises -> GbdtOpts:
    """Lane gbdt-cpu-rest (2026-11-23), weighted: 0 QueryRMSE greedy, 1
    YetiRank pointwise Cosine, 2 QueryRMSE pointwise NewtonL2, 3 MAE Exact,
    4 MAPE Exact, 5 MultiClass with class weights, 6 RMSE Bayesian + noise,
    7 Logloss one-hot + CTR, 8 RMSE CTR + one-hot Bernoulli; NaN: 9 RMSE
    symmetric (nan_mode Min), 10 Depthwise RMSE (Max); 11 Lossguide Logloss
    Cosine; 12 Depthwise Quantile (weighted, boost_from_average unset); 13
    Lossguide MAE Exact with an eval set (Iter, use_best_model); feature
    fraction 0.5: 14 symmetric RMSE, 15 Depthwise RMSE, 16 symmetric Logloss
    (weighted, Bernoulli); 17 the pointwise searcher, Logloss L2 Bayesian,
    no sample weight and no eval set."""
    var loss = _rest_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    if loss == String("RMSE"):
        o.boost_from_average = 0
    if unit == 1 or unit == 2:
        o.pointwise = True
        o.score_function = "Cosine" if unit == 1 else "NewtonL2"
    elif unit == 3 or unit == 4:
        o.leaf_method = "Exact"
    elif unit == 5:
        o.class_weights = [1.0, 2.0, 0.5]
    elif unit == 6:
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 7:
        o.cat_features = [0, 1]
    elif unit == 8:
        o.cat_features = [0, 1]
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 9:
        o.nan_mode = "Min"
    elif unit == 10:
        o.nan_mode = "Max"
        o.grow_policy = "Depthwise"
        o.score_function = "Cosine"
    elif unit == 11:
        o.grow_policy = "Lossguide"
        o.score_function = "Cosine"
        o.max_leaves = 16
        o.min_data_in_leaf = 4
    elif unit == 12:
        o.grow_policy = "Depthwise"
        o.score_function = "Cosine"
    elif unit == 13:
        o.grow_policy = "Lossguide"
        o.score_function = "NewtonL2"
        o.max_leaves = 16
        o.min_data_in_leaf = 4
        o.leaf_method = "Exact"
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 14 or unit == 15 or unit == 16:
        o.feature_fraction = 0.5
        if unit == 15:
            o.grow_policy = "Depthwise"
            o.score_function = "Cosine"
        if unit == 16:
            o.bootstrap = "Bernoulli"
            o.subsample = 0.7
    elif unit == 17:
        o.pointwise = True
        o.score_function = "L2"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 0.5
        o.boost_from_average = 1
    return o^


def test_rest_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest: every host fit across the cores
    first, then one device graph at a time."""
    var host_texts = List[String](length=REST_UNITS, fill=String(""))
    var texts_addr = Int(host_texts.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var outcome = fit[_HostFit](_rest_opts(unit), _rest_inputs(unit))
        p[unit] = outcome.text.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest host", REST_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest_opts(unit), _rest_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest device: " + String(count) + " of " + String(REST_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-cpu-rest-2 (2026-11-23): the last refusals, host text against
# device text at rate 0.1 ----
comptime REST2_UNITS = 6


def _rest2_loss(unit: Int) raises -> String:
    if unit == 0:
        return String("Quantile")
    if unit == 1:
        return String("MultiClass")
    if unit == 2:
        return String("MAE")
    if unit == 3:
        return String("MultiClassOneVsAll")
    if unit < 0 or unit >= REST2_UNITS:
        raise Error("gbdt_host_device_cat rest2: no unit " + String(unit))
    return String("RMSE")


def _rest2_inputs(unit: Int) raises -> GbdtInputs:
    """Four numeric columns of `_rest_inputs`' numeric fixture, the target
    of the unit's loss (three classes for the multi-output losses); units 0,
    1 and 5 carry a held-out slice of the same construction, its target of
    the same rule."""
    var loss = _rest2_loss(unit)
    var multi = loss == String("MultiClass") or loss == String("MultiClassOneVsAll")
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 90 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 95) - Float32(0.5)))
        if multi:
            y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 0 or unit == 1 or unit == 5:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 100 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            var ev = inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r] + Float32(3.0) * (_unit01(r, 105) - Float32(0.5))
            if multi:
                inp.eval_y.append(Float32(0.0) if ev < Float32(-0.5) else (Float32(1.0) if ev < Float32(0.5) else Float32(2.0)))
            else:
                inp.eval_y.append(ev)
    return inp^


def _rest2_opts(unit: Int) raises -> GbdtOpts:
    """0 symmetric Quantile with an eval set (Iter, use_best_model, Gradient
    leaves); 1 MultiClass with an eval set (Iter); feature_fraction 0.5: 2
    symmetric MAE Exact, 3 MultiClassOneVsAll; the pointwise searcher with
    RMSE (L2, Bayesian at 0.5, Newton, boost_from_average): 4 without and 5
    with an eval set (Iter, use_best_model)."""
    var loss = _rest2_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    if unit == 0 or unit == 1 or unit == 5:
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    if unit == 0:
        o.leaf_method = "Gradient"
        o.leaf_iterations = 1
    elif unit == 2:
        o.leaf_method = "Exact"
        o.feature_fraction = 0.5
    elif unit == 3:
        o.feature_fraction = 0.5
    if unit == 4 or unit == 5:
        o.pointwise = True
        o.score_function = "L2"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 0.5
        o.boost_from_average = 1
        o.leaf_method = "Newton"
        o.leaf_iterations = 1
    return o^


def test_rest2_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-2: every host fit across the cores
    first, then one device graph at a time; the held-out curves too."""
    var host_texts = List[String](length=REST2_UNITS, fill=String(""))
    var host_tests = List[List[Float64]](length=REST2_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest2_opts(unit), _rest2_inputs(unit))
        p[unit] = outcome.text.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest2 host", REST2_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST2_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest2_opts(unit), _rest2_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest2 unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest2 unit " + String(unit) + ": held-out curve lengths differ")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest2 unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest2 device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest2 device: " + String(count) + " of " + String(REST2_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-rest-3 (2026-11-23): the pointwise searcher's arms, host
# text against device text at rate 0.1 ----
comptime REST3_UNITS = 8


def _rest3_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= REST3_UNITS:
        raise Error("gbdt_host_device_cat rest3: no unit " + String(unit))
    if unit == 0 or unit == 1 or unit == 4:
        return String("Logloss")
    if unit == 6:
        return String("QueryRMSE")
    if unit == 7:
        return String("YetiRank")
    return String("RMSE")


def _rest3_inputs(unit: Int) raises -> GbdtInputs:
    """Units 6-7 the ranking fixture; every other unit `_rest2_inputs`'
    numeric construction with a target of its loss (0/1 for Logloss);
    unit 4 carries hashed sample weights in [0.25, 4), unit 5 a held-out
    slice."""
    if unit == 6 or unit == 7:
        return _rank_inputs(0)
    var logloss = _rest3_loss(unit) == String("Logloss")
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 90 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 95) - Float32(0.5)))
        if logloss:
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 4:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 110))
    if unit == 5:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 100 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            inp.eval_y.append(inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                              + Float32(3.0) * (_unit01(r, 105) - Float32(0.5)))
    return inp^


def _rest3_opts(unit: Int) raises -> GbdtOpts:
    """The pointwise searcher throughout: 0 Logloss NewtonL2 Bernoulli
    (subsample 0.7, Newton 3); 1 Logloss Cosine Poisson with random_strength
    1 and Gradient leaves; 2 RMSE NewtonCosine, no bootstrap, random_strength
    1; 3 RMSE Cosine at feature_fraction 0.5 with random_strength 1; 4
    weighted Logloss NewtonCosine Bernoulli with random_strength 1; 5 RMSE
    Cosine Poisson with an eval set (Iter, use_best_model); 6 QueryRMSE
    Cosine and 7 YetiRank NewtonL2 Bernoulli, both at feature_fraction 0.5."""
    var loss = _rest3_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.pointwise = True
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    if unit <= 5:
        o.boost_from_average = 1
    if unit == 0:
        o.score_function = "NewtonL2"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.leaf_iterations = 3
    elif unit == 1:
        o.score_function = "Cosine"
        o.bootstrap = "Poisson"
        o.subsample = 0.66
        o.random_strength = 1.0
        o.leaf_method = "Gradient"
        o.leaf_iterations = 4
    elif unit == 2:
        o.score_function = "NewtonCosine"
        o.random_strength = 1.0
    elif unit == 3:
        o.score_function = "Cosine"
        o.random_strength = 1.0
        o.feature_fraction = 0.5
    elif unit == 4:
        o.score_function = "NewtonCosine"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.random_strength = 1.0
        o.leaf_iterations = 3
    elif unit == 5:
        o.score_function = "Cosine"
        o.bootstrap = "Poisson"
        o.subsample = 0.66
        o.random_strength = 1.0
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 6:
        o.score_function = "Cosine"
        o.feature_fraction = 0.5
    else:
        o.score_function = "NewtonL2"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.feature_fraction = 0.5
    return o^


def test_rest3_host_text_is_device_text() raises:
    """The units of lane gbdt-rest-3: every host fit across the cores first,
    then one device graph at a time; the held-out curves too."""
    var host_texts = List[String](length=REST3_UNITS, fill=String(""))
    var host_tests = List[List[Float64]](length=REST3_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest3_opts(unit), _rest3_inputs(unit))
        p[unit] = outcome.text.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest3 host", REST3_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST3_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest3_opts(unit), _rest3_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest3 unit " + String(unit) + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest3 unit " + String(unit) + ": held-out curve lengths differ")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest3 unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest3 device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest3 device: " + String(count) + " of " + String(REST3_UNITS)
                       + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-ordered-weights (2026-11-23): sample and class weights under
# Ordered boosting, host text against device text at rate 0.1 ----
comptime ORDW_UNITS = 8


def _ordw_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= ORDW_UNITS:
        raise Error("gbdt_host_device_cat ordered weights: no unit " + String(unit))
    if unit == 3 or unit == 6:
        return String("RMSE")
    if unit == 4:
        return String("MAE")
    if unit == 5:
        return String("CrossEntropy")
    return String("Logloss")


def _ordw_inputs(unit: Int) raises -> GbdtInputs:
    """Four numeric columns (unit 7: `_inputs`' CTR fixture), the target of
    the unit's loss (a 0/1 label for Logloss, a probability in [0, 1] for
    CrossEntropy), and hashed row weights on [0.25, 4) on every unit but 1
    (class weights alone); unit 6 zeroes every seventh weight and carries a
    held-out slice of the same construction."""
    var loss = _ordw_loss(unit)
    if unit == 7:
        var cat = _inputs(False)
        for r in range(cat.n):  # driver-loop: over the fixture's rows
            cat.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 130))
        return cat^
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 110 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 115) - Float32(0.5)))
        if loss == String("Logloss"):
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        elif loss == String("CrossEntropy"):
            y.append(_unit01(r, 116) * Float32(0.5) + (Float32(0.5) if v > Float32(0.0) else Float32(0.0)))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit != 1:
        for r in range(n):  # driver-loop: over the fixture's rows
            var w = Float32(0.25) + Float32(3.75) * _unit01(r, 120)
            if unit == 6 and r % 7 == 0:
                w = Float32(0.0)
            inp.weights.append(w)
    if unit == 6:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 125 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            inp.eval_y.append(inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                              + Float32(2.0) * (_unit01(r, 129) - Float32(0.5)))
    return inp^


def _ordw_opts(unit: Int) raises -> GbdtOpts:
    """Ordered boosting, every work-changing option explicit: 0 weighted
    Logloss (Cosine, no bootstrap); 1 Logloss with class weights [1, 2.5]
    (Bayesian at 1 with score noise 1); 2 Logloss with sample and class
    weights (NewtonCosine, Bernoulli 0.7); 3 weighted RMSE with
    boost_from_average (NewtonCosine, Bayesian); 4 weighted MAE with
    boost_from_average (the weighted median, Gradient leaves); 5
    CrossEntropy with sample and class weights; 6 weighted RMSE, zero
    weights, an eval set (Iter, use_best_model); 7 weighted Logloss over a
    CTR column (Poisson 0.66)."""
    var loss = _ordw_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.boosting_type = "Ordered"
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 1:
        o.class_weights = [1.0, 2.5]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 2:
        o.class_weights = [1.0, 2.5]
        o.score_function = "NewtonCosine"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 3:
        o.boost_from_average = 1
        o.score_function = "NewtonCosine"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    elif unit == 4:
        o.boost_from_average = 1
        o.leaf_method = "Gradient"
    elif unit == 5:
        o.class_weights = [2.0, 0.5]
    elif unit == 6:
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 7:
        o.cat_features = [0]
        o.bootstrap = "Poisson"
        o.subsample = 0.66
    return o^


def test_ordered_weights_host_text_is_device_text() raises:
    """The units of lane gbdt-ordered-weights: every host fit across the
    cores first, then one device graph at a time; the weighted learn curves
    and the held-out curve too."""
    var host_texts = List[String](length=ORDW_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=ORDW_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=ORDW_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_ordw_opts(unit), _ordw_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat ordered weights host", ORDW_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(ORDW_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_ordw_opts(unit), _ordw_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat ordered weights unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat ordered weights unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat ordered weights unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat ordered weights unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat ordered weights device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat ordered weights device: " + String(count) + " of "
                       + String(ORDW_UNITS) + " cases failed" + failed if count > 0 else ""))



# ---- lane gbdt-cpu-rest-4-pwl (2026-11-23): the rest of the pointwise
# searcher (the one-output losses, boost_from_average resolved, border
# types, detectors, one-hot and CTR columns), host text against device text
# at rate 0.1 ----
comptime REST4PWL_UNITS = 14


def _rest4pwl_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= REST4PWL_UNITS:
        raise Error("gbdt_host_device_cat rest4pwl: no unit " + String(unit))
    var names: List[String] = [
        "CrossEntropy", "MAE", "Quantile", "Poisson", "Tweedie", "Huber",
        "Logloss", "RMSE", "RMSE", "Logloss", "Lq", "Expectile", "MAPE",
        "LogLinQuantile",
    ]
    return names[unit]


def _rest4pwl_inputs(unit: Int) raises -> GbdtInputs:
    """Unit 8 `_inputs(True)` (its column 1 one-hot), unit 9 `_inputs(False)`
    (a CTR column and a one-hot one); every other unit four hashed numeric
    columns with a 0/1 target (the losses that read a probability or a
    non-negative count) or a real one; unit 1 carries hashed sample weights
    in [0.25, 4), unit 5 a held-out slice."""
    if unit == 8:
        return _inputs(True)
    if unit == 9:
        return _inputs(False)
    var loss = _rest4pwl_loss(unit)
    var binary = (
        loss == String("CrossEntropy") or loss == String("Poisson")
        or loss == String("Tweedie") or loss == String("Logloss")
        or loss == String("MAPE") or loss == String("LogLinQuantile")
    )
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 140 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 145) - Float32(0.5)))
        if binary:
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 1:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 150))
    if unit == 5:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 155 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            inp.eval_y.append(inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                              + Float32(3.0) * (_unit01(r, 159) - Float32(0.5)))
    return inp^


def _rest4pwl_opts(unit: Int) raises -> GbdtOpts:
    """The pointwise searcher throughout, every work-changing option
    explicit: 0 CrossEntropy Cosine Bayesian with boost_from_average; 1
    weighted MAE at its Exact default, boost_from_average unset (True); 2
    Quantile alpha 0.3 Exact under NewtonL2 and Bernoulli 0.7; 3 Poisson
    NewtonCosine, Poisson 0.66, random_strength 1, unset start (False); 4
    Tweedie 1.5 under L2; 5 Huber delta 1 with an eval set under IncToDec
    (p 0.01, wait 2) and use_best_model; 6 Logloss with class weights [1,
    2.5], unset start (False); 7 RMSE on Median borders; 8 RMSE with a
    one-hot column; 9 Logloss with a CTR and a one-hot column (Bayesian); 10
    Lq q 3; 11 Expectile alpha 0.3 (Bayesian); 12 MAPE at its Exact
    default; 13 LogLinQuantile with Gradient leaves."""
    var loss = _rest4pwl_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.pointwise = True
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 0:
        o.boost_from_average = 1
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.leaf_iterations = 2
    elif unit == 1:
        o.boost_from_average = -1
        o.score_function = "L2"
        o.leaf_method = ""
        o.leaf_iterations = -1
    elif unit == 2:
        o.boost_from_average = 1
        o.loss_alpha = 0.3
        o.score_function = "NewtonL2"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.leaf_method = "Exact"
        o.leaf_iterations = -1
    elif unit == 3:
        o.boost_from_average = -1
        o.score_function = "NewtonCosine"
        o.bootstrap = "Poisson"
        o.subsample = 0.66
        o.random_strength = 1.0
        o.leaf_iterations = 3
    elif unit == 4:
        o.score_function = "L2"
        o.loss_variance_power = 1.5
    elif unit == 5:
        o.loss_delta = 1.0
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "IncToDec"
        o.od_pvalue = 0.01
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 6:
        o.boost_from_average = -1
        o.class_weights = [1.0, 2.5]
        o.leaf_iterations = 3
    elif unit == 7:
        o.boost_from_average = 1
        o.border_type = "Median"
    elif unit == 8:
        o.boost_from_average = 1
        o.cat_features = [1]
    elif unit == 9:
        o.cat_features = [0, 1]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.leaf_iterations = 3
    elif unit == 10:
        o.loss_q = 3.0
        o.score_function = "L2"
    elif unit == 11:
        o.loss_alpha = 0.3
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 0.5
    elif unit == 12:
        o.boost_from_average = 1
        o.leaf_method = ""
        o.leaf_iterations = -1
    else:
        o.leaf_method = "Gradient"
        o.leaf_iterations = 2
    return o^


def test_rest4pwl_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-pwl: every host fit across the
    cores first, then one device graph at a time; the learn curves and the
    held-out curve too."""
    var host_texts = List[String](length=REST4PWL_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4PWL_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4PWL_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4pwl_opts(unit), _rest4pwl_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest4pwl host", REST4PWL_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4PWL_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4pwl_opts(unit), _rest4pwl_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest4pwl unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest4pwl unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest4pwl unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest4pwl unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest4pwl device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest4pwl device: " + String(count) + " of "
                       + String(REST4PWL_UNITS) + " cases failed" + failed if count > 0 else ""))

# ---- lane gbdt-cpu-rest-4-ns (2026-11-23): the Depthwise / Lossguide
# combinations the host refused by name, host text against device text at
# rate 0.1 ----
comptime REST4NS_UNITS = 10


def _rest4ns_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= REST4NS_UNITS:
        raise Error("gbdt_host_device_cat rest4ns: no unit " + String(unit))
    if unit == 4 or unit == 6:
        return String("RMSE")
    if unit == 8 or unit == 9:
        return String("CrossEntropy")
    return String("Logloss")


def _rest4ns_inputs(unit: Int) raises -> GbdtInputs:
    """`_rest3_inputs`' numeric construction with a target of the unit's
    loss (0/1 for Logloss and CrossEntropy); unit 9 carries hashed sample
    weights in [0.25, 4), unit 7 a held-out slice with a 0/1 target."""
    var binary = _rest4ns_loss(unit) != String("RMSE")
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 120 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 125) - Float32(0.5)))
        if binary:
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 9:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 130))
    if unit == 7:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 135 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            var ev = (inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                      + Float32(1.5) * (_unit01(r, 140) - Float32(0.5)))
            inp.eval_y.append(Float32(1.0) if ev > Float32(0.0) else Float32(0.0))
    return inp^


def _rest4ns_opts(unit: Int) raises -> GbdtOpts:
    """0-2 Depthwise Logloss L2, NewtonL2, NewtonCosine; 3 Lossguide Logloss
    L2 (max_leaves 16); 4 Depthwise RMSE NewtonCosine with min_split_gain
    0.01, min_child_hessian 1 and min_data_in_leaf 8; 5 Depthwise Logloss
    Cosine with Gradient leaves, Poisson (0.7) and random_strength 1; 6
    Lossguide RMSE NewtonL2, Gradient leaves at 3 iterations, Bernoulli
    (0.7); 7 Depthwise Logloss Cosine boost_from_average with an eval set
    (Iter, use_best_model); 8 Lossguide CrossEntropy NewtonL2
    boost_from_average (the Newton planes of a pointwise loss); 9 weighted
    Depthwise CrossEntropy Cosine with class weights [1, 3]."""
    var loss = _rest4ns_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Newton"
    o.grow_policy = "Depthwise"
    o.score_function = "Cosine"
    if unit == 0:
        o.score_function = "L2"
    elif unit == 1:
        o.score_function = "NewtonL2"
    elif unit == 2:
        o.score_function = "NewtonCosine"
    elif unit == 3:
        o.grow_policy = "Lossguide"
        o.max_leaves = 16
        o.score_function = "L2"
    elif unit == 4:
        o.score_function = "NewtonCosine"
        o.min_split_gain = 0.01
        o.min_child_hessian = 1.0
        o.min_data_in_leaf = 8
    elif unit == 5:
        o.leaf_method = "Gradient"
        o.bootstrap = "Poisson"
        o.subsample = 0.7
        o.random_strength = 1.0
    elif unit == 6:
        o.grow_policy = "Lossguide"
        o.max_leaves = 16
        o.score_function = "NewtonL2"
        o.leaf_method = "Gradient"
        o.leaf_iterations = 3
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 7:
        o.boost_from_average = 1
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 8:
        o.grow_policy = "Lossguide"
        o.max_leaves = 16
        o.score_function = "NewtonL2"
        o.boost_from_average = 1
    else:
        o.class_weights = [1.0, 3.0]
    return o^


def test_rest4ns_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-ns: every host fit across the cores
    first, then one device graph at a time; the learn and held-out curves
    too."""
    var host_texts = List[String](length=REST4NS_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4NS_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4NS_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4ns_opts(unit), _rest4ns_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest4ns host", REST4NS_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4NS_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4ns_opts(unit), _rest4ns_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest4ns unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest4ns unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest4ns unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest4ns unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest4ns device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest4ns device: " + String(count) + " of "
                       + String(REST4NS_UNITS) + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-cpu-rest-4-sym (2026-11-23): the greedy SymmetricTree
# scores, leaves and starts and the Ordered boost_from_average the host
# refused by name, host text against device text at rate 0.1 ----
comptime REST4SYM_UNITS = 12


def _rest4sym_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= REST4SYM_UNITS:
        raise Error("gbdt_host_device_cat rest4sym: no unit " + String(unit))
    if unit == 3 or unit == 4:
        return String("RMSE")
    if unit == 6:
        return String("MAE")
    if unit == 7 or unit == 11:
        return String("CrossEntropy")
    if unit == 8:
        return String("MultiClass")
    return String("Logloss")


def _rest4sym_inputs(unit: Int) raises -> GbdtInputs:
    """Four numeric columns (unit 9: `_inputs`' CTR and one-hot fixture) and
    the target of the unit's loss: a 0/1 label for Logloss, a probability in
    [0, 1] for CrossEntropy, three class codes for MultiClass, the value
    otherwise. Unit 2 carries hashed row weights on [0.25, 4), unit 4 a
    held-out slice of the same construction."""
    var loss = _rest4sym_loss(unit)
    if unit == 9:
        return _inputs(False)
    var n = REST_ROWS
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 140 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[r] - Float32(0.5) * x[n + r] + Float32(0.25) * x[2 * n + r] * x[3 * n + r]
                 + Float32(0.4) * (_unit01(r, 145) - Float32(0.5)))
        if loss == String("Logloss"):
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(0.0))
        elif loss == String("CrossEntropy"):
            y.append(_unit01(r, 146) * Float32(0.5) + (Float32(0.5) if v > Float32(0.0) else Float32(0.0)))
        elif loss == String("MultiClass"):
            y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 2:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 150))
    if unit == 4:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 155 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            inp.eval_y.append(inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r]
                              + Float32(2.0) * (_unit01(r, 159) - Float32(0.5)))
    return inp^


def _rest4sym_opts(unit: Int) raises -> GbdtOpts:
    """The greedy searcher (units 0-9) and Ordered boosting (10-11), every
    work-changing option explicit: 0 Logloss L2, Bayesian at 1 (no
    score noise: L2 refuses it); 1 Logloss NewtonL2,
    Bernoulli 0.7; 2 weighted Logloss NewtonCosine with random_strength 1;
    3 RMSE L2, Poisson 0.66, Newton leaves at three iterations,
    boost_from_average; 4 RMSE NewtonCosine with Gradient leaves and an eval
    set (Iter, use_best_model); 5 Logloss Cosine, Gradient leaves at four
    iterations, boost_from_average; 6 MAE L2 (Exact leaves) with class
    weights [1, 2]; 7 CrossEntropy NewtonL2 with boost_from_average; 8
    MultiClass L2; 9 Logloss L2 over a CTR and a one-hot column
    (`cat_features=[0, 1]`) with boost_from_average; 10 Ordered Logloss with boost_from_average; 11
    Ordered CrossEntropy NewtonCosine with boost_from_average."""
    var loss = _rest4sym_loss(unit)
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 0:
        # lane gbdt-units-8: no score noise under L2 (refused on both
        # columns since 2026-08-21: the L2 calcer has no noise term); unit 2
        # carries the noise under NewtonCosine
        o.score_function = "L2"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    elif unit == 1:
        o.score_function = "NewtonL2"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 2:
        o.score_function = "NewtonCosine"
        o.random_strength = 1.0
    elif unit == 3:
        o.score_function = "L2"
        o.bootstrap = "Poisson"
        o.subsample = 0.66
        o.leaf_method = "Newton"
        o.leaf_iterations = 3
        o.boost_from_average = 1
    elif unit == 4:
        o.score_function = "NewtonCosine"
        o.leaf_method = "Gradient"
        o.n_estimators = 30
        o.learning_rate = 1.0
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 5:
        o.leaf_method = "Gradient"
        o.leaf_iterations = 4
        o.boost_from_average = 1
    elif unit == 6:
        o.score_function = "L2"
        o.leaf_method = "Exact"
        o.class_weights = [1.0, 2.0]
    elif unit == 7:
        o.score_function = "NewtonL2"
        o.boost_from_average = 1
    elif unit == 8:
        o.score_function = "L2"
    elif unit == 9:
        o.score_function = "L2"
        o.cat_features = [0, 1]
        o.boost_from_average = 1
    elif unit == 10:
        o.boosting_type = "Ordered"
        o.boost_from_average = 1
    else:
        o.boosting_type = "Ordered"
        o.score_function = "NewtonCosine"
        o.boost_from_average = 1
    return o^


def test_rest4sym_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-sym: every host fit across the
    cores first, then one device graph at a time; the learn curves and the
    held-out curve too."""
    var host_texts = List[String](length=REST4SYM_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4SYM_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4SYM_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4sym_opts(unit), _rest4sym_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest4sym host", REST4SYM_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4SYM_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4sym_opts(unit), _rest4sym_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest4sym unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest4sym unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest4sym unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest4sym unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest4sym device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest4sym device: " + String(count) + " of "
                       + String(REST4SYM_UNITS) + " cases failed" + failed if count > 0 else ""))



# ---- lane gbdt-cpu-rest-4-cat (2026-11-23): categorical and one-hot columns
# on the SymmetricTree pointwise losses and the multiclass family, which the
# host refused by name before (gbdt_oracle_losses.mojo and
# gbdt_oracle_multiclass.mojo through gbdt_oracle_ctr.mojo's prelude: every
# permutation, the tree CTRs at max_ctr_complexity 2) ----

comptime REST4CAT_UNITS = 10


def _rest4cat_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= REST4CAT_UNITS:
        raise Error("gbdt_host_device_cat rest-4 cat: no unit " + String(unit))
    if unit == 0 or unit == 3 or unit == 9:
        return String("Quantile")
    if unit == 1:
        return String("MAE")
    if unit == 2:
        return String("CrossEntropy")
    if unit == 4 or unit == 5 or unit == 8:
        return String("MultiClass")
    return String("MultiClassOneVsAll")


def _rest4cat_inputs(unit: Int) raises -> GbdtInputs:
    """`_inputs`' four columns (0: a CTR column of 40 categories, 1: a
    one-hot column of two, 2 and 3 numeric) and a fifth of four codes (a
    plain one_hot_features column); the target of the unit's loss (the
    regression value, a probability in [0, 1] for CrossEntropy, three
    classes off the value for the multiclass losses); hashed row weights
    on [0.25, 4) on units 1, 7 and 9; the learn rows again as the held-out
    pool on units 3 and 6."""
    var loss = _rest4cat_loss(unit)
    var base = _inputs(True)
    var n = base.n
    var x = base.x.copy()
    for r in range(n):  # driver-loop: over the fixture's rows (fixture construction, once per unit)
        x.append(Float32(Int(_unit01(r, 140) * Float32(4.0))))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = base.y[r]
        if loss == String("CrossEntropy"):
            y.append(_unit01(r, 141) * Float32(0.5) + (Float32(0.5) if v > Float32(0.5) else Float32(0.0)))
        elif loss == String("MultiClass") or loss == String("MultiClassOneVsAll"):
            y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
        else:
            y.append(v)
    var inp = GbdtInputs(x^, n, 5, y^)
    if unit == 1 or unit == 7 or unit == 9:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 142))
    if unit == 3 or unit == 6:
        inp.eval_x = inp.x.copy()
        inp.eval_y = inp.y.copy()
    return inp^


def _rest4cat_opts(unit: Int) raises -> GbdtOpts:
    """SymmetricTree at rate 0.1, every work-changing option explicit:
    0 Quantile over the CTR, one-hot and one_hot_features columns; 1 MAE
    (Exact leaves) weighted over the CTR column; 2 CrossEntropy with
    feature combinations at the Bayesian bootstrap and score noise; 3
    Quantile with feature combinations and an eval set (Iter); 4
    MultiClass over all three; 5 MultiClass with feature combinations at
    the Bayesian bootstrap and score noise; 6 MultiClassOneVsAll with an
    eval set (Iter); 7 MultiClassOneVsAll weighted under Bernoulli; 8
    MultiClass with class weights; 9 Quantile weighted under Bernoulli."""
    var o = GbdtOpts(_rest4cat_loss(unit), 10, 4)
    o.learning_rate = 0.1
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.cat_features = [0]
    if o.loss == String("Quantile"):
        o.leaf_method = "Gradient"
        o.leaf_iterations = 1
    if unit == 0 or unit == 4:
        o.cat_features = [0, 1]
        o.one_hot_features = [4]
    elif unit == 2 or unit == 5:
        o.max_ctr_complexity = 2
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 3:
        o.max_ctr_complexity = 2
        o.od_type = "Iter"
        o.od_wait = 2
    elif unit == 6:
        o.od_type = "Iter"
        o.od_wait = 2
    elif unit == 7 or unit == 9:
        o.cat_features = [0, 1]
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 8:
        o.class_weights = [1.0, 2.0, 0.5]
    return o^


def test_rest4cat_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-cat: every host fit across the
    cores first, then one device graph at a time; the learn curves and the
    held-out curves too."""
    var host_texts = List[String](length=REST4CAT_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4CAT_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4CAT_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4cat_opts(unit), _rest4cat_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest-4 cat host", REST4CAT_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4CAT_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4cat_opts(unit), _rest4cat_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest-4 cat unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest-4 cat unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest-4 cat unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest-4 cat unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest-4 cat device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest-4 cat device: " + String(count) + " of "
                       + String(REST4CAT_UNITS) + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-cpu-rest-4-cat-ns (2026-11-23): Depthwise and Lossguide over
# CTR and one-hot columns, Plain boosting, host text against device text at
# rate 0.1 ----
comptime NSC_UNITS = 8


def _nsc_loss(unit: Int) raises -> String:
    if unit < 0 or unit >= NSC_UNITS:
        raise Error("gbdt_host_device_cat cat non-symmetric: no unit " + String(unit))
    if unit == 2:
        return String("RMSE")
    if unit == 4:
        return String("Quantile")
    if unit == 5:
        return String("CrossEntropy")
    if unit == 6:
        return String("MAE")
    return String("Logloss")


def _nsc_inputs(unit: Int) raises -> GbdtInputs:
    """`_inputs`' fixture (column 0 a 40-category CTR column, column 1 a
    two-category column, columns 2 and 3 numeric) with the unit's target
    (a 0/1 label for Logloss, a probability in [0, 1] for CrossEntropy, the
    regression value otherwise); hashed row weights on [0.25, 4) on units 2
    and 6; units 4 and 7 carry the learn rows again as the held-out set."""
    var loss = _nsc_loss(unit)
    var reg = _inputs(True)
    var inp = _inputs(loss == String("Logloss") or loss == String("CrossEntropy"))
    if loss == String("CrossEntropy"):
        for r in range(inp.n):  # driver-loop: over the fixture's rows
            inp.y[r] = _unit01(r, 140) * Float32(0.5) + Float32(0.5) * inp.y[r]
    elif loss != String("Logloss"):
        inp.y = reg.y.copy()
    if unit == 2 or unit == 6:
        for r in range(inp.n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 141))
    if unit == 4 or unit == 7:
        inp.eval_x = inp.x.copy()
        inp.eval_y = inp.y.copy()
    return inp^


def _nsc_opts(unit: Int) raises -> GbdtOpts:
    """Plain boosting under Depthwise (depth 4) or Lossguide (max_leaves 12,
    depth 6), every work-changing option explicit: 0 Depthwise Logloss over
    the CTR column (Cosine, no bootstrap); 1 Depthwise Logloss over the CTR
    and one-hot columns (Bayesian at 1 with score noise 1); 2 Lossguide
    weighted RMSE over both with boost_from_average (NewtonL2); 3 Lossguide
    Logloss over the one-hot column alone (NewtonCosine, Bernoulli 0.7); 4
    Depthwise Quantile over the CTR column with an eval set (Iter,
    use_best_model) and boost_from_average; 5 Lossguide CrossEntropy over
    the CTR column with column 1 in one_hot_features; 6 Depthwise weighted
    MAE over both with boost_from_average; 7 Lossguide Logloss with class
    weights over the CTR column and an eval set (Iter)."""
    var loss = _nsc_loss(unit)
    var depthwise = unit == 0 or unit == 1 or unit == 4 or unit == 6
    var o = GbdtOpts(loss, REST_TREES, 4 if depthwise else 6)
    o.grow_policy = "Depthwise" if depthwise else "Lossguide"
    if not depthwise:
        o.max_leaves = 12
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_iterations = 1
    o.boost_from_average = 0
    o.cat_features = [0]
    if unit == 1:
        o.cat_features = [0, 1]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 2:
        o.cat_features = [0, 1]
        o.score_function = "NewtonL2"
        o.boost_from_average = 1
    elif unit == 3:
        o.cat_features = [1]
        o.score_function = "NewtonCosine"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
    elif unit == 4:
        o.boost_from_average = 1
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
    elif unit == 5:
        o.one_hot_features = [1]
    elif unit == 6:
        o.cat_features = [0, 1]
        o.boost_from_average = 1
    elif unit == 7:
        o.class_weights = [1.0, 2.0]
        o.od_type = "Iter"
        o.od_wait = 2
    return o^


def test_rest4cat_ns_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-cat-ns: every host fit across the
    cores first, then one device graph at a time; the model text, the learn
    curve and the held-out curve compared."""
    var host_texts = List[String](length=NSC_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=NSC_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=NSC_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_nsc_opts(unit), _nsc_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat cat non-symmetric host", NSC_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(NSC_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_nsc_opts(unit), _nsc_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat cat non-symmetric unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat cat non-symmetric unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat cat non-symmetric unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat cat non-symmetric unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat cat non-symmetric device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat cat non-symmetric device: " + String(count) + " of "
                       + String(NSC_UNITS) + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-cpu-rest-4-tail (2026-11-23): the multi-output losses' leaf
# walk under Newton past one iteration and under Gradient (the host restated
# one Newton step before), Lossguide past depth 16 and border_count 255,
# and `train`'s two limits (`check_tree_limits`) refused in the same words
# on both columns ----

comptime REST4TAIL_UNITS = 8


def _rest4tail_inputs(unit: Int) raises -> GbdtInputs:
    """Units 0-5: `_rest4sym_inputs`' three-class fixture (unit 2 with
    hashed row weights on [0.25, 4), unit 4 with a held-out slice of class
    codes); units 6-7: its Logloss fixture."""
    if unit < 0 or unit >= REST4TAIL_UNITS:
        raise Error("gbdt_host_device_cat rest4tail: no unit " + String(unit))
    if unit >= 6:
        return _rest4sym_inputs(0)
    var inp = _rest4sym_inputs(8)
    var n = inp.n
    if unit == 2:
        for r in range(n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 170))
    if unit == 4:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 175 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            var v = inp.eval_x[r] - Float32(0.5) * inp.eval_x[ne + r] + Float32(0.4) * (_unit01(r, 179) - Float32(0.5))
            inp.eval_y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
    return inp^


def _rest4tail_opts(unit: Int) raises -> GbdtOpts:
    """Every work-changing option explicit, SymmetricTree Cosine at rate
    0.1 unless named: 0 MultiClass Newton at three iterations; 1 MultiClass
    Gradient at its default count (10); 2 weighted MultiClass Gradient at
    two iterations, Bayesian at 1; 3 MultiClassOneVsAll Gradient at its
    default (10); 4 MultiClassOneVsAll Newton at two iterations with an eval
    set (Iter, use_best_model); 5 MultiClass Gradient at three iterations
    with class weights [1, 2, 0.5] and L2; 6 Lossguide Logloss at max_depth
    20, 16 leaves; 7 Logloss at border_count 255."""
    if unit < 0 or unit >= REST4TAIL_UNITS:
        raise Error("gbdt_host_device_cat rest4tail: no unit " + String(unit))
    var loss = String("Logloss")
    if unit <= 2 or unit == 5:
        loss = String("MultiClass")
    elif unit <= 4:
        loss = String("MultiClassOneVsAll")
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 0:
        o.leaf_iterations = 3
    elif unit == 1 or unit == 3:
        o.leaf_method = "Gradient"
        o.leaf_iterations = -1
    elif unit == 2:
        o.leaf_method = "Gradient"
        o.leaf_iterations = 2
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    elif unit == 4:
        o.leaf_iterations = 2
        o.n_estimators = 30
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 5:
        o.leaf_method = "Gradient"
        o.leaf_iterations = 3
        o.score_function = "L2"
        o.class_weights = [1.0, 2.0, 0.5]
    elif unit == 6:
        o.grow_policy = "Lossguide"
        o.max_depth = 20
        o.max_leaves = 16
    else:
        o.border_count = 255
    return o^


def _rest4tail_refusal(which: Int) raises -> GbdtOpts:
    """The limits both columns refuse: 0 border_count 256, 1 border_count
    0, 2 SymmetricTree max_depth 17, 3 Depthwise max_depth 17."""
    var o = _rest4tail_opts(7)
    if which == 0:
        o.border_count = 256
    elif which == 1:
        o.border_count = 0
    else:
        o.border_count = 128
        o.max_depth = 17
        if which == 3:
            o.grow_policy = "Depthwise"
    return o^


def test_rest4tail_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-tail: every host fit across the
    cores first, then one device graph at a time; the learn curves and the
    held-out curve too; then the four limits, which both columns must
    refuse in `check_tree_limits`' words."""
    var host_texts = List[String](length=REST4TAIL_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4TAIL_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4TAIL_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4tail_opts(unit), _rest4tail_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest4tail host", REST4TAIL_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4TAIL_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4tail_opts(unit), _rest4tail_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest4tail unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest4tail unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest4tail unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest4tail unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest4tail device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    # the limits: both columns refuse, in the same words
    var needles: List[String] = [
        "border_count must be in 1..255", "border_count must be in 1..255",
        "Maximum tree depth is 16", "Maximum tree depth is 16",
    ]
    for which in range(4):  # small-loop(the four limit cases)
        var host_said = String("")
        var device_said = String("")
        try:
            _ = fit[_HostFit](_rest4tail_refusal(which), _rest4tail_inputs(7))
        except error:
            host_said = String(error)
        try:
            _ = fit[_DeviceFit](_rest4tail_refusal(which), _rest4tail_inputs(7))
        except error:
            device_said = String(error)
        # the FULL text, the same on both columns (lane gbdt-pw-multiclass)
        if not (needles[which] in host_said) or host_said != device_said:
            count += 1
            failed += ("\n      gbdt_host_device_cat rest4tail limit " + String(which) + ": host '"
                       + host_said + "', device '" + device_said + "'")
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest4tail device: " + String(count) + " of "
                       + String(REST4TAIL_UNITS + 4) + " cases failed" + failed if count > 0 else ""))



# ---- lane gbdt-cpu-rest-4-simple (2026-11-23): `leaf_estimation_method=
# 'Simple'` (the greedy SymmetricTree searcher's own leaves, `need_estimation`
# False: the learn cursor only, no estimation task) host text against device
# text at rate 0.1, and the admission both columns call
# (`simple_leaves_check`, `simple_leaf_iterations_check`) refusing in the same
# words ----

comptime REST4SIMPLE_UNITS = 13


def _rest4simple_inputs(unit: Int) raises -> GbdtInputs:
    """0, 5: `_rest4sym_inputs`' Logloss and CrossEntropy fixtures; 1, 4:
    its value target; 2: its weighted Logloss fixture; 3: its value target
    with a held-out slice; 6: the weighted value target; 7, 12: `_inputs`'
    CTR and one-hot fixture (0/1 label); 8: the same with the value target;
    9: `_rest4cat_inputs`' Quantile fixture (CTR, one-hot and a plain
    one_hot_features column); 10, 11: `_rank_inputs`' graded queries."""
    if unit < 0 or unit >= REST4SIMPLE_UNITS:
        raise Error("gbdt_host_device_cat rest4simple: no unit " + String(unit))
    if unit == 0:
        return _rest4sym_inputs(0)
    if unit == 1 or unit == 4:
        return _rest4sym_inputs(3)
    if unit == 2:
        return _rest4sym_inputs(2)
    if unit == 3:
        return _rest4sym_inputs(4)
    if unit == 5:
        return _rest4sym_inputs(7)
    if unit == 6:
        var inp = _rest4sym_inputs(3)
        for r in range(inp.n):  # driver-loop: over the fixture's rows
            inp.weights.append(Float32(0.25) + Float32(3.75) * _unit01(r, 190))
        return inp^
    if unit == 7 or unit == 12:
        return _inputs(False)
    if unit == 8:
        return _inputs(True)
    if unit == 9:
        return _rest4cat_inputs(0)
    return _rank_inputs(0)


def _rest4simple_opts(unit: Int) raises -> GbdtOpts:
    """SymmetricTree, Simple leaves at one iteration, rate 0.1, no
    boost_from_average, every work-changing option explicit: 0 Logloss
    Cosine; 1 RMSE NewtonCosine under Bayesian (temperature 1) with score
    noise 1; 2 weighted Logloss L2 under Bernoulli 0.7 at the unset iteration
    count; 3 RMSE with an eval set (Iter, use_best_model, 30 trees); 4
    Quantile Cosine; 5 CrossEntropy NewtonCosine; 6 weighted MAE; 7 Logloss
    over the CTR and one-hot columns (four permutations); 8 RMSE with
    feature combinations (max_ctr_complexity 2); 9 Quantile over CTR,
    one-hot and one_hot_features columns; 10 greedy QueryRMSE; 11 greedy
    PairLogit; 12 Logloss with a one_hot_features column only."""
    if unit < 0 or unit >= REST4SIMPLE_UNITS:
        raise Error("gbdt_host_device_cat rest4simple: no unit " + String(unit))
    var loss = String("Logloss")
    if unit == 1 or unit == 3 or unit == 8:
        loss = String("RMSE")
    elif unit == 4 or unit == 9:
        loss = String("Quantile")
    elif unit == 5:
        loss = String("CrossEntropy")
    elif unit == 6:
        loss = String("MAE")
    elif unit == 10:
        loss = String("QueryRMSE")
    elif unit == 11:
        loss = String("PairLogit")
    var o = GbdtOpts(loss, REST_TREES, 4)
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Simple"
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 1:
        # lane gbdt-units-8: the noise under NewtonCosine (NewtonL2 refuses
        # random_strength > 0 on both columns: the L2 calcer has no noise term)
        o.score_function = "NewtonCosine"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.random_strength = 1.0
    elif unit == 2:
        o.score_function = "L2"
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.leaf_iterations = -1
    elif unit == 3:
        o.n_estimators = 30
        o.od_type = "Iter"
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 5:
        o.score_function = "NewtonCosine"
    elif unit == 7:
        o.cat_features = [0, 1]
    elif unit == 8:
        o.cat_features = [0]
        o.max_ctr_complexity = 2
    elif unit == 9:
        o.cat_features = [0, 1]
        o.one_hot_features = [4]
    elif unit == 12:
        o.one_hot_features = [1]
    return o^


comptime REST4SIMPLE_REFUSALS = 7


def _rest4simple_refusal(which: Int) raises -> GbdtOpts:
    """What both columns refuse before any tree: 0 MultiClass, 1 Depthwise
    Logloss, 2 Ordered RMSE, 3 the pointwise searcher on Logloss, 4 Logloss
    at three iterations, 5 greedy YetiRank (its own words), 6 Depthwise with
    the pointwise searcher (the public fit's search-option check refuses it
    first, on both columns; lane gbdt-pw-multiclass / gbdt-units-11)."""
    var o = _rest4simple_opts(0)
    if which == 0:
        o.loss = String("MultiClass")
    elif which == 1:
        o.grow_policy = "Depthwise"
    elif which == 2:
        o.loss = String("RMSE")
        o.boosting_type = "Ordered"
    elif which == 3:
        o.pointwise = True
    elif which == 4:
        o.leaf_iterations = 3
    elif which == 5:
        o.loss = String("YetiRank")
    else:
        o.grow_policy = "Depthwise"
        o.pointwise = True
    return o^


def _rest4simple_refusal_inputs(which: Int) raises -> GbdtInputs:
    if which == 0:
        return _rest4sym_inputs(8)
    if which == 2:
        return _rest4sym_inputs(3)
    if which == 5:
        return _rank_inputs(0)
    return _rest4sym_inputs(0)


def test_rest4simple_host_text_is_device_text() raises:
    """The units of lane gbdt-cpu-rest-4-simple: every host fit across the
    cores first, then one device graph at a time; the learn curves and the
    held-out curve too; then the six refusals, which both columns must raise
    in the same words."""
    var host_texts = List[String](length=REST4SIMPLE_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=REST4SIMPLE_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=REST4SIMPLE_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_rest4simple_opts(unit), _rest4simple_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat rest4simple host", REST4SIMPLE_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(REST4SIMPLE_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_rest4simple_opts(unit), _rest4simple_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat rest4simple unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat rest4simple unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat rest4simple unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat rest4simple unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat rest4simple device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    var needles: List[String] = [
        "the multi-output losses",
        "grow_policy Depthwise / Lossguide searches the structure only",
        "boosting_type='Ordered' searches the structure only",
        "use_pointwise_searcher searches the structure only",
        "can't be greater, than 1 for Simple",
        "changing the leaf_estimation_method parameter is prohibited",
        # the public fit's search-option check refuses it first, on both
        # columns, before `pointwise_policy_check` (lane gbdt-units-11)
        "use_pointwise_searcher=True is an OBLIVIOUS searcher; grow_policy='Depthwise'",
    ]
    for which in range(REST4SIMPLE_REFUSALS):  # small-loop(the seven refusals)
        var host_said = String("")
        var device_said = String("")
        try:
            _ = fit[_HostFit](_rest4simple_refusal(which), _rest4simple_refusal_inputs(which))
        except error:
            host_said = String(error)
        try:
            _ = fit[_DeviceFit](_rest4simple_refusal(which), _rest4simple_refusal_inputs(which))
        except error:
            device_said = String(error)
        # the FULL text, the same on both columns (lane gbdt-pw-multiclass)
        if not (needles[which] in host_said) or host_said != device_said:
            count += 1
            failed += ("\n      gbdt_host_device_cat rest4simple refusal " + String(which) + ": host '"
                       + host_said + "', device '" + device_said + "'")
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat rest4simple device: " + String(count) + " of "
                       + String(REST4SIMPLE_UNITS + REST4SIMPLE_REFUSALS) + " cases failed" + failed if count > 0 else ""))


# ---- lane gbdt-pw-multiclass (2026-11-23): MultiClass, MultiClassOneVsAll
# and MultiRMSE on the pointwise searcher, every approx dimension's score summed (the
# dimensions on the searcher's fold axis), host text against device text at
# rate 0.1 ----

comptime PWMC_UNITS = 10


def _pwmc_inputs(unit: Int) raises -> GbdtInputs:
    """Units 0-3, 5 and 7: four hashed numeric columns, the label a 3-class
    cut of a linear score (unit 6: a 4-class cut); unit 4 `_inputs(False)`
    (a CTR and a one-hot column, two classes: MultiClass at one approx
    dimension, the pinned class); unit 3 carries a held-out slice. Every
    third row of units 0-3 is class 0 whatever its columns say, so the
    first class's gradient is blind to the deciding columns."""
    if unit < 0 or unit >= PWMC_UNITS:
        raise Error("gbdt_host_device_cat pwmc: no unit " + String(unit))
    if unit == 4:
        return _inputs(False)
    if unit >= 8:
        # MultiRMSE: four hashed columns, `dims` dim-major real target planes
        # (unit 8 two, unit 9 three), each its own mix of the columns
        var nr = REST_ROWS
        var dims = 2 if unit == 8 else 3
        var xr = List[Float32](capacity=4 * nr)
        for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
            for r in range(nr):  # driver-loop: over the fixture's rows
                xr.append(_unit01(r, 190 + j) * Float32(4.0) - Float32(2.0))
        var yr = List[Float32](capacity=dims * nr)
        for d in range(dims):  # driver-loop: over the target's dimensions
            for r in range(nr):  # driver-loop: over the fixture's rows
                var c = Float32(d + 1)
                yr.append(xr[((d + 1) % 4) * nr + r] - Float32(0.5) * c * xr[(d % 4) * nr + r]
                          + Float32(0.3) * (_unit01(r, 195 + d) - Float32(0.5)))
        return GbdtInputs(xr^, nr, 4, yr^)
    var n = REST_ROWS
    var k = 4 if unit == 6 else 3
    var x = List[Float32](capacity=4 * n)
    for j in range(4):  # driver-loop: over the fixture's columns (fixture construction, once per unit)
        for r in range(n):  # driver-loop: over the fixture's rows
            x.append(_unit01(r, 170 + j) * Float32(4.0) - Float32(2.0))
    var y = List[Float32](capacity=n)
    for r in range(n):  # driver-loop: over the fixture's rows
        var v = (x[n + r] - Float32(0.5) * x[2 * n + r] + Float32(0.25) * x[3 * n + r]
                 + Float32(0.3) * (_unit01(r, 175) - Float32(0.5)))
        if unit <= 3 and r % 3 == 0:
            y.append(Float32(0.0))
        elif k == 4:
            y.append(Float32(0.0) if v < Float32(-1.0) else (
                Float32(1.0) if v < Float32(0.0) else (Float32(2.0) if v < Float32(1.0) else Float32(3.0))))
        elif unit <= 3:
            y.append(Float32(1.0) if v > Float32(0.0) else Float32(2.0))
        else:
            y.append(Float32(0.0) if v < Float32(-0.5) else (Float32(1.0) if v < Float32(0.5) else Float32(2.0)))
    var inp = GbdtInputs(x^, n, 4, y^)
    if unit == 3:
        var ne = n // 2
        for j in range(4):  # driver-loop: over the held-out columns
            for r in range(ne):  # driver-loop: over the held-out rows
                inp.eval_x.append(_unit01(r, 180 + j) * Float32(4.0) - Float32(2.0))
        for r in range(ne):  # driver-loop: over the held-out rows
            var ev = inp.eval_x[ne + r] - Float32(0.5) * inp.eval_x[2 * ne + r]
            inp.eval_y.append(Float32(0.0) if r % 3 == 0 else (Float32(1.0) if ev > Float32(0.0) else Float32(2.0)))
    return inp^


def _pwmc_opts(unit: Int) raises -> GbdtOpts:
    """The pointwise searcher throughout, every work-changing option
    explicit, rate 0.1: 0 MultiClass Cosine, no bootstrap; 1 MultiClass L2
    Bayesian; 2 MultiClassOneVsAll Cosine, Bernoulli 0.7, random_strength 1
    (the multi-output score-noise deviation); 3 MultiClass with class
    weights [1, 2, 0.5], Gradient leaves at 2 iterations and an eval set
    under IncToDec with use_best_model; 4 MultiClass over a CTR and a
    one-hot column (two classes, the pinned class at one dimension); 5
    MultiClassOneVsAll at feature_fraction 0.5 with random_strength 1; 6
    MultiClass on four classes at depth 6, Newton at 3 iterations; 7
    MultiClassOneVsAll L2 Poisson 0.66; 8 MultiRMSE on two target
    dimensions under Cosine with random_strength 1; 9 MultiRMSE on three
    under L2, Bayesian, Gradient leaves at 2 iterations."""
    if unit < 0 or unit >= PWMC_UNITS:
        raise Error("gbdt_host_device_cat pwmc: no unit " + String(unit))
    var ova = unit == 2 or unit == 5 or unit == 7
    var o = GbdtOpts("MultiClassOneVsAll" if ova else "MultiClass", REST_TREES, 4)
    if unit >= 8:
        o.loss = String("MultiRMSE")
        o.target_dim = 2 if unit == 8 else 3
    o.learning_rate = REST_RATE
    o.l2_leaf_reg = 3.0
    o.random_state = 7
    o.pointwise = True
    o.score_function = "Cosine"
    o.bootstrap = "No"
    o.random_strength = 0.0
    o.leaf_method = "Newton"
    o.leaf_iterations = 1
    o.boost_from_average = 0
    if unit == 1:
        o.score_function = "L2"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    elif unit == 2:
        o.bootstrap = "Bernoulli"
        o.subsample = 0.7
        o.random_strength = 1.0
    elif unit == 3:
        o.class_weights = [1.0, 2.0, 0.5]
        o.leaf_method = "Gradient"
        o.leaf_iterations = 2
        o.n_estimators = 30
        o.od_type = "IncToDec"
        o.od_pvalue = 0.01
        o.od_wait = 2
        o.use_best_model = 1
        o.best_model_min_trees = 3
    elif unit == 4:
        o.cat_features = [0, 1]
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
    elif unit == 5:
        o.feature_fraction = 0.5
        o.random_strength = 1.0
    elif unit == 6:
        o.max_depth = 6
        o.leaf_iterations = 3
    elif unit == 7:
        o.score_function = "L2"
        o.bootstrap = "Poisson"
        o.subsample = 0.66
    elif unit == 8:
        o.random_strength = 1.0
    else:
        o.score_function = "L2"
        o.bootstrap = "Bayesian"
        o.bagging_temperature = 1.0
        o.leaf_method = "Gradient"
        o.leaf_iterations = 2
    return o^


def test_pwmc_host_text_is_device_text() raises:
    """The units of lane gbdt-pw-multiclass: every host fit across the cores
    first, then one device graph at a time; the model text, the learn curve
    and the held-out curve must be the device's to the bit."""
    var host_texts = List[String](length=PWMC_UNITS, fill=String(""))
    var host_learn = List[List[Float64]](length=PWMC_UNITS, fill=List[Float64]())
    var host_tests = List[List[Float64]](length=PWMC_UNITS, fill=List[Float64]())
    var texts_addr = Int(host_texts.unsafe_ptr())
    var learn_addr = Int(host_learn.unsafe_ptr())
    var tests_addr = Int(host_tests.unsafe_ptr())

    def host_fit(unit: Int) raises {imm texts_addr, imm learn_addr, imm tests_addr}:
        var p = UnsafePointer[String, MutUntrackedOrigin](unsafe_from_address=texts_addr)
        var l = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=learn_addr)
        var q = UnsafePointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=tests_addr)
        var outcome = fit[_HostFit](_pwmc_opts(unit), _pwmc_inputs(unit))
        p[unit] = outcome.text.copy()
        l[unit] = outcome.learn.copy()
        q[unit] = outcome.test.copy()

    var host_error = String("")
    try:
        check_cases("gbdt_host_device_cat pwmc host", PWMC_UNITS, host_fit)
    except error:
        host_error = String(error)
    var failed = String("")
    var count = 0
    for unit in range(PWMC_UNITS):  # one device graph at a time (see the docstring)
        if host_texts[unit].byte_length() == 0:
            continue  # the host fit failed and is recorded
        try:
            var outcome = fit[_DeviceFit](_pwmc_opts(unit), _pwmc_inputs(unit))
            if outcome.text != host_texts[unit]:
                raise Error(
                    "gbdt_host_device_cat pwmc unit " + String(unit)
                    + ": the host model text is not the device's ("
                    + _first_difference(outcome.text, host_texts[unit]) + ")"
                )
            if len(outcome.learn) != len(host_learn[unit]) or len(outcome.test) != len(host_tests[unit]):
                raise Error("gbdt_host_device_cat pwmc unit " + String(unit) + ": curve lengths differ")
            for i in range(len(outcome.learn)):  # small-loop(the learn curve)
                if outcome.learn[i] != host_learn[unit][i]:
                    raise Error("gbdt_host_device_cat pwmc unit " + String(unit) + ": learn loss "
                                + String(i) + " differs")
            for i in range(len(outcome.test)):  # small-loop(the held-out curve)
                if outcome.test[i] != host_tests[unit][i]:
                    raise Error("gbdt_host_device_cat pwmc unit " + String(unit) + ": held-out loss "
                                + String(i) + " differs")
        except error:
            count += 1
            failed += "\n      gbdt_host_device_cat pwmc device row " + String(unit) + ": " + String(error)
    _ = host_texts^
    _ = host_learn^
    _ = host_tests^
    if count > 0 or host_error.byte_length() > 0:
        raise Error(host_error + ("\n" if host_error.byte_length() > 0 and count > 0 else "")
                    + ("gbdt_host_device_cat pwmc device: " + String(count) + " of "
                       + String(PWMC_UNITS) + " cases failed" + failed if count > 0 else ""))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

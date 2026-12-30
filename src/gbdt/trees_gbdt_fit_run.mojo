# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of the GradientBoosting fit door (bindings/trees_public_gbdt_fit_door.mojo):
the parts of `GradientBoosting.fit` and its option checks that read only
typed values. The door's UNPACK reads the estimator's Python fields and the
connected option tables into `GbdtSearchFacts` / plain scalars; these
functions decide on those values with the same order and wording the door
had. No Python import: `tools/python_free_dirs.sh` covers this directory.

Lane doorsplit-trees (2026-11-11): moved word for word from the door;
`gbdt_auto_rate` is the arithmetic half of `gbdt_auto_learning_rate` (the
coefficient lookup stays in UNPACK). Each function is a scalar decision on
one fit's options; there is no independent work to split across cores.
"""
from std.math import isfinite, floor, copysign
from std.memory import bitcast
from checks.numerics import portable_exp64, portable_log64, pinned_mul_f64
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32
from core.admitted_weights import admitted_weight_words
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.soft_f64 import sf64_from_f32
from xtrees.exact_oob_sum import E64_FLAGS, E64_LIMBS, e64_add, e64_round

comptime GBDT_F32_MAX = 3.4028234663852886e+38


def gbdt_nan() -> Float64:
    return bitcast[DType.float64](UInt64(0x7FF8000000000000))


def gbdt_c_round(number: Float64, precision: Int) -> Float64:
    """`ensemble._c_round`: C `round` (halves away from zero) at
    `precision` decimals."""
    var multiplier = Float64(1.0)
    for _ in range(precision):  # small-loop(precision): six decimal places
        multiplier = multiplier * 10.0
    var scaled = pinned_mul_f64(number, multiplier)
    var rounded = floor(abs(scaled) + 0.5)
    return copysign(rounded, scaled) / multiplier


def gbdt_auto_rate(a: Float64, b: Float64, c: Float64, d: Float64, n_rows: Float64,
                   iterations: Float64) raises -> Float64:
    """CatBoost's GPU automatic learning rate from one table row's four
    coefficients (`ensemble.catboost_auto_learning_rate` after its lookup).
    `exp` and `log` are the package's portable binary64 routines."""
    if iterations <= 0.0 or n_rows <= 0.0:
        raise Error("math domain error")
    var custom = portable_exp64(pinned_mul_f64(c, portable_log64(iterations)) + d)
    var default_iter = portable_exp64(pinned_mul_f64(c, portable_log64(1000.0)) + d)
    var default_rate = portable_exp64(pinned_mul_f64(a, portable_log64(n_rows)) + b)
    if not isfinite(custom) or not isfinite(default_iter) or not isfinite(default_rate):
        raise Error("OverflowError: math range error")
    var rate = pinned_mul_f64(default_rate, custom) / default_iter
    return gbdt_c_round(min(rate, 0.5), 6)


@fieldwise_init
struct GbdtOrderedFacts(Copyable, Movable):
    """What `ensemble._check_ordered_options` reads, as values: the option
    tables' membership answers and the texts its refusals print (Python
    `str` and `repr` of the loss and score, taken by UNPACK)."""
    var grow_symmetric: Bool
    var loss_multi_output: Bool
    var loss_multi_regression: Bool
    var loss_querywise: Bool
    var score_cosine: Bool          # Cosine or NewtonCosine
    var leaf_exact: Bool
    var pointwise: Bool
    var loss_str: String
    var loss_repr: String
    var score_str: String


def gbdt_check_ordered_options(boosting: String, facts: GbdtOrderedFacts) raises:
    """`ensemble._check_ordered_options` on typed facts."""
    if boosting != "Ordered":
        return
    if not facts.grow_symmetric:
        raise Error("mojolearn: Ordered boosting is not supported for nonsymmetric "
                    + "trees. Pass grow_policy='SymmetricTree' or boosting_type='Plain'")
    if facts.loss_multi_output:
        raise Error("mojolearn: On GPU loss " + facts.loss_str + " can't be used with ordered "
                    + "boosting; pass boosting_type='Plain'")
    # ((lane w1089d) MultiRMSE under Ordered is served: gbdt/methods/ordered_boosting.mojo THE DIMENSIONS. Its refusal
    # stood here; `loss_multi_regression` stays a fact of the request, read by the boosting type's resolution.)
    if not facts.score_cosine:
        raise Error("mojolearn: Score function " + facts.score_str + " can't be used with "
                    + "ordered boosting; pass score_function='Cosine' or boosting_type='Plain'")
    if facts.leaf_exact:
        raise Error("mojolearn: Exact leaf estimation method don't work with ordered "
                    + "boosting on GPU; pass another leaf_estimation_method or boosting_type='Plain'")
    # ((lane w1089d) QueryRMSE under Ordered is served: gbdt/methods/ordered_grouped.mojo, the fit over query groups.
    # The other ranking losses stay refused by name.)
    # (the served loss is gbdt/data/ordered_group_plan.mojo `ordered_grouped_served_loss`'s, named here so this
    # option check imports no plan)
    # ((lane w1089e) and PairLogit, the fit's `pairwise` instantiation)
    # ((lane w1089f) and QuerySoftMax and YetiRank, its `softmax` and `yeti` instantiations)
    if (facts.loss_querywise and facts.loss_str != "QueryRMSE" and facts.loss_str != "PairLogit"
            and facts.loss_str != "QuerySoftMax" and facts.loss_str != "YetiRank"):
        raise Error("NotImplementedError: mojolearn: boosting_type='Ordered' with loss_function=" + facts.loss_repr + " is not "
                    + "implemented: the Ordered fit over query groups carries 'QueryRMSE', 'PairLogit', 'QuerySoftMax' and 'YetiRank'; use "
                    + "boosting_type='Plain'")
    if facts.pointwise:
        raise Error("mojolearn: use_pointwise_searcher selects the doc-parallel Plain "
                    + "searcher; an Ordered fit runs the feature-parallel fold searcher")


@fieldwise_init
struct GbdtSearchFacts(Copyable, Movable):
    """What `ensemble._validate_search_options` reads, as values. `strength`
    is `float(random_strength)` of a real non-bool, NaN for anything else or
    a refused conversion; `strength_str` is Python's `str` of that float
    (the refusal prints it)."""
    var pointwise: Bool
    var grow_symmetric: Bool
    var grow_repr: String
    var score_l2: Bool              # L2 or NewtonL2
    var score_repr: String
    var strength_unset: Bool        # random_strength is None
    var strength: Float64
    var strength_str: String
    var catboost_strength: Float64  # the tables' defaults
    var legacy_strength: Float64


def gbdt_validate_search_options(facts: GbdtSearchFacts) raises -> Float64:
    """`ensemble._validate_search_options`: the strength the fit uses."""
    if facts.pointwise and not facts.grow_symmetric:
        raise Error("mojolearn: use_pointwise_searcher=True is an OBLIVIOUS searcher; "
                    + "grow_policy=" + facts.grow_repr + " requires the greedy subsets searcher")
    if facts.strength_unset:
        # THE DEFAULT (decided by lane w1067, 2026-12-28, on audit w1057a's question; AGENTS.md "Parameters are what
        # people expect": a default never follows the reference into a slower or less exact route). CatBoost's default
        # is 1 under every grow_policy. Ours is 1 under SymmetricTree with a Cosine score and 0 under Depthwise and
        # Lossguide, because on those two policies the trees are grown by the greedy subsets searcher, where
        # - the noise is drawn the same for a split's score and the score before it and leaves the gain to within one
        #   rounding of the noise (gbdt/options/catboost_options.mojo, `random_strength`): it chooses no other split
        #   but by rounding, and
        # - a Lossguide fit with noise keeps one leaf an iteration: the batched leaf rounds need no draw per round
        #   (methods/greedy_subsets_searcher/greedy_search_helper_depthwise.mojo, `lg_exact`).
        # The SYNTAX is CatBoost's (the name, the range, what a given value does under every policy); a given value
        # is honoured as given, 1 included. Either default is deterministic: the noise is drawn from random_seed.
        # Lane w1057 had made it 1 under every policy (for a day; no release carried it).
        if facts.grow_symmetric and not facts.score_l2:
            return facts.catboost_strength
        return facts.legacy_strength
    var strength = facts.strength
    if not isfinite(strength) or not (strength >= 0 and strength <= GBDT_F32_MAX):
        raise Error("mojolearn: random_strength must be finite, nonnegative and "
                    + "<= Float32.MAX_FINITE")
    if strength != 0.0 and facts.score_l2:
        raise Error("mojolearn: random_strength=" + facts.strength_str + " does nothing under "
                    + "score_function=" + facts.score_repr + "; use Cosine or NewtonCosine, "
                    + "or random_strength=0.0")
    return strength


def gbdt_id_code(typestr: String) -> Int:
    """The id vector's element kind as one word, chosen once per vector."""
    if typestr == "<i8":
        return 0
    if typestr == "<i4":
        return 1
    if typestr == "<u4":
        return 2
    if typestr == "<i2":
        return 3
    if typestr == "<u2":
        return 4
    if typestr == "|i1" or typestr == "<i1":
        return 5
    return 6


def gbdt_id_typestr_supported(t: String) -> Bool:
    """The integer id kinds the one-pass group scan reads."""
    return (t == "<i8" or t == "<i4" or t == "<u4" or t == "<i2" or t == "<u2" or t == "|i1" or t == "<i1"
            or t == "|u1" or t == "<u1")


def gbdt_check_group_rows(n: Int, n_rows: Int) raises:
    """`_group_sizes`' length and row-count refusals."""
    if n != n_rows:
        raise Error("mojolearn: Length of group_id=" + String(n) + " and length of "
                    + "data=" + String(n_rows) + " are different.")
    if n_rows > 0xFFFFFFFF:
        raise Error("mojolearn: group_id needs at most 2**32 - 1 rows")


def gbdt_bias_of(text: String, mut rest: List[Float64]) raises -> Float64:
    """The `bias ...` line's float64 value (0.0 without one): every output column's start, or (lane w707b) the first
    one's, with the starts of columns 1, 2, ... appended to `rest` (gbdt/models/model_text.mojo; none for a model of
    one starting point, whose read makes no list)."""
    var at = -1
    if text.startswith("bias "):
        at = 0
    else:
        var found = text.find("\nbias ")
        if found >= 0:
            at = found + 1
    if at < 0:
        return 0.0
    var end = text.find("\n", at)
    var line = String(text[byte=at:text.byte_length()]) if end < 0 else String(text[byte=at:end])
    var words = line.split()
    if len(words) < 2:
        raise Error("IndexError: list index out of range")
    for k in range(2, len(words)):  # small-loop(the output columns past the first)
        rest.append(_f64_of_bias_token(String(words[k])))
    return _f64_of_bias_token(String(words[1]))


def _f64_of_bias_token(token: String) raises -> Float64:
    """`<decimal>/<16 hex digits>`: the bits after the slash."""
    var slash = token.find("/")
    if slash < 0:
        raise Error("IndexError: list index out of range")
    var rest = String(token[byte=slash + 1:token.byte_length()])
    var next = rest.find("/")
    var hex = rest if next < 0 else String(rest[byte=0:next])
    var bits = UInt64(0)
    var digits = hex.as_bytes()
    for i in range(len(digits)):  # small-loop(hex): at most sixteen hex digits of one word
        var c = Int(digits[i])
        var d = -1
        if c >= 48 and c <= 57:
            d = c - 48
        elif c >= 97 and c <= 102:
            d = c - 87
        elif c >= 65 and c <= 70:
            d = c - 55
        if d < 0:
            raise Error("invalid literal for int() with base 16: '" + hex + "'")
        bits = (bits << 4) | UInt64(d)
    return bitcast[DType.float64](bits)


def _pair_end_range(v: Int, i: Int, j: Int, n_rows: Int) raises:
    if not (0 <= v and v < n_rows):
        raise Error("mojolearn: pairs[" + String(i) + "][" + String(j) + "] = " + String(v) + " is outside the "
                    + String(n_rows) + " rows")


# ------------------------------------------------------------ the two-level FeatureFreq checks (lane mf-meta5)
# ONE BODY of `ExperimentalTwoLevelFeatureFreq.fit`'s data checks: the fit door
# (bindings/trees_public_gbdt_door.mojo `feature_freq_unpack`) and the member's fit (gbdt/gbdt_member.mojo
# kind 3, `_fit_feature_freq`) call these, in the door's order and words. Every column is an independent
# unit of the scan (host workers); the refusal is then the first one in the door's order.
comptime _FF_OK = 0
comptime _FF_NONFINITE = 1
comptime _FF_CODES = 2
comptime _FF_SPARSE = 3
comptime _FF_CONSTANT = 4


def _ff_columns_text(values: List[Int]) -> String:
    """`[a, b, ...]`, the refusal's spelling of the source columns."""
    var text = String("[")
    for i in range(len(values)):  # small-loop(the named source columns of one refusal message)
        if i > 0:
            text += ", "
        text += String(values[i])
    return text + "]"


def gbdt_feature_freq_shape(n: Int, d: Int, sources: List[Int]) raises:
    """The first of the FeatureFreq fit's X checks, which read no row: rows and columns, the sources in range."""
    if n == 0 or d < 2:
        raise Error("mojolearn: experimental FeatureFreq needs rows and columns")
    for i in range(len(sources)):  # small-loop(the named source columns)
        if sources[i] < 0 or sources[i] >= d:
            raise Error("mojolearn: sources " + _ff_columns_text(sources) + " outside " + String(d) + " features")


#: The refusals of what the rows hold (`gbdt_feature_freq_check`, and gbdt/estimator.mojo of rows on the device).
comptime GBDT_FF_NONFINITE: StaticString = "mojolearn: experimental FeatureFreq X must be finite"
comptime GBDT_FF_CODES: StaticString = "mojolearn: experimental FeatureFreq source columns must contain non-negative integer category codes"


def gbdt_ff_sparse_text(f: Int, high: Int) -> String:
    """A source column whose codes are not 0..k-1, every one present; `high` is its largest."""
    return ("mojolearn: every experimental FeatureFreq source must "
            + "be densely coded 0..k-1; column " + String(f) + " has codes up to " + String(high)
            + " with at least one missing (or fewer than two codes)")


def gbdt_ff_constant_text(f: Int) -> String:
    """A numeric column of one value."""
    return "mojolearn: experimental FeatureFreq numeric columns must vary; column " + String(f) + " is constant"


def gbdt_feature_freq_check(xcm: Int, n: Int, d: Int, sources: List[Int]) raises:
    """The FeatureFreq fit's X checks over the column-major float32 X at `xcm` (n x d) and the source
    columns: rows and columns, the sources in range, X finite, every source a column of non-negative
    integer codes densely coded 0..k-1 (k >= 2, k <= n), every other column varying."""
    gbdt_feature_freq_shape(n, d, sources)
    var is_source = List[Int](length=d, fill=0)
    for i in range(len(sources)):  # small-loop(the named source columns)
        is_source[sources[i]] = 1
    var status = List[Int](length=d, fill=_FF_OK)
    var highs = List[Int](length=d, fill=0)
    var source_at = Int(is_source.unsafe_ptr())
    var status_at = Int(status.unsafe_ptr())
    var highs_at = Int(highs.unsafe_ptr())

    def _column(f: Int) {imm xcm, imm n, imm source_at, imm status_at, imm highs_at}:
        var col = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=xcm + 4 * f * n)
        var state = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=status_at)
        var high = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=highs_at)
        var lo = Float64(col[unsafe_offset=0])
        var hi = Float64(col[unsafe_offset=0])
        var integral = True
        for i in range(n):  # native data loop (one column's rows)
            var v = Float64(col[unsafe_offset=i])
            if not isfinite(v):
                state[unsafe_offset=f] = _FF_NONFINITE
                return
            lo = min(lo, v)
            hi = max(hi, v)
            if v != floor(v):
                integral = False
        if MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=source_at)[unsafe_offset=f] == 0:
            if lo == hi:
                state[unsafe_offset=f] = _FF_CONSTANT
            return
        if not integral or lo < 0.0:
            state[unsafe_offset=f] = _FF_CODES
            return
        high[unsafe_offset=f] = Int(hi)
        var k = Int(hi) + 1
        if k < 2 or k > n:
            state[unsafe_offset=f] = _FF_SPARSE
            return
        var seen = List[Bool](length=k, fill=False)
        for i in range(n):  # native data loop (one source column's codes)
            seen[Int(col[unsafe_offset=i])] = True
        for c in range(k):  # native data loop (one source column's code presence)
            if not seen[c]:
                state[unsafe_offset=f] = _FF_SPARSE
                return

    host_parallelize(_column, d, 2 * d * n)
    _ = len(is_source)  # read through the scan above
    for f in range(d):  # driver-loop: over the feature columns (the door's first refusal: X finite)
        if status[f] == _FF_NONFINITE:
            raise Error(String(GBDT_FF_NONFINITE))
    for i in range(len(sources)):  # small-loop(the named source columns, in the door's order)
        var f = sources[i]
        if status[f] == _FF_CODES:
            raise Error(String(GBDT_FF_CODES))
        if status[f] == _FF_SPARSE:
            raise Error(gbdt_ff_sparse_text(f, highs[f]))
    for f in range(d):  # driver-loop: over the feature columns (the numeric ones vary)
        if status[f] == _FF_CONSTANT:
            raise Error(gbdt_ff_constant_text(f))


#: The OrderedRMSE fit's permutation refusal (the door's words).
comptime GBDT_ORDERED_BIJECTION = "mojolearn: permutation must be an integer bijection of row ids"


def _finite_words(x: Int, count: Int) -> Bool:
    """The `count` float32 words at `x` are finite: the one host scan (SIMD tasks across cores)."""
    if count <= 0:
        return True
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x), count)


def gbdt_ordered_shape(n: Int, d: Int) raises:
    """The first of the OrderedRMSE fit's X checks, which reads no row (rows on the device are tested by the fit itself)."""
    if n < 4 or n > 4294967295 or d < 1:
        raise Error("mojolearn: ordered RMSE requires >=4 rows and >=1 feature")


def gbdt_ordered_rows_check(x: Int, n: Int, d: Int) raises:
    """THE ONE BODY of the OrderedRMSE fit's X checks (lane mf-hostent5; the door's `ordered_rmse_unpack` and
    the Gbdt member's OrderedRMSE kind both run it, after their admission of X as float32 words): at least 4
    rows (at most 2^32 - 1, the uint32 row ids) and one feature, then every value finite (one parallel scan;
    the layout of X does not matter to it)."""
    gbdt_ordered_shape(n, d)
    if not _finite_words(x, n * d):
        raise Error("mojolearn: ordered RMSE X must be finite")


def gbdt_ordered_target_check(y: Int, n: Int) raises:
    """THE ONE BODY of the OrderedRMSE fit's target check (door and member): the `n` float32 targets finite."""
    if not _finite_words(y, n):
        raise Error("mojolearn: y must be finite")


def gbdt_ordered_order(ids: Int, m: Int, n: Int) raises -> List[UInt32]:
    """THE ONE BODY of the OrderedRMSE fit's permutation check and cast (door and member): the `m` int64 row
    ids at `ids` must be a bijection of 0 .. n-1 (`m == n`, each in range, none repeated; the door's
    `base_check_indices_i64` test), returned as the uint32 order the fit reads (the door's `trees_cast`
    <i8 -> <u4 of the same values). Refused in the door's words (`GBDT_ORDERED_BIJECTION`). SERIAL BY NATURE:
    the repeat test reads the marks of every earlier id (one pass over n words, as the helper's)."""
    if m != n or n < 1:
        raise Error(GBDT_ORDERED_BIJECTION)
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=ids)
    var seen = List[Bool](length=n, fill=False)
    var order = List[UInt32](length=n, fill=UInt32(0))
    for i in range(n):  # native data loop (the permutation, one pass: the repeat marks)
        var v = Int(src[unsafe_offset=i])
        if v < 0 or v >= n or seen[v]:
            raise Error(GBDT_ORDERED_BIJECTION)
        seen[v] = True
        order[i] = UInt32(v)
    return order^


def gbdt_weights_check(w: Int, n: Int, name: StaticString = "sample_weight") raises -> Float64:
    """The OrderedRMSE / FeatureFreq fits' sample_weight checks (the door's `_checked_weights` after its
    admission): finite and non-negative, with a positive sum, which it returns: EXACT, rounded once (audit w1090da: a
    serial fold in row order, one rounding a row; the integer limbs of xtrees/exact_oob_sum.mojo are split over the
    host's cores and give the word a GPU image forms of weights in a slot, gbdt/weight_sum_device.mojo; bits change in
    the last place of a weighted fit's train_score_, every column together). `name`: the argument a refusal names
    (sample_weight_val for the held-out rows' weights)."""
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=w)
    var tasks = max(host_predict_task_count_work(n, 4 * n), 1)
    var chunk = host_predict_chunk(n, tasks)
    var limbs = List[Int64](length=tasks * E64_LIMBS, fill=Int64(0))
    # a task's words: a weight not finite or below zero, one above zero
    var seen = List[Int32](length=tasks * E64_FLAGS, fill=Int32(0))
    var lp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(limbs.unsafe_ptr()))
    var sp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr()))

    def rows(task: Int) {imm p, imm lp, imm sp, imm chunk, imm n}:
        var own = lp.unsafe_offset(task * E64_LIMBS)
        var flags = sp.unsafe_offset(task * E64_FLAGS)
        var above = False
        for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's weights)
            var v = p[unsafe_offset=i]
            if v < Float32(0.0):
                flags[unsafe_offset=0] = Int32(1)
            if v > Float32(0.0):
                above = True
            e64_add(own, sf64_from_f32(v), flags)  # (a NaN or an infinity sets flags[0])
        if above:
            flags[unsafe_offset=2] = Int32(1)

    host_parallelize(rows, tasks)
    var bad = False
    var above = False
    for t in range(tasks):  # small-loop(the tasks' limb rows, added limb by limb: exact)
        bad = bad or seen[t * E64_FLAGS] != Int32(0)
        above = above or seen[t * E64_FLAGS + 2] != Int32(0)
        if t > 0:
            for k in range(E64_LIMBS):  # small-loop(the limbs)
                limbs[k] += limbs[t * E64_LIMBS + k]
    if bad:
        raise Error(admitted_weight_words(String(name), False))
    if not above:
        raise Error(admitted_weight_words(String(name), True))
    var total = e64_round(lp, sp)
    _ = len(limbs)  # both read and written through their addresses above
    _ = len(seen)
    return bitcast[DType.float64](total)

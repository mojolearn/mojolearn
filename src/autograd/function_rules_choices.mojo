# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ANSWERS MADE AFTER A DISCRETE CHOICE, AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4): which atoms a row uses, which scenarios are the worst, which rank an item has are constant between the points where they
change; the numbers made with that choice are a formula, one statement each (autograd/function_rule_state.mojo).

  decomposition.sparse_encode        on the atoms S whose code is not 0 (the solvers write exact zeros): D_S D_S' w = D_S x - c, c what
                                     the penalty adds, constant; 'threshold' D_S x - c. 'lars' stops between two such points: no rule.
                                     The coders' transform too (autograd/member_rules_answers.mojo, word `coded`)
  linear_model.orthogonal_mp, orthogonal_mp_gram   the same least squares on the columns chosen, for one target
  linear_model.ridge_regression      (X'WX + alpha I) b = X'W y, both centred with return_intercept=True
  mcrisk.value_at_risk, expected_shortfall, var_es   minus the k-th smallest scenario; minus the mean of the k smallest
  metrics.dcg_score, ndcg_score      in the relevances: each item's discount is that of its rank, a tied group's mean discount
  minmax_similarity, fingerprint_distances (metric='minmax')   sum of min(x, y) over sum of max(x, y)
  feature_extraction.image.extract_patches_2d, reconstruct_from_patches_2d   every patch in order; the mean of what covers a pixel
  conformal.split_conformal_interval   the prediction less and plus the k-th smallest residual (times sigma)

AT A CHANGE OF THE CHOICE. Two scenarios equal at the tail's end are refused in words: which of them is in it is a choice. An atom
at the edge of its support has the slope of the support the answer shows. min and max of two equal counts take half each.

REFUSED in words: max_patches (a random draw), a Gram matrix or products given beside the data, positive=True of a ridge, the
scores a ranking is made of (piecewise constant), confidence levels whose interval is infinite.

CARE: once per node, output and set of shapes; the loops are over a patch's places and the confidence levels. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LE, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from checks.numerics import identical_mul64

comptime CHOICES_FIRST = 21200

comptime CHOICE_NAMES: StaticString = """
decomposition.sparse_encode,linear_model.orthogonal_mp,linear_model.orthogonal_mp_gram,linear_model.ridge_regression
mcrisk.value_at_risk,mcrisk.expected_shortfall,mcrisk.var_es
metrics.dcg_score,metrics.ndcg_score
minmax_similarity,fingerprint_distances
feature_extraction.image.extract_patches_2d,feature_extraction.image.reconstruct_from_patches_2d
conformal.split_conformal_interval
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_PLACES = 256
#: float32 holds every whole number up to here: the most scenarios whose places in order are read as numbers
comptime _MOST_PLACED = 16777216


def fn_choices_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return CHOICES_FIRST if rule_row(CHOICE_NAMES, name, row) >= 0 else -1


def fn_choices_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_choices_find(name) < 0:
        return String("")
    if name.startswith("metrics."):
        return String(". Its rule serves the relevances y_true; the score is constant in y_score between two orders of it")
    if name.startswith("decomposition."):
        return String(". Its rule serves X and the dictionary on the atoms chosen, for every algorithm but 'lars', without gram or cov")
    if name.startswith("linear_model."):
        return String(". Its rule serves the coefficients of dense X and y (a ridge: sample_weight and alpha too, positive=False)")
    if name.startswith("feature_extraction."):
        return String(". Its rule serves every patch in order (max_patches=None), of at most 256 places")
    if name.startswith("conformal."):
        return String(". Its rule serves the predictions, the targets and sigma, where every interval is finite")
    return String(". Its rule serves real counts (metric='minmax') or scenarios without a tie at the tail's end")


def fn_choices_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name.startswith("mcrisk."):
        return _tail(call, s)
    if call.output != 0:
        return -1
    if name == "decomposition.sparse_encode":
        if s.arg(String("gram")) >= 0 or s.arg(String("cov")) >= 0:
            return -1
        return choices_coded(s, s.arg(String("X")), s.arg(String("dictionary")), s.answer, call.text("algorithm", String("lasso_lars")))
    if name.startswith("linear_model.orthogonal_mp"):
        return _pursued(call, s)
    if name == "linear_model.ridge_regression":
        return _ridge(call, s)
    if name.startswith("metrics."):
        return _gain(call, s)
    if name.startswith("feature_extraction."):
        if name.endswith("extract_patches_2d"):
            var image = s.arg(String("image"))
            if image < 0 or s.p.rank(image) < 2 or s.p.rank(image) > 3:
                return -1
            var dims: List[Int] = [1]
            for k in range(s.p.rank(image)):  # small-loop(two or three axes)
                dims.append(s.p.dim(image, k))
            return choices_patches(call, s, s.p.reshape(image, dims))
        return _rebuilt(call, s)
    if name.startswith("conformal."):
        return _interval(call, s)
    return _shared(call, s)


# ================================================================================================ least squares on a support
def _on_support(mut s: RuleStatement, gram: Int, products: Int, code: Int) raises -> Int:
    """The rows w (n, k), 0 outside the places where `code` is not 0, with G_SS w_S = b_S - c_S: `gram` G (k, k), `products` b (n, k), c
    the constant that makes `code` itself the solution."""
    var n = s.p.dim(products, 0)
    var k = s.p.dim(products, 1)
    var chosen = s.hold(s.p.compare(RULE_NE, code, s.p.number(code, Float32(0))))  # (n, k)
    var both = s.p.mul(s.p.reshape(chosen, [n, k, 1]), s.p.reshape(chosen, [n, 1, k]))
    var apart = s.p.sub(s.p.number(chosen, Float32(1)), chosen)
    var held_out = s.p.mul(s.p.pattern(k, RULE_EQ), s.p.reshape(apart, [n, k, 1]))
    var system = s.p.add(s.p.mul(both, s.p.reshape(gram, [1, k, k])), held_out)
    var right = s.p.reshape(s.p.mul(products, chosen), [n, k, 1])
    var shift = s.hold(s.p.sub(s.p.matmul(s.hold(system), s.p.reshape(code, [n, k, 1])), s.hold(right)))
    var made = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.add(right, shift)], [n, k, 1])
    return s.p.reshape(made, [n, k])


def choices_coded(mut s: RuleStatement, x: Int, atoms: Int, answer: Int, algorithm: String) raises -> Int:
    """The codes of the rows x (n, f) by the dictionary `atoms` (k, f), whose support `answer` (n, k) shows."""
    if x < 0 or atoms < 0 or s.p.rank(x) != 2 or s.p.rank(atoms) != 2 or s.p.dim(x, 1) != s.p.dim(atoms, 1) or algorithm == "lars":
        return -1
    var n = s.p.dim(x, 0)
    var k = s.p.dim(atoms, 0)
    if n * k * k > _MOST_VALUES or s.p.shapes[answer].count() != n * k:
        return -1
    var code = s.p.reshape(answer, [n, k])
    var turned = s.p.transpose(atoms)
    var products = s.p.matmul(x, turned)
    if algorithm == "threshold":
        return s.p.mul(products, s.hold(s.p.compare(RULE_NE, code, s.p.number(code, Float32(0)))))
    return _on_support(s, s.p.matmul(atoms, turned), products, code)


def _pursued(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var gram: Int
    var products: Int
    if call.name.endswith("_gram"):
        gram = s.arg(String("Gram"))
        products = s.arg(String("Xy"))
        if gram < 0 or products < 0 or s.p.rank(gram) != 2 or s.p.rank(products) != 1:
            return -1
        products = s.p.reshape(products, [1, s.p.dim(products, 0)])
    else:
        var x = s.arg(String("X"))
        var y = s.arg(String("y"))
        if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.rank(y) != 1:
            return -1
        gram = s.p.matmul(s.p.transpose(x), x)
        products = s.p.matmul(s.p.reshape(y, [1, s.p.dim(y, 0)]), x)
    var d = s.p.dim(products, 1)
    if call.out_shape.count() != d or d * d > _MOST_VALUES:
        return -1  # (the whole path, or more targets than one)
    return _on_support(s, gram, products, s.p.reshape(s.answer, [1, d]))


def _ridge(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.rank(y) > 2 or call.truth("positive", False):
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var t = 1 if s.p.rank(y) == 1 else s.p.dim(y, 1)
    if s.p.dim(y, 0) != n:
        return -1
    var alpha = s.number_or(call, String("alpha"), 0.0)
    if s.p.shapes[alpha].count() != 1:
        return -1
    var targets = s.p.reshape(y, [n, t])
    var weights = s.arg(String("sample_weight"))
    if weights >= 0:
        weights = s.p.reshape(weights, [n, 1])
    if call.truth("return_intercept", False):
        var middle: Int
        var level: Int
        if weights < 0:
            middle = s.mean(x, [0])
            level = s.mean(targets, [0])
        else:
            var total = s.p.sum(weights, [0])
            middle = s.p.div(s.p.sum(s.p.mul(x, weights), [0]), total)
            level = s.p.div(s.p.sum(s.p.mul(targets, weights), [0]), total)
        x = s.p.sub(x, middle)
        targets = s.p.sub(targets, level)
    var left = s.p.transpose(x if weights < 0 else s.p.mul(x, weights))
    var penalty = s.p.mul(s.p.pattern(d, RULE_EQ), s.p.reshape(alpha, [1, 1]))
    var system = s.p.add(s.p.matmul(left, x), penalty)
    var made = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.matmul(left, targets)], [d, t])
    return s.p.transpose(made)  # (t, d): one row a target, as answered


# ================================================================================================ the worst scenarios
def _tail(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var pnl = s.arg(String("pnl"))
    if pnl < 0 or s.p.rank(pnl) > 2 or s.p.rank(pnl) < 1 or call.output > 1:
        return -1
    var n = s.p.dim(pnl, 0)
    var m = 1 if s.p.rank(pnl) == 1 else s.p.dim(pnl, 1)
    # mcrisk/risk.mojo `mc_tail_count`, the same float64 statement (its product rounded before the sum on every column)
    var k = max(Int(identical_mul64(Float64(n), 1.0 - call.real("confidence", 0.99)) + 1e-9), 1)
    if k > n or n > _MOST_PLACED:
        return -1
    var ordered = s.sorted(s.p.transpose(s.p.reshape(pnl, [n, m])))  # (m, n), ascending
    var last = s.p.narrow(ordered, 1, k - 1, 1)
    var words = String("two scenarios at the end of the tail are equal, and which of them is in it is a choice")
    if k < n:
        s.refuse(s.p.compare(RULE_EQ, s.hold(last), s.hold(s.p.narrow(ordered, 1, k, 1))), words)
    if call.name == "mcrisk.expected_shortfall" or call.output == 1:
        return s.p.scale(s.p.sum(s.p.narrow(ordered, 1, 0, k), [1]), Float32(-1.0 / Float64(k)))
    if k > 1:
        s.refuse(s.p.compare(RULE_EQ, s.hold(last), s.hold(s.p.narrow(ordered, 1, k - 2, 1))), words)
    return s.p.scale(last, Float32(-1))


# ================================================================================================ rankings
def _discounts(mut s: RuleStatement, scores: Int, places: Int, log_base: Float64, ties_shared: Bool) raises -> Int:
    """(n, c): the discount log(b) / log(1 + rank) of each item of the rows `scores` (n, c), 0 past the rank `places`; a tied group
    has the mean of the ranks it fills, or, not `ties_shared`, its later items come first."""
    var n = s.p.dim(scores, 0)
    var c = s.p.dim(scores, 1)
    var others = s.p.reshape(scores, [n, 1, c])
    var own = s.p.reshape(scores, [n, c, 1])
    var above = s.p.compare(RULE_GT, others, own)
    var equal = s.p.compare(RULE_EQ, others, own)
    var size: Int
    if ties_shared:
        size = s.p.sum(equal, [2])  # (n, c, 1): how many share the place
    else:
        above = s.p.add(above, s.p.mul(equal, s.p.pattern(c, RULE_LT)))
        size = s.p.full([1, 1, 1], Float32(1))
    var before = s.p.sum(above, [2])  # how many stand before the group
    var ranks = s.p.reshape(s.p.narrow(s.p._places(c, 1), 0, 0, 1), [1, 1, c])  # 1, 2, .., c
    var each = s.formula(String("where(le(r,k),log(b)/log(r+1),0)"), [String("r"), String("k"), String("b")],
                         [ranks, s.constant(Float64(places)), s.constant(log_base)])
    var filled = s.p.mul(s.p.compare(RULE_GT, ranks, before), s.p.compare(RULE_LE, ranks, s.p.add(before, size)))
    var mean = s.p.div(s.p.sum(s.p.mul(filled, each), [2]), size)
    return s.hold(s.p.reshape(mean, [n, c]))


def _gain(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var y = s.arg(String("y_true"))
    var scores = s.arg(String("y_score"))
    if y < 0 or scores < 0 or s.p.rank(y) != 2 or s.p.rank(scores) != 2 or s.wants(String("y_score")):
        return -1
    var n = s.p.dim(y, 0)
    var c = s.p.dim(y, 1)
    if s.p.dim(scores, 0) != n or s.p.dim(scores, 1) != c or n * c * c > _MOST_VALUES:
        return -1
    var places = call.whole("k", 0)
    if places <= 0 or places > c:
        places = c
    var shared = not call.truth("ignore_ties", False)
    var base = call.real("log_base", 2.0) if call.name == "metrics.dcg_score" else 2.0
    var each = s.p.sum(s.p.mul(y, _discounts(s, scores, places, base, shared)), [1])
    if call.name == "metrics.ndcg_score":
        var best = s.p.sum(s.p.mul(y, _discounts(s, s.hold(y), places, 2.0, True)), [1])
        each = s.formula(String("where(eq(b,0),0,g/where(eq(b,0),1,b))"), [String("g"), String("b")], [each, best])
    var weights = s.arg(String("sample_weight"))
    if weights < 0:
        return s.mean(each, [0])
    weights = s.p.reshape(weights, [n, 1])
    return s.p.div(s.p.sum(s.p.mul(each, weights), [0]), s.p.sum(weights, [0]))


# ================================================================================================ counts, patches, intervals
def _shared(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.name == "fingerprint_distances" and call.text("metric", String("tanimoto")) != "minmax":
        return -1  # (packed bits)
    var x = s.arg(String("X"))
    var y = s.arg(String("Y"))
    if y < 0:
        y = x
    if x < 0 or s.p.rank(x) != 2 or s.p.rank(y) != 2 or s.p.dim(x, 1) != s.p.dim(y, 1):
        return -1
    var n = s.p.dim(x, 0)
    var m = s.p.dim(y, 0)
    var w = s.p.dim(x, 1)
    if n * m * w > _MOST_VALUES:
        return -1
    var a = s.p.reshape(x, [n, 1, w])
    var b = s.p.reshape(y, [1, m, w])
    var share = s.formula(String("where(gt(b,0),t/where(gt(b,0),b,1),0)"), [String("t"), String("b")],
                          [s.p.sum(s.least_of(a, b), [2]), s.p.sum(s.most_of(a, b), [2])])
    return share if call.name == "minmax_similarity" else s.p.scale(share, Float32(-1))  # (1 less it: the slope is the same)


def choices_patches(call: RuleCall, mut s: RuleStatement, images: Int) raises -> Int:
    """Every patch of the images (n, h, w) or (n, h, w, channels), image after image, in row order. PatchExtractor.transform's too."""
    var size = call.whole_list("patch_size")
    if len(size) != 2 or call.at("max_patches") >= 0:
        return -1
    var n = s.p.dim(images, 0)
    var h = size[0]
    var w = size[1]
    var rows = s.p.dim(images, 1) - h + 1
    var columns = s.p.dim(images, 2) - w + 1
    var channels = s.p.dim(images, 3) if s.p.rank(images) == 4 else 1
    if h < 1 or w < 1 or rows < 1 or columns < 1 or h * w > _MOST_PLACES or call.out_shape.count() != n * rows * columns * h * w * channels:
        return -1
    var parts = List[Int]()  # place (i, j) of every patch: the images without their first i rows and j columns
    for i in range(h):  # small-loop(a patch's places: at most 256)
        for j in range(w):  # small-loop(as above)
            var piece = s.p.narrow(s.p.narrow(images, 1, i, rows), 2, j, columns)
            parts.append(s.p.reshape(piece, [n * rows * columns, 1, channels]))
    return s.p.join(parts, 1)


def _rebuilt(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var patches = s.arg(String("patches"))
    if patches < 0 or s.p.rank(patches) < 3 or s.p.rank(patches) > 4 or call.out_shape.ndim < 2:
        return -1
    var h = s.p.dim(patches, 1)
    var w = s.p.dim(patches, 2)
    var channels = s.p.dim(patches, 3) if s.p.rank(patches) == 4 else 1
    var rows = call.out_shape.d[0] - h + 1
    var columns = call.out_shape.d[1] - w + 1
    if (rows < 1 or columns < 1 or h * w > _MOST_PLACES or s.p.dim(patches, 0) != rows * columns
            or call.out_shape.count() != call.out_shape.d[0] * call.out_shape.d[1] * channels):
        return -1
    var wide = s.p.reshape(patches, [rows * columns, h * w, channels])
    var one = s.p.full([rows, columns, 1], Float32(1))
    var total = -1
    var covers = -1
    for place in range(h * w):  # small-loop(a patch's places: at most 256)
        var i = place // w
        var j = place % w
        var piece = s.p.reshape(s.p.narrow(wide, 1, place, 1), [rows, columns, channels])
        var laid = s.p.pad(s.p.pad(piece, 0, i, h - 1 - i), 1, j, w - 1 - j)
        var there = s.p.pad(s.p.pad(one, 0, i, h - 1 - i), 1, j, w - 1 - j)
        total = laid if total < 0 else s.p.add(total, laid)
        covers = there if covers < 0 else s.p.add(covers, there)
    return s.p.div(total, covers)


def _interval(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("y_pred"))
    var y = s.arg(String("y_conformalize"))
    var told = s.arg(String("y_pred_conformalize"))
    if given < 0 or y < 0 or told < 0 or s.p.shapes[y].count() != s.p.shapes[told].count() or call.out_shape.ndim != 3:
        return -1
    var rows = s.p.shapes[given].count()
    var m = s.p.shapes[y].count()
    var levels = List[Float64]()
    var at = call.at("confidence_level")
    if at >= 0 and len(call.values[at].numbers) > 0:
        levels = call.values[at].numbers.copy()
    else:
        levels.append(call.real("confidence_level", 0.9))
    if s.arg(String("confidence_level")) >= 0 or call.out_shape.d[0] != rows or call.out_shape.d[2] != len(levels):
        return -1
    var residuals = s.p.abs(s.p.sub(s.p.line(y), s.p.line(told)))
    var spread = -1
    if call.text("conformity_score", String("absolute")) != "absolute":
        spread = s.arg(String("sigma"))
        var known = s.arg(String("sigma_conformalize"))
        if spread < 0 or known < 0 or s.p.shapes[spread].count() != rows or s.p.shapes[known].count() != m:
            return -1
        spread = s.p.reshape(spread, [rows, 1, 1])
        residuals = s.p.div(residuals, s.p.line(known))
    var ordered = s.sorted(s.p.reshape(residuals, [1, m]))
    var half = List[Int]()
    for l in range(len(levels)):  # small-loop(the confidence levels)
        # conformal/common.mojo `rank_at_least`: the ceiling of one float64 product
        var product = Float64(m + 1) * levels[l]
        var k = Int(product)
        if Float64(k) < product:
            k += 1
        if k > m and not call.truth("allow_infinite_bounds", False):
            k = m  # (more coverage than the rows certify: the largest residual, `order_stat`'s clip)
        if k < 1 or k > m:
            return -1
        half.append(s.p.reshape(s.p.narrow(ordered, 1, k - 1, 1), [1, 1, 1]))
    var width = s.p.join(half, 2)  # (1, 1, levels)
    if spread >= 0:
        width = s.p.mul(width, spread)
    var middle = s.p.add(s.p.reshape(given, [rows, 1, 1]), s.p.full([1, 1, len(levels)], Float32(0)))
    return s.p.join([s.p.sub(middle, width), s.p.add(middle, width)], 1)

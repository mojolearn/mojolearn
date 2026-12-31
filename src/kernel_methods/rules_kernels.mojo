# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THE KERNELS OVER PAIRS OF ROWS (lane w899, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(f), T-f2): the named kernels of the kernel models, and the kernel objects of the Gaussian processes, alone or inside a
model (beside the kernel methods since lane w1110e, answered by kernel_methods/rule_rows_kernels.mojo). A kernel's VALUE is the
library's own: metrics.pairwise.* and spatial.distance.cdist as function nodes, a kernel
object's `__call__` as an estimator node, so no formula of a value is written again here; this module holds derivatives.

With K = k(x_i, s_j), W the gradient of K (n x m) and k's gradient in x_i written out:

  linear            dX = W S
  rbf               2 g (M S - x sum M), M = W * K
  poly              g p (W * (g x s + c)^(p - 1)) S
  sigmoid           g (W * (1 - K^2)) S
  laplacian         -g sum_j M_ij sign(x_i - s_j)                          refused where a coordinate of x equals one of s
  chi2              -g sum_j M_ij (1 - 4 r^2), r = s_j / (x_i + s_j)       (r = 0 where both are 0: the slope from above)
  additive_chi2     the same with W for M and g = 1
  cosine            (W s^ - x^ (x^ . W s^)) / |x|, ^ a row over its length refused at a row of zeros

  the kernel objects, u = x / l, v = s / l, r = |u - v|: dX = (w S - x sum w) / l^2 with
  RBF               w = W K
  Matern            nu 1/2: W K / r (refused at r = 0); 3/2: 3 W e^-a, a = sqrt(3) r; 5/2: (5/3) W (1 + a) e^-a,
                    a = sqrt(5) r; another nu: 2 nu W 2^(1 - nu) / Gamma(nu) z^(nu - 1) K_(nu - 1)(z), z = sqrt(2 nu) r
  RationalQuadratic W K / (1 + r^2 / (2 alpha))
  ExpSineSquared    W K (2 pi / p) sin(2 pi d / p) / d, d = |x - s| (p the period), over l^2
  DotProduct        dX = W S
  TanimotoKernel    v (S (D + N) - 2 N x) / D^2, N = x . s, D = |x|^2 + |s|^2 - N, v the variance
  MinMaxKernel      K = v A / B, A = sum_f min(x_f, s_f), B = sum_f max(x_f, s_f): dX_f = sum_j W / (2 B) ((v - K) - (v + K)
                    sign(x_f - s_f)). AT A TIE x_f = s_f min and max each take half of the slope, sign(0) = 0, as torch.minimum
                    and torch.maximum: halfway between the two one-sided slopes, on every column and the host
  ConstantKernel, WhiteKernel   nothing (a white kernel's noise lies on the diagonal, where it is a constant)
  Sum, Product, Exponentiation  the sum's, the product's and the power's rules over the kernels inside
  PairwiseKernel    the named kernel of its metric
  CompoundKernel    one matrix a kernel on a last axis: the sum of each kernel's rule at its own matrix of W

IN THETA (lane w1097), the logarithms of the free numbers, given as a tensor to clone_with_theta: dtheta_f = sum_ij W_ij
dK_ij / dtheta_f, and dK / dtheta is the kernel's own (eval_gradient=True, the body a Gaussian process' fit climbs by), made
with the recorded call and kept. K(X, Y) with a Y is the block of the matrix of both sets of rows, for eval_gradient takes no Y.
WHERE THE ROWS MOVE BESIDE THETA (audit w1097a) the rule in X and Y reads no number that theta moves: such a number is its
place in theta (kernel_methods/kernel_text.mojo `member_theta_text`), and the programs read it from exp(theta), so a loop
that moves both binds its rule once. A kernel inside another is then made of its numbers as tensors, and a sum's, a product's
and a power's own values are session operations on the kernels' inside it. A PairwiseKernel's gamma g is the kernel at 1 of
the rows times sqrt(g) (rbf, poly, sigmoid) or g (laplacian, chi2).

A kernel of one matrix (Y left out) moves with both of its rows: dX is the rule at W + W^T; the pairs of a row with
itself, whose value is a constant, are not refused and add nothing.

CARE: built once per binding. A backward calls each kernel value it needs once; `laplacian`, the chi2 kernels, MinMax and
its guard hold n x m x d words; theta's gradient n x n words a free number, (n + m) x (n + m) with a Y. State: none. Unsafe memory operations: none."""
from checks.numerics import identical_log64
from core.d64_words import dsqrt64  # the owned float64 sqrt: host numbers that enter the gradient's bits
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JSON_STRING, json_parse, json_kind, json_count, json_item, json_member,
    json_string, json_number_int,
)
from core.native_json_value import json_float_text as _number_text
from core.json_schema_value import json_number_value
from core.member_schema_types import SCHEMA_VALUE_TEXT
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from kernel_methods.kernel_text import kernel_numbers, kernel_children
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LE, RULE_NE,
)
from autograd.member_rule_kit import (
    member_keep, member_kept, member_read, member_shaped, member_softmax, member_setting_refuse, MEMBER_FIT_THETA, MR_EXP,
    MR_LOG, MR_SIN,
)
from autograd.rankn import ShapeN

comptime _PI: Float64 = 3.141592653589793

# ------------------------------------------------------------------ the named kernels


@fieldwise_init
struct PairKernel(Copyable, Movable):
    """A named kernel and its numbers. `degree` is whole and at least 1."""
    var kind: String
    var gamma: Float64
    var offset: Float64
    var degree: Int


def pair_kernel_known(kind: String) -> Bool:
    return (kind == "linear" or kind == "rbf" or kind == "poly" or kind == "sigmoid" or kind == "laplacian"
            or kind == "cosine" or kind == "chi2" or kind == "additive_chi2")


def _pair_call(mut p: RuleProgram, name: String, more: String, x: Int, s: Int) raises -> Int:
    var dims: List[Int] = [p.dim(x, 0), p.dim(s, 0)]
    return p.call(name, [x, s], rule_mark(String("X"), 0) + ", " + rule_mark(String("Y"), 1) + more, dims)


def pair_kernel_value(mut p: RuleProgram, k: PairKernel, x: Int, s: Int) raises -> Int:
    """K(x, s) by the library's public function."""
    var gamma = String(", \"gamma\": ") + String(k.gamma)
    if k.kind == "linear":
        return _pair_call(p, String("metrics.pairwise.linear_kernel"), String(""), x, s)
    if k.kind == "rbf":
        return _pair_call(p, String("metrics.pairwise.rbf_kernel"), gamma, x, s)
    if k.kind == "poly":
        return _pair_call(p, String("metrics.pairwise.polynomial_kernel"),
                          gamma + ", \"degree\": " + String(k.degree) + ", \"coef0\": " + String(k.offset), x, s)
    if k.kind == "sigmoid":
        return _pair_call(p, String("metrics.pairwise.sigmoid_kernel"), gamma + ", \"coef0\": " + String(k.offset), x, s)
    if k.kind == "laplacian":
        return _pair_call(p, String("metrics.pairwise.laplacian_kernel"), gamma, x, s)
    if k.kind == "chi2":
        return _pair_call(p, String("metrics.pairwise.chi2_kernel"), gamma, x, s)
    if k.kind == "additive_chi2":
        return _pair_call(p, String("metrics.pairwise.additive_chi2_kernel"), String(""), x, s)
    return _pair_call(p, String("metrics.pairwise.cosine_similarity"), String(""), x, s)


def _towards(mut p: RuleProgram, w: Int, x: Int, s: Int) raises -> Int:
    """sum_j w_ij (s_j - x_i)."""
    var towards = p.matmul(w, s)
    var total = p.sum(w, [1])
    var away = p.mul(x, total)
    return p.sub(towards, away)


def _pairs(mut p: RuleProgram, x: Int, s: Int, mut rows: Int, mut marks: Int) raises:
    """x as (n, 1, d) and s as (1, m, d)."""
    var d = p.dim(x, 1)
    rows = p.reshape(x, [p.dim(x, 0), 1, d])
    marks = p.reshape(s, [1, p.dim(s, 0), d])


def _over_marks(mut p: RuleProgram, w: Int, cells: Int) raises -> Int:
    """sum_j w_ij cells_ijk."""
    var n = p.dim(cells, 0)
    var d = p.dim(cells, 2)
    var weight = p.reshape(w, [n, p.dim(cells, 1), 1])
    var parts = p.mul(cells, weight)
    var total = p.sum(parts, [1])
    return p.reshape(total, [n, d])


def _or_one(mut p: RuleProgram, a: Int) raises -> Int:
    """a, and 1 where it is 0."""
    var none = p.number(a, Float32(0))
    var empty = p.compare(RULE_EQ, a, none)
    return p.add(a, empty)


def _length(mut p: RuleProgram, x: Int) raises -> Int:
    """The Euclidean length of each row, 1 for a row of zeros."""
    var square = p.mul(x, x)
    var total = p.sum(square, [1])
    var root = p.sqrt(total)
    return _or_one(p, root)


def pair_kernel_pull(mut p: RuleProgram, k: PairKernel, w: Int, x: Int, s: Int, value: Int) raises -> Int:
    """The gradient of x under the gradient `w` of K(x, s) (module note); `value`: K where the program holds it, else -1."""
    if k.kind == "linear":
        return p.matmul(w, s)
    if k.kind == "poly":
        # (the power one lower is no kernel at degree 1 and 2, so it is taken of the inner product itself)
        var weight = w
        if k.degree > 1:
            var s_turned = p.transpose(s)
            var cross = p.matmul(x, s_turned)
            var scaled = p.scale(cross, Float32(k.gamma))
            var by = p.number(scaled, Float32(k.offset))
            var base = p.add(scaled, by)
            var less = p.whole_power(base, k.degree - 1)
            weight = p.mul(w, less)
        var pulled = p.matmul(weight, s)
        return p.scale(pulled, Float32(k.gamma * Float64(k.degree)))
    if k.kind == "cosine":
        var length = _length(p, x)
        var marks = _length(p, s)
        var unit = p.div(x, length)
        var unit_s = p.div(s, marks)
        var towards = p.matmul(w, unit_s)
        var product = p.mul(unit, towards)
        var along = p.sum(product, [1])
        var part = p.mul(unit, along)
        var across = p.sub(towards, part)
        return p.div(across, length)
    if k.kind == "additive_chi2":
        return _chi2_pull(p, w, x, s, 1.0)
    var held = value if value >= 0 else pair_kernel_value(p, k, x, s)
    if k.kind == "sigmoid":
        var square = p.mul(held, held)
        var one = p.number(square, Float32(1))
        var slope = p.sub(one, square)
        var weight = p.mul(w, slope)
        var pulled = p.matmul(weight, s)
        return p.scale(pulled, Float32(k.gamma))
    var m = p.mul(w, held)
    if k.kind == "rbf":
        var pulled = _towards(p, m, x, s)
        return p.scale(pulled, Float32(2.0 * k.gamma))
    if k.kind == "chi2":
        return _chi2_pull(p, m, x, s, k.gamma)
    var rows = -1
    var marks = -1
    _pairs(p, x, s, rows, marks)
    var apart = p.sub(rows, marks)
    var side = p.sign(apart)
    var total = _over_marks(p, m, side)
    return p.scale(total, Float32(-k.gamma))


def _chi2_pull(mut p: RuleProgram, w: Int, x: Int, s: Int, gamma: Float64) raises -> Int:
    var rows = -1
    var marks = -1
    _pairs(p, x, s, rows, marks)
    var both = p.add(rows, marks)
    var safe = _or_one(p, both)
    var ratio = p.div(marks, safe)
    var square = p.mul(ratio, ratio)
    var weighted = _over_marks(p, w, square)
    var four = p.scale(weighted, Float32(4))
    var total = p.sum(w, [1])
    var apart = p.sub(four, total)
    return p.scale(apart, Float32(gamma))


def _twice_most(mut p: RuleProgram, x: Int, s: Int, apart: Int) raises -> Int:
    """2 sum_f max(x_if, s_jf), (n, m), as sum x_i + sum s_j + sum |x_i - s_j|: `apart` the differences (n, m, d)."""
    var rows = p.sum(x, [1])
    var marks = p.sum(s, [1])
    var marks_turned = p.transpose(marks)
    var both = p.add(rows, marks_turned)
    var far = p.abs(apart)
    var total = p.sum(far, [2])
    var cells = p.reshape(total, [p.dim(x, 0), p.dim(s, 0)])
    return p.add(both, cells)


def _touching(mut q: RuleProgram, cells: Int, itself: Bool) raises -> Int:
    """1 where a pair's cell is not 0, a row with itself left out where the pairs are of one matrix with itself."""
    if not itself:
        return q.worst(cells)
    var others = q.pattern(q.dim(cells, 0), RULE_NE)
    var kept = q.mul(cells, others)
    return q.worst(kept)


def pair_kernel_guard(mut q: RuleProgram, k: PairKernel, x: Int, s: Int, itself: Bool) raises -> Int:
    """A line of the guard, not 0 where the kernel has no derivative; -1: it has one everywhere."""
    if k.kind == "laplacian":
        var rows = -1
        var marks = -1
        _pairs(q, x, s, rows, marks)
        var same = q.compare(RULE_EQ, rows, marks)
        var any = q.largest(same, [2])
        var cells = q.reshape(any, [q.dim(x, 0), q.dim(s, 0)])
        return _touching(q, cells, itself)
    if k.kind == "cosine":
        var square = q.mul(x, x)
        var total = q.sum(square, [1])
        var none = q.number(total, Float32(0))
        var empty = q.compare(RULE_EQ, total, none)
        return q.worst(empty)
    return -1


#: the words of a kernel's guard
comptime PAIR_KERNEL_REFUSAL: StaticString = "a kernel of distances or directions has no derivative where a row meets a fitted one, or is all zeros"

# ------------------------------------------------------------------ the kernel objects


@fieldwise_init
struct KernelNode(Copyable, Movable):
    """One kernel object: its class, its construction as the members of a JSON object, its numbers (what they are is the
    class's), a word (PairwiseKernel's metric) and the kernels inside it, by their places in the tree. `lengths_at` and
    `numbers_at`: where in theta the length scales begin and where each number is, -1 for one the rule is bound with (then
    `lengths` and `numbers` hold it; of a place they hold 1, and `lengths` as many as there are)."""
    var name: String
    var members: String
    var lengths: List[Float64]
    var numbers: List[Float64]
    var word: String
    var inside: List[Int]
    var lengths_at: Int
    var numbers_at: List[Int]


def _numbers_text(values: List[Float64]) -> String:
    if len(values) == 1:
        return _number_text(values[0])
    var text = String("[")
    for k in range(len(values)):  # small-loop(a kernel's length scales: one a column)
        text += (", " if k > 0 else "") + _number_text(values[k])
    return text + "]"


def _kernel_scaled(name: String) -> Bool:
    return name == "RBF" or name == "Matern" or name == "RationalQuadratic" or name == "ExpSineSquared"


def _kernel_add(name: String, values: List[List[Float64]], places: List[Int], word: String, inside: List[Int],
                mut tree: List[KernelNode]) raises -> Int:
    """The object of class `name` with its numbers in `kernel_numbers`' order at the end of the tree; its place, -1 for a
    class or a value without a rule. `places`: each number's place in theta, -1 for one that is bound; empty: all are."""
    var keys = kernel_numbers(name)
    if len(keys) == 0 and len(inside) == 0:
        return -1
    var one = KernelNode(name.copy(), String(""), List[Float64](), List[Float64](), word.copy(), inside.copy(), -1,
                         List[Int]())
    for k in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
        if len(values[k]) == 0:
            return -1
        var place = places[k] if len(places) > 0 else -1
        if k == 0 and _kernel_scaled(name):
            one.lengths = values[k].copy()
            one.lengths_at = place
        elif len(values[k]) != 1:
            return -1
        else:
            one.numbers.append(values[k][0])
            one.numbers_at.append(place)
        one.members += (", " if k > 0 else "") + String("\"") + keys[k] + "\": " + _numbers_text(values[k])
    if name == "Matern" and one.numbers[0] - one.numbers[0] != 0.0:
        one.name = String("RBF")  # (nu = inf: the Gaussian)
        one.members = String("\"length_scale\": ") + _numbers_text(one.lengths)
        one.numbers.clear()
        one.numbers_at.clear()
    if name == "PairwiseKernel":
        one.members += String(", \"metric\": \"") + word + "\""
    var parts = kernel_children(name)
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        ref child = tree[inside[k]]
        one.members += (", " if one.members.byte_length() > 0 else "") + String("\"") + parts[k] + "\": {\"@make\": \""
        one.members += child.name + "\"" + (", " if child.members.byte_length() > 0 else "") + child.members + "}"
    tree.append(one^)
    return len(tree) - 1


def _kernel_read(doc: JsonDoc, node: Int, mut tree: List[KernelNode]) raises -> Int:
    """The kernel object a JSON construction {"@make": class, its numbers and kernels} describes, its insides first."""
    if json_kind(doc, node) != JSON_OBJECT:
        return -1
    var made = json_member(doc, node, String("@make"))
    if made < 0 or json_kind(doc, made) != JSON_STRING:
        return -1
    var name = json_string(doc, made)
    var inside = List[Int]()
    var parts = kernel_children(name)
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        var at = json_member(doc, node, parts[k])
        var one = _kernel_read(doc, at, tree) if at >= 0 else -1
        if one < 0:
            return -1
        inside.append(one)
    var keys = kernel_numbers(name)
    var values = List[List[Float64]]()
    var places = List[Int]()
    for k in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
        var at = json_member(doc, node, keys[k])
        var found = List[Float64]()
        var place = -1
        if at >= 0 and json_kind(doc, at) == JSON_OBJECT:  # ({"@theta": place, "count": n}: `member_theta_text`)
            place = json_number_int(doc, json_member(doc, at, String("@theta")))
            for _ in range(json_number_int(doc, json_member(doc, at, String("count")))):  # small-loop(as below)
                found.append(1.0)
        places.append(place)
        if at >= 0 and json_kind(doc, at) == JSON_NUMBER:
            found.append(json_number_value(doc.text[at]))
        elif at >= 0 and json_kind(doc, at) == JSON_ARRAY:
            for i in range(json_count(doc, at)):  # small-loop(the length scales: one a column)
                found.append(json_number_value(doc.text[json_item(doc, at, i)]))
        values.append(found^)
    var word = json_member(doc, node, String("metric"))
    return _kernel_add(name, values, places, json_string(doc, word) if word >= 0 else String(""), inside, tree)


def kernel_tree_of(text: String, mut tree: List[KernelNode]) raises -> Int:
    """The tree of the kernel object whose construction is the JSON text `text` (kernel_methods/kernel_text.mojo
    `member_kernel_text`); the root's place, -1 without a rule or without a text."""
    if text.byte_length() == 0:
        return -1
    var doc = JsonDoc()
    var root = json_parse(doc, List[UInt8](text.as_bytes()))
    return _kernel_read(doc, root, tree)


def _call_tree(call: RuleCall, name: String, mut tree: List[KernelNode]) raises -> Int:
    """The tree of the object whose method the call is, from its own parameters."""
    var inside = List[Int]()
    var parts = kernel_children(name)
    for k in range(len(parts)):  # small-loop(the kernels inside: one or two)
        var one = kernel_tree_of(_object_text(call, parts[k]), tree)
        if one < 0:
            return -1
        inside.append(one)
    var keys = kernel_numbers(name)
    var values = List[List[Float64]]()
    for k in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
        var at = call.at(keys[k])
        var found = List[Float64]()
        if at >= 0:
            found = call.values[at].numbers.copy()
            if len(found) == 0 and call.values[at].kind != SCHEMA_VALUE_TEXT:
                found.append(call.values[at].number)
        values.append(found^)
    if call.at("pairwise_kernels_kwargs") >= 0:
        return -1
    return _kernel_add(name, values, List[Int](), call.text("metric", String("")), inside, tree)


def _object_text(call: RuleCall, key: String) -> String:
    """The construction of the kernel object parameter `key` holds, as its value carries it (nothing: not read)."""
    var at = call.at(key)
    return call.values[at].text.copy() if at >= 0 else String("")


struct KernelRead(Movable):
    """The kernel objects of one program, each node's value computed at most once."""
    var x: Int
    var s: Int
    var itself: Bool
    var values: List[Int]
    #: the value that holds the theta the object was cloned with, and exp of it as one line, made when first read; -1: the
    #: rule is bound with every number
    var theta: Int
    var free: Int

    def __init__(out self, x: Int, s: Int, itself: Bool, count: Int):
        self.x = x
        self.s = s
        self.itself = itself
        self.values = List[Int](length=count, fill=-1)
        self.theta = -1
        self.free = -1

    def numbers(mut self, mut p: RuleProgram, at: Int, count: Int) raises -> Int:
        """The free numbers at .. at + count - 1 of theta's order, (count,)."""
        if self.free < 0:
            var line = p.line(self.theta)
            self.free = p._unary(MR_EXP, line)
        return p.narrow(self.free, 0, at, count)

    def number(mut self, mut p: RuleProgram, k: KernelNode, which: Int) raises -> Int:
        """Number `which` of an object, (1, 1)."""
        if k.numbers_at[which] < 0:
            return p.full([1, 1], Float32(k.numbers[which]))
        var one = self.numbers(p, k.numbers_at[which], 1)
        return p.reshape(one, [1, 1])

    def over_lengths(mut self, mut p: RuleProgram, k: KernelNode, a: Int, back: Bool) raises -> Int:
        """`_over_lengths` by the object's own length scales, bound or free."""
        if k.lengths_at < 0:
            return _over_lengths(p, a, k.lengths, back)
        var line = self.numbers(p, k.lengths_at, len(k.lengths))
        var each = p.reshape(line, [1, len(k.lengths)])
        if back:
            each = p.mul(each, each)
        return p.div(a, each)

    def made(mut self, mut p: RuleProgram, k: KernelNode) raises -> Int:
        """The object itself, a state of the program: a free number is a setting that is a tensor (autograd/member_node.mojo).
        Of an object without kernels inside where theta is held."""
        if self.theta < 0:
            return p.node(OPS_FUNCTION, List[Int](),
                          fn_node_words(k.name, String("{\"@new\": {") + k.members + "}}"),
                          List[Float32](), ShapeN.of([1]))
        var keys = kernel_numbers(k.name)
        var args = List[Int]()
        var text = String("{\"@new\": {")
        var which = 0
        for i in range(len(keys)):  # small-loop(a kernel's numbers: one or two)
            var scaled = i == 0 and _kernel_scaled(k.name)
            var place = k.lengths_at if scaled else k.numbers_at[which]
            text += (", " if i > 0 else "") + String("\"") + keys[i] + "\": "
            if place >= 0:
                text += "{\"@value\": " + String(len(args)) + "}"
                var held = self.numbers(p, place, len(k.lengths) if scaled else 1)
                args.append(held)
            else:
                text += _numbers_text(k.lengths) if scaled else _number_text(k.numbers[which])
            if not scaled:
                which += 1
        if k.name == "PairwiseKernel":
            text += String(", \"metric\": \"") + k.word + "\""
        return p.node(OPS_FUNCTION, args, fn_node_words(k.name, text + "}}"), List[Float32](), ShapeN.of([1]))

    def value(mut self, mut p: RuleProgram, tree: List[KernelNode], at: Int) raises -> Int:
        """The object's own matrix K(x, s): made and called as the library's callers do (one body)."""
        if self.values[at] >= 0:
            return self.values[at]
        if self.theta >= 0 and len(tree[at].inside) > 0:
            # (a kernel of kernels whose numbers move: from the values inside, module note)
            var one = self.value(p, tree, tree[at].inside[0])
            if tree[at].name == "Exponentiation":
                var power = tree[at].numbers[0]
                self.values[at] = p.whole_power(one, Int(power)) if _whole(power) else p.power(one, Float32(power))
                return self.values[at]
            var two = self.value(p, tree, tree[at].inside[1])
            self.values[at] = p.add(one, two) if tree[at].name == "Sum" else p.mul(one, two)
            return self.values[at]
        if tree[at].name == "RBF":
            # (the same cell as the public rbf_kernel of the scaled rows at gamma 1/2, kernel_methods/kernel_cells.mojo
            # `exp_kernel_cell`: no object is made for the commonest kernel)
            var x = self.x
            var s = self.s
            var u = self.over_lengths(p, tree[at], x, False)
            var v = self.over_lengths(p, tree[at], s, False)
            var plain = PairKernel(String("rbf"), 0.5, 0.0, 1)
            self.values[at] = pair_kernel_value(p, plain, u, v)
        else:
            var made = self.made(p, tree[at])
            var words = String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}")
            var args: List[Int] = [made, self.x]
            if not self.itself:
                words += ", \"Y\": {\"@input\": 2}"
                args.append(self.s)
            self.values[at] = p.node(OPS_FUNCTION, args, fn_node_words(tree[at].name + ".__call__", words + "}"),
                                     List[Float32](), ShapeN.of([p.dim(self.x, 0), p.dim(self.s, 0)]))
        return self.values[at]


def _over_lengths(mut p: RuleProgram, a: Int, lengths: List[Float64], back: Bool) raises -> Int:
    """a over the length scales a column, or (`back`) over their squares."""
    if len(lengths) == 1:
        var one = lengths[0] * lengths[0] if back else lengths[0]
        return p.scale(a, Float32(1.0 / one))
    var parts = List[Int]()
    for k in range(len(lengths)):  # small-loop(the length scales: one a column)
        var one = lengths[k] * lengths[k] if back else lengths[k]
        parts.append(p.full([1, 1], Float32(one)))
    var line = p.join(parts, 1)
    return p.div(a, line)


def _distance(mut p: RuleProgram, metric: String, x: Int, s: Int) raises -> Int:
    var dims: List[Int] = [p.dim(x, 0), p.dim(s, 0)]
    return p.call(String("spatial.distance.cdist"), [x, s], rule_mark(String("XA"), 0) + ", "
                  + rule_mark(String("XB"), 1) + ", \"metric\": \"" + metric + "\"", dims)


def _over_distance(mut p: RuleProgram, a: Int, r: Int) raises -> Int:
    """a / r, and 0 where r is 0 (a row on a mark adds nothing: its difference is 0)."""
    var none = p.number(r, Float32(0))
    var away = p.compare(RULE_GT, r, none)
    var safe = _or_one(p, r)
    var part = p.div(a, safe)
    return p.mul(part, away)


def _exp_less(mut p: RuleProgram, a: Int) raises -> Int:
    var less = p.scale(a, Float32(-1))
    return p._unary(MR_EXP, less)


def kernel_pull(mut p: RuleProgram, tree: List[KernelNode], at: Int, w: Int, mut read_of: KernelRead) raises -> Int:
    """The gradient of x under the gradient `w` of the object's K(x, s) (module note); -1: none, K is a constant of x."""
    ref k = tree[at]
    if k.name == "ConstantKernel" or k.name == "WhiteKernel":
        return -1
    if k.name == "Sum" or k.name == "Product":
        var first = w
        var second = w
        if k.name == "Product":
            var one = read_of.value(p, tree, k.inside[0])
            var two = read_of.value(p, tree, k.inside[1])
            first = p.mul(w, two)
            second = p.mul(w, one)
        var a = kernel_pull(p, tree, k.inside[0], first, read_of)
        var b = kernel_pull(p, tree, k.inside[1], second, read_of)
        if a < 0 or b < 0:
            return max(a, b)
        return p.add(a, b)
    if k.name == "Exponentiation":
        var power = k.numbers[0]
        var weight = w
        if power != 1.0:
            var inner = read_of.value(p, tree, k.inside[0])
            var less = p.whole_power(inner, Int(power) - 1) if _whole(power) else p.power(inner, Float32(power - 1.0))
            weight = p.mul(w, less)
        var scaled = p.scale(weight, Float32(power))
        return kernel_pull(p, tree, k.inside[0], scaled, read_of)
    var x = read_of.x
    var s = read_of.s
    if k.name == "PairwiseKernel":
        var named = _pairwise(k)
        var given = w
        if read_of.itself and (named.kind == "chi2" or named.kind == "additive_chi2"):
            # (a row with itself is a constant; where one of its values is 0 the kernel's slope from above, which is that of
            # one row moving alone, would be counted for it)
            var others = p.pattern(p.dim(w, 0), RULE_NE)
            given = p.mul(w, others)
        if k.numbers_at[0] >= 0 and named.kind != "linear" and named.kind != "cosine" and named.kind != "additive_chi2":
            # (gamma is a free number: the kernel at gamma 1 of the scaled rows, module note)
            var factor = read_of.number(p, k, 0)
            if named.kind != "laplacian" and named.kind != "chi2":
                factor = p.sqrt(factor)
            named.gamma = 1.0
            var u = p.mul(x, factor)
            var v = p.mul(s, factor)
            var moved = pair_kernel_pull(p, named, given, u, v, -1)
            return p.mul(moved, factor)
        return pair_kernel_pull(p, named, given, x, s, -1)
    if k.name == "DotProduct":
        return p.matmul(w, s)
    if k.name == "TanimotoKernel":
        var s_turned = p.transpose(s)
        var shared = p.matmul(x, s_turned)
        var xx = p.mul(x, x)
        var ss = p.mul(s, s)
        var rows = p.sum(xx, [1])
        var marks = p.sum(ss, [1])
        var marks_turned = p.transpose(marks)
        var both = p.add(rows, marks_turned)
        var union = p.sub(both, shared)
        var safe = _or_one(p, union)
        var square = p.mul(safe, safe)
        var over = p.div(w, square)
        var toward = p.mul(over, both)  # D + N is |x|^2 + |s|^2
        var pulled = p.matmul(toward, s)
        var away = p.mul(over, shared)
        var total = p.sum(away, [1])
        var from_rows = p.mul(x, total)
        var twice = p.scale(from_rows, Float32(2))
        var apart = p.sub(pulled, twice)
        if k.numbers_at[0] >= 0:
            var variance = read_of.number(p, k, 0)
            return p.mul(apart, variance)
        return p.scale(apart, Float32(k.numbers[0]))
    if k.name == "MinMaxKernel":
        # (module note: with c = w / (2 B), sum_j c (v - K) less sum_j c (v + K) sign(x - s))
        var value = read_of.value(p, tree, at)
        var rows = -1
        var marks = -1
        _pairs(p, x, s, rows, marks)
        var apart = p.sub(rows, marks)
        var side = p.sign(apart)
        var twice = _twice_most(p, x, s, apart)
        var safe = _or_one(p, twice)
        var share = p.div(w, safe)
        var most = read_of.number(p, k, 0)
        var short = p.sub(most, value)
        var both = p.add(most, value)
        var up = p.mul(share, short)
        var gained = p.sum(up, [1])
        var down = p.mul(share, both)
        var lost = _over_marks(p, down, side)
        return p.sub(gained, lost)
    var weight: Int
    if k.name == "ExpSineSquared":
        var value = read_of.value(p, tree, at)
        var far = _distance(p, String("euclidean"), x, s)
        var period = -1  # (its value where it is a free number)
        if k.numbers_at[0] >= 0:
            period = read_of.number(p, k, 0)
        var around = Float32(2.0 * _PI) if period >= 0 else Float32(2.0 * _PI / k.numbers[0])
        var turn = p.scale(far, around)
        if period >= 0:
            turn = p.div(turn, period)
        var sine = p._unary(MR_SIN, turn)
        var slope = _over_distance(p, sine, far)
        var part = p.mul(w, value)
        var product = p.mul(part, slope)
        weight = p.scale(product, around)
        if period >= 0:
            weight = p.div(weight, period)
    elif k.name == "RBF":
        var value = read_of.value(p, tree, at)
        weight = p.mul(w, value)
    else:
        var u = read_of.over_lengths(p, k, x, False)
        var v = read_of.over_lengths(p, k, s, False)
        if k.name == "RationalQuadratic":
            var value = read_of.value(p, tree, at)
            var square = _distance(p, String("sqeuclidean"), u, v)
            var over: Int
            if k.numbers_at[0] >= 0:
                var alpha = read_of.number(p, k, 0)
                var half = p.scale(square, Float32(0.5))
                over = p.div(half, alpha)
            else:
                over = p.scale(square, Float32(0.5 / k.numbers[0]))
            var one = p.number(over, Float32(1))
            var base = p.add(over, one)
            var part = p.mul(w, value)
            weight = p.div(part, base)
        else:
            var far = _distance(p, String("euclidean"), u, v)
            weight = _matern(p, tree, at, w, far, read_of)
    var pulled = _towards(p, weight, x, s)
    return read_of.over_lengths(p, k, pulled, True)


def _matern(mut p: RuleProgram, tree: List[KernelNode], at: Int, w: Int, r: Int, mut read_of: KernelRead) raises -> Int:
    """The weight of a Matern kernel at the scaled distances r (module note)."""
    var nu = tree[at].numbers[0]
    if nu == 0.5:
        var value = read_of.value(p, tree, at)
        var part = p.mul(w, value)
        return _over_distance(p, part, r)
    if nu == 1.5:
        var a = p.scale(r, Float32(dsqrt64(3.0)))
        var decay = _exp_less(p, a)
        var part = p.mul(w, decay)
        return p.scale(part, Float32(3))
    if nu == 2.5:
        var a = p.scale(r, Float32(dsqrt64(5.0)))
        var decay = _exp_less(p, a)
        var one = p.number(a, Float32(1))
        var up = p.add(a, one)
        var shape = p.mul(up, decay)
        var part = p.mul(w, shape)
        return p.scale(part, Float32(5.0 / 3.0))
    # c z^(nu - 1) K_(nu - 1)(z) with c = 2^(1 - nu) / Gamma(nu), its logarithms summed: each factor alone leaves float32
    var z = p.scale(r, Float32(dsqrt64(2.0 * nu)))
    var safe = _or_one(p, z)
    var order = p.full([1, 1], Float32(nu - 1.0))
    var shape_of = p.dims(z)
    var bessel = p.call(String("special.kve"), [order, safe], rule_mark(String("v"), 0) + ", " + rule_mark(String("z"), 1),
                        shape_of)
    var log_bessel = p._unary(MR_LOG, bessel)
    var log_z = p._unary(MR_LOG, safe)
    var raised = p.scale(log_z, Float32(nu - 1.0))
    var both = p.add(log_bessel, raised)
    var whole = p.full([1, 1], Float32(nu))
    var log_gamma = p.call(String("special.gammaln"), [whole], rule_mark(String("x"), 0), [1, 1])
    var less = p.sub(both, log_gamma)
    var decayed = p.sub(less, safe)
    var by = p.number(decayed, Float32((1.0 - nu) * identical_log64(2.0)))
    var total = p.add(decayed, by)
    var value = p._unary(MR_EXP, total)
    var none = p.number(z, Float32(0))
    var away = p.compare(RULE_GT, z, none)
    var kept = p.mul(value, away)
    var part = p.mul(w, kept)
    return p.scale(part, Float32(2.0 * nu))


def _whole(v: Float64) -> Bool:
    return v >= 1.0 and v <= 1024.0 and v == Float64(Int(v))


def _pairwise(k: KernelNode) -> PairKernel:
    """PairwiseKernel's named kernel, at the defaults of the numbers it takes no other of."""
    var kind = k.word.copy()
    if kind == "polynomial":
        kind = String("poly")
    return PairKernel(kind^, k.numbers[0], 1.0, 3)


def kernel_guard(mut q: RuleProgram, tree: List[KernelNode], at: Int, mut read_of: KernelRead) raises -> Int:
    """A line of the guard, not 0 where the object has no derivative; -1: it has one everywhere."""
    ref k = tree[at]
    if len(k.inside) > 0:
        var flag = -1
        for j in range(len(k.inside)):  # small-loop(the kernels inside: one or two)
            var one = kernel_guard(q, tree, k.inside[j], read_of)
            if one >= 0:
                flag = one if flag < 0 else q.add(flag, one)
        if k.name == "Exponentiation" and not _whole(k.numbers[0]):
            var inner = read_of.value(q, tree, k.inside[0])
            var none = q.number(inner, Float32(0))
            var under = q.compare(RULE_LE, inner, none)
            var one = q.worst(under)
            flag = one if flag < 0 else q.add(flag, one)
        return flag
    if k.name == "PairwiseKernel":
        return pair_kernel_guard(q, _pairwise(k), read_of.x, read_of.s, read_of.itself)
    if k.name == "Matern" and k.numbers[0] <= 0.5:
        var far = _distance(q, String("euclidean"), read_of.x, read_of.s)
        var none = q.number(far, Float32(0))
        var touch = q.compare(RULE_EQ, far, none)
        return _touching(q, touch, read_of.itself)
    if k.name == "TanimotoKernel":
        # (two rows of zeros share nothing: the ratio 0 / 0 is set, and jumps beside it)
        var xx = q.mul(read_of.x, read_of.x)
        var ss = q.mul(read_of.s, read_of.s)
        var rows = q.sum(xx, [1])
        var marks = q.sum(ss, [1])
        var turned = q.transpose(marks)
        var both = q.add(rows, turned)
        var none = q.number(both, Float32(0))
        var empty = q.compare(RULE_EQ, both, none)
        return q.worst(empty)
    if k.name == "MinMaxKernel":
        # (the same of the sums of maxima; the pair of a row with itself is the constant v)
        var rows = -1
        var marks = -1
        _pairs(q, read_of.x, read_of.s, rows, marks)
        var apart = q.sub(rows, marks)
        var twice = _twice_most(q, read_of.x, read_of.s, apart)
        var none = q.number(twice, Float32(0))
        var empty = q.compare(RULE_EQ, twice, none)
        return _touching(q, empty, read_of.itself)
    return -1


def _served(tree: List[KernelNode], d: Int) -> Bool:
    """Whether every object of the tree has numbers the rules read."""
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        if len(tree[k].lengths) > 1 and len(tree[k].lengths) != d:
            return False
        if tree[k].name == "PairwiseKernel" and not pair_kernel_known(_pairwise(tree[k]).kind):
            return False
        if tree[k].name == "Matern" and tree[k].numbers[0] < 0.5:
            return False  # (its slope at a fitted row is not bounded)
    return True


def member_object_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """The rule of a kernel object's own `__call__`: X, Y where one is given, and the theta it was cloned with."""
    var name = String(call.name[byte=:call.name.find(".")])
    var compound = name == "CompoundKernel"
    var y = call.array("Y")
    var count = 2 if y < 0 else 3
    var theta = -1
    var by_theta = call.at(String("@set:") + MEMBER_FIT_THETA)
    if call.named("@fit"):  # (lane w1097: a kernel made with tensors; theta is the one the rule reads)
        if by_theta < 0 or len(call.in_shapes) != count + 1:
            return member_setting_refuse(call, r)
        theta = count
    elif len(call.in_shapes) != count:
        return False
    if (call.complex or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != (3 if compound else 2)
            or (y >= 0 and (call.in_ids[y] or call.in_shapes[y].ndim != 2))):
        return False
    var n = call.out_shape.d[0]
    var m = call.out_shape.d[1]
    var kernels = call.out_shape.d[2] if compound else 1
    var by_y = y >= 0 and r.wants(y)
    var moves = r.wants(x) or by_y
    var trees = List[List[KernelNode]]()
    var roots = List[Int]()
    if moves:  # (theta alone: its gradient reads no number of the kernel)
        # (with a theta the object as the text of its places in it, module note WHERE THE ROWS MOVE BESIDE THETA)
        var found: Bool
        if theta >= 0:
            found = _text_trees(call.values[by_theta].text, compound, trees, roots)
        else:
            found = _call_trees(call, name, trees, roots)
        if not found or len(roots) != kernels:
            return False
        for k in range(kernels):  # small-loop(a compound's kernels; one for every other object)
            if not _served(trees[k], call.in_shapes[x].d[1]):
                return False
    var slopes = -1
    if r.wants(theta):
        slopes = _theta_slopes(call, r, x, y, theta, n, m, kernels, compound, state)
        if slopes < 0:
            return False
    var given = -1
    var marks = -1
    var values = -1
    if moves:
        given = r.keep_input(x)
        marks = given if y < 0 else r.keep_input(y)
        values = r.keep_answer()
    var held = r.keep_input(theta) if moves and theta >= 0 else -1
    var gradients = r.gradient()
    if slopes >= 0:
        var dims = r.forward.shapes[theta].dims()
        var total = _theta_pull(r.backward, gradients, slopes, n * m, kernels, dims)
        r.give(theta, total)
    var flag = -1
    for k in range(len(roots)):  # small-loop(as above)
        ref tree = trees[k]
        var root = roots[k]
        ref p = r.backward
        var g = _one_kernel(p, gradients, k, n, m, compound)
        var value = _one_kernel(p, values, k, n, m, compound)
        var read_of = KernelRead(given, marks, y < 0, len(tree))
        read_of.values[root] = value
        read_of.theta = held
        if r.wants(x):
            var w = g
            if y < 0:
                var turned = p.transpose(g)
                w = p.add(g, turned)
            var back = kernel_pull(p, tree, root, w, read_of)
            if back >= 0:  # (a constant: nothing given, which is zeros)
                r.give(x, back)
        if by_y:
            var turned = p.transpose(g)
            var other = KernelRead(marks, given, False, len(tree))
            # (K(y, x) is K(x, y) turned: the kernels inside that X's rule computed are not computed again)
            for j in range(len(tree)):  # small-loop(a kernel's objects)
                if read_of.values[j] >= 0:
                    other.values[j] = p.transpose(read_of.values[j])
            other.theta = held
            var back = kernel_pull(p, tree, root, turned, other)
            if back >= 0:
                r.give(y, back)
        var asked = KernelRead(x, x if y < 0 else y, y < 0, len(tree))
        asked.theta = theta
        var one = kernel_guard(r.guard, tree, root, asked)
        if one >= 0:
            flag = one if flag < 0 else r.guard.add(flag, one)
        if by_y and _directions(tree):  # (a row of zeros of Y, where it moves; every other guard reads both rows alike)
            var turned_read = KernelRead(y, x, False, len(tree))
            turned_read.theta = theta
            var other_flag = kernel_guard(r.guard, tree, root, turned_read)
            if other_flag >= 0:
                flag = other_flag if flag < 0 else r.guard.add(flag, other_flag)
    if flag >= 0:
        r.refuse_if(flag, String(PAIR_KERNEL_REFUSAL))
    return True


def _directions(tree: List[KernelNode]) -> Bool:
    """Whether the tree holds a kernel of directions, whose guard reads its first rows alone (`pair_kernel_guard`)."""
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        if tree[k].name == "PairwiseKernel" and tree[k].word == "cosine":
            return True
    return False


def _diagonal_moves(k: KernelNode) -> Bool:
    """Whether the value of a kernel object without kernels inside at a row and itself moves with the row: that of a kernel of
    distances, directions or shares is a constant."""
    if k.name == "PairwiseKernel":
        var kind = _pairwise(k).kind
        return kind == "linear" or kind == "poly" or kind == "sigmoid"
    return k.name == "DotProduct"


def _diagonal_value(mut p: RuleProgram, tree: List[KernelNode], at: Int, x: Int, mut read_of: KernelRead) raises -> Int:
    """The object's own `diag` of the rows x, (n, 1), computed at most once (`read_of.values` holds a diagonal here)."""
    if read_of.values[at] >= 0:
        return read_of.values[at]
    var made = read_of.made(p, tree[at])
    var words = fn_node_words(tree[at].name + ".diag", String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
    var line = p.node(OPS_FUNCTION, [made, x], words, List[Float32](), ShapeN.of([p.dim(x, 0)]))
    read_of.values[at] = p.reshape(line, [p.dim(x, 0), 1])
    return read_of.values[at]


def _diagonal_pull(mut p: RuleProgram, tree: List[KernelNode], at: Int, w: Int, x: Int, mut read_of: KernelRead) raises -> Int:
    """The gradient of the rows x under the gradient `w`, (n, 1), of K(x_i, x_i); -1: that is a constant. With t = |x|^2,
    dt / dx = 2 x: DotProduct 1; of a PairwiseKernel linear 1, poly 3 g (g t + 1)^2, sigmoid g (1 - K^2)."""
    ref k = tree[at]
    if k.name == "Sum" or k.name == "Product":
        var first = w
        var second = w
        if k.name == "Product":
            var one = _diagonal_value(p, tree, k.inside[0], x, read_of)
            var two = _diagonal_value(p, tree, k.inside[1], x, read_of)
            first = p.mul(w, two)
            second = p.mul(w, one)
        var a = _diagonal_pull(p, tree, k.inside[0], first, x, read_of)
        var b = _diagonal_pull(p, tree, k.inside[1], second, x, read_of)
        if a < 0 or b < 0:
            return max(a, b)
        return p.add(a, b)
    if k.name == "Exponentiation":
        var weight = p.scale(w, Float32(k.numbers[0]))
        if k.numbers[0] > 1.0:
            var inner = _diagonal_value(p, tree, k.inside[0], x, read_of)
            var less = p.whole_power(inner, Int(k.numbers[0]) - 1)
            weight = p.mul(weight, less)
        return _diagonal_pull(p, tree, k.inside[0], weight, x, read_of)
    if not _diagonal_moves(k):
        return -1
    var slope = w
    if k.name == "PairwiseKernel":
        var named = _pairwise(k)
        if named.kind == "poly":
            var squares = p.mul(x, x)
            var t = p.sum(squares, [1])
            var scaled = p.scale(t, Float32(named.gamma))
            var by = p.number(scaled, Float32(named.offset))
            var base = p.add(scaled, by)
            var less = p.whole_power(base, named.degree - 1)
            var part = p.mul(w, less)
            slope = p.scale(part, Float32(named.gamma * Float64(named.degree)))
        elif named.kind == "sigmoid":
            var value = _diagonal_value(p, tree, at, x, read_of)
            var square = p.mul(value, value)
            var one = p.number(square, Float32(1))
            var less = p.sub(one, square)
            var part = p.mul(w, less)
            slope = p.scale(part, Float32(named.gamma))
    var pulled = p.mul(x, slope)
    return p.scale(pulled, Float32(2))


def member_diagonal_rule(call: RuleCall, mut r: RuleBuild, x: Int) raises -> Bool:
    """The rule of a kernel object's `diag` (audit w1097a): K(x_i, x_i) in the rows, a column a kernel for a CompoundKernel's."""
    if call.named("@fit"):  # (theta: `__call__` has its derivative)
        return member_setting_refuse(call, r)
    if call.complex or call.in_shapes[x].ndim != 2:
        return False
    var name = String(call.name[byte=:call.name.find(".")])
    var trees = List[List[KernelNode]]()
    var roots = List[Int]()
    if not _call_trees(call, name, trees, roots):
        return False
    var n = call.in_shapes[x].d[0]
    var kernels = len(roots)
    if call.out_shape.count() != n * kernels:
        return False
    for k in range(kernels):  # small-loop(a compound's kernels; one for every other object)
        if not _served(trees[k], call.in_shapes[x].d[1]):
            return False
        for j in range(len(trees[k])):  # small-loop(a kernel's objects)
            if trees[k][j].name == "Exponentiation" and not _whole(trees[k][j].numbers[0]):
                return False
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var table = p.reshape(g, [n, kernels])
    for k in range(kernels):  # small-loop(as above)
        var one = p.narrow(table, 1, k, 1)
        var read_of = KernelRead(given, given, True, len(trees[k]))
        var back = _diagonal_pull(p, trees[k], roots[k], one, given, read_of)
        if back >= 0:
            r.give(x, back)
    r.give_zero(x)  # (where every kernel's value at a row and itself is a constant)
    return True


def _call_trees(call: RuleCall, name: String, mut trees: List[List[KernelNode]], mut roots: List[Int]) raises -> Bool:
    """The object whose method the call is, one tree; a CompoundKernel's kernels, one each, from the list its value carries
    (kernel_methods/kernel_text.mojo `member_kernel_list_text`). False: one of them has no rule."""
    if name != "CompoundKernel":
        var tree = List[KernelNode]()
        roots.append(_call_tree(call, name, tree))
        trees.append(tree^)
        return roots[0] >= 0
    return _text_trees(_object_text(call, String("kernels")), True, trees, roots)


def _text_trees(text: String, listed_kernels: Bool, mut trees: List[List[KernelNode]], mut roots: List[Int]) raises -> Bool:
    """The trees of an object given as its construction, or (`listed_kernels`) of a list of them. False: one of them has no
    rule, or there is no text."""
    if text.byte_length() == 0:
        return False
    if not listed_kernels:
        var tree = List[KernelNode]()
        roots.append(kernel_tree_of(text, tree))
        trees.append(tree^)
        return roots[0] >= 0
    var doc = JsonDoc()
    var listed = json_parse(doc, List[UInt8](text.as_bytes()))
    for k in range(json_count(doc, listed)):  # small-loop(the compound's kernels)
        var tree = List[KernelNode]()
        var root = _kernel_read(doc, json_item(doc, listed, k), tree)
        if root < 0:
            return False
        roots.append(root)
        trees.append(tree^)
    return len(roots) > 0


def _one_kernel(mut p: RuleProgram, a: Int, k: Int, n: Int, m: Int, compound: Bool) raises -> Int:
    """Kernel k's matrix (n, m) of a compound's (n, m, kernels); every other object's own."""
    if not compound:
        return a
    var plane = p.narrow(a, 2, k, 1)
    return p.reshape(plane, [n, m])


def _theta_slopes(call: RuleCall, mut r: RuleBuild, x: Int, y: Int, theta: Int, n: Int, m: Int, kernels: Int, compound: Bool,
                  state: Int) raises -> Int:
    """dK / dtheta, (n, m, free numbers) and a compound's last axis, by the object's own eval_gradient (module note, IN
    THETA), made with the recorded call and kept for the backward; -1: theta holds no free number a kernel."""
    var count = call.in_shapes[theta].count()
    if count < 1 or count % kernels != 0:
        return -1
    ref f = r.forward
    var rows = x
    var both = n
    if y >= 0:
        rows = f.join([x, y], 0)
        both = n + m
    var matrix: List[Int] = [both, both]
    var table: List[Int] = [both, both, count // kernels]
    if compound:
        matrix.append(kernels)
        table.append(kernels)
    var words = fn_node_words(call.name, String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"eval_gradient\": true}"))
    var called = f.node(OPS_FUNCTION, [state, rows], words, List[Float32](), ShapeN.of(matrix))
    var answered = f.output(called, 1, table)
    var slopes = member_shaped(f, answered, table)
    if y >= 0:
        slopes = f.narrow(slopes, 0, 0, n)
        slopes = f.narrow(slopes, 1, n, m)
    return member_kept(r, slopes)


def _theta_pull(mut p: RuleProgram, g: Int, slopes: Int, cells: Int, kernels: Int, dims: List[Int]) raises -> Int:
    """sum over the cells of g dK / dtheta, laid out as theta: kernel after kernel, each one's free numbers in order."""
    var free = p.dim(slopes, 2)
    var table = p.reshape(slopes, [cells, free, kernels])
    var turned = p.permute(table, [2, 0, 1])
    var line = p.reshape(g, [cells, kernels])
    var line_turned = p.transpose(line)
    var weights = p.reshape(line_turned, [kernels, 1, cells])
    var total = p.matmul(weights, turned)
    return p.reshape(total, dims)


def member_process_tree(call: RuleCall, mut tree: List[KernelNode], d: Int) raises -> Int:
    """The tree of a Gaussian process' kernel over `d` columns, the fitted object or the class's own default 1 x RBF(1) where none was
    given; its root, -1 for a kernel without a rule. (The regressor's and the classifier's: lane w1268.)"""
    if not call.named("kernel"):
        return -1
    var root: Int
    if call.at("kernel") < 0:
        var one: List[Float64] = [1.0]
        root = _kernel_add(String("RBF"), [one^], List[Int](), String(""), List[Int](), tree)
    else:
        root = kernel_tree_of(_object_text(call, String("kernel")), tree)
    return root if root >= 0 and _served(tree, d) else -1


def member_process_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """A Gaussian process' mean: Y = K(X, X_train_) alpha_ std + mean, its kernel the fitted object, or the class's own
    default 1 x RBF(1) where none was given."""
    var m = call.whole("#X_train_", 0)
    var tree = List[KernelNode]()
    var root = member_process_tree(call, tree, d)
    if m < 1 or root < 0:
        return False
    var rows = member_keep(r, call, state, String("X_train_"), [m, d])
    var weights = member_keep(r, call, state, String("alpha_"), [m, c])
    var spread = member_keep(r, call, state, String("_y_train_std"), [1, c])
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var dz = p.reshape(g, [n, c])
    dz = p.mul(dz, spread)
    var turned = p.transpose(weights)
    var w = p.matmul(dz, turned)
    var read_of = KernelRead(given, rows, False, len(tree))
    var back = kernel_pull(p, tree, root, w, read_of)
    if back >= 0:  # (a constant kernel: nothing given, which is zeros)
        r.give(x, back)
    var marks = process_guard_rows(r, call, state, tree, m, d)
    var asked = KernelRead(x, marks, False, len(tree))
    var flag = kernel_guard(r.guard, tree, root, asked)
    if flag >= 0:
        r.refuse_if(flag, String(PAIR_KERNEL_REFUSAL))
    return True


def process_guard_rows(mut r: RuleBuild, call: RuleCall, state: Int, tree: List[KernelNode], m: Int, d: Int) raises -> Int:
    """The fitted rows as a value of the guard where the guard of one of the objects (`kernel_guard`) reads them, else -1
    (a direction's reads x alone)."""
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        ref one = tree[k]
        if (one.name == "TanimotoKernel" or one.name == "MinMaxKernel" or (one.name == "Matern" and one.numbers[0] <= 0.5)
                or (one.name == "Exponentiation" and not _whole(one.numbers[0]))
                or (one.name == "PairwiseKernel" and one.word == "laplacian")):
            return member_read(r.guard, call, state, String("X_train_"), [m, d])
    return -1


# ------------------------------------------------------------------ the kernel density


def member_density_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int) raises -> Bool:
    """Y = log sum_j w_j k(|x - x_j| / h) + a constant, so dX = G sum_j S_j k'(r) / (k h r) (x - x_j) with S the shares
    w k / sum w k:  gaussian -1 / h^2;  exponential -1 / (h r);  and over the rows nearer than h, with T = sum w k,
    epanechnikov -2 w / (h^2 T), linear -w / (h r T), cosine -(pi / 2 h) w sin(pi r / 2 h) / (r T). The kernels of r
    itself are refused where a row lies on a fitted one, and those that end at h where no fitted row is nearer than h."""
    var kernel = call.text("kernel", String("gaussian"))
    if call.text("metric", String("euclidean")) != "euclidean":
        return False
    if (kernel != "gaussian" and kernel != "exponential" and kernel != "epanechnikov" and kernel != "linear"
            and kernel != "cosine"):
        return False  # (tophat: constant between its edges)
    var m = call.whole("#_fit_X", 0)
    if m < 1 or call.out_shape.ndim != 1:
        return False
    var rows = member_keep(r, call, state, String("_fit_X"), [m, d])
    var width = member_keep(r, call, state, String("bandwidth_"), [1, 1])
    var weights = -1
    if call.whole("#_sample_weight", 0) == m:
        weights = member_keep(r, call, state, String("_sample_weight"), [1, m])
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var u = p.div(given, width)
    var v = p.div(rows, width)
    var smooth = kernel == "gaussian" or kernel == "epanechnikov"
    var far = _distance(p, String("sqeuclidean") if smooth else String("euclidean"), u, v)
    var share: Int  # the weight of (x - x_j) / h, less its sign
    if kernel == "gaussian" or kernel == "exponential":
        var z = p.scale(far, Float32(-0.5) if kernel == "gaussian" else Float32(-1))
        if weights >= 0:
            var logs = p._unary(MR_LOG, weights)
            z = p.add(z, logs)
        share = member_softmax(p, z)
        if kernel == "exponential":
            share = _over_distance(p, share, far)
    else:
        var one = p.number(far, Float32(1))
        var inside = p.compare(RULE_GT, one, far)
        var height: Int
        var slope = inside
        if kernel == "cosine":
            var quarter = Float32(0.5 * _PI)
            var angle = p.scale(far, quarter)
            var level = p.number(angle, quarter)
            var rest = p.sub(level, angle)
            height = p._unary(MR_SIN, rest)  # cos(a) = sin(pi / 2 - a)
            var sine = p._unary(MR_SIN, angle)
            var per = _over_distance(p, sine, far)
            var bent = p.scale(per, quarter)
            slope = p.mul(inside, bent)
        else:
            height = p.sub(one, far)
            if kernel == "linear":
                slope = _over_distance(p, inside, far)
            else:
                slope = p.scale(inside, Float32(2))
        height = p.mul(height, inside)
        if weights >= 0:
            height = p.mul(height, weights)
            slope = p.mul(slope, weights)
        var total = p.sum(height, [1])
        share = p.div(slope, total)
    var pulled = _towards(p, share, given, rows)
    var square = p.mul(width, width)
    var over = p.div(pulled, square)
    var column = p.reshape(g, [n, 1])
    var back = p.mul(over, column)
    r.give(x, back)
    if kernel == "gaussian":
        return True
    # (the backward's own scaled distances: the class takes its distances by another formula, so a row that rounding puts
    # beyond the bandwidth here may be inside it there, and its answer would not say that the sum below is 0)
    ref q = r.guard
    var q_rows = member_read(q, call, state, String("_fit_X"), [m, d])
    var q_width = member_read(q, call, state, String("bandwidth_"), [1, 1])
    var q_u = q.div(x, q_width)
    var q_v = q.div(q_rows, q_width)
    var q_far = _distance(q, String("sqeuclidean") if smooth else String("euclidean"), q_u, q_v)
    var flag = -1
    if kernel == "exponential" or kernel == "linear":
        var none = q.number(q_far, Float32(0))
        var touch = q.compare(RULE_EQ, q_far, none)
        flag = q.worst(touch)
    if kernel != "exponential":
        var edge = q.number(q_far, Float32(1))
        var near = q.compare(RULE_GT, edge, q_far)
        if weights >= 0:
            var q_weights = member_read(q, call, state, String("_sample_weight"), [1, m])
            near = q.mul(near, q_weights)
        var most = q.largest(near, [1])
        var nothing = q.number(most, Float32(0))
        var alone = q.compare(RULE_LE, most, nothing)
        var one = q.worst(alone)
        flag = one if flag < 0 else q.add(flag, one)
    r.refuse_if(flag, String("a row lies on a fitted one, or no fitted row is nearer to it than the bandwidth, where the ")
                + "density's logarithm has no derivative")
    return True

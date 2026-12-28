# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ELEMENTWISE DERIVATIVE RULES WRITTEN AS EXPRESSIONS (lane w881, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d) T4, groups r1 and r2). Two tables of text hold what each function's derivative is: autograd/function_rules_special.mojo
(the elementwise special functions) and autograd/function_rules_laws.mojo (the continuous distributions). This module
turns a row into the backward program of the function's custom operation (autograd/function_rules.mojo HOW A RECORDING
SESSION USES IT): session operations, and the library's own functions as function nodes where the session has no
operation for them. No kernel, no derivative of its own, no branch in any backward entry.

THE EXPRESSIONS. Numbers, names, + - * /, a sign, parentheses, calls, and names given to a part (`Q=x/df; ...`):
  session operations   exp log sqrt abs sign floor sin cos tanh sigmoid softplus erf lgamma digamma pow(x, p)
                       where(condition, a, b) and the comparisons eq gt lt ge le (1 or 0)
  the library's        any function of the special table by its name and arrays (polygamma(1, x)); `airy#1(z)` its
                       output 1; `spherical_jn!(n, z)` with derivative=True, `jvp!2(v, z)` with n=2; and a
                       distribution's function of the standard variable (or of k) and its shapes (ncx2.pdf(x, df, nc)),
                       its mean, var and entropy of the shapes alone (nchypergeom_fisher.mean(M, n, N, odds))
  only differentiated  xlogy(a, x) = a log x (0 at a = 0), logi0(x) = log I_0(x), logkv(v, x) = log K_v(x): their
                       values are never needed, their derivatives are
  ld(x, c) = log(1 + c x) / c, x at c = 0; ldc(x, c) = d ld / dc; ldp(x, c) = (1 + c x) ldc(x, c), which is
                       finite where 1 + c x = 0; asinh(x)
  gent(x) = 1 - (x - 1) psi'(x), the slope of the gamma law's entropy (autograd/function_rules_quantiles.mojo)
They become a graph of nodes, each kept once (`put`), numbers folded, and only the nodes a gradient reads are written to
the program (`rule_finish`).

`rule_diff` differentiates a node in another (forward: a tangent a node, so that `where` takes the derivative of the
taken side only and a NaN of the other side never reaches it). The derivative of each operation is one line of
`_tangent_text`, and that of a special function, called as a function or as the session's operation (erf, sigmoid, softplus,
lgamma, digamma), is its row of the special table (`_row_tangent`, lane w886): the row its own node's gradient is made of.

THE SHAPES. The function broadcast its arrays, so each gradient is computed in the answer's shape and summed over the
axes its array was broadcast along (`_to_shape`). An integer (ids) array is read as its values.

IDENTITY. The same program on every column: the session's operations and the functions' own entries, float32 between
them. CARE: everything here runs once per function node and set of shapes, when its custom operation is bound; nothing
runs per call or per element. No state."""
from std.collections.string import atof
from std.sys.compile import is_defined
from std.memory import bitcast  # (lane w1026: a number's float64 word, for a wide constant)
from autograd.wide import (
    OPS_WIDE, WIDE_WIDEN, WIDE_NARROW, WIDE_CONST, WIDE_BINARY, WIDE_UNARY, WIDE_WHERE, WIDE_FIELD, WIDE_ADD, WIDE_SUB,
    WIDE_MUL, WIDE_DIV, WIDE_POW, WIDE_COMPARE, WIDE_EXP, WIDE_LOG, WIDE_SQRT, WIDE_ABS, WIDE_SIGN, WIDE_FLOOR,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT,
)
from core.member_dtypes import MEMBER_C64, MEMBER_C128
from autograd.program import OpsProgram, same_shape
from autograd.rankn import ShapeN, rn_normalize_axis
from autograd.function_node import OPS_FUNCTION, OPS_FUNCTION_OUTPUT, fn_node_words
from autograd.function_rules_build import rule_node, rule_unary, rule_scale, rule_input, rule_output
from autograd.row_adjoint import (
    OPS_ROW_ADJOINT, ROW_ADJOINT_SOFTMAX, ROW_ADJOINT_LOG_SOFTMAX, ROW_ADJOINT_LOGSUMEXP,
)
from autograd.function_rules_laws import LAW_RULES, MASS_RULES
from autograd.function_rules_special import SPECIAL_RULES, SPECIAL_GUARDS
# (lane w895: what the rules of linear algebra and of the linear transforms serve, for `fn_rule_words`; both modules import
# rankn, function_rule_kit and core.d64_words only, and the kit imports function_node and function_rules_build: no cycle)
from autograd.function_rules_linalg import fn_linalg_words
from autograd.function_rules_linalg2 import fn_linalg2_words  # lane w916
from autograd.function_rules_linear import fn_linear_words
from autograd.function_rules_metrics import fn_metrics_words  # lane w918 (it imports rankn and the kit only: no cycle)
# lane w917 (it imports the kit, function_rules_linear, function_bind and core/signal_lengths.mojo: none imports this module)
from autograd.function_rules_signal2 import fn_signal2_words

# the session operation codes the programs hold (autograd/ops_api.mojo OPS_*, autograd/special_session.mojo OPS_SPF_*;
# not imported: ops_api imports this module)
comptime _OPS_ADD = 2
comptime _OPS_SUB = 3
comptime _OPS_MUL = 4
comptime _OPS_DIV = 5
comptime _OPS_SIGMOID = 7
comptime _OPS_TANH = 8
comptime _OPS_EXP = 9
comptime RULE_OPS_LOG = 10
comptime _OPS_SQRT = 11
comptime _OPS_FULL = 30
comptime _OPS_RESHAPE_N = 33
comptime _OPS_SUM_N = 35
comptime _OPS_ERF = 48
comptime _OPS_SOFTPLUS = 50
comptime RULE_OPS_ABS = 57
comptime _OPS_FLOOR = 58
comptime _OPS_SIN = 61
comptime _OPS_COS = 62
comptime _OPS_SIGN = 63
comptime _OPS_POW = 65
comptime _OPS_WHERE = 68
comptime _OPS_EXPAND = 71  # (lane w1026: an input repeated to the answer's extents before it is widened)
comptime _OPS_COMPARE = 69
comptime _OPS_LGAMMA = 240
comptime _OPS_DIGAMMA = 241

# the graph's other nodes (never a session code): an input of the backward program, a number, a call of a library
# function, one more output of such a call, a function known by its derivative
comptime _G_INPUT = -1
comptime RULE_G_NUMBER = -2
comptime _G_CALL = -3
comptime RULE_G_PART = -4
comptime _G_NAMED = -5

# the parser's operators beside + - * / (their ASCII codes)
comptime _P_SIGN = 1
comptime _P_PAREN = 2
comptime _P_CALL = 3

# the six functions of a continuous distribution, and the two of a discrete one that have a rule
comptime _LAW_LOGPDF = 0
comptime _LAW_PDF = 1
comptime _LAW_CDF = 2
comptime _LAW_SF = 3
comptime _LAW_LOGCDF = 4
comptime _LAW_LOGSF = 5
comptime _LAW_LOGPMF = 6
comptime _LAW_PMF = 7
#: what a discrete law's line is counted from in `fn_law_rule`
comptime _MASS_LINE = 1000


# ------------------------------------------------------------------------------------------------ the tables' text
def rule_cut(text: String, separator: Int) raises -> List[String]:
    """`text` at each `separator` byte; an empty text is one empty part."""
    var parts = List[String]()
    var one = List[UInt8]()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(one row's bytes, once per rule bound)
        if Int(view[i]) == separator:
            parts.append(String(from_utf8=Span(one)))
            one.clear()
        else:
            one.append(view[i])
    parts.append(String(from_utf8=Span(one)))
    return parts^


def rule_slice(text: String, start: Int, end: Int) raises -> String:
    """Bytes [start, end) of a table's text."""
    var one = List[UInt8]()
    var view = text.as_bytes()
    for i in range(start, end):  # small-loop(one name's or number's bytes)
        one.append(view[i])
    return String(from_utf8=Span(one))


def rule_row(table: StaticString, name: String, mut row: String) raises -> Int:
    """The line of `table` whose first column names `name` (a comma parts two names of one function), into `row`; its
    line number, -1 when there is none. Once per function node per session, and once per name an expression calls."""
    var t = table.as_bytes()
    var want = name.as_bytes()
    var at = 0
    var line = 0
    while at < len(t):  # small-loop(the table's lines, once per lookup)
        var hit = False
        var same = True
        var k = 0
        var p = at
        while p < len(t):  # small-loop(one line's names)
            var ch = Int(t[p])
            if ch == ord(",") or ch == ord("|") or ch == ord("\n"):
                if same and k > 0 and k == len(want):
                    hit = True
                same = True
                k = 0
                if ch != ord(","):
                    break
            else:
                if k >= len(want) or t[p] != want[k]:
                    same = False
                k += 1
            p += 1
        var end = p
        while end < len(t) and Int(t[end]) != ord("\n"):  # small-loop(one line's bytes)
            end += 1
        if hit:
            var one = List[UInt8]()
            for i in range(at, end):  # small-loop(one line's bytes)
                one.append(t[i])
            row = String(from_utf8=Span(one))
            return line
        line += 1
        at = end + 1
    return -1


def rule_array_names(column: String) raises -> List[String]:
    """The arrays a row's second column names, without a default (`k:0`) or a shape's mark (`a-`)."""
    var names = List[String]()
    if column.byte_length() == 0:
        return names^
    var parts = rule_cut(column, ord(","))
    for j in range(len(parts)):  # small-loop(one function's arrays: at most five)
        var view = parts[j].as_bytes()
        var end = 0
        while end < len(view) and Int(view[end]) != ord(":") and Int(view[end]) != ord("-"):  # small-loop(one name)
            end += 1
        names.append(rule_slice(parts[j], 0, end))
    return names^


# ------------------------------------------------------------------------------------------------ the graph
struct RuleNode(Copyable, Movable):
    """One node: a session code or `_G_*`, the nodes it reads, and its words (a number's value, a comparison's kind, a
    call's path, its arrays' names and its other arguments as JSON text, a reduction's axes)."""
    var op: Int
    var args: List[Int]
    var value: Float64
    var text: String
    var keys: List[String]
    var extra: String
    var ints: List[Int]

    def __init__(out self, op: Int, var args: List[Int]):
        self.op = op
        self.args = args^
        self.value = 0.0
        self.text = String("")
        self.keys = List[String]()
        self.extra = String("")
        self.ints = List[Int]()


def _same_ints(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a node's words)
        if a[i] != b[i]:
            return False
    return True


struct RuleGraph(Movable):
    """The nodes of one rule, each after the nodes it reads."""
    var nodes: List[RuleNode]
    #: what every library function called here is given besides its own arguments: the device the node asked for, or nothing
    #: (as RuleProgram.tail of autograd/function_rule_kit.mojo; no part of a node, so `put` and `_row_name` do not see it)
    var tail: String
    #: lane w1026 (lane w915a's need 4): THE FLOAT64 WIDTH. The graph's operations are written as wide ones
    #: (autograd/wide.mojo): float64 from the rule's inputs, through the library's functions (which compute in float64),
    #: to ONE rounding of each value the rule gives. A rule's own choice (the quantiles' and summaries': their
    #: derivatives are differences of function values); False for every other, whose program is the float32 one it was
    var wide: Bool

    def __init__(out self):
        self.nodes = List[RuleNode]()
        self.tail = String("")
        self.wide = False

    def put(mut self, var node: RuleNode) -> Int:
        """The node's index; a node equal to an earlier one is that one."""
        for k in range(len(self.nodes)):  # small-loop(one rule's nodes: tens to two hundred, once per bind)
            ref n = self.nodes[k]
            if (n.op == node.op and n.value == node.value and _same_ints(n.args, node.args)
                    and _same_ints(n.ints, node.ints) and n.text == node.text and n.extra == node.extra):
                return k
        self.nodes.append(node^)
        return len(self.nodes) - 1

    def number(mut self, value: Float64) -> Int:
        var node = RuleNode(RULE_G_NUMBER, List[Int]())
        node.value = value
        return self.put(node^)

    def input(mut self, which: Int) -> Int:
        var node = RuleNode(_G_INPUT, List[Int]())
        node.ints.append(which)
        return self.put(node^)

    def is_number(self, k: Int, value: Float64) -> Bool:
        return self.nodes[k].op == RULE_G_NUMBER and self.nodes[k].value == value

    def both_numbers(self, a: Int, b: Int) -> Bool:
        return self.nodes[a].op == RULE_G_NUMBER and self.nodes[b].op == RULE_G_NUMBER

    def pair(mut self, op: Int, a: Int, b: Int) -> Int:
        var args: List[Int] = [a, b]
        return self.put(RuleNode(op, args^))

    def add(mut self, a: Int, b: Int) -> Int:
        if self.both_numbers(a, b):
            return self.number(self.nodes[a].value + self.nodes[b].value)
        if self.is_number(a, 0.0):
            return b
        if self.is_number(b, 0.0):
            return a
        return self.pair(_OPS_ADD, a, b)

    def sub(mut self, a: Int, b: Int) -> Int:
        if self.both_numbers(a, b):
            return self.number(self.nodes[a].value - self.nodes[b].value)
        if self.is_number(b, 0.0):
            return a
        if self.is_number(a, 0.0):
            var minus = self.number(-1.0)
            return self.mul(minus, b)
        return self.pair(_OPS_SUB, a, b)

    def mul(mut self, a: Int, b: Int) -> Int:
        """a b; a number is kept first, and a number times (a number times x) is one product. A factor that is the
        number 0 answers 0: it is the derivative of what does not depend on the variable, whatever the other is."""
        if self.both_numbers(a, b):
            return self.number(self.nodes[a].value * self.nodes[b].value)
        if self.is_number(a, 0.0) or self.is_number(b, 0.0):
            return self.number(0.0)
        if self.is_number(a, 1.0):
            return b
        if self.is_number(b, 1.0):
            return a
        var c = a
        var x = b
        if self.nodes[b].op == RULE_G_NUMBER:
            c = b
            x = a
        if self.nodes[c].op == RULE_G_NUMBER and self.nodes[x].op == _OPS_MUL:
            var inner = self.nodes[x].args[0]
            if self.nodes[inner].op == RULE_G_NUMBER:
                var rest = self.nodes[x].args[1]
                var product = self.number(self.nodes[c].value * self.nodes[inner].value)
                if self.is_number(product, 1.0):
                    return rest
                return self.pair(_OPS_MUL, product, rest)
        return self.pair(_OPS_MUL, c, x)

    def div(mut self, a: Int, b: Int) -> Int:
        if self.is_number(a, 0.0):
            return a
        if self.nodes[b].op == RULE_G_NUMBER and self.nodes[b].value != 0.0:
            var inverse = self.number(1.0 / self.nodes[b].value)
            return self.mul(inverse, a)
        return self.pair(_OPS_DIV, a, b)

    def unary(mut self, op: Int, a: Int) -> Int:
        var args: List[Int] = [a]
        return self.put(RuleNode(op, args^))

    def choose(mut self, condition: Int, a: Int, b: Int) -> Int:
        if a == b:
            return a
        var args: List[Int] = [condition, a, b]
        return self.put(RuleNode(_OPS_WHERE, args^))

    def compare(mut self, kind: Int, a: Int, b: Int) -> Int:
        var args: List[Int] = [a, b]
        var node = RuleNode(_OPS_COMPARE, args^)
        node.ints.append(kind)
        return self.put(node^)

    def call(mut self, path: String, keys: List[String], args: List[Int], extra: String) -> Int:
        """A call of the library's function `path`: its arrays `keys` are the nodes `args`; `extra` its other arguments
        as JSON text (`, "n": 2`)."""
        var node = RuleNode(_G_CALL, args.copy())
        node.text = path.copy()
        node.keys = keys.copy()
        node.extra = extra.copy()
        return self.put(node^)

    def named(mut self, name: String, args: List[Int], value: Int) -> Int:
        """A function `_tangent_text` knows by `name`; `value`: the node that is its value, -1 none."""
        var node = RuleNode(_G_NAMED, args.copy())
        node.text = name.copy()
        node.ints.append(value)
        return self.put(node^)


# ------------------------------------------------------------------------------------------------ the calls
def _session_code(name: String) -> Int:
    """The session operation of one tensor an expression names, or -1."""
    if name == "exp":
        return _OPS_EXP
    if name == "log":
        return RULE_OPS_LOG
    if name == "sqrt":
        return _OPS_SQRT
    if name == "abs":
        return RULE_OPS_ABS
    if name == "sign":
        return _OPS_SIGN
    if name == "floor":
        return _OPS_FLOOR
    if name == "sin":
        return _OPS_SIN
    if name == "cos":
        return _OPS_COS
    if name == "tanh":
        return _OPS_TANH
    if name == "sigmoid":
        return _OPS_SIGMOID
    if name == "softplus":
        return _OPS_SOFTPLUS
    if name == "erf":
        return _OPS_ERF
    if name == "lgamma":
        return _OPS_LGAMMA
    if name == "digamma":
        return _OPS_DIGAMMA
    return -1


def _compare_kind(name: String) -> Int:
    """OPS_COMPARE's kind of a comparison an expression names, or -1."""
    if name == "eq":
        return 0
    if name == "gt":
        return 1
    if name == "lt":
        return 2
    if name == "ge":
        return 3
    if name == "le":
        return 4
    return -1


def _ld_slope(mut g: RuleGraph, x: Int, c: Int) raises -> Int:
    """ldc(x, c) = d ld(x, c) / dc = x^2 h(V), V = c x, h(V) = (V / (1 + V) - log(1 + V)) / V^2 the derivative of
    log(1 + V) / V: by its series -1/2 + 2 V / 3 - 3 V^2 / 4 + ... while |V| < 0.1."""
    var v = g.mul(c, x)
    var terms: List[Float64] = [-0.5, 0.6666666666666666, -0.75, 0.8, -0.8333333333333334, 0.8571428571428571, -0.875]
    var series = g.number(terms[6])
    for back in range(6):  # small-loop(the series' terms)
        var term = g.number(terms[5 - back])
        var rest = g.mul(v, series)
        series = g.add(term, rest)
    var square = g.mul(x, x)
    var near = g.mul(square, series)
    var one = g.number(1.0)
    var whole = g.add(one, v)
    var part = g.div(v, whole)
    var log_of = _library(g, String("log1p"), [v])
    var over = g.sub(part, log_of)
    var under = g.mul(c, c)
    var far = g.div(over, under)
    var size = g.unary(RULE_OPS_ABS, v)
    var tenth = g.number(0.1)
    var close = g.compare(2, size, tenth)
    return g.choose(close, near, far)


def _ld_product(mut g: RuleGraph, x: Int, c: Int) raises -> Int:
    """ldp(x, c) = (1 + V) ldc(x, c), V = c x; from V < -1/2 on (V - (1 + V) log(1 + V)) / c^2, which is -1 / c^2 at
    V = -1, where ldc is infinite."""
    var v = g.mul(c, x)
    var one = g.number(1.0)
    var whole = g.add(one, v)
    var slope = _ld_slope(g, x, c)
    var plain = g.mul(whole, slope)
    var entropy = _library(g, String("entr"), [whole])
    var over = g.add(v, entropy)
    var under = g.mul(c, c)
    var end = g.div(over, under)
    var half = g.number(-0.5)
    var low = g.compare(2, v, half)
    return g.choose(low, end, plain)


def _entropy_slope(mut g: RuleGraph, x: Int) raises -> Int:
    """gent(x) = d/dx (log Gamma(x) - (x - 1) psi(x) + x) = 1 - (x - 1) psi'(x), x > 0: the slope of the gamma law's entropy
    (core/contin_moments.mojo `d_entropy_g`), which the entropies of its kin are sums of (lane w915). It falls as 1 / (2 x),
    a difference of two numbers near 1: from x = 8 on by the series of psi', 1/(2 x) + 1/(3 x^2) + 1/(6 x^3) + 1/(30 x^4) -
    1/(30 x^5) - 1/(42 x^6) + 1/(42 x^7). (Its operations are written out: an expression here would call `_eval` from
    `_apply`, which `_eval` calls.)"""
    var one = g.number(1.0)
    var past = g.sub(x, one)
    var orders: List[Int] = [one, x]
    var curve = _library(g, String("polygamma"), orders)
    var lost = g.mul(past, curve)
    var near = g.sub(one, lost)
    var back = g.div(one, x)
    var terms: List[Float64] = [0.5, 0.3333333333333333, 0.16666666666666666, 0.03333333333333333, -0.03333333333333333,
                                -0.023809523809523808, 0.023809523809523808]
    var series = g.number(terms[6])
    for down in range(6):  # small-loop(the series' terms)
        var term = g.number(terms[5 - down])
        var rest = g.mul(back, series)
        series = g.add(term, rest)
    var far = g.mul(back, series)
    var eight = g.number(8.0)
    var low = g.compare(2, x, eight)
    return g.choose(low, near, far)


def _apply(mut g: RuleGraph, name: String, args: List[Int]) raises -> Int:
    """The node of a call an expression makes."""
    var n = len(args)
    if n == 1:
        var code = _session_code(name)
        if code >= 0:
            return g.unary(code, args[0])
        if name == "gent":
            return _entropy_slope(g, args[0])
        if name == "logi0":
            return g.named(name, args, -1)
        if name == "asinh":
            # sign(x) log1p(|x| + x^2 / (1 + sqrt(1 + x^2))): no digit lost near 0
            var size = g.unary(RULE_OPS_ABS, args[0])
            var square = g.mul(args[0], args[0])
            var one = g.number(1.0)
            var under = g.add(one, square)
            var root = g.unary(_OPS_SQRT, under)
            var below = g.add(one, root)
            var part = g.div(square, below)
            var inside = g.add(size, part)
            var log_of = _library(g, String("log1p"), [inside])
            var side = g.unary(_OPS_SIGN, args[0])
            var value = g.mul(side, log_of)
            return g.named(name, args, value)
    if n == 2:
        var kind = _compare_kind(name)
        if kind >= 0:
            return g.compare(kind, args[0], args[1])
        if name == "pow":
            return g.pair(_OPS_POW, args[0], args[1])
        if name == "xlogy" or name == "logkv":
            return g.named(name, args, -1)
        if name == "ldc":
            return _ld_slope(g, args[0], args[1])
        if name == "ldp":
            return _ld_product(g, args[0], args[1])
        if name == "ld":
            var product = g.mul(args[1], args[0])
            var log_of = _library(g, String("log1p"), [product])
            var ratio = g.div(log_of, args[1])
            var zero = g.number(0.0)
            var flat = g.compare(0, args[1], zero)
            var value = g.choose(flat, args[0], ratio)
            return g.named(name, args, value)
    if n == 3 and name == "where":
        return g.choose(args[0], args[1], args[2])
    return _library(g, name, args)


def _library(mut g: RuleGraph, name: String, args: List[Int]) raises -> Int:
    """A call of a function of the library: `name` as THE EXPRESSIONS write it. Its arrays' names are its row's."""
    var view = name.as_bytes()
    var dot = -1
    var mark = -1
    var part = -1
    for i in range(len(view)):  # small-loop(one name's bytes)
        if Int(view[i]) == ord("."):
            dot = i
        elif Int(view[i]) == ord("!"):
            mark = i
        elif Int(view[i]) == ord("#"):
            part = i
    var end = len(view)
    if mark >= 0:
        end = mark
    if part >= 0:
        end = part
    var base = rule_slice(name, 0, end)
    var row = String("")
    var keys = List[String]()
    var path: String
    if dot >= 0:
        var variable = String("x")
        if rule_row(LAW_RULES, rule_slice(name, 0, dot), row) < 0:
            variable = String("k")
        if row.byte_length() == 0 and rule_row(MASS_RULES, rule_slice(name, 0, dot), row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no distribution '" + name + "'")
        if not (name.endswith(".mean") or name.endswith(".var") or name.endswith(".entropy")):
            keys.append(variable^)
        path = String("stats.") + base
    else:
        if rule_row(SPECIAL_RULES, base, row) < 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no function '" + name + "'")
        path = String("special.") + base
    var columns = rule_cut(row, ord("|"))
    var names = rule_array_names(columns[1])
    for j in range(len(names)):  # small-loop(one function's arrays: at most five)
        keys.append(names[j].copy())
    if len(keys) < len(args) or (dot >= 0 and len(keys) != len(args)):
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: '" + name + "' takes "
                    + String(len(keys)) + " arrays")
    var extra = String("")
    if mark >= 0:
        if mark + 1 == len(view):
            extra = String(", \"derivative\": true")
        else:
            extra = String(", \"n\": ") + rule_slice(name, mark + 1, len(view))
    var made = g.call(path, keys, args, extra)
    if part < 0:
        return made
    var args_of: List[Int] = [made]
    var node = RuleNode(RULE_G_PART, args_of^)
    node.ints.append(Int(atof(rule_slice(name, part + 1, len(view)))))
    return g.put(node^)


# ------------------------------------------------------------------------------------------------ the expressions
def _rank_of(op: Int) -> Int:
    """How tightly an operator binds; an open parenthesis or call not at all."""
    if op == ord("+") or op == ord("-"):
        return 1
    if op == ord("*") or op == ord("/"):
        return 2
    if op == _P_SIGN:
        return 3
    return 0


def _reduce(mut g: RuleGraph, mut values: List[Int], op: Int) raises:
    """One operator applied to the values on top of the stack."""
    if len(values) < (1 if op == _P_SIGN else 2):
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: an operator without its operand")
    var b = values.pop()
    if op == _P_SIGN:
        var minus = g.number(-1.0)
        values.append(g.mul(minus, b))
        return
    var a = values.pop()
    if op == ord("+"):
        values.append(g.add(a, b))
    elif op == ord("-"):
        values.append(g.sub(a, b))
    elif op == ord("*"):
        values.append(g.mul(a, b))
    else:
        values.append(g.div(a, b))


def _is_digit(ch: Int) -> Bool:
    return ch >= ord("0") and ch <= ord("9")


def _is_letter(ch: Int) -> Bool:
    return (ch >= ord("a") and ch <= ord("z")) or (ch >= ord("A") and ch <= ord("Z")) or ch == ord("_")


def _eval(mut g: RuleGraph, text: String, names: List[String], ids: List[Int]) raises -> Int:
    """The node of one expression over the named nodes. Two stacks, no recursion."""
    var view = text.as_bytes()
    var n = len(view)
    var values = List[Int]()
    var ops = List[Int]()
    var calls = List[String]()
    var starts = List[Int]()
    var operand = True  # an operand comes next, so a '-' here is a sign
    var i = 0
    while i < n:  # small-loop(one expression's bytes, once per rule bound)
        var ch = Int(view[i])
        if ch == ord(" "):
            i += 1
            continue
        if _is_digit(ch):
            var j = i
            while j < n and (_is_digit(Int(view[j])) or Int(view[j]) == ord(".") or Int(view[j]) == ord("e")):  # small-loop(a number)
                j += 1
            values.append(g.number(atof(rule_slice(text, i, j))))
            operand = False
            i = j
            continue
        if _is_letter(ch):
            var j = i
            while j < n and (_is_letter(Int(view[j])) or _is_digit(Int(view[j])) or Int(view[j]) == ord(".")
                             or Int(view[j]) == ord("#") or Int(view[j]) == ord("!")):  # small-loop(a name)
                j += 1
            var name = rule_slice(text, i, j)
            i = j
            if j < n and Int(view[j]) == ord("("):
                calls.append(name^)
                starts.append(len(values))
                ops.append(_P_CALL)
                operand = True
                i = j + 1
                continue
            var found = -1
            for k in range(len(names)):  # small-loop(the names an expression may use; the last given wins)
                if names[k] == name:
                    found = ids[k]
            if found < 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no value named '" + name
                            + "' in " + text)
            values.append(found)
            operand = False
            continue
        i += 1
        if ch == ord("("):
            ops.append(_P_PAREN)
            operand = True
            continue
        if ch == ord(")") or ch == ord(","):
            while len(ops) > 0 and _rank_of(ops[len(ops) - 1]) > 0:  # small-loop(the open operators)
                _reduce(g, values, ops.pop())
            if len(ops) == 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: parentheses in " + text)
            if ch == ord(","):
                operand = True
                continue
            var opened = ops.pop()
            if opened == _P_CALL:
                var called = calls.pop()
                var start = starts.pop()
                var args = List[Int]()
                for k in range(start, len(values)):  # small-loop(one call's arguments)
                    args.append(values[k])
                while len(values) > start:  # small-loop(as above)
                    _ = values.pop()
                values.append(_apply(g, called, args))
            operand = False
            continue
        if ch == ord("-") and operand:
            ops.append(_P_SIGN)
            continue
        if _rank_of(ch) == 0 or operand:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: byte " + String(i - 1) + " of "
                        + text)
        while len(ops) > 0 and _rank_of(ops[len(ops) - 1]) >= _rank_of(ch):  # small-loop(the open operators)
            _reduce(g, values, ops.pop())
        ops.append(ch)
        operand = True
    while len(ops) > 0:  # small-loop(the open operators)
        if _rank_of(ops[len(ops) - 1]) == 0:
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: parentheses in " + text)
        _reduce(g, values, ops.pop())
    if len(values) != 1:
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: " + text)
    return values[0]


def rule_build(mut g: RuleGraph, text: String, names: List[String], ids: List[Int]) raises -> List[Int]:
    """The nodes of a column: its parts named first (`Q=x/df;`), then its expressions, parted by &."""
    var known = names.copy()
    var nodes = ids.copy()
    var pieces = rule_cut(text, ord(";"))
    for j in range(len(pieces) - 1):  # small-loop(the named parts: at most a handful)
        var view = pieces[j].as_bytes()
        var at = 0
        while at < len(view) and Int(view[at]) != ord("="):  # small-loop(one name)
            at += 1
        var made = _eval(g, rule_slice(pieces[j], at + 1, len(view)), known, nodes)
        known.append(rule_slice(pieces[j], 0, at))
        nodes.append(made)
    var answers = List[Int]()
    var parts = rule_cut(pieces[len(pieces) - 1], ord("&"))
    for j in range(len(parts)):  # small-loop(one row's expressions: at most five)
        answers.append(_eval(g, parts[j], known, nodes))
    return answers^


# ------------------------------------------------------------------------------------------------ differentiation
def _tangent_text(node: RuleNode, mut closed: Int) raises -> String:
    """The derivative of one operation: A, B, C, D its operands, dA .. dD their derivatives, K its own value. `closed`:
    how many of its first operands have no derivative (an order, a shape); a row that needs one is damaged."""
    closed = 0
    var op = node.op
    if op == _OPS_ADD:
        return "dA+dB"
    if op == _OPS_SUB:
        return "dA-dB"
    if op == _OPS_MUL:
        return "dA*B+A*dB"
    if op == _OPS_DIV:
        return "(dA-K*dB)/B"
    if op == _OPS_WHERE:
        return "where(A,dB,dC)"
    if op == _OPS_POW:
        # (lane w893: B pow(A, B - 1) is 0 times an infinity at A = 0, B = 0, where A^0 = 1 has the derivative 0)
        return "where(eq(B,0),0,B*pow(A,B-1))*dA+where(eq(A,0),0,K*log(A))*dB"
    if op == _OPS_EXP:
        return "K*dA"
    if op == RULE_OPS_LOG:
        return "dA/A"
    if op == _OPS_SQRT:
        return "0.5*dA/K"
    if op == RULE_OPS_ABS:
        return "sign(A)*dA"
    if op == _OPS_SIN:
        return "cos(A)*dA"
    if op == _OPS_COS:
        return "-sin(A)*dA"
    if op == _OPS_TANH:
        return "(1-K*K)*dA"
    if op == _OPS_SIGN or op == _OPS_FLOOR or op == _OPS_COMPARE:
        return "0"
    if op == _G_NAMED:
        if node.text == "xlogy":
            return "dA*log(B)+where(eq(A,0),0,A/B)*dB"
        if node.text == "asinh":
            return "dA/sqrt(1+A*A)"
        if node.text == "logi0":
            return "i1e(A)/i0e(A)*dA"
        if node.text == "logkv":
            closed = 1
            return "-0.5*(kve(A-1,B)+kve(A+1,B))/kve(A,B)*dB"
        if node.text == "ld":
            return "dA/(1+A*B)+ldc(A,B)*dB"
    raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no derivative of node " + String(op) + " "
                + node.text)


def _row_name(node: RuleNode) raises -> String:
    """The row of the special table whose function `node` computes, empty for none."""
    if node.op == _OPS_ERF:
        return "erf"
    if node.op == _OPS_SIGMOID:
        return "expit"
    if node.op == _OPS_SOFTPLUS:
        return "softplus"
    if node.op == _OPS_LGAMMA:
        return "gammaln"
    if node.op == _OPS_DIGAMMA:
        return "digamma"
    if node.op == _G_CALL and node.extra.byte_length() == 0 and node.text.startswith("special."):
        return rule_slice(node.text, 8, node.text.byte_length())
    return ""


def _row_tangent(mut g: RuleGraph, k: Int, node: RuleNode, name: String, tangents: List[Int], zero: Int) raises -> Int:
    """The derivative of node k, a special function's value, from its row (lane w886: `_tangent_text` held a second copy
    of eleven of the table's derivatives): the sum over its operands of the row's derivative times the operand's."""
    var row = String("")
    if rule_row(SPECIAL_RULES, name, row) < 0:
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no function '" + name + "'")
    var columns = rule_cut(row, ord("|"))
    var names = rule_array_names(columns[1])
    var forms = rule_cut(columns[1], ord(","))
    var ids = List[Int]()
    for j in range(len(names)):  # small-loop(the function's arrays: at most five)
        if j < len(node.args):
            ids.append(node.args[j])
        else:
            var form = rule_cut(forms[j], ord(":"))  # (an array the call left out: its row's default)
            if len(form) != 2:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: '" + name + "' lacks " + names[j])
            ids.append(g.number(atof(form[1])))
    names.append(String("R"))
    ids.append(k)
    var total = zero
    for j in range(len(node.args)):  # small-loop(as above)
        var tangent = tangents[node.args[j]]
        if tangent == zero:
            continue
        if columns[2 + j] == "-":
            raise Error("RuntimeError: mojolearn: internal error in a derivative rule: " + name
                        + " has no derivative in its operand " + String(j))
        var slope = rule_build(g, columns[2 + j], names, ids)[0]
        var part: Int
        if g.nodes[slope].op == _OPS_DIV and g.is_number(g.nodes[slope].args[0], 1.0):
            var under = g.nodes[slope].args[1]
            part = g.div(tangent, under)  # (1 / u) t is t / u: one operation, one rounding
        else:
            part = g.mul(slope, tangent)
        total = g.add(total, part)
    return total


def rule_diff(mut g: RuleGraph, target: Int, variable: Int) raises -> Int:
    """The node of d target / d variable, every other input held."""
    var n = target + 1
    var used = List[Bool](length=n, fill=False)
    used[target] = True
    for back in range(n):  # small-loop(one rule's nodes)
        var k = target - back
        if not used[k]:
            continue
        for j in range(len(g.nodes[k].args)):  # small-loop(one node's operands)
            used[g.nodes[k].args[j]] = True
    var zero = g.number(0.0)
    var tangents = List[Int](length=n, fill=zero)
    for k in range(n):  # small-loop(one rule's nodes, each after its operands)
        if not used[k]:
            continue
        if k == variable:
            tangents[k] = g.number(1.0)
            continue
        var node = g.nodes[k].copy()
        var moves = False
        for j in range(len(node.args)):  # small-loop(one node's operands)
            if tangents[node.args[j]] != zero:
                moves = True
        if not moves:
            continue
        var row_name = _row_name(node)
        if row_name.byte_length() > 0:
            tangents[k] = _row_tangent(g, k, node, row_name, tangents, zero)
            continue
        var closed = 0
        var text = _tangent_text(node, closed)
        var letters: List[String] = ["A", "B", "C", "D"]
        var names = List[String]()
        var ids = List[Int]()
        names.append(String("K"))
        ids.append(k)
        for j in range(len(node.args)):  # small-loop(one node's operands: at most four)
            var a = node.args[j]
            if j < closed and tangents[a] != zero:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: " + node.text
                            + " has no derivative in its operand " + String(j))
            names.append(letters[j].copy())
            ids.append(a)
            names.append(String("d") + letters[j])
            ids.append(tangents[a])
        tangents[k] = rule_build(g, text, names, ids)[0]
    return tangents[target]


# ------------------------------------------------------------------------------------------------ the programs
def _zeros(mut p: OpsProgram, shape: ShapeN) -> Int:
    """A node of zeros of `shape`: the gradient of what needs none."""
    var none = List[Int]()
    var dims = List[Int]()
    for k in range(shape.ndim):  # small-loop(the tensor's axes: at most 8)
        dims.append(shape.d[k])
    var fs: List[Float32] = [Float32(0)]
    if shape.ndim > 0:
        return rule_node(p, _OPS_FULL, none, dims, fs)
    var one: List[Int] = [1]
    var row = rule_node(p, _OPS_FULL, none, one, fs)
    var scalar: List[Int] = [0]
    return rule_unary(p, _OPS_RESHAPE_N, row, scalar)


def _to_shape(mut p: OpsProgram, at: Int, have: ShapeN, want: ShapeN) -> Int:
    """The gradient `at`, of shape `have` (the answer's), in the shape `want` of an array that was broadcast to it:
    summed over the axes the array had not or had with length 1."""
    if have.ndim > 0 and same_shape(have, want):
        return at
    var x = at
    if have.count() != want.count():
        var axes: List[Int] = [0]  # (keepdims 0, then the axes)
        var lead = have.ndim - want.ndim
        for k in range(have.ndim):  # small-loop(the tensor's axes: at most 8)
            if have.d[k] != 1 and (k < lead or want.d[k - lead] == 1):
                axes.append(k)
        x = rule_unary(p, _OPS_SUM_N, x, axes)
    var dims: List[Int] = [0]
    for k in range(want.ndim):  # small-loop(the tensor's axes: at most 8)
        dims.append(want.d[k])
    return rule_unary(p, _OPS_RESHAPE_N, x, dims)


# ------------------------------------------------------------------------------------------------ the float64 width
def _wide_node(mut p: OpsProgram, args: List[Int], ints: List[Int]) -> Int:
    """One node of the wide operation (autograd/wide.mojo OPS_WIDE)."""
    return rule_node(p, OPS_WIDE, args, ints, List[Float32]())


def _wide_const(mut p: OpsProgram, value: Float64) -> Int:
    """The number `value` as one wide value: its float64 word as two int32 (no float32 holds it)."""
    var word = Int(bitcast[DType.int64](value))
    var low = word & 4294967295
    var high = (word >> 32) & 4294967295
    if low >= 2147483648:
        low -= 4294967296
    if high >= 2147483648:
        high -= 4294967296
    var ints: List[Int] = [WIDE_CONST, low, high]
    return _wide_node(p, List[Int](), ints)


def _wide_extents(p: OpsProgram, ref_of: List[Int]) -> List[Int]:
    """The extents every array of a wide program is repeated to: NumPy's broadcast of the program's inputs (the answer's
    own extents wherever the incoming gradient or the answer is one of them, as in every gradient)."""
    var dims = List[Int]()
    for s in range(len(ref_of)):  # small-loop(the node's inputs, the answer and the gradient)
        if ref_of[s] < 0:
            continue
        ref have = p.in_shapes[ref_of[s]]
        while len(dims) < have.ndim:
            dims.insert(0, 1)
        var lead = len(dims) - have.ndim
        for k in range(have.ndim):  # small-loop(the tensor's axes: at most 8)
            if have.d[k] != 1:
                dims[lead + k] = have.d[k]
    return dims^


def _to_answer(mut p: OpsProgram, v: Int, have: ShapeN, dims: List[Int]) -> Int:
    """The array v, of shape `have`, repeated to the answer's extents `dims` (NumPy's broadcast, which the function made
    of its arrays): its axes lined up from the last, then expanded. v itself where it has those extents."""
    var lead = len(dims) - have.ndim
    var same = lead == 0
    if same:
        for k in range(len(dims)):  # small-loop(the tensor's axes: at most 8)
            same = same and have.d[k] == dims[k]
    if same or lead < 0 or len(dims) == 0:
        return v
    var lined: List[Int] = [0]  # (the reshape's mode, then its extents)
    for k in range(len(dims)):  # small-loop(as above)
        lined.append(1 if k < lead else have.d[k - lead])
    var shaped = rule_unary(p, _OPS_RESHAPE_N, v, lined)
    var args: List[Int] = [shaped]
    return rule_node(p, _OPS_EXPAND, args, dims, List[Float32]())


def _wide_binary_of(op: Int) -> Int:
    """The wide operation of two values a session code names, -1 for none."""
    if op == _OPS_ADD:
        return WIDE_ADD
    if op == _OPS_SUB:
        return WIDE_SUB
    if op == _OPS_MUL:
        return WIDE_MUL
    if op == _OPS_DIV:
        return WIDE_DIV
    if op == _OPS_POW:
        return WIDE_POW
    return -1


def _wide_unary_of(op: Int) -> Int:
    """The wide operation of one value a session code names, -1 for none."""
    if op == _OPS_EXP:
        return WIDE_EXP
    if op == RULE_OPS_LOG:
        return WIDE_LOG
    if op == _OPS_SQRT:
        return WIDE_SQRT
    if op == RULE_OPS_ABS:
        return WIDE_ABS
    if op == _OPS_SIGN:
        return WIDE_SIGN
    if op == _OPS_FLOOR:
        return WIDE_FLOOR
    return -1


def _write_wide(g: RuleGraph, used: List[Bool], slots: List[Int], ref_of: List[Int], ids_ref: List[Bool],
                mut p: OpsProgram) raises -> List[Int]:
    """`_write_nodes` in THE FLOAT64 WIDTH (lane w1026; `RuleGraph.wide`, autograd/wide.mojo): by node, its WIDE value in
    `p`. The same graph and the same order of nodes; what differs is the width each is computed in:
      an input             repeated to the answer's extents (float32, as the function broadcast it), then widened: exact
      a number             its float64 word (the float32 program rounded 0.5772156649015329 to seven digits)
      + - * / pow, a comparison, where, exp, log, sqrt, abs, sign, floor
                           the wide operation of that name
      a library function   given its wide arguments as the float64 arrays they are ("@wide"), and its answer taken as
                           the wide value its own float64 words are (WIDE_FIELD): no rounding on either side
      lgamma, digamma      the library's special.gammaln and special.digamma, in float64 (the session's own are
                           float32 kernels)
      sigmoid, tanh, softplus, erf, sin, cos
                           the session's float32 operation between a rounding and a widening: no float64 word of them
                           is a session operation, and no row whose derivative is a difference reads them
    A caller takes a value by `_rounded`, its ONE rounding to float32. Once per node bound."""
    var count = len(g.nodes)
    var at = List[Int](length=max(count, 1), fill=-1)
    var raw = List[Int](length=max(count, 1), fill=-1)  # a call's own tensor, which a part of it is asked of
    var widened = List[Int](length=len(ref_of), fill=-1)  # by slot: an input's wide value, made once
    var one: List[Int] = [1]
    var no_words = List[Int]()
    var no_floats = List[Float32]()
    var widen: List[Int] = [WIDE_WIDEN]
    var narrow: List[Int] = [WIDE_NARROW]
    var field: List[Int] = [WIDE_FIELD]
    var extents = _wide_extents(p, ref_of)
    for k in range(count):  # small-loop(one rule's nodes, each after its operands)
        if not used[k]:
            continue
        ref node = g.nodes[k]
        if node.op == _G_INPUT:
            var slot = slots[node.ints[0]]
            if widened[slot] < 0:
                var v = ref_of[slot]
                if ids_ref[slot]:
                    # an integer tensor's values: where's promotion (the taken side is every element)
                    var ones: List[Float32] = [Float32(1)]
                    var zeros: List[Float32] = [Float32(0)]
                    var yes = rule_node(p, _OPS_FULL, no_words, one, ones)
                    var no = rule_node(p, _OPS_FULL, no_words, one, zeros)
                    var picked: List[Int] = [yes, ref_of[slot], no]
                    v = rule_node(p, _OPS_WHERE, picked, no_words, no_floats)
                var given: List[Int] = [_to_answer(p, v, p.in_shapes[ref_of[slot]], extents)]
                widened[slot] = _wide_node(p, given, widen)
            at[k] = widened[slot]
        elif node.op == RULE_G_NUMBER:
            at[k] = _wide_const(p, node.value)
        elif node.op == _G_NAMED:
            at[k] = at[node.ints[0]]
        elif node.op == _G_CALL or node.op == _OPS_LGAMMA or node.op == _OPS_DIGAMMA:
            var args = List[Int]()
            var path = node.text.copy()
            var keys = node.keys.copy()
            var extra = node.extra.copy()
            if node.op == _OPS_DIGAMMA:
                path = String("special.digamma")
                keys.append(String("z"))
            elif node.op == _OPS_LGAMMA:
                path = String("special.gammaln")
                keys.append(String("x"))
            for j in range(len(node.args)):  # small-loop(one node's operands)
                args.append(at[node.args[j]])
            var text = String("{")
            for j in range(len(args)):  # small-loop(one call's arrays)
                if j > 0:
                    text += ", "
                text += "\"" + keys[j] + "\": {\"@input\": " + String(j) + ", \"@wide\": true}"
            text += extra + g.tail + "}"
            raw[k] = rule_node(p, OPS_FUNCTION, args, fn_node_words(path, text), no_floats)
            var made: List[Int] = [raw[k]]
            at[k] = _wide_node(p, made, field)
        elif node.op == RULE_G_PART:
            var called: List[Int] = [raw[node.args[0]]]
            raw[k] = rule_node(p, OPS_FUNCTION_OUTPUT, called, node.ints, no_floats)
            var made: List[Int] = [raw[k]]
            at[k] = _wide_node(p, made, field)
        elif node.op == _OPS_MUL and g.nodes[node.args[0]].op == RULE_G_NUMBER:
            # (a product's number is no node of its own in the float32 program: the scale operation's word)
            var pair: List[Int] = [_wide_const(p, g.nodes[node.args[0]].value), at[node.args[1]]]
            var kind: List[Int] = [WIDE_BINARY, WIDE_MUL]
            at[k] = _wide_node(p, pair, kind)
        else:
            var args = List[Int]()
            for j in range(len(node.args)):  # small-loop(one node's operands)
                args.append(at[node.args[j]])
            var both = _wide_binary_of(node.op)
            var alone = _wide_unary_of(node.op)
            if both >= 0:
                var kind: List[Int] = [WIDE_BINARY, both]
                at[k] = _wide_node(p, args, kind)
            elif node.op == _OPS_COMPARE:
                var kind: List[Int] = [WIDE_BINARY, WIDE_COMPARE, node.ints[0]]
                at[k] = _wide_node(p, args, kind)
            elif node.op == _OPS_WHERE:
                var kind: List[Int] = [WIDE_WHERE]
                at[k] = _wide_node(p, args, kind)
            elif alone >= 0:
                var kind: List[Int] = [WIDE_UNARY, alone]
                at[k] = _wide_node(p, args, kind)
            else:
                var rounded: List[Int] = [_wide_node(p, args, narrow)]
                var made: List[Int] = [rule_node(p, node.op, rounded, node.ints, no_floats)]
                at[k] = _wide_node(p, made, widen)
    return at^


def _rounded(g: RuleGraph, mut p: OpsProgram, at: List[Int], k: Int) -> Int:
    """Node k's value as the float32 tensor a program gives: itself, or (the float64 width) its one rounding."""
    if not g.wide:
        return at[k]
    var args: List[Int] = [at[k]]
    var kind: List[Int] = [WIDE_NARROW]
    return _wide_node(p, args, kind)


def _write_nodes(g: RuleGraph, used: List[Bool], slots: List[Int], ref_of: List[Int], ids_ref: List[Bool],
                 mut p: OpsProgram) raises -> List[Int]:
    """The nodes `used` marks as nodes of `p`; by node, its value there. `ref_of`: by slot the program's input; `ids_ref`:
    whether that input holds whole numbers. (lane w893: `rule_finish`'s own loop, the same statements, so that a rule's
    condition is written by the body its gradient is: `rule_condition`.) Once per node bound."""
    if g.wide:
        return _write_wide(g, used, slots, ref_of, ids_ref, p)  # lane w1026: the same graph in float64
    var count = len(g.nodes)
    var at = List[Int](length=max(count, 1), fill=-1)
    var values = List[Int](length=len(ref_of), fill=-1)  # by slot: an ids input's values, made once
    var one: List[Int] = [1]
    var no_words = List[Int]()
    var no_floats = List[Float32]()
    for k in range(count):  # small-loop(one rule's nodes, each after its operands)
        if not used[k]:
            continue
        ref node = g.nodes[k]
        if node.op == _G_INPUT:
            var slot = slots[node.ints[0]]
            at[k] = ref_of[slot]
            if ids_ref[slot]:
                if values[slot] < 0:
                    # an integer tensor's values: where's promotion (the taken side is every element)
                    var ones: List[Float32] = [Float32(1)]
                    var zeros: List[Float32] = [Float32(0)]
                    var yes = rule_node(p, _OPS_FULL, no_words, one, ones)
                    var no = rule_node(p, _OPS_FULL, no_words, one, zeros)
                    var picked: List[Int] = [yes, ref_of[slot], no]
                    values[slot] = rule_node(p, _OPS_WHERE, picked, no_words, no_floats)
                at[k] = values[slot]
        elif node.op == RULE_G_NUMBER:
            var fs: List[Float32] = [Float32(node.value)]
            at[k] = rule_node(p, _OPS_FULL, no_words, one, fs)
        elif node.op == _G_NAMED:
            at[k] = at[node.ints[0]]
        elif node.op == _OPS_MUL and g.nodes[node.args[0]].op == RULE_G_NUMBER:
            at[k] = rule_scale(p, at[node.args[1]], Float32(g.nodes[node.args[0]].value))
        else:
            var args = List[Int]()
            for j in range(len(node.args)):  # small-loop(one node's operands)
                args.append(at[node.args[j]])
            if node.op == _G_CALL:
                var text = String("{")
                for j in range(len(args)):  # small-loop(one call's arrays)
                    if j > 0:
                        text += ", "
                    text += "\"" + node.keys[j] + "\": {\"@input\": " + String(j) + "}"
                text += node.extra + g.tail + "}"
                at[k] = rule_node(p, OPS_FUNCTION, args, fn_node_words(node.text, text), no_floats)
            elif node.op == RULE_G_PART:
                at[k] = rule_node(p, OPS_FUNCTION_OUTPUT, args, node.ints, no_floats)
            else:
                at[k] = rule_node(p, node.op, args, node.ints, no_floats)
    return at^


def rule_finish(g: RuleGraph, slots: List[Int], grads: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool],
            out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram, mut saved: List[Int]) raises:
    """The backward program of `grads` (by input of the node: the node of its gradient, -1 none is needed) and what the
    forward saves for it: only the inputs, and the answer, that a gradient reads. `slots`: by graph input, the input of
    the function node it is, len(in_shapes) the answer, len(in_shapes) + 1 the incoming gradient."""
    var n = len(in_shapes)
    var count = len(g.nodes)
    var used = List[Bool](length=count, fill=False)
    for i in range(n):  # small-loop(the node's inputs)
        if grads[i] >= 0 and not in_ids[i] and not g.is_number(grads[i], 0.0):
            used[grads[i]] = True
    var reads = List[Bool](length=n + 1, fill=False)
    for back in range(count):  # small-loop(one rule's nodes, the last first)
        var k = count - 1 - back
        if not used[k]:
            continue
        ref node = g.nodes[k]
        if node.op == _G_INPUT:
            if slots[node.ints[0]] <= n:
                reads[slots[node.ints[0]]] = True
            continue
        if node.op == _G_NAMED:
            if node.ints[0] < 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: the value of " + node.text)
            used[node.ints[0]] = True
            continue
        for j in range(len(node.args)):  # small-loop(one node's operands)
            # (a product's number is the scale operation's own word, no node)
            if j == 0 and node.op == _OPS_MUL and g.nodes[node.args[0]].op == RULE_G_NUMBER:
                continue
            used[node.args[j]] = True
    # the saved tensors, then the incoming gradient: the backward's inputs
    var ref_of = List[Int](length=n + 2, fill=-1)
    var ids_ref = List[Bool](length=n + 2, fill=False)
    for i in range(n):  # small-loop(the node's inputs)
        if reads[i]:
            rule_output(forward, i, in_shapes[i])
            saved.append(len(forward.outs) - 1)
            ref_of[i] = backward.n_in
            ids_ref[i] = in_ids[i]
            rule_input(backward, in_shapes[i], in_ids[i])
    if reads[n]:
        saved.append(0)  # (the forward's first output is the answer itself: no copy)
        ref_of[n] = backward.n_in
        rule_input(backward, out_shape, False)
    ref_of[n + 1] = backward.n_in
    rule_input(backward, out_shape, False)
    var at = _write_nodes(g, used, slots, ref_of, ids_ref, backward)
    for i in range(n):  # small-loop(the node's inputs)
        if in_ids[i]:
            continue
        if grads[i] < 0 or g.is_number(grads[i], 0.0):
            var nothing = _zeros(backward, in_shapes[i])
            rule_output(backward, nothing, in_shapes[i])
        else:
            var summed = _to_shape(backward, _rounded(g, backward, at, grads[i]), out_shape, in_shapes[i])
            rule_output(backward, summed, in_shapes[i])
    var answer_zeros = _zeros(backward, out_shape)
    rule_output(backward, answer_zeros, out_shape)


def rule_condition(g: RuleGraph, worst: Int, slots: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool],
               out_shape: ShapeN, mut p: OpsProgram) raises:
    """The program of a guard (autograd/function_node.mojo FnGuard) over (the node's inputs, the answer): how many
    elements node `worst` is not 0 at (lane w893). Once per node bound whose rule has a guard."""
    var n = len(in_shapes)
    var count = len(g.nodes)
    var used = List[Bool](length=count, fill=False)
    used[worst] = True
    for back in range(count):  # small-loop(one rule's nodes, the last first)
        var k = count - 1 - back
        if not used[k] or g.nodes[k].op == _G_INPUT:
            continue
        if g.nodes[k].op == _G_NAMED:
            # (as `rule_finish` reads one: its value's node)
            if g.nodes[k].ints[0] < 0:
                raise Error("RuntimeError: mojolearn: internal error in a derivative rule: the value of " + g.nodes[k].text)
            used[g.nodes[k].ints[0]] = True
            continue
        for j in range(len(g.nodes[k].args)):  # small-loop(one node's operands)
            if j == 0 and g.nodes[k].op == _OPS_MUL and g.nodes[g.nodes[k].args[0]].op == RULE_G_NUMBER:
                continue
            used[g.nodes[k].args[j]] = True
    var ref_of = List[Int](length=n + 2, fill=-1)
    var ids_ref = List[Bool](length=n + 2, fill=False)
    for i in range(n):  # small-loop(the node's inputs)
        ref_of[i] = i
        ids_ref[i] = in_ids[i]
        rule_input(p, in_shapes[i], in_ids[i])
    ref_of[n] = n
    rule_input(p, out_shape, False)
    var at = _write_nodes(g, used, slots, ref_of, ids_ref, p)
    var nothing = _zeros(p, out_shape)
    var pair: List[Int] = [nothing, _rounded(g, p, at, worst)]
    var whole = rule_node(p, _OPS_ADD, pair, List[Int](), List[Float32]())
    if out_shape.ndim > 0:
        var axes: List[Int] = [0]  # (keepdims 0, then the axes)
        for k in range(out_shape.ndim):  # small-loop(the tensor's axes: at most 8)
            axes.append(k)
        whole = rule_unary(p, _OPS_SUM_N, whole, axes)
    var one: List[Int] = [1]
    rule_output(p, whole, ShapeN.of(one))


def rule_value_at(keys: List[String], name: String) -> Int:
    """The place of `name` among a node's names, -1 for none."""
    for k in range(len(keys)):  # small-loop(the node's named values)
        if keys[k] == name:
            return k
    return -1


def _truthy(keys: List[String], values: List[SchemaValue], name: String) -> Bool:
    var k = rule_value_at(keys, name)
    if k < 0 or values[k].kind == SCHEMA_VALUE_NONE:
        return False
    if values[k].kind == SCHEMA_VALUE_INT or values[k].kind == SCHEMA_VALUE_BOOL:
        return values[k].integer != 0
    return values[k].number != 0.0


struct RuleArgs(Movable):
    """The graph of one function node's rule: a graph input an array argument, then the answer R and the incoming
    gradient G; the names an expression may use; and by input of the node the sum of its gradients."""
    var g: RuleGraph
    var slots: List[Int]
    var names: List[String]
    var ids: List[Int]
    var grads: List[Int]
    var answer: Int
    var incoming: Int

    def __init__(out self, array_keys: List[String], array_inputs: List[Int], n: Int):
        self.g = RuleGraph()
        self.slots = List[Int]()
        self.names = List[String]()
        self.ids = List[Int]()
        self.answer = 0
        self.incoming = 0
        self.grads = List[Int](length=max(n, 1), fill=-1)
        # one graph input an ARGUMENT: a tensor given to two arguments is two variables whose gradients add up
        for k in range(len(array_keys)):  # small-loop(the node's array arguments)
            self.slots.append(array_inputs[k])
            self.names.append(array_keys[k].copy())
            self.ids.append(self.g.input(k))
        self.slots.append(n)
        self.answer = self.g.input(len(array_keys))
        self.slots.append(n + 1)
        self.incoming = self.g.input(len(array_keys) + 1)

    def give(mut self, k: Int, gradient: Int):
        """`gradient` added to the gradient of the input array argument `k` names."""
        var i = self.slots[k]
        if self.grads[i] < 0:
            self.grads[i] = gradient
        else:
            self.grads[i] = self.g.add(self.grads[i], gradient)


def _axes_of(keys: List[String], values: List[SchemaValue], mut axes: List[Int]) -> Bool:
    """The axes `axis` names (none: every one). False: a form this rule does not read."""
    var k = rule_value_at(keys, String("axis"))
    if k < 0 or values[k].kind == SCHEMA_VALUE_NONE:
        return True
    if values[k].kind == SCHEMA_VALUE_INT:
        axes.append(Int(values[k].integer))
        return True
    for j in range(len(values[k].exact)):  # small-loop(a tuple of axes: at most 8)
        axes.append(Int(values[k].exact[j]))
    return len(values[k].exact) > 0


#: THE LONGEST LINE whose softmax gradient is the one row launch (autograd/row_adjoint.mojo, the session operation's). It
#: folds a line on 32 lanes: 4,096 values are 128 steps a lane, less than one of the three launches it saves. A longer line
#: keeps the program of four launches, whose sums run over blocks of the line on as many threads as it has: another
#: algorithm for another regime. No measurement stands behind the boundary; the A/B of the row launch at every length is
#: MOJOLEARN_AG_FAST_LONG_LINE_VJP (docs/plans/OPEN_WORK_0.9.2.md section G; lane w886a).
comptime ROW_LINE_MOST = 4096
comptime ROW_FOLD_LONG = is_defined["MOJOLEARN_AG_FAST_LONG_LINE_VJP"]()


def _line_width(keys: List[String], values: List[SchemaValue], shape: ShapeN) raises -> Int:
    """The values in one line of an array of `shape` along `axis` (none: all of them). Once per node bound."""
    var axes = List[Int]()
    if not _axes_of(keys, values, axes) or len(axes) == 0:
        return shape.count()
    var width = 1
    for k in range(len(axes)):  # small-loop(the axes: at most 8)
        width *= shape.d[rn_normalize_axis(axes[k], shape.ndim)]
    return width


def fn_row_programs(kind: Int, keys: List[String], values: List[SchemaValue], in_shapes: List[ShapeN],
                    out_shape: ShapeN, mut forward: OpsProgram, mut backward: OpsProgram,
                    mut saved: List[Int]) raises -> Bool:
    """The rule of a function of one array `kind` names (autograd/row_adjoint.mojo ROW_ADJOINT_*) along `axis`, one,
    several or every one: ONE node, the derivative the session's own operation has. It reads the function's answer
    (softmax, log_softmax) or its array (logsumexp). False: no axis, or a form of `axis` that is not read."""
    var words: List[Int] = [kind]
    if in_shapes[0].ndim < 1 or not _axes_of(keys, values, words):
        return False
    var operand = out_shape  # (never a local named `read`: AGENTS.md part 6, the parser claims the word)
    if kind == ROW_ADJOINT_LOGSUMEXP:
        operand = in_shapes[0]
        rule_output(forward, 0, operand)
        saved.append(1)
    else:
        saved.append(0)  # (the forward's first output is the answer itself: no copy)
    rule_input(backward, operand, False)    # ref 0: what the derivative reads
    rule_input(backward, out_shape, False)  # ref 1: the incoming gradient
    var args: List[Int] = [0, 1]
    var gradient = rule_node(backward, OPS_ROW_ADJOINT, args, words, List[Float32]())
    rule_output(backward, gradient, in_shapes[0])
    var answer_zeros = _zeros(backward, out_shape)
    rule_output(backward, answer_zeros, out_shape)
    return True


def rule_argument(mut a: RuleArgs, keys: List[String], values: List[SchemaValue], array_keys: List[String], name: String,
              required: Bool, absent: Float64) raises -> Int:
    """The node of the function's argument `name`: its tensor, the number it was given as, or the number `absent` it
    takes when it is not given. -1: it is `required` and not given, or given as something else. (a.ids[k] is argument
    k's node: RuleArgs appends one id an array argument, in the order of array_keys, before any other.) Once per argument
    per node bound (lane w893)."""
    var k = rule_value_at(array_keys, name)
    if k >= 0:
        return a.ids[k]
    var v = rule_value_at(keys, name)
    if v < 0 or values[v].kind == SCHEMA_VALUE_NONE:
        return -1 if required else a.g.number(absent)
    if values[v].kind == SCHEMA_VALUE_INT or values[v].kind == SCHEMA_VALUE_BOOL:
        return a.g.number(Float64(values[v].integer))
    if values[v].kind == SCHEMA_VALUE_FLOAT:
        return a.g.number(values[v].number)
    return -1


# ---- the special functions
def fn_special_rule(name: String) raises -> Int:
    """The line of the special table that holds function `name` ('special.erf'), or -1."""
    var row = String("")
    return rule_row(SPECIAL_RULES, rule_slice(name, 8, name.byte_length()), row)


def fn_special_programs(name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                        array_inputs: List[Int], in_shapes: List[ShapeN], in_ids: List[Bool], needs: List[Bool],
                        output: Int, out_dtype: Int, out_shape: ShapeN, mut forward: OpsProgram,
                        mut backward: OpsProgram, mut saved: List[Int], mut condition: OpsProgram,
                        mut words: String) raises -> Bool:
    """The rule of an elementwise special function (autograd/function_rules_special.mojo). `needs`: which inputs require
    a gradient; `output`: which output of the function this is; `out_dtype`: its dtype. False (the refusal): a complex
    answer, an array the row does not name (`where`, `out`), or a gradient the row has none of. `condition` and
    `words`: the rule's guard (function_rules_special.mojo THE EDGES), left empty without one."""
    if out_dtype == MEMBER_C64 or out_dtype == MEMBER_C128:
        return False
    var base = rule_slice(name, 8, name.byte_length())
    if base == "softmax" or base == "log_softmax":
        if len(array_keys) != 1 or len(in_shapes) != 1 or in_ids[0] or output != 0:
            return False
        var kind = ROW_ADJOINT_SOFTMAX if base == "softmax" else ROW_ADJOINT_LOG_SOFTMAX
        if ROW_FOLD_LONG or _line_width(keys, values, in_shapes[0]) <= ROW_LINE_MOST:
            return fn_row_programs(kind, keys, values, in_shapes, out_shape, forward, backward, saved)
        # a long line: y = softmax(x): g y - y sum(g y); y = log softmax(x): g - e^y sum(g), the sums along `axis`
        var line = RuleArgs(array_keys, array_inputs, len(in_shapes))
        var node = RuleNode(_OPS_SUM_N, List[Int]())
        node.ints.append(1)
        if in_shapes[0].ndim < 1 or not _axes_of(keys, values, node.ints):
            return False
        var weight = line.answer
        var part = line.incoming
        if kind == ROW_ADJOINT_SOFTMAX:
            part = line.g.mul(line.incoming, line.answer)
        else:
            weight = line.g.unary(_OPS_EXP, line.answer)
        node.args.append(part)
        var total = line.g.put(node^)
        var pulled = line.g.mul(weight, total)
        var gradient = line.g.sub(part, pulled)
        line.give(0, gradient)
        rule_finish(line.g, line.slots, line.grads, in_shapes, in_ids, out_shape, forward, backward, saved)
        return True
    var a = RuleArgs(array_keys, array_inputs, len(in_shapes))
    a.g.tail = _text_member(keys, values, String("device"))  # lane w915a: as in fn_law_programs
    if _truthy(keys, values, String("repetition")):
        return False
    if _truthy(keys, values, String("derivative")):
        base += "!"
    if output > 0:
        base += "#" + String(output)
    var row = String("")
    if rule_row(SPECIAL_RULES, base, row) < 0:
        return False
    if row.find("!!") >= 0:
        # jvp and its kin: the derivative of the n-th derivative is the next one
        var at = rule_value_at(keys, String("n"))
        var order = Int(values[at].integer) if at >= 0 else 1
        row = row.replace("!!", String("!") + String(order + 1))
    var columns = rule_cut(row, ord("|"))
    var names = rule_array_names(columns[1])
    var forms = rule_cut(columns[1], ord(","))
    a.names.append(String("R"))
    a.ids.append(a.answer)
    var argument = List[Int](length=len(names), fill=-1)
    var known = 0
    for j in range(len(names)):  # small-loop(the function's arrays: at most five)
        for k in range(len(array_keys)):  # small-loop(as above)
            if array_keys[k] == names[j]:
                argument[j] = k
                known += 1
        if argument[j] < 0:
            # lane w893: an array the node gives as a NUMBER (jv with "v": 0), else the row's default for one left out
            var form = rule_cut(forms[j], ord(":"))
            var usual = atof(form[1]) if len(form) == 2 else 0.0
            var made = rule_argument(a, keys, values, array_keys, names[j], len(form) != 2, usual)
            if made < 0:
                return False
            a.names.append(names[j].copy())
            a.ids.append(made)
    if known != len(array_keys):
        return False
    var worst = -1
    for j in range(len(names)):  # small-loop(as above)
        var k = argument[j]
        if k < 0 or not needs[array_inputs[k]]:
            continue
        if columns[2 + j] == "-":
            return False
        var derivative = rule_build(a.g, columns[2 + j], a.names, a.ids)[0]
        var gradient = a.g.mul(a.incoming, derivative)
        a.give(k, gradient)
        # lane w893: where a finite value has no derivative in this argument (SPECIAL_GUARDS: eight lines, read once per
        # argument that needs a gradient when the rule is bound)
        var edge = String("")
        if rule_row(SPECIAL_GUARDS, base + "." + names[j], edge) >= 0:
            var parts = rule_cut(edge, ord("|"))
            var fails = rule_build(a.g, parts[1], a.names, a.ids)[0]
            worst = fails if worst < 0 else a.g.add(worst, fails)
            if words.byte_length() > 0:
                words += ", or "
            words += parts[2]
    rule_finish(a.g, a.slots, a.grads, in_shapes, in_ids, out_shape, forward, backward, saved)
    if worst >= 0:
        rule_condition(a.g, worst, a.slots, in_shapes, in_ids, out_shape, condition)
    return True


# ---- the distributions
def _law_form(method: String) -> Int:
    if method == "logpdf":
        return _LAW_LOGPDF
    if method == "pdf":
        return _LAW_PDF
    if method == "cdf":
        return _LAW_CDF
    if method == "sf":
        return _LAW_SF
    if method == "logcdf":
        return _LAW_LOGCDF
    if method == "logsf":
        return _LAW_LOGSF
    if method == "logpmf":
        return _LAW_LOGPMF
    if method == "pmf":
        return _LAW_PMF
    return -1


def fn_law_rule(name: String) raises -> Int:
    """Eight times the line of the law table that holds the distribution of `name` ('stats.gamma.logpdf'; a discrete law's
    line counts from _MASS_LINE) plus which of the eight functions it is, or -1. Once per function node per session."""
    var parts = rule_cut(name, ord("."))
    if len(parts) != 3:
        return -1
    var form = _law_form(parts[2])
    if form < 0:
        return -1
    var row = String("")
    if form >= _LAW_LOGPMF:
        var mass_line = rule_row(MASS_RULES, parts[1], row)
        return 8 * (_MASS_LINE + mass_line) + form if mass_line >= 0 else -1
    var line = rule_row(LAW_RULES, parts[1], row)
    return 8 * line + form if line >= 0 else -1


def _text_member(keys: List[String], values: List[SchemaValue], name: String) -> String:
    """The JSON member that hands the node's own text argument `name` to a function a rule calls; nothing where it named none."""
    var k = rule_value_at(keys, name)
    if k < 0 or values[k].kind != SCHEMA_VALUE_TEXT:
        return String("")
    return String(", \"") + name + "\": \"" + values[k].text + "\""


def fn_law_words(keys: List[String], values: List[SchemaValue]) -> String:
    """A law's own setting for a function of that law a rule calls: levy_stable's `parameterization`, where the node named
    one (lane w915). Nothing for every other law. (The device goes to every call by RuleGraph.tail.)"""
    return _text_member(keys, values, String("parameterization"))


def rule_stable_turn(mut g: RuleGraph, law: String, keys: List[String], values: List[SchemaValue], names: List[String],
                 ids: List[Int]) raises -> Int:
    """What the scale adds to X in d F / d scale = -p (X + it): the number 0, but for levy_stable at alpha = 1 in S1, the
    default, whose variable is moved by 2 beta scale log(scale) / pi too (core/special_tails_eval.mojo `dist_loc`): with
    Z = X - 2 beta log(scale) / pi, dZ / dscale = -(X + 2 beta / pi) / scale (lane w915: it was left out)."""
    if law != "levy_stable":
        return g.number(0.0)
    var k = rule_value_at(keys, String("parameterization"))
    if k >= 0 and values[k].kind == SCHEMA_VALUE_TEXT and values[k].text == "S0":
        return g.number(0.0)
    return rule_build(g, String("where(eq(alpha,1),0.6366197723675814*beta,0)"), names, ids)[0]


def fn_law_programs(name: String, keys: List[String], values: List[SchemaValue], array_keys: List[String],
                    array_inputs: List[Int], in_shapes: List[ShapeN],
                    in_ids: List[Bool], needs: List[Bool], out_shape: ShapeN, mut forward: OpsProgram,
                    mut backward: OpsProgram, mut saved: List[Int]) raises -> Bool:
    """THE ONE RULE of the six functions of every continuous distribution and of the mass of every discrete one
    (autograd/function_rules_laws.mojo, the module note). False (the refusal): a density with no closed derivative, a
    shape the row refuses, or a whole number (k and loc of a discrete law)."""
    var parts = rule_cut(name, ord("."))
    var form = _law_form(parts[2])
    var row = String("")
    var mass = form >= _LAW_LOGPMF
    if form < 0 or rule_row(MASS_RULES if mass else LAW_RULES, parts[1], row) < 0:
        return False
    var columns = rule_cut(row, ord("|"))
    var shapes = rule_array_names(columns[1])
    var marks = rule_cut(columns[1], ord(","))
    var density = form == _LAW_LOGPDF or form == _LAW_PDF or mass
    var logarithm = form == _LAW_LOGPDF or form == _LAW_LOGCDF or form == _LAW_LOGSF or form == _LAW_LOGPMF
    if density and columns[2] == "none":
        return False
    var a = RuleArgs(array_keys, array_inputs, len(in_shapes))
    # (lane w915a: the density and the row's own functions run on the device the node asked for: they were called without
    # it, so a node on device='cpu' of a GPU library had its backward's density on the GPU)
    a.g.tail = _text_member(keys, values, String("device"))
    var variable = String("k") if mass else String("x")
    var x_at = rule_value_at(array_keys, variable)
    var loc_at = rule_value_at(array_keys, String("loc"))
    var scale_at = rule_value_at(array_keys, String("scale"))
    # x (a discrete law's k), loc, scale and the shapes: each a tensor, or a NUMBER of the node's arguments (lane w893: a
    # number was not looked for, so norm.logpdf(x, loc=1.0, scale=2.0) took X = x and scale = 1, a silent wrong gradient)
    var x_id = rule_argument(a, keys, values, array_keys, variable, True, 0.0)
    var loc_id = rule_argument(a, keys, values, array_keys, String("loc"), False, 0.0)
    var scale = rule_argument(a, keys, values, array_keys, String("scale"), False, 1.0)
    if x_id < 0 or loc_id < 0 or scale < 0:
        return False
    # a discrete law (lane w894): k and loc are whole numbers, and it has no scale: no gradient in any of the three
    if mass and ((x_at >= 0 and needs[array_inputs[x_at]]) or (loc_at >= 0 and needs[array_inputs[loc_at]])
                 or (scale_at >= 0 and needs[array_inputs[scale_at]])):
        return False
    # X = (x - loc) / scale
    var standard = a.g.sub(x_id, loc_id)
    standard = a.g.div(standard, scale)
    var folds = a.g.nodes[standard].op == RULE_G_NUMBER
    if a.g.nodes[standard].op == _OPS_MUL:
        folds = a.g.nodes[a.g.nodes[standard].args[0]].op == RULE_G_NUMBER
    if folds:
        # X is a node of its own (its value, by name) where the graph would fold it away. x, loc and scale all numbers:
        # a derivative in X would be one in every equal number. A scale given as a number: X is (1 / scale) (x - loc), a
        # product by a number, and `RuleGraph.mul` makes of c X the one product (c / scale) (x - loc), which is no longer
        # X to `rule_diff`: -0.5 X X lost one of its two factors, half the slope (lane w898, found by tracing
        # norm.logpdf(3, loc=1, scale=2) by hand: ~/mojolearn-evidence/w898/law_trace.txt)
        var value: List[Int] = [standard]
        standard = a.g.named(String("value"), value, standard)
    var names = List[String]()
    var ids = List[Int]()
    names.append(String("X"))
    ids.append(standard)
    # each shape: its argument (-1: a number), whether its row serves it here, and whether its gradient is needed
    var shape_at = List[Int]()
    var served = List[Bool]()
    var asked = List[Bool]()
    var tensors = (1 if x_at >= 0 else 0) + (1 if loc_at >= 0 else 0) + (1 if scale_at >= 0 else 0)
    # what the law's own density is called with (the distribution functions): every tensor, and every number given
    var own_keys = array_keys.copy()
    var given = List[Int]()
    for k in range(len(array_keys)):  # small-loop(the node's array arguments)
        given.append(a.ids[k])
    if x_at < 0:
        own_keys.append(variable.copy())
        given.append(x_id)
    if loc_at < 0 and rule_value_at(keys, String("loc")) >= 0:
        own_keys.append(String("loc"))
        given.append(loc_id)
    if scale_at < 0 and rule_value_at(keys, String("scale")) >= 0:
        own_keys.append(String("scale"))
        given.append(scale)
    for j in range(len(shapes)):  # small-loop(the law's shapes: at most four)
        var k = rule_value_at(array_keys, shapes[j])
        var shape_id = rule_argument(a, keys, values, array_keys, shapes[j], True, 0.0)
        if shape_id < 0:
            return False
        if k >= 0:
            tensors += 1
        else:
            own_keys.append(shapes[j].copy())
            given.append(shape_id)
        shape_at.append(k)
        names.append(shapes[j].copy())
        ids.append(shape_id)
        var refused = marks[j].endswith("--") or (not density and marks[j].endswith("-"))
        served.append(not refused)
        asked.append(k >= 0 and needs[array_inputs[k]])
        if refused and asked[j]:
            return False
    if len(array_keys) != tensors:
        return False
    var lowest = a.g.number(-3.4028234e38)
    var zero = a.g.number(0.0)
    var one = a.g.number(1.0)
    # the row's fifth column: the law has an end, a pole or a corner at X = 0 (the module note of the laws)
    var corner = len(columns) > 4
    var at_corner = a.g.compare(0, standard, zero) if corner else zero
    var d_x: Int
    var outside: Int  # (-1: the derivatives hold everywhere)
    var d_shapes = List[Int](length=len(shapes), fill=zero)
    var d_scale: Int
    if density:
        # the derivatives of log f in X and in each served shape
        var weight = a.incoming if logarithm else a.g.mul(a.incoming, a.answer)
        outside = a.g.compare(4, a.answer, lowest) if logarithm else a.g.compare(0, a.answer, zero)
        if mass:
            names.append(String("R"))
            ids.append(a.answer)
        var slope = zero
        var made = List[Int]()
        var explicit = columns[2].startswith(":")
        if explicit:
            made = rule_build(a.g, rule_slice(columns[2], 1, columns[2].byte_length()), names, ids)
            slope = made[0]
        else:
            made = rule_build(a.g, columns[2], names, ids)
            if not mass:
                slope = rule_diff(a.g, made[0], standard)
        var pulled = a.g.mul(weight, slope)
        d_x = a.g.div(pulled, scale)
        var turned = a.g.mul(standard, pulled)
        var both = a.g.add(weight, turned)
        d_scale = a.g.div(both, scale)
        if corner:
            # 1 + X s, X s having the row's limit at X = 0, where it is 0 times an infinite slope; the density comes last:
            # it may be infinite there too
            var limit = rule_build(a.g, columns[4], names, ids)[0]
            var product = a.g.mul(standard, slope)
            var part = a.g.choose(at_corner, limit, product)
            var whole = a.g.add(one, part)
            var weighed = a.g.mul(weight, whole)
            d_scale = a.g.div(weighed, scale)
        # (the explicit derivatives of a density begin with X's, those of a mass with the first served parameter's)
        var next = 0 if mass else 1
        # the derivatives of the mass itself, where the row gives them: they hold where the mass is 0 too
        var direct = form == _LAW_PMF and columns[3].byte_length() > 0
        if direct:
            made = rule_build(a.g, columns[3], names, ids)
            outside = -1
            weight = a.incoming
        for j in range(len(shapes)):  # small-loop(the law's shapes)
            if not served[j]:
                continue
            var here = next
            next += 1
            if not asked[j]:
                continue
            var d = made[here] if explicit or direct else rule_diff(a.g, made[0], ids[1 + j])
            d_shapes[j] = a.g.mul(weight, d)
    else:
        # the law's own density at the node's own arguments, over the answer for the two logarithms
        var path = String("stats.") + parts[1] + (String(".logpdf") if logarithm else String(".pdf"))
        # (lane w915: levy_stable's own density in the parameterization the node asked for; it was always S1's)
        var own = a.g.call(path, own_keys, given, fn_law_words(keys, values))
        var weight = a.incoming
        if form == _LAW_SF or form == _LAW_LOGSF:
            var minus = a.g.number(-1.0)
            weight = a.g.mul(minus, weight)
        outside = a.g.compare(0, own, zero)
        var ratio = own
        if logarithm:
            # no density, or an answer of -inf (the logarithm of the 0 at the support's own end)
            var no_density = a.g.compare(4, own, lowest)
            var no_answer = a.g.compare(4, a.answer, lowest)
            outside = a.g.choose(no_density, one, no_answer)
            var apart = a.g.sub(own, a.answer)
            ratio = a.g.unary(_OPS_EXP, apart)
        d_x = a.g.mul(weight, ratio)
        var turn = rule_stable_turn(a.g, parts[1], keys, values, names, ids)  # (the number 0 for every other law: no node)
        var moved = a.g.add(standard, turn)
        d_scale = a.g.mul(moved, d_x)
        if corner:
            d_scale = a.g.choose(at_corner, zero, d_scale)
        var wanted = False
        for j in range(len(shapes)):  # small-loop(the law's shapes)
            wanted = wanted or (served[j] and asked[j])
        if wanted:
            # (dF / dshape) / f(X), given ("r:") or as (dt / dshape) / (dt / dX); f(X) is scale times the density
            var ratios = columns[3].startswith("r:")
            var made = rule_build(a.g, rule_slice(columns[3], 2 if ratios else 0, columns[3].byte_length()), names, ids)
            var next = 0
            for j in range(len(shapes)):  # small-loop(the law's shapes)
                if not served[j]:
                    continue
                var here = next
                next += 1
                if not asked[j]:
                    continue
                if ratios:
                    var spread = a.g.mul(scale, made[here])
                    d_shapes[j] = a.g.mul(d_x, spread)
                else:
                    var along = rule_diff(a.g, made[0], ids[1 + j])
                    var across = rule_diff(a.g, made[0], standard)
                    var slope = a.g.div(along, across)
                    var spread = a.g.mul(scale, slope)
                    d_shapes[j] = a.g.mul(d_x, spread)
                if corner:
                    d_shapes[j] = a.g.choose(at_corner, zero, d_shapes[j])
    # outside the support every one of them is 0
    if x_at >= 0 and needs[array_inputs[x_at]]:
        var gradient = a.g.choose(outside, zero, d_x)
        a.give(x_at, gradient)
    var minus = a.g.number(-1.0)
    if loc_at >= 0 and needs[array_inputs[loc_at]]:
        var d = a.g.mul(minus, d_x)
        var gradient = a.g.choose(outside, zero, d)
        a.give(loc_at, gradient)
    if scale_at >= 0 and needs[array_inputs[scale_at]]:
        var d = a.g.mul(minus, d_scale)
        var gradient = a.g.choose(outside, zero, d)
        a.give(scale_at, gradient)
    for j in range(len(shapes)):  # small-loop(the law's shapes)
        if served[j] and asked[j]:
            var gradient = a.g.choose(outside, zero, d_shapes[j]) if outside >= 0 else d_shapes[j]
            a.give(shape_at[j], gradient)
    rule_finish(a.g, a.slots, a.grads, in_shapes, in_ids, out_shape, forward, backward, saved)
    return True


def fn_rule_words(name: String) raises -> String:
    """What a refusal adds for a function that has a rule for some of its arguments: which (error path only)."""
    if name.startswith("linalg."):
        return fn_linalg_words(name) + fn_linalg2_words(name)  # lane w916 (each answers nothing for the other's functions)
    if name.startswith("fft.") or name.startswith("signal."):
        return fn_linear_words(name) + fn_signal2_words(name)  # lane w917 (each name has words in one of the two only)
    if name.startswith("metrics.") or name.startswith("spatial."):
        return fn_metrics_words(name)  # lane w918
    var row = String("")
    var listed = List[String]()
    if name.startswith("special."):
        if rule_row(SPECIAL_RULES, rule_slice(name, 8, name.byte_length()), row) < 0:
            return String("")
        var columns = rule_cut(row, ord("|"))
        var names = rule_array_names(columns[1])
        for j in range(len(names)):  # small-loop(the function's arrays)
            if columns[2 + j] != "-":
                listed.append(names[j].copy())
    elif fn_law_rule(name) >= 0:
        var parts = rule_cut(name, ord("."))
        var mass = _law_form(parts[2]) >= _LAW_LOGPMF
        _ = rule_row(MASS_RULES if mass else LAW_RULES, parts[1], row)
        var columns = rule_cut(row, ord("|"))
        var density = mass or parts[2] == "pdf" or parts[2] == "logpdf"
        if density and columns[2] == "none" and not mass:
            return String(". The derivative of this distribution's density has no closed form in the library's functions")
        var names = rule_array_names(columns[1])
        var marks = rule_cut(columns[1], ord(","))
        if not mass:
            listed.append(String("x"))
            listed.append(String("loc"))
            listed.append(String("scale"))
        for j in range(len(names)):  # small-loop(the law's shapes)
            if not (marks[j].endswith("--") or (not density and marks[j].endswith("-"))):
                listed.append(names[j].copy())
        if mass and len(listed) == 0:
            return (String(". Every argument is a whole number, or one in which the mass has no derivative in closed form in ")
                    + "the library's functions")
    if len(listed) == 0:
        return String("")
    var text = String(". Its rule serves real values, and gradients with respect to ")
    for j in range(len(listed)):  # small-loop(the served arguments)
        if j > 0:
            text += ", "
        text += listed[j]
    if name.endswith("pmf"):
        return text + " only: the others are whole numbers, or have no closed form in the library's functions"
    return text + " only: the others have no closed form in the library's functions"

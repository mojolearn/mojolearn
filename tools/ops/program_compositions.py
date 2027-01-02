# SPDX-License-Identifier: Apache-2.0
"""THE COMPOSITION TESTS: programs that nobody planned, drawn from a fixed number, which a release runs on every column (lane w1473), and what
follows from them for a function whose answer is a program (THE MARK). A part of tools/ops/gen_property_tests.py, which writes the tests and
their fault arms; tools/ops/gen_function_schema.py and gen_verify_table.py read the mark here. Nothing of it runs the library.

WHY. A program is data. What a vendor's compiler made is the evaluator's kernels, and they are verified here in compositions. A function that
only writes a program and hands it to the same evaluator brings no machine code of its own, so its bits on a GPU follow from the
evaluator's, as far as these tests reach: the operations, the pairs of classes and the depth they cover. docs/plans/PROGRAMS_AS_DATA.md
section 11 states the conditions and what is outside.

THE CLASSES (`CLASSES`): every operation that src/usermodel/lower.mojo takes (read from the file up to the line where its language ends: one without a
class is refused, so a new operation is not left out), and the library's functions and solvers that a program may call. A comparison and a choice are a
Session's in every tree and the point evaluator's where its language has them (`LATER`). log1p, expm1, arctan, arcsin and tan (`WRITTEN`) have no
method in a Session, so no drawn program can hold them: where the tree has them, the programs of equations do (`equation_tests`).

THE DRAW. Programs of DEPTH operations, each reading the one before it (so DEPTH is the length of the longest way through one) and, where it
takes two, an earlier value or constants. The classes walk so that an ordered pair nobody took comes next, then a class with an operation
nobody took, then the pair used least; in a class the operation used least comes first. An operation is taken only where the value stays a number of ordinary size and its rounding small (`Value.fine`): the
answer is then worked out HERE, in Python's float64 from the same numbers, with a running bound of what float32 may miss, and stated. So a test
decides three things: the answer is right, the program as written and as the optimizer leaves it have one digest (`same_as`: two
runs on one column, so the CPU column alone finds a pass that moves a bit), and every column has that digest.
DETERMINISTIC: the draws are SHA-256 of a word and a counter; nothing reads a clock, an order of a set or a library's generator, and the values are worked
out in +, -, *, / and sqrt alone (THE SAME TESTS ON EVERY MACHINE, below), so every system and Python version writes one file.
COMPLETE BY CONSTRUCTION: a program is kept only where the set is on its way to every pair and every operation (`Used.on_time`).

THE GRADIENTS BY HAND (`gradient_tests`): a small program of each class whose gradient is stated from a hand's arithmetic; the drawn programs' pushforwards
and pullbacks are stated from differences of the float64 value where both sides of the point agree.

THE OPERATIONS BY THEMSELVES: a test each (`primitive_tests`), without which no program that holds the operation inherits (AGENTS.md "Algorithms are
composable programs"). Most have older tests too, in forms of their own; these are named by the operation, so that the derivation can ask for one.

THE INPUTS hold a negative zero, a number below float32's least normal one, and sizes from thousandths to thousands; a reduction adds 65, 67 or
130 numbers in every second program, past the 64 of one block and no power of two.

THE TWO EVALUATORS are tested apart, because they give other words for one program:
  session   a launch an operation, float32: as written (run with dynamic_shapes), by default and optimized; and the programs of its
            gradient, its pushforward and its pullback, as written and optimized
  point     a whole evaluation in one thread (src/usermodel/eval.mojo), in float64 by integrate.fixed_quad with one node and in float32
            by optimize.line_search, which asks the value and the exact gradient

THE PASSES (`PASSES`): a program on which each pass has work, as written and optimized, held to one digest; the report of Program.validate
says that the pass rewrote it. The list is held to graph_pass_name of src/autograd/program_optimize.mojo: a new pass without a test
is refused."""
import decimal
import hashlib
import json
import math
import re
import struct

UNIT, WIDE = 2.0 ** -24, 2.0 ** -53
LEAST = 1.2e-38              # (a number below this is read as 0 by float32's kernels)
DEPTH = 16                   # the operations of a drawn program, one behind another
SESSION_PROGRAMS, POINT_PROGRAMS = 12, 8
WIDTHS = (5, 65, 7, 130, 6, 67)  # by program in turn: the numbers of a row of its input
MOST_ROWS, MOST_COLS = 5, 130
MOST_CALLS, MOST_NUMBERS = 110, 1700
MOST_STATED = 130            # the numbers an expectation states
TRIES, SALTS = 400, 8        # the draws a program is tried with, and the sets
NAME = "identity.composed."
FILE = "composed"            # (the file's domain: property_gen_composed.json)
LOWERING = "usermodel/lower.mojo"
OPTIMIZER = "autograd/program_optimize.mojo"

#: {class: its operations, by the names of `_OPS_*` in LOWERING without the letter N of their second forms}
CLASSES = {
    "elementwise": ("ADD", "SUB", "MUL", "DIV", "POW", "MINIMUM", "MAXIMUM", "SCALE", "EXP", "LOG", "SQRT", "SIGMOID", "TANH", "SOFTPLUS", "ABS",
                    "SIN", "COS", "RECIPROCAL", "RELU", "ERF", "DETACH", "COMPARE", "WHERE"),
    "reduction": ("SUM", "MEAN"),
    "linear-algebra": ("MATMUL", "TRANSPOSE"),
    "indexing": ("RESHAPE", "NARROW", "CONCAT", "PAD"),
    "constant": ("FULL",),
    "function": ("FUNCTION special.erf", "FUNCTION special.expit"),
    "solver": ("FUNCTION linalg.solve",),
}
#: functions of one number that a Session has no method for: only a program the library writes holds them (an equation's: `equation_tests`), by the codes
#: of ELEMENTARY. They are elementwise, in the tests where the tree has them
WRITTEN = ("LOG1P", "EXPM1", "ARCTAN", "ARCSIN", "TAN")
ELEMENTARY = "core/elementary_words.mojo"
#: what a Session has and the point evaluator's language may be without (LOWERING says): then its programs are drawn without them
LATER = ("COMPARE", "WHERE")
CLASS_OF = {op: word for word, ops in CLASSES.items() for op in ops}
CLASS_OF.update(dict.fromkeys(WRITTEN, "elementwise"))
CLASS_OF["PERMUTE"] = CLASS_OF["TRANSPOSE"]   # (a transposition whose axes are named: the same value, by another method of a session)
#: the classes a program walks through (a constant is an operand and no step)
STEPS = tuple(word for word in CLASSES if word != "constant")
POINT_STEPS = ("elementwise", "reduction", "linear-algebra", "indexing")
#: the record codes of a call of the library and of one more of its outputs (LOWERING _OPS_FUNCTION): their operation is the function's name
CALL, CALL_OUTPUT = 310, 311

#: {a pass of an `identical` build, by the name it records: the operations it needs one of, or all of where they stand as a tuple}
PASSES = {
    "explicit_reshape_chain": ("RESHAPE",),
    "permutation_composition": ("TRANSPOSE",),
    "number_fold": ("FULL",),
    "dead_intermediates": ("RESHAPE", "TRANSPOSE", "FULL"),
    "broadcast_map_hoist": ("EXPAND",),
    "exact_duplicate_elimination": CLASSES["elementwise"] + CLASSES["reduction"] + CLASSES["linear-algebra"] + CLASSES["indexing"] + WRITTEN,
    "linear_fusion": (("MATMUL", "ADD"),),
    "elementwise_chain_fusion": CLASSES["elementwise"],
}
#: the passes of a `fast` build alone: no identity to hold
FAST_PASSES = ("fast_scale_fold", "fast_half_products")


class Refused(Exception):
    """Why no tests are written, or why a mark is not one."""


def single(x):
    """The float32 number nearest to x."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


# ---- THE SAME TESTS ON EVERY MACHINE. Python's exp, log, sin, tanh, erf and ** are the C library's, whose last bit differs from one system to
# another, and sum() of floats adds otherwise from Python 3.12 on: a stated digit, or a draw at a limit, could differ between the machine that wrote
# the file and the one that checks it. So they are written here in +, -, *, / and sqrt, which IEEE-754 decides everywhere; each is within a few last bits.

LN2_HIGH, LN2_LOW = 6.93147180369123816490e-01, 1.90821492927058770002e-10        # (the first has 21 zero bits at its end: k times it is exact)
HALF_PI_HIGH, HALF_PI_LOW = 1.57079632673412561417e+00, 6.07710050650619224932e-11  # (33 bits, and the rest)


def series(first, factor, terms):
    """first (1 + factor(1) (1 + factor(2) (1 + ..))), `terms` of them."""
    total = 1.0
    for k in range(terms, 0, -1):
        total = 1.0 + factor(k) * total
    return first * total


def exp(x):
    """e to the x; 0 below -700."""
    if x < -700.0:
        return 0.0
    k = math.floor(x / 0.6931471805599453 + 0.5)
    r = (x - k * LN2_HIGH) - k * LN2_LOW
    return math.ldexp(series(1.0, lambda i: r / i, 16), k)


def log(x):
    """The natural logarithm of x > 0: x = 2^k m, log m = 2 artanh((m - 1) / (m + 1))."""
    m, k = math.frexp(x)
    if m < 0.7071067811865476:
        m, k = 2.0 * m, k - 1
    f = (m - 1.0) / (m + 1.0)
    square, total = f * f, 0.0
    for i in range(12, -1, -1):
        total = total * square + 1.0 / (2 * i + 1)
    return k * LN2_HIGH + (2.0 * f * total + k * LN2_LOW)


def turned(x, quarter):
    """sin(x + quarter pi / 2), |x| <= 30."""
    k = math.floor(x / 1.5707963267948966 + 0.5)
    r = (x - k * HALF_PI_HIGH) - k * HALF_PI_LOW
    square, at = r * r, (k + quarter) % 4
    value = series(1.0, lambda i: -square / ((2 * i - 1) * (2 * i)), 11) if at % 2 else series(r, lambda i: -square / (2 * i * (2 * i + 1)), 11)
    return -value if at >= 2 else value


def sin(x):
    return turned(x, 0)


def cos(x):
    return turned(x, 1)


def tanh(x):
    if abs(x) < 0.01:   # (x - x^3 / 3 + 2 x^5 / 15 - 17 x^7 / 315: the quotient below loses digits at 0)
        square = x * x
        return x * (1.0 - square * (1.0 / 3.0 - square * (2.0 / 15.0 - square * 17.0 / 315.0)))
    e = exp(-2.0 * abs(x))
    return math.copysign((1.0 - e) / (1.0 + e), x)


def erf(x):
    """2 / sqrt(pi) e^(-x^2) (x + 2 x^3 / 3 + 4 x^5 / 15 + ..): every term has x's sign."""
    if abs(x) >= 6.0:
        return math.copysign(1.0, x)
    return series(1.1283791670955126 * x * exp(-x * x), lambda i: 2.0 * x * x / (2 * i + 1), 20 + int(6.0 * x * x))


def power(x, p):
    """x > 0 to the p."""
    return exp(p * log(x))


def arctan(x):
    """Above 1 by 1 / x; then the angle halved twice, and the series."""
    a = abs(x)
    if a > 1.0:
        return math.copysign(1.5707963267948966 - arctan(1.0 / a), x)
    for _ in range(2):
        a = a / (1.0 + math.sqrt(1.0 + a * a))
    total = 0.0
    for i in range(14, -1, -1):
        total = 1.0 / (2 * i + 1) - a * a * total
    return math.copysign(4.0 * a * total, x)


def arcsin(x):
    """|x| < 1."""
    return arctan(x / math.sqrt((1.0 - x) * (1.0 + x)))


def tan(x):
    return sin(x) / cos(x)


class Draw:
    """Numbers in [0, 1) from a word and a counter."""

    def __init__(self, word):
        self.word, self.at = word, 0

    def unit(self):
        self.at += 1
        return int.from_bytes(hashlib.sha256(("%s %d" % (self.word, self.at)).encode()).digest()[:6], "big") / 2.0 ** 48

    def below(self, n):
        return int(self.unit() * n)

    def pick(self, items):
        return items[self.below(len(items))]

    def number(self):
        """A constant: a sign, 1/4 to 2, and a power of ten from a hundredth to ten."""
        return single((-1 if self.unit() < 0.4 else 1) * (0.25 + 1.75 * self.unit()) * self.pick((0.01, 0.1, 1.0, 1.0, 1.0, 10.0)))


# ---- the values: float64, and how far a kernel's may be from them

class Value:
    """A matrix by rows, `err` a bound on what each of its numbers misses."""
    __slots__ = ("rows", "cols", "v", "err")

    def __init__(self, rows, cols, v, err=0.0):
        self.rows, self.cols, self.v, self.err = rows, cols, v, err

    def most(self):
        return max(map(abs, self.v))

    def fine(self):
        """Whether an answer may be stated of it: numbers of ordinary size, and a bound under a thousandth of the largest."""
        top = self.most()
        return all(map(math.isfinite, self.v)) and 1e-3 <= top <= 2e4 and self.err <= 1e-3 * top


def sigmoid(x):
    return 1 / (1 + exp(-x)) if x >= 0 else exp(x) / (1 + exp(x))


#: {operation: (whether it is taken at x, the function, a bound of its slope at x)}
ONE = {
    "EXP": (lambda x: x < 8, exp, lambda x: exp(min(x, 8.0)) * 1.1),
    "LOG": (lambda x: x > 2e-3, log, lambda x: 1.1 / x),
    "SQRT": (lambda x: x > 1e-4, math.sqrt, lambda x: 0.55 / math.sqrt(x)),
    "SIGMOID": (lambda x: True, sigmoid, lambda x: 0.25),
    "TANH": (lambda x: True, tanh, lambda x: 1.0),
    "SOFTPLUS": (lambda x: True, lambda x: max(x, 0.0) + log(1.0 + exp(-abs(x))), lambda x: 1.0),
    "ABS": (lambda x: True, abs, lambda x: 1.0),
    "SIN": (lambda x: abs(x) < 30, sin, lambda x: 1.0),
    "COS": (lambda x: abs(x) < 30, cos, lambda x: 1.0),
    "RECIPROCAL": (lambda x: abs(x) > 2e-3, lambda x: 1 / x, lambda x: 1.1 / (x * x)),
    "RELU": (lambda x: True, lambda x: x if x > 0 else 0.0, lambda x: 1.0),
    "ERF": (lambda x: True, erf, lambda x: 1.13),
    "DETACH": (lambda x: True, lambda x: x, lambda x: 1.0),
    "FUNCTION special.erf": (lambda x: True, erf, lambda x: 1.13),
    "FUNCTION special.expit": (lambda x: True, sigmoid, lambda x: 0.25),
    "LOG1P": (lambda x: x > -0.98, lambda x: log(1.0 + x), lambda x: 1.1 / (1.0 + x)),
    "EXPM1": (lambda x: x < 8, lambda x: exp(x) - 1.0, lambda x: exp(x) * 1.1),
    "ARCTAN": (lambda x: True, arctan, lambda x: 1.0),
    "ARCSIN": (lambda x: abs(x) < 0.98, arcsin, lambda x: 1.1 / math.sqrt((1.0 - x) * (1.0 + x))),
    "TAN": (lambda x: abs(x) < 1.3, tan, lambda x: 1.1 * (1.0 + tan(x) * tan(x))),
}
TWO = ("ADD", "SUB", "MUL", "DIV", "POW", "MINIMUM", "MAXIMUM")
#: the comparisons by their number in a record (src/autograd/ops_api.mojo OPS_COMPARE): the session's method, and what it says of two numbers
COMPARED = (("eq", lambda p, q: p == q), ("greater", lambda p, q: p > q), ("less", lambda p, q: p < q),
            ("greater_equal", lambda p, q: p >= q), ("less_equal", lambda p, q: p <= q), ("not_equal", lambda p, q: p != q))
#: of each comparison the one that holds where it does not
CONTRARY = (5, 4, 3, 2, 1, 0)


def joined_shape(a, b):
    """The shape two matrices broadcast to; None where they do not."""
    if (a.rows != b.rows and 1 not in (a.rows, b.rows)) or (a.cols != b.cols and 1 not in (a.cols, b.cols)):
        return None
    return max(a.rows, b.rows), max(a.cols, b.cols)


def spread(a, rows, cols):
    return [a.v[(i if a.rows > 1 else 0) * a.cols + (j if a.cols > 1 else 0)] for i in range(rows) for j in range(cols)]


def solved(a, b):
    """x of a x = b, by elimination with row exchanges; `a` is dominated by its diagonal by 1 at least, so |a^-1| is at most 1."""
    n, m = a.rows, b.cols
    left = [a.v[i * n:(i + 1) * n] + b.v[i * m:(i + 1) * m] for i in range(n)]
    for k in range(n):
        at = max(range(k, n), key=lambda i: abs(left[i][k]))
        left[k], left[at] = left[at], left[k]
        for i in range(n):
            if i != k:
                by = left[i][k] / left[k][k]
                left[i] = [x - by * y for x, y in zip(left[i], left[k])]
    return [left[i][n + j] / left[i][i] for i in range(n) for j in range(m)]


def applied(op, words, args, unit):
    """The Value of an operation, None where it is not taken at these numbers. `words`: its settings."""
    a = args[0] if args else None
    flush = LEAST if unit == UNIT else 0.0
    if op == "FULL":
        return Value(words["rows"], words["cols"], [words["value"]] * (words["rows"] * words["cols"]))
    if op == "COMPARE":
        b, shape = args[1], joined_shape(a, args[1])
        if shape is None or shape[0] > MOST_ROWS or shape[1] > MOST_COLS:
            return None
        x, y = spread(a, *shape), spread(b, *shape)
        # (1 or 0 exactly, and taken only where no rounding of an operand could turn it)
        if a.err + b.err > 0 and any(abs(p - q) <= a.err + b.err for p, q in zip(x, y)):
            return None
        return Value(shape[0], shape[1], [float(COMPARED[words["kind"]][1](p, q)) for p, q in zip(x, y)])
    if op == "WHERE":
        taken, left = args[1], args[2]
        shape = joined_shape(taken, left)
        shape = None if shape is None else joined_shape(a, Value(shape[0], shape[1], ()))
        if shape is None or shape[0] > MOST_ROWS or shape[1] > MOST_COLS:
            return None
        out = [p if c else q for c, p, q in zip(spread(a, *shape), spread(taken, *shape), spread(left, *shape))]
        return Value(shape[0], shape[1], out, max(taken.err, left.err) + flush)
    if op in ONE and op != "SCALE":
        taken, f, slope = ONE[op]
        if not all(map(taken, a.v)):
            return None
        out = [f(x) for x in a.v]
        exact = op in ("ABS", "RELU", "DETACH")
        return Value(a.rows, a.cols, out, a.err * max(map(slope, a.v)) + (0.0 if exact else 16 * unit * max(map(abs, out))) + flush)
    if op == "SCALE":
        out = [x * words["factor"] for x in a.v]
        return Value(a.rows, a.cols, out, a.err * abs(words["factor"]) + 2 * unit * max(map(abs, out)) + flush)
    if op == "POW" and len(args) == 1:
        p = words["exponent"]
        if min(a.v) < 2e-3:
            return None
        out = [power(x, p) for x in a.v]
        return Value(a.rows, a.cols, out, a.err * max(abs(p) * power(x, p - 1) for x in a.v) * 1.1 + 16 * unit * max(out) + flush)
    if op in TWO:
        b = args[1]
        shape = joined_shape(a, b)
        if shape is None or shape[0] > MOST_ROWS or shape[1] > MOST_COLS:
            return None
        x, y = spread(a, *shape), spread(b, *shape)
        if op == "ADD":
            out, err = [p + q for p, q in zip(x, y)], a.err + b.err
        elif op == "SUB":
            out, err = [p - q for p, q in zip(x, y)], a.err + b.err
        elif op == "MUL":
            out, err = [p * q for p, q in zip(x, y)], a.most() * b.err + b.most() * a.err + a.err * b.err
        elif op == "DIV":
            least = min(map(abs, y))
            if least < 2e-2:
                return None
            out = [p / q for p, q in zip(x, y)]
            err = (a.err + max(map(abs, out)) * b.err) / (least - b.err)
        elif op == "POW":
            if min(x) < 2e-2 or max(map(abs, y)) > 3:
                return None
            out = [power(p, q) for p, q in zip(x, y)]
            err = max(r * (abs(q) * a.err / p + abs(log(p)) * b.err) for p, q, r in zip(x, y, out)) * 1.1 + 24 * unit * max(out)
        else:
            out, err = [(min if op == "MINIMUM" else max)(p, q) for p, q in zip(x, y)], max(a.err, b.err)
        return Value(shape[0], shape[1], out, err + 2 * unit * max(map(abs, out)) + flush)
    if op in ("SUM", "MEAN"):
        rows = [a.v[i * a.cols:(i + 1) * a.cols] for i in range(a.rows)]
        axis = words["axis"]
        lines = [a.v] if axis is None else [[r[j] for r in rows] for j in range(a.cols)] if axis == 0 else rows
        count = len(lines[0])
        out = [math.fsum(line) for line in lines]
        err = count * a.err + (count + 1) * unit * max(math.fsum(map(abs, line)) for line in lines)
        if op == "MEAN":
            out, err = [x / count for x in out], err / count + 2 * unit * max(map(abs, out)) / count
        return Value(1 if axis in (None, 0) else a.rows, 1 if axis in (None, 1) else a.cols, out, err + flush)
    if op == "MATMUL":
        b = args[1]
        if a.cols != b.rows:
            return None
        out = [math.fsum(a.v[i * a.cols + k] * b.v[k * b.cols + j] for k in range(a.cols)) for i in range(a.rows) for j in range(b.cols)]
        size = a.most() * b.most()
        return Value(a.rows, b.cols, out, a.cols * (a.most() * b.err + b.most() * a.err + (a.cols + 2) * unit * size) + flush)
    if op in ("TRANSPOSE", "PERMUTE"):
        return Value(a.cols, a.rows, [a.v[i * a.cols + j] for j in range(a.cols) for i in range(a.rows)], a.err)
    if op == "FUNCTION linalg.solve":
        b = args[1]
        if a.rows != a.cols or a.rows != b.rows:
            return None
        out, n = solved(a, b), a.rows
        # (elimination misses by |a^-1| 3 n u |L| |U| |x| at most, |a^-1| is under 1 and |L| |U| a few times |a|: 16 n^2 u |a| |x| holds it with room, and
        # leaves a system of MOST_ROWS inside what `fine` takes, so the solver can stand behind every class)
        return Value(n, b.cols, out, b.err + 16 * n * n * unit * (a.most() * max(map(abs, out)) + b.most()) + flush)
    if op == "RESHAPE":
        return Value(words["rows"], words["cols"], list(a.v), a.err)
    if op == "EXPAND":
        return Value(words["rows"], words["cols"], spread(a, words["rows"], words["cols"]), a.err)
    if op == "NARROW":
        at = range(words["start"], words["stop"], words["step"])
        if words["axis"] == 0:
            return Value(len(at), a.cols, [a.v[i * a.cols + j] for i in at for j in range(a.cols)], a.err)
        return Value(a.rows, len(at), [a.v[i * a.cols + j] for i in range(a.rows) for j in at], a.err)
    if op == "CONCAT":
        err = max(x.err for x in args)
        if words["axis"] == 0:
            return Value(sum(x.rows for x in args), a.cols, [x for one in args for x in one.v], err)
        return Value(a.rows, sum(x.cols for x in args), [x for i in range(a.rows) for one in args for x in one.v[i * one.cols:(i + 1) * one.cols]], err)
    if op == "PAD":
        up, down, low, high = words["before"][0], words["after"][0], words["before"][1], words["after"][1]
        line = [words["value"]] * (a.cols + low + high)
        out = line * up + [x for i in range(a.rows) for x in [words["value"]] * low + a.v[i * a.cols:(i + 1) * a.cols] + [words["value"]] * high] + line * down
        return Value(a.rows + up + down, a.cols + low + high, out, a.err)
    raise Refused("no value is worked out for the operation %s" % op)


# ---- a program

class Program:
    """A program of one input. A reference is "x", ("held", k) or ("node", k)."""

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.held = []      # Values, whose numbers float32 holds
        self.nodes = []     # (operation, its settings, its references)

    def copy(self):
        made = Program(self.rows, self.cols)
        made.held, made.nodes = list(self.held), list(self.nodes)
        return made

    def hold(self, rows, cols, numbers):
        self.held.append(Value(rows, cols, [single(x) for x in numbers]))
        return "held", len(self.held) - 1

    def put(self, op, refs, **words):
        self.nodes.append((op, words, list(refs)))
        return "node", len(self.nodes) - 1

    def value(self, ref, x, made):
        return x if ref == "x" else self.held[ref[1]] if ref[0] == "held" else made[ref[1]]

    def values(self, x, unit=UNIT, known=(), fault=None):
        """Each node's Value at the input `x`; None where one is not taken. Settings are float32 numbers where `unit` is float32's.
        `known`: the values of the first nodes, where they are worked out already. `fault`: what a fault arm makes of an operation's numbers."""
        made = list(known)
        for op, words, refs in self.nodes[len(made):]:
            if unit == UNIT:
                words = {k: single(w) if isinstance(w, float) else w for k, w in words.items()}
            one = applied(op, words, [self.value(r, x, made) for r in refs], unit)
            if one is None or not all(map(math.isfinite, one.v)):
                return None
            if unit == UNIT:  # (a kernel of float32 reads and writes a number below the least normal one as 0)
                one.v = [0.0 if abs(v) < 2.0 ** -126 else v for v in one.v]
            if fault:
                one.v = fault(op, one.v, [self.value(r, x, made) for r in refs], words)
            made.append(one)
        return made

    def graph(self):
        """[(operation, the nodes it reads)], as `facts` takes them."""
        return [(op, [r[1] for r in refs if r[0] == "node"]) for op, _, refs in self.nodes]


def facts(graph):
    """(the operations, the ordered pairs of classes that stand one behind the other, the longest way) of a graph."""
    ops, pairs, deep = set(), set(), []
    for op, reads in graph:
        ops.add(op)
        for k in reads:
            if CLASS_OF.get(graph[k][0], "constant") != "constant" and op in CLASS_OF:
                pairs.add((CLASS_OF[graph[k][0]], CLASS_OF[op]))
        # (a constant is no step: it is 0 deep)
        deep.append(0 if CLASS_OF.get(op) == "constant" else 1 + max([deep[k] for k in reads], default=0))
    return ops, pairs, max(deep, default=0)


class Used:
    """How often each ordered pair of classes and each operation stands in the programs so far."""

    def __init__(self, absent=()):
        self.pairs, self.ops, self.long = {}, {}, 0
        self.absent = tuple(absent)   # the operations that the evaluator does not take

    def held(self, word):
        """A class's operations, without the absent ones."""
        return tuple(op for op in CLASSES[word] if op not in self.absent)

    def lacks(self, steps):
        """What the programs so far leave out: [an operation, or an ordered pair of classes in words]."""
        return [op for word in steps + ("constant",) for op in self.held(word) if op not in self.ops] + [
            "%s behind %s" % (b, a) for a in steps for b in steps if (a, b) not in self.pairs]

    def on_time(self, steps, k, programs):
        """THE COVERAGE IS BUILT, NOT HOPED FOR: whether the programs up to number k (from 0) of `programs` leave no more out than is left for the ones
        behind them, in equal parts: nothing behind the last. A draw that is late is thrown away and drawn again, so a whole set leaves
        nothing out, whatever was drawn, or the program that could not be drawn is named. There is room for it: the walk (`drawn`) takes a pair
        nobody took first, then a class with an operation nobody took, then the pair used least (a rotor walk, which on classes that may
        all follow one another crosses every pair within 2 x pairs steps): some 72 + 24 of the session's 192 places, 32 + 24 of the point's 120."""
        return len(self.lacks(steps)) * (programs - 1) <= len(Used(self.absent).lacks(steps)) * (programs - 1 - k)

    def copy(self):
        made = Used(self.absent)
        made.pairs, made.ops, made.long = dict(self.pairs), dict(self.ops), self.long
        return made


def candidates(op, draw, program, x, made, last):
    """Ways to set `op` behind the value `last` (its reference): [(the operations to put, each (op, references, settings))], the drawn one
    first. A reference None is the operation put before it."""
    a = program.value(last, x, made)

    def other(rows, cols, positive=False):
        """A second operand that broadcasts with (rows, cols): an earlier value, or constants."""
        earlier = [("node", k) for k, v in enumerate(made) if ("node", k) != last and joined_shape(v, a) is not None]
        if earlier and not positive and draw.unit() < 0.5:
            return draw.pick(earlier)
        if rows * cols > 40:
            rows, cols = (1, cols) if cols <= 40 else (rows, 1)
        numbers = [draw.number() for _ in range(rows * cols)]
        return program.hold(rows, cols, [0.25 + abs(n) % 2 for n in numbers] if positive else numbers)
    if op in ("SUM", "MEAN"):
        longest = 1 if a.cols >= a.rows else 0
        return [[(op, [last], {"axis": axis})] for axis in (longest, draw.pick((None, 0, 1)))]
    if op == "TRANSPOSE":
        return [[(op, [last], {})]] if a.cols <= MOST_ROWS else []
    if op == "MATMUL":
        ways = []
        few = 1 + draw.below(6)
        if a.cols * few <= 2 * MOST_COLS:
            ways.append([(op, [last, program.hold(a.cols, few, [draw.number() for _ in range(a.cols * few)])], {})])
        k = 2 + draw.below(MOST_ROWS - 1)
        ways.append([(op, [program.hold(k, a.rows, [draw.number() for _ in range(k * a.rows)]), last], {})])
        return ways if draw.unit() < 0.5 else ways[::-1]
    if op == "FUNCTION linalg.solve":
        if a.rows > MOST_ROWS:
            return []
        n = a.rows
        numbers = [(-1 if draw.unit() < 0.5 else 1) * (0.1 + 0.9 * draw.unit()) if i != j else (n + 1 + draw.unit()) for i in range(n) for j in range(n)]
        return [[(op, [program.hold(n, n, numbers), last], {})]]
    if op == "RESHAPE":
        count = a.rows * a.cols
        ways = [(r, count // r) for r in range(1, MOST_ROWS + 1) if count % r == 0 and count // r <= MOST_COLS and r != a.rows]
        return [[(op, [last], dict(zip(("rows", "cols"), draw.pick(ways))))]] if ways else []
    if op == "NARROW":
        axis = 1 if a.cols > 2 else 0
        size = a.cols if axis else a.rows
        if size < 2:
            return []
        start, step = draw.below(2), 1 + draw.below(2)
        return [[(op, [last], {"axis": axis, "start": start, "stop": size, "step": step})]]
    if op == "CONCAT":
        ways = []
        for axis in (draw.below(2), 0, 1):
            beside = [last] + [("node", k) for k, v in enumerate(made) if ("node", k) != last and (v.cols == a.cols if axis == 0 else v.rows == a.rows)]
            second = draw.pick(beside)
            b = program.value(second, x, made)
            if (a.rows + b.rows <= MOST_ROWS) if axis == 0 else (a.cols + b.cols <= MOST_COLS):
                ways.append([(op, [last, second], {"axis": axis})])
        return ways
    if op == "PAD":
        up = 1 if a.rows < MOST_ROWS else 0
        before, after = [up, draw.below(3)], [0, 1 + draw.below(2)]
        if a.cols + before[1] + after[1] > MOST_COLS:
            return []
        return [[(op, [last], {"before": before, "after": after, "value": draw.number()})]]
    if op == "FULL":  # (the constant and the step that reads it)
        return [[(op, [], {"rows": 1, "cols": 1, "value": draw.number()}), (draw.pick(("ADD", "MUL", "MAXIMUM")), [last, None], {})]]
    if op == "DETACH":  # (beside the value itself, so that a slope still goes through the program)
        return [[(op, [last], {}), ("ADD", [last, None], {})]]
    if op in LATER:  # (a comparison is flat: the value itself stands beside it, or is what the choice hands on. The contrary one where nothing holds)
        second, third, kind = other(a.rows, a.cols), other(a.rows, a.cols), draw.below(len(COMPARED))
        reads = ("ADD", [last, None], {}) if op == "COMPARE" else ("WHERE", [None, last, third], {})
        return [[("COMPARE", [last, second], {"kind": k}), reads] for k in (kind, CONTRARY[kind])]
    positive = op in ("LOG", "SQRT", "RECIPROCAL", "POW")
    if op == "SCALE":
        one = (op, [last], {"factor": draw.number()})
    elif op == "POW" and draw.unit() < 0.5:
        one = (op, [last], {"exponent": draw.pick((2.0, 3.0, 0.5, 1.5, -1.5))})
    elif op in TWO:
        one = (op, [last, other(a.rows, a.cols, op in ("DIV", "POW"))], {})
    else:
        one = (op, [last], {})
    # (behind a sigmoid every number is above 0 and under 1)
    return [[one]] + ([[("SIGMOID", [last], {}), (one[0], [None] + one[1][1:], one[2])]] if positive or op == "EXP" else [])


def drawn(word, used, steps, rows, cols, x, first=None):
    """(a program whose longest way is DEPTH operations, its values at `x`), and in `used` what it holds; None where the draw came to an end before."""
    draw, program = Draw(word), Program(rows, cols)
    last, made, before = "x", [], None
    if first is not None:
        last = program.put("MUL", ["x", program.hold(*first)])
        made = program.values(x)
        if made is None or not made[-1].fine():
            return None
        before = "elementwise"
        used.ops["MUL"] = used.ops.get("MUL", 0) + 1
    while facts(program.graph())[2] < DEPTH:
        left = DEPTH - facts(program.graph())[2]
        # (the last step is a reduction, so an answer has few numbers and every width is added up)
        of_class = {w: used.held(w) + (("FULL",) if w == "elementwise" else ()) for w in steps}
        times = {w: used.pairs.get((before, w), 0) if before else 0 for w in steps}
        words = ["reduction"] if left == 1 else sorted(steps, key=lambda w: (
            times[w] > 0, all(op in used.ops for op in of_class[w]), times[w], draw.unit()))
        found = None
        for word_ in words:
            ops = sorted(of_class[word_], key=lambda op: (used.ops.get(op, 0), draw.unit()))
            for op in ops:
                held = len(program.held)
                for way in candidates(op, draw, program, x, made, last):
                    at = len(program.nodes)
                    for one, refs, settings in way:
                        program.put(one, [("node", len(program.nodes) - 1) if r is None else r for r in refs], **settings)
                    values = program.values(x, UNIT, made)
                    # (a way of two steps may not take the place of the closing reduction)
                    if values is not None and all(v.fine() for v in values[at:]) and facts(program.graph())[2] <= DEPTH - (left > 1):
                        found = values
                        break
                    del program.nodes[at:]
                if found:
                    break
                del program.held[held:]
            if found:
                break
        if not found:
            return None
        for op, _, refs in program.nodes[len(made):]:
            used.ops[op] = used.ops.get(op, 0) + 1
        if before is not None:
            used.pairs[before, word_] = used.pairs.get((before, word_), 0) + 1
        op, settings, refs = program.nodes[-1]
        if op in ("SUM", "MEAN"):
            read = program.value(refs[0], x, found)
            used.long += (read.rows * read.cols if settings["axis"] is None else read.rows if settings["axis"] == 0 else read.cols) > 64
        made, last, before = found, ("node", len(program.nodes) - 1), word_
    return program, made


def trimmed(program):
    """The program without the constants that no step reads (a way that was tried and not taken leaves its own)."""
    kept = sorted({r[1] for _, _, refs in program.nodes for r in refs if r[0] == "held"})
    place = {k: at for at, k in enumerate(kept)}
    made = Program(program.rows, program.cols)
    made.held = [program.held[k] for k in kept]
    made.nodes = [(op, words, [("held", place[r[1]]) if r[0] == "held" else r for r in refs]) for op, words, refs in program.nodes]
    return made


def moves(program, x, values):
    """Whether the answer moves with the input's first number, which the tamper changes."""
    moved = program.values(Value(x.rows, x.cols, [x.v[0] * 1.125 + 0.03125] + x.v[1:]))
    return moved is not None and max(abs(a - b) for a, b in zip(moved[-1].v, values[-1].v)) > 1e-5 * values[-1].most()


def moves_with_held(program, x, values):
    """`moves` for the first number of the first constants, which the tamper changes where the call that answers takes no array."""
    made, first = trimmed(program), trimmed(program).held[0]
    made.held[0] = Value(first.rows, first.cols, [first.v[0] * 1.125 + 0.03125] + first.v[1:])
    moved = made.values(x)
    return moved is not None and max(abs(a - b) for a, b in zip(moved[-1].v, values[-1].v)) > 1e-5 * values[-1].most()


def stressed(draw, rows, cols):
    """An input: an ordinary number first, then a negative zero, one below float32's least normal number, a large and a small one, and
    numbers of every size."""
    numbers = [0.3 + 0.5 * draw.unit(), -0.0, 1e-40, 1e3 * (1 + draw.unit()), -1e-3 * (1 + draw.unit())]
    while len(numbers) < rows * cols:
        numbers.append(draw.number())
    return Value(rows, cols, [single(n) for n in numbers[:rows * cols]])


def whole_set(make):
    """What `make(salt)` gives for the first salt whose programs together leave nothing out (`complete`): the same one every time."""
    for salt in range(SALTS):
        try:
            return make(salt)
        except Refused as why:
            last = why
    raise last


def session_programs(salt=0):
    """[(a name, a program, its input, its values)]: together every ordered pair of STEPS and every operation."""
    used, out = Used(), []
    for k in range(SESSION_PROGRAMS):
        cols = WIDTHS[k % len(WIDTHS)]
        rows = 1 + k % 3
        for turn in range(TRIES):
            word, trial = "session %d %d %d" % (salt, k, turn), used.copy()
            x = stressed(Draw(word + " x"), rows, cols)
            found = drawn(word, trial, STEPS, rows, cols, x)
            if (found and trial.on_time(STEPS, k, SESSION_PROGRAMS) and moves(found[0], x, found[1]) and (cols < 64 or trial.long > used.long)
                    and small(found[0])):
                used = trial
                out.append(("session-%02d" % (k + 1), trimmed(found[0]), x, found[1]))
                break
        else:
            raise Refused("program %d of the session: no draw of %d gave one" % (k + 1, TRIES))
    complete(out, STEPS, "the session")
    return out


def point_programs(salt=0, absent=()):
    """`session_programs` for the point evaluator: a program of one number, spread over constants first. `absent`: the operations of LATER that its
    language is without."""
    used, out = Used(absent), []
    for k in range(POINT_PROGRAMS):
        cols = WIDTHS[k % len(WIDTHS)]
        rows = 1 + k % 3
        for turn in range(TRIES):
            word, trial = "point %d %d %d" % (salt, k, turn), used.copy()
            draw = Draw(word + " x")
            x = Value(1, 1, [0.75])
            found = drawn(word, trial, POINT_STEPS, 1, 1, x, (rows, cols, stressed(draw, rows, cols).v))
            if (found and trial.on_time(POINT_STEPS, k, POINT_PROGRAMS) and moves(found[0], x, found[1]) and moves_with_held(found[0], x, found[1])
                    and (cols < 64 or trial.long > used.long) and small(found[0]) and slope_at(found[0], x)):
                used = trial
                out.append(("point-%02d" % (k + 1), trimmed(found[0]), x, found[1]))
                break
        else:
            raise Refused("program %d of the point evaluator: no draw of %d gave one" % (k + 1, TRIES))
    complete(out, POINT_STEPS, "the point evaluator", absent)
    return out


def small(program):
    return sum(v.rows * v.cols for v in trimmed(program).held) <= 400


def complete(programs, steps, what, absent=()):
    """Refuses a set of programs that leaves a pair of classes or an operation out, or that holds an `absent` one."""
    ops, pairs, deep = set(), set(), []
    for _, program, _, _ in programs:
        one = facts(program.graph())
        ops, pairs = ops | one[0], pairs | one[1]
        deep.append(one[2])
    wanted = {op for word in steps + ("constant",) for op in CLASSES[word]} - set(absent)
    if ops & set(absent):
        raise Refused("the programs of %s hold %s, which it does not take" % (what, ", ".join(sorted(ops & set(absent)))))
    lacks = sorted(wanted - ops) + sorted("%s behind %s" % (b, a) for a in steps for b in steps if (a, b) not in pairs)
    if lacks or min(deep) < DEPTH:
        raise Refused("the programs of %s leave out %s (the shortest is %d deep): draw more of them" % (what, ", ".join(lacks) or "nothing", min(deep)))


def slope_at(program, x):
    """The slope of the sum of the answer at the point's one number, by differences on both sides; 0 where they do not agree or it is too flat
    for a search to begin."""
    def at(h):
        made = program.values(Value(1, 1, [x.v[0] + h]), WIDE)
        return None if made is None else math.fsum(made[-1].v)
    here, up, down = at(0.0), at(1e-6), at(-1e-6)
    if None in (here, up, down):
        return 0.0
    a, b = (up - here) / 1e-6, (here - down) / 1e-6
    return (a + b) / 2 if abs(a - b) <= 1e-2 * abs(a) and 1e-2 < abs(a) < 1e3 else 0.0


# ---- the programs on which each pass has work

def apart():
    """(a, b): constants whose quotient rounded once is not a times b's rounded reciprocal: what an optimizer that folds by another
    rounding gets wrong."""
    for b in range(3, 60):
        for a in range(2, 60):
            if single(a * single(1.0 / b)) != single(a / b):
                return float(a), float(b)
    raise Refused("no two constants round apart")


def pass_programs():
    """{a pass: (its program, its input)}, and "every-pass"."""
    out = {}

    def begun(name, rows, cols):
        draw = Draw("pass " + name)
        program = Program(rows, cols)
        out[name] = program, Value(rows, cols, [single(0.2 + 1.3 * draw.unit()) for _ in range(rows * cols)])
        return draw, program

    def constants(draw, program, rows, cols):
        return program.hold(rows, cols, [draw.number() for _ in range(rows * cols)])

    def reshapes(draw, p, v, shapes):
        for rows, cols in shapes:
            v = p.put("RESHAPE", [v], rows=rows, cols=cols)
        return v

    def quotient(p, v):
        a, b = apart()
        c = p.put("DIV", [p.put("FULL", [], rows=1, cols=1, value=a), p.put("FULL", [], rows=1, cols=1, value=b)])
        return p.put("MUL", [v, c])

    def layer(draw, p, v, rows, cols, wide):
        v = p.put("RESHAPE", [v], rows=rows, cols=cols)
        v = p.put("ADD", [p.put("MATMUL", [v, constants(draw, p, cols, wide)]), constants(draw, p, 1, wide)])
        return p.put("TANH", [v])

    draw, p = begun("explicit_reshape_chain", 2, 6)
    v = reshapes(draw, p, p.put("TANH", ["x"]), ((3, 4), (4, 3)))
    p.put("SUM", [p.put("MATMUL", [v, constants(draw, p, 3, 2)])], axis=0)
    draw, p = begun("permutation_composition", 4, 4)
    v = p.put("PERMUTE", [p.put("PERMUTE", [p.put("EXP", ["x"])])])
    p.put("MATMUL", [v, constants(draw, p, 4, 2)])
    # (the input begins with 1, so the answer begins with the folded quotient itself: a last bit of it is a last bit of the answer)
    draw, p = begun("number_fold", 1, 7)
    out["number_fold"][1].v[0] = 1.0
    quotient(p, p.put("ABS", ["x"]))
    # a constant that float32's kernels read as 0, times a large one: 0 as the run computes it, 1e-10 where the plain product is taken
    draw, p = begun("number_fold_below_normal", 1, 7)
    v = p.put("MUL", [p.put("FULL", [], rows=1, cols=1, value=1e-40), p.put("FULL", [], rows=1, cols=1, value=1e30)])
    p.put("ADD", [p.put("TANH", ["x"]), p.put("SCALE", [v], factor=1e10)])
    draw, p = begun("dead_intermediates", 2, 6)
    v = reshapes(draw, p, p.put("SIN", ["x"]), ((1, 12), (3, 4), (4, 3)))
    v = p.put("MATMUL", [p.put("TANH", [v]), constants(draw, p, 3, 3)])
    p.put("MEAN", [v], axis=0)
    draw, p = begun("broadcast_map_hoist", 1, 6)
    v = p.put("EXPAND", [p.put("RESHAPE", ["x"], rows=1, cols=6)], rows=4, cols=6)
    v = p.put("TANH", [p.put("SCALE", [v], factor=1.7)])
    p.put("MATMUL", [v, constants(draw, p, 6, 2)])
    draw, p = begun("exact_duplicate_elimination", 2, 5)
    v = p.put("ADD", [p.put("SIN", ["x"]), p.put("COS", ["x"])])
    p.put("SUM", [p.put("MUL", [v, p.put("COS", ["x"])])], axis=1)
    draw, p = begun("linear_fusion", 3, 4)
    p.put("SUM", [layer(draw, p, "x", 3, 4, 2)], axis=0)
    draw, p = begun("elementwise_chain_fusion", 2, 5)
    v = p.put("SCALE", [p.put("SUB", ["x", constants(draw, p, 1, 5)])], factor=1.3)
    v = p.put("MUL", [p.put("TANH", [v]), constants(draw, p, 1, 5)])
    p.put("SUM", [v], axis=1)
    draw, p = begun("every-pass", 4, 4)
    v = reshapes(draw, p, p.put("TANH", ["x"]), ((2, 8), (4, 4)))
    v = p.put("PERMUTE", [p.put("PERMUTE", [v])])
    v = quotient(p, layer(draw, p, v, 4, 4, 3))
    v = p.put("MUL", [p.put("ADD", [p.put("SIN", [v]), p.put("COS", [v])]), p.put("COS", [v])])
    v = p.put("MEAN", [v], axis=0)
    v = p.put("EXPAND", [p.put("RESHAPE", [v], rows=1, cols=3)], rows=4, cols=3)
    v = p.put("TANH", [p.put("SCALE", [v], factor=2.5)])
    v = p.put("SCALE", [p.put("SUB", [v, constants(draw, p, 4, 3)])], factor=0.7)
    p.put("SUM", [v], axis=1)
    missing = sorted(set(PASSES) - set(out))
    if missing:
        raise Refused("no program has work for the passes %s" % ", ".join(missing))
    return out


# ---- the calls of a test

#: {operation: the session's method}, where it is the operation's name in small letters
METHODS = {"NARROW": "slice", "CONCAT": "cat"}


def method_of(op):
    return METHODS.get(op, op.lower())


def whole(key, n):
    return {"key": key, "kind": "int", "integer": n}


def array(x, shape=None, key="arrays"):
    # (nine digits name a float32 number)
    return {"key": key, "dtype": "F32", "shape": list(shape or (x.rows, x.cols)), "data": [float("%.9g" % v) for v in x.v]}


class Calls:
    """The calls of one test."""

    def __init__(self):
        self.calls, self.made = [], 0

    def call(self, body, letter="z"):
        self.made += 1
        name = "$%s%d" % (letter, self.made)
        self.calls.append(dict(body, **{"as": name}))
        return name

    def captured(self, program, x, shape=None, summed=False):
        """(the program, and where asked the program of its answer's sum), captured at the input itself: a call in it meets ordinary numbers."""
        at = {"x": self.call({"method": "tensor", "arrays": [array(x, shape, "x")]}, "x")}
        for k, v in enumerate(program.held):
            at["held", k] = self.call({"method": "tensor", "arrays": [array(v, None, "x")]}, "h")
        for k, (op, words, refs) in enumerate(program.nodes):
            at["node", k] = self.node(op, words, [at[r] for r in refs])
        last = at["node", len(program.nodes) - 1]
        first = self.call({"method": "capture", "values": [{"key": "inputs", "ref": at["x"]}, {"key": "outputs", "ref": last}]}, "p")
        if not summed:
            return first
        total = self.node("SUM", {"axis": None}, [last])
        return first, self.call({"method": "capture", "values": [{"key": "inputs", "ref": at["x"]}, {"key": "outputs", "ref": total}]}, "p")

    def node(self, op, words, refs):
        if op.startswith("FUNCTION "):
            path = op.partition(" ")[2]
            names = {"special.erf": ("z",), "special.expit": ("x",), "linalg.solve": ("a", "b")}[path]
            self.made += 1
            name = "$f%d" % self.made
            self.calls.append({"method": "function", "values": [
                {"key": "function", "kind": "str", "text": path},
                {"key": "arguments", "kind": "str", "text": json.dumps({n: {"@input": k} for k, n in enumerate(names)})}]
                + [{"key": "inputs", "ref": r} for r in refs], "also": {name: "field:outputs#0"}})
            return name
        if op in LATER:
            keys = ("input", "other") if op == "COMPARE" else ("condition", "input", "other")
            return self.call({"method": COMPARED[words["kind"]][0] if op == "COMPARE" else "where", "values": [{"key": k, "ref": r} for k, r in zip(keys, refs)]})
        if op == "CONCAT":
            values = [{"key": "tensors", "ref": r} for r in refs] + [whole("dim", words["axis"])]
        elif op == "FULL":
            values = [{"key": "shape", "kind": "numbers", "tuple": [words["rows"], words["cols"]]}, {"key": "value", "kind": "float", "number": words["value"]}]
        else:
            values = [{"key": "input", "ref": refs[0]}]
            if op == "POW":
                values.append({"key": "exponent", "ref": refs[1]} if len(refs) > 1 else {"key": "exponent", "kind": "float", "number": words["exponent"]})
            elif len(refs) > 1:
                values.append({"key": "other", "ref": refs[1]})
            elif op == "SCALE":
                values.append({"key": "factor", "kind": "float", "number": words["factor"]})
            elif op in ("SUM", "MEAN"):
                values += ([] if words["axis"] is None else [whole("dim", words["axis"])]) + ([] if words.get("flat") else [{"key": "keepdim", "kind": "bool", "integer": 1}])
            elif op in ("RESHAPE", "EXPAND"):
                values.append({"key": "shape", "kind": "integers", "integers": [words["rows"], words["cols"]]})
            elif op == "PERMUTE":
                values.append({"key": "dims", "kind": "integers", "integers": [1, 0]})
            elif op == "NARROW":
                values += [whole("axis", words["axis"]), whole("start", words["start"]), whole("stop", words["stop"]), whole("step", words["step"])]
            elif op == "PAD":
                values += [{"key": "pad", "kind": "integers", "integers": [words["before"][1], words["after"][1], words["before"][0], words["after"][0]]},
                           {"key": "value", "kind": "float", "number": words["value"]}]
        return self.call({"method": method_of(op), "values": values})

    def run(self, on, arrays, how=None, expect=None, tamper=False):
        """A run that is digested. `how`: None as a program runs by default, "dynamic_shapes" as it was captured, "optimize"."""
        body = {"on": on, "method": "run", "digest": True}
        if tamper:
            body["tamper"] = True
        if how:
            body["values"] = [{"key": how, "kind": "bool", "integer": 1}]
        self.calls.append(dict(body, arrays=arrays, **({"expect": expect} if expect else {})))


def up(x):
    """A bound rounded up to two digits."""
    return float(decimal.Context(prec=2, rounding=decimal.ROUND_UP).create_decimal_from_float(x))


def stated(name, value, atol=None):
    """An expectation of a Value; none where it has more numbers than a test states."""
    if len(value.v) > MOST_STATED:
        return []
    return [{"name": name, "values": [float("%.12g" % v) + 0.0 for v in value.v], "atol": up(max(2 * value.err, 1e-9) if atol is None else atol)}]


def along(x):
    draw = Draw("direction %d %d" % (x.rows, x.cols))
    return Value(x.rows, x.cols, [single(0.5 + draw.unit()) * (-1 if draw.unit() < 0.5 else 1) for _ in x.v])


def pushed(program, x, t):
    """The answer's slope along t by differences; None where the two sides of the point differ (a kink) or a step cuts the slope off."""
    if any(op == "DETACH" for op, _, _ in program.nodes):
        return None
    h = 1e-6
    sides = [program.values(Value(x.rows, x.cols, [a + s * b for a, b in zip(x.v, t.v)]), WIDE) for s in (-h, 0.0, h)]
    if None in sides:
        return None
    low, here, high = (s[-1].v for s in sides)
    back, on = [(b - a) / h for a, b in zip(low, here)], [(b - a) / h for a, b in zip(here, high)]
    size = max(map(abs, on))
    if size < 1e-2 or max(abs(a - b) for a, b in zip(back, on)) > 1e-3 * size:
        return None
    return Value(sides[0][-1].rows, sides[0][-1].cols, [(a + b) / 2 for a, b in zip(back, on)])


def pulled(program, x, u):
    """The gradient in x of sum(answer u) by differences, a number of x at a time; None as `pushed`, or where x has more numbers than are stated."""
    if len(x.v) > MOST_STATED or any(op == "DETACH" for op, _, _ in program.nodes):
        return None
    h = 1e-6

    def at(j, s):
        made = program.values(Value(x.rows, x.cols, x.v[:j] + [x.v[j] + s] + x.v[j + 1:]), WIDE)
        return None if made is None else math.fsum(a * b for a, b in zip(made[-1].v, u.v))
    here, back, on = at(0, 0.0), [at(j, -h) for j in range(len(x.v))], [at(j, h) for j in range(len(x.v))]
    if here is None or None in back or None in on:
        return None
    back, on = [(here - a) / h for a in back], [(b - here) / h for b in on]
    size = max(map(abs, on))
    if size < 1e-2 or max(abs(a - b) for a, b in zip(back, on)) > 1e-3 * size:
        return None
    return Value(x.rows, x.cols, [(a + b) / 2 for a, b in zip(back, on)])


def test(name, note, source, calls, same_as=None):
    lane = {"lane": NAME + name, "profile": "identity", "note": note, "expect_source": source, "estimator": "Session",
            "construct": {"record": False}, "fit": False}
    if same_as:
        lane["same_as"] = NAME + same_as
    lane["calls"] = calls.calls
    numbers = sum(len(a.get("data") or ()) for c in calls.calls for a in c.get("arrays") or ())
    if len(calls.calls) > MOST_CALLS or numbers > MOST_NUMBERS:
        raise Refused("%s: %d calls and %d numbers: a test has at most %d and %d" % (name, len(calls.calls), numbers, MOST_CALLS, MOST_NUMBERS))
    return lane


def words_of(program):
    """A program in words: its operations in their order."""
    return ", ".join(op.lower().replace("function ", "") for op, _, _ in program.nodes)


WORKED = ("Worked out by the definition of each operation, in float64 from the same numbers, by tools/ops/program_compositions.py and never by the library; "
          "the tolerance is twice the running bound of float32's rounding over the operations.")
TWIN = "The digest is its twin's: the optimizer keeps every word. " + WORKED


def session_tests(programs):
    out = []
    for name, program, x, values in programs:
        y = values[-1]
        said = "A drawn program of %d operations on %d by %d numbers, a negative zero and a subnormal one among them: %s." % (
            len(program.nodes), x.rows, x.cols, words_of(program))
        for how, runs, twin in (("written", ("dynamic_shapes", "dynamic_shapes"), None), ("optimized", (None, "optimize"), name + ".written")):
            calls = Calls()
            p = calls.captured(program, x)
            calls.run(p, [array(x)], runs[0], stated("outputs.0", y))
            calls.run(p, [array(x)], runs[1], None, True)
            out.append(test("%s.%s" % (name, how), said + (" Run twice as it was written." if twin is None else " Run by default, then with optimize=True."),
                            WORKED if twin is None else TWIN, calls, twin))
        t, u = along(x), along(y)
        slope, back = pushed(program, x, t), pulled(program, x, u)
        for how, form, twin in (("slopes-written", "dynamic_shapes", None), ("slopes-optimized", "optimize", name + ".slopes-written")):
            calls = Calls()
            p, total = calls.captured(program, x, summed=True)
            grad = calls.call({"on": total, "method": "grad"}, "g")
            push, pull = (calls.call({"on": p, "method": word}, "g") for word in ("jvp", "vjp"))
            calls.run(grad, [array(x)], form)
            calls.run(pull, [array(x), array(u)], form, stated("outputs.0", y) + ([] if back is None else stated("outputs.1", back, 1e-2 * back.most())))
            # (the tamper moves the input of the call that answers the value as well, which moves with it)
            calls.run(push, [array(x), array(t)], form, stated("outputs.0", y) + ([] if slope is None else stated("outputs.1", slope, 1e-2 * slope.most())), True)
            out.append(test("%s.%s" % (name, how), "The program of %s%s.written: its pushforward, its pullback and the gradient of its answer's sum, each a program, run %s." % (
                NAME, name, "as written" if twin is None else "with optimize=True"),
                (WORKED if twin is None else TWIN) + ("" if slope is None and back is None else " %s: differences of that float64 value on both sides of the point, "
                                                      "which agree to a thousandth; the tolerance is a hundredth of the largest." % " and ".join(
                                                          said_ for said_, of_it in (("The slope along the direction", slope), ("The pulled-back gradient", back))
                                                          if of_it is not None)), calls, twin))
    return out


def gradient_tests():
    """The gradient of a small program of each class, WORKED OUT BY HAND: a wrong rule that is wrong alike on every column has one digest everywhere and
    fails here. Each answer is of degree two in its input, so that its gradient moves with it (the tamper)."""
    def column(*numbers):
        return Value(len(numbers), 1, [float(x) for x in numbers])

    def row(*numbers):
        return Value(1, len(numbers), [float(x) for x in numbers])

    def squared(p, v):
        return p.put("MUL", [v, v])
    out = []

    def add(word, x, build, gradient, atol, by_hand):
        program = Program(x.rows, x.cols)
        build(program)
        calls = Calls()
        _, total = calls.captured(program, x, summed=True)
        grad = calls.call({"on": total, "method": "grad"}, "g")
        said = [{"name": "outputs.0", "values": [float(g) for g in gradient], "atol": atol}]
        calls.run(grad, [array(x)], "dynamic_shapes", said, True)
        calls.run(grad, [array(x)], "optimize", said)
        out.append(test("gradient-" + word, "The gradient of the sum of a program's answer, for the class %s: %s. Run as it was written, then with optimize=True." % (
            word, words_of(program)), "By hand. " + by_hand, calls))

    def quotients(p):
        p.put("ADD", [p.put("DIV", [p.hold(1, 2, [8.0, 16.0]), "x"]), squared(p, "x")])
    add("elementwise", row(2, 4), quotients, (2, 7), 1e-5,
        "f = sum(c / x + x^2), c = (8, 16), x = (2, 4): -c / x^2 + 2 x = (-2 + 4, -1 + 8) = (2, 7).")
    add("reduction", row(1, 2, 3, 6), lambda p: squared(p, p.put("MEAN", ["x"], axis=1)), (1.5, 1.5, 1.5, 1.5), 1e-6,
        "f = m^2, m the mean of x = (1, 2, 3, 6), 3: 2 m / 4 = 1.5 for each.")
    add("linear-algebra", row(1, 0.5), lambda p: squared(p, p.put("MATMUL", [p.put("MATMUL", ["x", p.hold(2, 3, [1, 2, 3, 4, 5, 6])]), p.hold(3, 1, [1, 2, -1])])),
        (24, 96), 1e-4, "f = (x W c)^2, W = ((1, 2, 3), (4, 5, 6)), c = (1, 2, -1): W c = (1 + 4 - 3, 4 + 10 - 6) = (2, 8), x W c = 2 + 4 = 6 at x = (1, 1/2), and "
        "2 (6) (2, 8) = (24, 96).")

    def pieces(p):
        v = p.put("CONCAT", ["x", p.put("NARROW", ["x"], axis=1, start=0, stop=4, step=2)], axis=1)
        p.put("MUL", [squared(p, p.put("RESHAPE", [v], rows=2, cols=3)), p.hold(2, 3, [1, 2, 3, 4, 5, 6])])
    add("indexing", row(1, 2, 3, 4), pieces, (12, 8, 54, 32), 1e-5,
        "The numbers 0 and 2 of x = (1, 2, 3, 4) are joined behind it, the six are laid in two rows, squared and weighted by 1 to 6: x_0 is read with the weights "
        "1 and 5, x_1 with 2, x_2 with 3 and 6, x_3 with 4: 2 x (6, 2, 9, 4) = (12, 8, 54, 32).")
    add("function", row(0, single(1.0986122886681098)), lambda p: p.put("MUL", [p.put("FUNCTION special.expit", ["x"]), p.hold(1, 2, [4, 8])]), (1, 1.5), 1e-6,
        "expit's slope is s (1 - s): 1/4 at 0, and at log 3, where s = 3/4, 3/16; times the weights 4 and 8: 1 and 3/2.")
    add("solver", column(4, 8), lambda p: squared(p, p.put("FUNCTION linalg.solve", [p.hold(2, 2, [2, 1, 0, 4]), "x"])), (1, 0.75), 1e-5,
        "f = |s|^2, A s = x, A = ((2, 1), (0, 4)), x = (4, 8): s = (1, 2), and the gradient g solves A' g = 2 s = (2, 4): g_0 = 1, g_0 + 4 g_1 = 4, g_1 = 3/4.")
    words = {x["lane"].partition("gradient-")[2] for x in out}
    if words != set(STEPS):
        raise Refused("the classes without a gradient by hand: %s" % ", ".join(sorted(set(STEPS) ^ words)))
    return out


def point_tests(programs):
    out = []
    for name, program, x, values in programs:
        said = "A drawn program of one number and %d operations, evaluated in one thread: %s." % (len(program.nodes), words_of(program))
        at = x.v[0]
        wide = program.values(x, WIDE)[-1]
        calls = Calls()
        p = calls.captured(program, x, (1,))
        path = "{verify_dir}/composed-%s.prog" % name
        calls.calls.append({"on": p, "method": "save", "values": [{"key": "path", "kind": "str", "text": path}]})
        one = calls.call({"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": path}]}, "u")
        calls.calls[1]["tamper"] = True   # (the constants the point is spread over: the call that answers takes no array)
        calls.calls.append({"function": "integrate.fixed_quad", "digest": True,
                            "values": [{"key": "func", "ref": one}, {"key": "a", "kind": "float", "number": at - 0.5},
                                       {"key": "b", "kind": "float", "number": at + 0.5}, whole("n", 1)],
                            "expect": stated("val", wide, max(1e-9 * wide.most(), 1e-5 * values[-1].err))})
        out.append(test(name + ".float64", said + " In float64: Gauss's rule of one node over (%g, %g), a length of 1, is the value at %g." % (at - 0.5, at + 0.5, at),
                        "Gauss's rule of one node is the middle times the length 1, by its definition. " + WORKED.partition(";")[0] + "; the tolerance is a "
                        "billionth of the largest number, or a hundred-thousandth of what float32 would miss, far past float64's rounding.", calls))
        total = program.copy()
        total.put("SUM", [("node", len(program.nodes) - 1)], axis=None)
        slope = slope_at(program, x)
        calls = Calls()
        p = calls.captured(total, x, (1,))
        path = "{verify_dir}/composed-%s-sum.prog" % name
        calls.calls.append({"on": p, "method": "save", "values": [{"key": "path", "kind": "str", "text": path}]})
        one = calls.call({"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": path}]}, "u")
        step = single(-math.copysign(min(0.125, 1 / abs(slope)), slope))
        calls.calls.append({"function": "optimize.line_search", "digest": True, "tamper": True, "values": [{"key": "f", "ref": one}],
                            "arrays": [{"key": "xk", "dtype": "F64", "shape": [1], "data": [at]}, {"key": "pk", "dtype": "F64", "shape": [1], "data": [step]}],
                            "expect": stated("old_fval", total.values(x)[-1])})
        out.append(test(name + ".float32", said + " In float32: a line search from %g, which asks the value of its answer's sum and the exact gradient there and at each "
                        "step; the value at the start is stated, and the digest holds the gradient too." % at, WORKED, calls))
    return out


def primitive_name(op):
    return "primitive-" + op.replace("FUNCTION ", "").replace(".", "-").replace("_", "-").lower()


def added(numbers, back=False):
    """The float32 sum of a row as autograd/fold.mojo adds it: blocks of 64 in order from +0, then the blocks' sums. `back`: each block from its last
    term, as the reductions' fault arms do."""
    def chain(terms):
        total = 0.0
        for term in terms:
            total = single(total + term)
        return total
    terms = [0.0 if abs(x) < 2.0 ** -126 else x for x in numbers]
    blocks = [terms[k:k + 64] for k in range(0, len(terms), 64)]
    return chain([chain(block[::-1] if back else block) for block in blocks])


def order_shows(op, numbers):
    """Whether the word that a reduction answers for a row tells the order of the additions."""
    factor = single(1.0 / len(numbers)) if op == "MEAN" else 1.0
    return single(added(numbers) * factor) != single(added(numbers, True) * factor)


def primitive_tests():
    """A test of each operation by itself (AGENTS.md "Algorithms are composable programs": a program inherits only where every primitive has its own):
    the operation behind the input alone, at the numbers of a drawn program's input where it is taken there, else at ordinary ones. What
    is a constant, or cuts a gradient, stands beside the one step that reads it."""
    out = []
    for op in (op for ops in CLASSES.values() for op in ops):
        rows, cols = (1, 67) if op in CLASSES["reduction"] else (2, 4)
        found = None
        for turn in range(TRIES):
            draw = Draw("%s %d" % (primitive_name(op), turn))
            x = stressed(draw, rows, cols) if turn < 8 else Value(rows, cols, [single(0.2 + 1.3 * draw.unit()) for _ in range(rows * cols)])
            program = Program(rows, cols)
            # (behind another operation it would be no test of its own; a choice needs the comparison it chooses by)
            ways = [way for way in candidates(op, draw, program, x, [], "x") if way[0][0] == op or op == "WHERE"]
            if not ways:
                continue
            for one, refs, settings in ways[0]:
                program.put(one, [("node", len(program.nodes) - 1) if r is None else r for r in refs], **settings)
            values = program.values(x)
            if values is not None and values[-1].fine() and moves(program, x, values) and (op not in CLASSES["reduction"] or order_shows(op, x.v)):
                found = trimmed(program), x, values
                break
        if not found:
            raise Refused("no numbers were drawn at which the operation %s is taken" % op)
        program, x, values = found
        calls = Calls()
        calls.run(calls.captured(program, x), [array(x)], "dynamic_shapes", stated("outputs.0", values[-1]), True)
        out.append(test(primitive_name(op), "The operation %s by itself, on %d by %d numbers: %s. Run as it was written." % (
            op.lower().replace("function ", ""), rows, cols, words_of(program)), WORKED, calls))
    return out


# ---- the programs of equations: what a Session has no method for

#: the functions of one value that an equation's text may name, by their operations (src/equations/expr.mojo function_names), beside WRITTEN
EQUATION = ("EXP", "LOG", "SQRT", "SIN", "COS", "TANH", "SIGMOID", "SOFTPLUS", "ABS", "RELU", "ERF")
CHAINS = 2


def equation_words(ops, raw):
    """The whole-number words of the program of "D(x) == f(.. (x))", `ops` innermost first, as src/equations/compiled.mojo `program_written` writes it
    for (t, x): x as a column, the functions one behind another, the last one in a line. `raw`: {the name of an `_OPS_` or `OPS_` word: its code}."""
    nodes = [[raw["RESHAPE"], 1, 1, 2, 1, 1, 0]] + [[raw[op], 1, 2 + k, 0, 0] for k, op in enumerate(ops)] + [[raw["RESHAPE_N"], 1, 2 + len(ops), 2, 0, 1, 0]]
    # (a code above 80 makes the record's version 3, which has a word for each input's kind: src/autograd/program.mojo `program_words`)
    late = any(raw[op] > 80 for op in ops)
    return [3 if late else 1, 2, 1, 1, 1, 1] + ([0, 0] if late else []) + [0, len(nodes)] + [w for node in nodes for w in node] + [1, 1 + len(nodes), 1, 1]


def equation_program(ops):
    program = Program(1, 1)
    v = program.put("RESHAPE", ["x"], rows=1, cols=1)
    for op in ops:
        v = program.put(op, [v])
    program.put("RESHAPE", [v], rows=1, cols=1)
    return program


def equation_calls(calls, ops, name, raw):
    """The calls that write the equation's program into a file of its own; the file."""
    text = "x"
    for op in ops:
        text = "%s(%s)" % (op.lower(), text)
    path = "{verify_dir}/composed-%s.prog" % name

    def asks(ref, field):
        return [{"key": field, "ref": ref, "field": field}]
    system = calls.call({"function": "integrate.equation_system"}, "s")
    system = calls.call({"function": "integrate.system_state", "values": [{"key": "name", "kind": "str", "text": "x"}], "arrays": asks(system, "system")}, "s")
    system = calls.call({"function": "integrate.system_equations", "values": [{"key": "equations", "kind": "texts", "texts": ["D(x) == " + text]}],
                         "arrays": asks(system, "system")}, "s")
    model = calls.call({"function": "integrate.system_compile", "arrays": asks(system, "system")}, "m")
    calls.calls.append({"function": "integrate.system_program", "values": [{"key": "path", "kind": "str", "text": path}], "arrays": asks(model, "model"),
                        "expect": [{"name": "int_words", "values": equation_words(ops, raw), "atol": 0}]})
    return path


def one_number(x):
    return Value(1, 1, [single(x)])


def chain_drawn(k, times):
    """(the functions, the input, its values) of chain `k`: DEPTH operations with the column and the line, the function used least first, kept where the
    slope of the whole stays between a twentieth and fifty. `times`: {a function: how often it stands in the chains so far}, added to."""
    for turn in range(TRIES):
        draw, ops = Draw("equation %d %d" % (k, turn)), []
        x, mine = one_number(0.2 + 0.7 * draw.unit()), dict(times)
        while len(ops) < DEPTH - 2:
            for op in sorted(EQUATION + WRITTEN, key=lambda f: (mine.get(f, 0), f not in WRITTEN, draw.unit())):
                program = equation_program(ops + [op])
                values, slope = program.values(x), pushed(program, x, one_number(1.0))
                if values is not None and values[-1].fine() and slope is not None and 0.05 <= abs(slope.v[0]) <= 50:
                    ops.append(op)
                    mine[op] = mine.get(op, 0) + 1
                    break
            else:
                break
        if len(ops) == DEPTH - 2 and set(WRITTEN) <= set(ops):
            times.update(mine)
            return ops, x, equation_program(ops).values(x)
    raise Refused("chain %d of the equations' functions: no draw of %d gave one" % (k + 1, TRIES))


def equation_tests(codes, raw):
    """The functions of WRITTEN, none where the tree has none: each by itself, and in chains of an equation's functions as deep as a drawn program, run
    by a Session as written, by default and optimized with their gradient, and by the point evaluator in float64 with its derivative."""
    if not set(WRITTEN) & set(codes.values()):
        return []
    out = []
    time = Value(1, 1, [0.0])

    def given(x):
        return [array(time, (1,)), array(x, (1,))]
    for op in WRITTEN:
        calls = Calls()
        path = equation_calls(calls, [op], primitive_name(op), raw)
        p = calls.call({"method": "load_program", "values": [{"key": "path", "kind": "str", "text": path}]}, "p")
        for at, number in enumerate((0.7, -0.4, 0.03, -0.0, 1e-40)):
            x = one_number(number)
            calls.run(p, given(x), "dynamic_shapes", stated("outputs.0", equation_program([op]).values(x)[-1]), at == 0)
        out.append(test(primitive_name(op), "The operation %s by itself, at five numbers, a negative zero and a subnormal one among them: the program of the "
                        "equation D(x) == %s(x), since a Session has no method for it. Run as it was written." % (op.lower(), op.lower()), WORKED, calls))
    times = {}
    for k in range(CHAINS):
        ops, x, values = chain_drawn(k, times)
        name, slope = "equation-%02d" % (k + 1), pushed(equation_program(ops), x, one_number(1.0))
        said = "The program of an equation, %d functions one in another (%s, the innermost first), at %.9g." % (len(ops), ", ".join(op.lower() for op in ops), x.v[0])
        source = WORKED + (" The slope: differences of that float64 value on both sides of the point, which agree to a thousandth; in float32 to a hundredth of it. "
                           "The program's words: x as a column, each function of the one before it, the last in a line.")
        for how, runs, twin in (("written", ("dynamic_shapes", "dynamic_shapes"), None), ("optimized", (None, "optimize"), name + ".written")):
            calls = Calls()
            path = equation_calls(calls, ops, "%s-%s" % (name, how), raw)
            p = calls.call({"method": "load_program", "values": [{"key": "path", "kind": "str", "text": path}]}, "p")
            grad = calls.call({"on": p, "method": "grad", "values": [whole("argnums", 1)]}, "g")
            calls.run(p, given(x), runs[0], stated("outputs.0", values[-1]))
            calls.run(p, given(x), runs[1], None, True)
            calls.run(grad, given(x), runs[1], stated("outputs.0", slope, 1e-2 * slope.most()))
            out.append(test("%s.%s" % (name, how), said + (" Run as it was written, and its gradient." if twin is None else " Run by default, then with optimize=True, and its gradient."),
                            source if twin is None else TWIN + source[len(WORKED):], calls, twin))
        calls = Calls()
        path = equation_calls(calls, ops, name + "-float64", raw)
        one = calls.call({"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": path}]}, "u")
        wide = equation_program(ops).values(x, WIDE)[-1]
        calls.calls.append({"function": "sensitivity.evaluate", "digest": True, "tamper": True,
                            "values": [{"key": "func", "ref": one}, {"key": "gradient", "kind": "bool", "integer": 1}],
                            "arrays": [{"key": "X", "dtype": "F64", "shape": [1, 2], "data": [0.0, x.v[0]]}],
                            "expect": stated("Y", wide, max(1e-9 * wide.most(), 1e-5 * values[-1].err)) + stated("dYdX", Value(1, 2, [0.0] + slope.v), 1e-5 * max(1.0, slope.most()))})
        out.append(test(name + ".float64", said + " In float64 by the point evaluator, with its derivative in the time and in x.", source, calls))
    return out


#: the passes whose operations Program.validate does not list (src/autograd/program_validate.mojo `check_fusion` runs five passes alone on the program
#: and lists theirs; any other that rewrote something in a run has a row that says "unknown")
UNLISTED = ("number_fold", "linear_fusion")


def worked_on(word):
    """What the report of Program.validate holds where the pass `word` has work: its row with an operation in its list, or, of a pass whose
    operations it does not list, its row, which says that it rewrites the run with optimize=True."""
    row = "\"pass\": \"%s\",\n      \"nodes\": " % word
    return row + ("\"unknown\",\n      \"on_with_optimize\": true" if word in UNLISTED else "[\n        ")


def pass_tests(programs):
    out = []
    for word, (program, x) in programs.items():
        values = program.values(x)
        if values is None:
            raise Refused("the program of the pass %s has no value" % word)
        name = "pass-" + word.replace("_", "-")
        # (dead_intermediates reports no work of its own; a pass may leave an operation on a number below the least normal one alone)
        fires = [p for p in (PASSES if word == "every-pass" else (word,)) if p in PASSES and p != "dead_intermediates"]
        said = ("A program of every graph pass's work: %s." if word == "every-pass" else "A program on which the pass " + word + " has work: %s." if word in PASSES
                else "A product of constants one of which float32's kernels read as 0, where a fold must answer what the run does: %s.") % words_of(program)
        for how, twin in (("written", None), ("optimized", name + ".written")):
            calls = Calls()
            p = calls.captured(program, x)
            if twin and fires:
                calls.calls.append({"on": p, "method": "validate", "expect": [{"name": "report", "contains": worked_on(one)} for one in fires]})
            calls.run(p, [array(x)], "optimize" if twin else "dynamic_shapes", stated("outputs.0", values[-1]), True)
            out.append(test("%s.%s" % (name, how), said + (" Run with optimize=True; Program.validate names the operations each pass rewrites." if twin else " Run as it was written."),
                            TWIN if twin else WORKED, calls, twin))
    return out


def step_tests():
    """Two steps of a fit of a small network, its step planned, and the same with its activations computed again in the backward."""
    draw, out = Draw("step"), []
    w1, b1, w2 = (Value(r, c, [single(draw.number()) for _ in range(r * c)]) for r, c in ((3, 4), (1, 4), (4, 2)))
    x = Value(5, 3, [single(0.2 + 1.3 * draw.unit()) for _ in range(15)])
    program = Program(5, 3)
    for v in (w1, b1, w2):
        program.held.append(v)
    v = program.put("TANH", [program.put("ADD", [program.put("MATMUL", ["x", ("held", 0)]), ("held", 1)])])
    v = program.put("SIGMOID", [program.put("SCALE", [program.put("MATMUL", [v, ("held", 2)])], factor=0.5)])
    program.put("MEAN", [program.put("MUL", [v, v])], axis=None, flat=True)   # (a loss is a number of no axis)
    for how, twin in (("plain", None), ("recomputed", "pass-step.plain")):
        calls = Calls()
        p = calls.captured(program, x)
        rate = calls.call({"method": "optimizer", "values": [{"key": "kind", "kind": "str", "text": "sgd"}, {"key": "lr", "kind": "float", "number": 0.5}]}, "o")
        calls.calls.append({"on": p, "method": "fit", "arrays": [array(x)], "values": [
            {"key": "optimizer", "ref": rate}, {"key": "loss", "kind": "str", "text": "output"}, whole("epochs", 2), whole("batch_size", 5),
            {"key": "shuffle", "kind": "bool", "integer": 0}] + ([whole("recompute_every", 2)] if twin else [])})
        calls.run(p, [array(x)], "dynamic_shapes", None, True)
        out.append(test("pass-step." + how, "Two steps of gradient descent on the mean square of a network of two layers, then its run%s." % (
            ", the activations computed again in the backward (recompute_every=2)" if twin else ""),
            "The digest is the twin's: a step's plan, its storage and its recomputed segments keep every word of every gradient." if twin else
            "No number is stated; the digest is what every column and its twin must give.", calls, twin))
    return out


# ---- the fault arms: a row a name, its patch, its columns, the tests it must fail, why

def _last_term_lost(v, args):
    a, b = args
    if a.cols == 1:   # (the patch leaves an inner product of one term alone)
        return v
    return [x - a.v[i * a.cols + a.cols - 1] * b.v[(b.rows - 1) * b.cols + j] for x, (i, j) in zip(v, ((i, j) for i in range(a.rows) for j in range(b.cols)))]


def _fourth_lost(v, args, words, mean):
    a = args[0]
    rows = [a.v[i * a.cols:(i + 1) * a.cols] for i in range(a.rows)]
    lines = [a.v] if words["axis"] is None else [list(line) for line in zip(*rows)] if words["axis"] == 0 else rows
    return [math.fsum(x for k, x in enumerate(line) if k % 4 != 3) / (len(line) if mean else 1) for line in lines]


#: {what an arm breaks: (an operation, its numbers, its operands, its settings) -> the numbers the arm makes of them}
FAULTS = {
    "SUB": lambda op, v, args, words: [-x for x in v] if op == "SUB" else v,
    "MATMUL": lambda op, v, args, words: _last_term_lost(v, args) if op == "MATMUL" else v,
    "RESHAPE": lambda op, v, args, words: [x for i in range(args[0].rows) for x in args[0].v[i * args[0].cols:(i + 1) * args[0].cols][::-1]] if op == "RESHAPE" else v,
    "ERF": lambda op, v, args, words: [-x for x in v] if op == "FUNCTION special.erf" else v,
    "SOLVE": lambda op, v, args, words: [-v[0]] + v[1:] if op == "FUNCTION linalg.solve" else v,
    "REDUCE": lambda op, v, args, words: _fourth_lost(v, args, words, op == "MEAN") if op in ("SUM", "MEAN") else v,
}


def felt(programs, word):
    """The names of the programs whose answer the fault moves by more than a hundred-thousandth: an arm is given the tests that show it."""
    out = []
    for name, program, x, values in programs:
        try:
            moved = program.values(x, UNIT, (), FAULTS[word])
        except (ValueError, OverflowError, ZeroDivisionError):
            moved = None
        if moved is None or max(abs(a - b) for a, b in zip(moved[-1].v, values[-1].v)) > 1e-5 * values[-1].most():
            out.append(name)
    return out


def arms(session, point):
    """[(a name, its patch, its columns, [its tests], why)]. `session`, `point`: the drawn programs."""
    def of(word):
        return [NAME + name + ".written" for name in felt(session, word)]
    # THE ORDER OF A SUM is inside every tolerance, so only a digest shows it, and behind other operations the last bit may be rounded away: these arms
    # are given the two tests whose answer IS the sum, drawn so that its float32 word moves (`primitive_tests`, `added`)
    sums = [NAME + primitive_name(op) for op in CLASSES["reduction"]]

    def of_pass(word):
        return [NAME + "pass-%s.optimized" % word.replace("_", "-"), NAME + "pass-every-pass.optimized"]
    at = "autograd/sabotage/w1473_"
    rows = [
        ("composed-elementwise", at + "subtract_turned.patch", "cpu+gpu", of("SUB"), "a difference is taken the other way round: WRONG on both columns"),
        ("composed-reduction-cpu", at + "fold_descends_cpu.patch", "cpu", sums,
         "the CPU library alone adds each block of a reduction from its last term: within the tolerance, and another digest than the reference: DIFFERS on that column"),
        # (the staged leaf of autograd/fold_kernels.mojo: the one kernel that adds the blocks of a row on every GPU of an `identical` build, Apple's too; the
        # CPU's body, autograd/ops.mojo _fold_chain, adds there only the blocks' two sums, whose order changes nothing)
        ("composed-reduction-gpu", at + "fold_descends_gpu.patch", "gpu", sums,
         "every GPU library (NVIDIA, AMD and Apple launch this one kernel) adds each block of a reduction from its last term: DIFFERS on that column"),
        ("composed-linear-algebra", "autograd/sabotage/w902_session_matmul_last_term.patch", "cpu+gpu", of("MATMUL"),
         "the last term of every inner product is left out: WRONG on both columns"),
        ("composed-indexing", "autograd/sabotage/w902_session_reshape_backwards.patch", "cpu+gpu", of("RESHAPE"),
         "a reshape reads each line backwards: WRONG or DIFFERS on both columns"),
        # (a tensor of a session is float32: the float32 body of special.erf, which no patch of the float64 one moves)
        ("composed-function", "core/sabotage/w1473_erf_turned.patch", "cpu+gpu", of("ERF") + [NAME + primitive_name("FUNCTION special.erf")],
         "special.erf of a float32 number has the other sign: WRONG on both columns"),
        ("composed-solver", "x_decomp/sabotage/w1448_solve_first_words.patch", "cpu+gpu", of("SOLVE"),
         "the first number of a solution has the other sign: WRONG on both columns"),
        ("composed-point-reduction", "usermodel/sabotage/usermodel_reduce_partial.patch", "cpu+gpu",
         [NAME + name + word for name in felt(point, "REDUCE") for word in (".float64", ".float32")],
         "every fourth term of a reduction is dropped in the point evaluator: WRONG on both columns"),
        ("composed-pass-reshape", at + "pass_reshape_reads_past.patch", "cpu+gpu", of_pass("explicit_reshape_chain"),
         "the step beneath two reshapes is dropped with them"),
        ("composed-pass-permutation", at + "pass_permutation_outer_alone.patch", "cpu+gpu", of_pass("permutation_composition"),
         "of two axis orders the inner one is dropped"),
        # (a last bit of one factor: the program of every pass has steps behind it that may round it away; the pass's own answers the factor itself, times 1)
        ("composed-pass-number-fold", at + "pass_number_fold_rounds_twice.patch", "cpu+gpu", of_pass("number_fold")[:1],
         "a quotient of two constants is folded by a reciprocal, rounded twice: a last bit, DIFFERS from the twin"),
        ("composed-pass-prune", at + "pass_prune_shifts.patch", "cpu+gpu", of_pass("dead_intermediates"),
         "behind a dropped operation each value is read as the one before it"),
        ("composed-pass-hoist", at + "pass_hoist_drops_a_map.patch", "cpu+gpu", of_pass("broadcast_map_hoist"),
         "of the maps moved before an expansion the last alone is computed"),
        ("composed-pass-duplicates", at + "pass_duplicate_reads_the_one_before.patch", "cpu+gpu", of_pass("exact_duplicate_elimination"),
         "a repeated operation is read as the one before its first"),
        ("composed-pass-linear", at + "pass_linear_drops_activation.patch", "cpu+gpu", of_pass("linear_fusion"),
         "the fused layer leaves its activation out: a fused step dropped"),
        ("composed-pass-chain", at + "pass_chain_drops_a_factor.patch", "cpu+gpu", of_pass("elementwise_chain_fusion"),
         "a fused scale multiplies by 1: a fused step dropped"),
        ("composed-pass-step", "autograd/sabotage/w1223_segment_answers_the_value_before.patch", "cpu+gpu", [NAME + "pass-step.recomputed"],
         "a recomputed segment answers the value before its last: DIFFERS from the twin"),
    ]
    empty = [name for name, _, _, tests, _ in rows if not tests]
    if empty:
        raise Refused("no test is there for the arms %s" % ", ".join(empty))
    return rows


# ---- what the product holds, read from its sources

#: where LOWERING's language ends: the operations named behind it are a Session's own, which the reverse pass alone reads
LANGUAGE_ENDS = "lane w1301b: THE SESSION'S OPERATIONS"


def raw_codes(src):
    """{the name of an operation of the language, as its word is written: its record code}: the words of LOWERING up to LANGUAGE_ENDS, and the functions of
    ELEMENTARY (EW_CODE and each one's place behind it) where the tree has that file."""
    text = (src / LOWERING).read_text(encoding="utf-8")
    if LANGUAGE_ENDS not in text:
        raise Refused("%s has no line with %r: where its language ends is not known" % (LOWERING, LANGUAGE_ENDS))
    out = {name: int(code) for name, code in re.findall(r"^comptime _OPS_(\w+) = (\d+)$", text[:text.index(LANGUAGE_ENDS)], re.M)
           if int(code) not in (CALL, CALL_OUTPUT)}
    path = src / ELEMENTARY
    if path.is_file():
        held = {name: int(k) for name, k in re.findall(r"^comptime EW_(\w+) = (\d+)$", path.read_text(encoding="utf-8"), re.M)}
        first, count = held.pop("CODE", None), held.pop("COUNT", None)
        if first is None or sorted(held.values()) != list(range(count or 0)):
            raise Refused("%s does not say its functions' codes: EW_CODE, EW_COUNT and a place each from 0" % ELEMENTARY)
        out.update((name, first + k) for name, k in held.items())
    return out


def lowered_codes(src):
    """{a record's code: its operation's name} of the language; refuses an operation that has no class, and one of CLASSES that the language is without,
    but for LATER."""
    out = {code: re.sub(r"_N$", "", name) for name, code in raw_codes(src).items()}
    lacks = sorted({op for op in out.values() if op not in CLASS_OF})
    if not out or lacks:
        raise Refused("%s takes %s, which no class of tools/ops/program_compositions.py CLASSES holds" % (LOWERING, ", ".join(lacks) or "nothing"))
    gone = sorted({op for ops in CLASSES.values() for op in ops if not op.startswith("FUNCTION ")} - set(out.values()) - set(LATER))
    written = set(WRITTEN) & set(out.values())
    if gone or (written and written != set(WRITTEN)):
        raise Refused("%s no longer takes %s" % (LOWERING, ", ".join(gone or sorted(set(WRITTEN) - written))))
    return out


def check_passes(src):
    """Refuses a graph pass of the optimizer that no test is for, and a test of one that is not there."""
    text = (src / OPTIMIZER).read_text(encoding="utf-8")
    body = text[text.index("def graph_pass_name("):text.index("def graph_pass_on(")]
    held = set(re.findall(r'return String\("(\w+)"\)', body))
    if held != set(PASSES) | set(FAST_PASSES):
        raise Refused("the passes of %s and those of tools/ops/program_compositions.py differ: %s" % (
            OPTIMIZER, ", ".join(sorted(held ^ (set(PASSES) | set(FAST_PASSES))))))


def tests(src):
    """([the tests], [their arms])."""
    codes = lowered_codes(src)
    check_passes(src)
    absent = tuple(op for op in LATER if op not in codes.values())
    session, point = whole_set(session_programs), whole_set(lambda salt: point_programs(salt, absent))
    lanes = primitive_tests() + equation_tests(codes, raw_codes(src)) + gradient_tests() + session_tests(session) + point_tests(point) + pass_tests(pass_programs()) + step_tests()
    made, named = {x["lane"] for x in lanes}, arms(session, point)
    lacks = sorted({t for _, _, _, of, _ in named for t in of} - made)
    if lacks:
        raise Refused("the arms name tests that are not there: %s" % ", ".join(lacks[:4]))
    return lanes, named


# ---- what the tests cover, read from the tests as they are written

OP_OF = {method_of(op): op for ops in CLASSES.values() for op in ops if "FUNCTION" not in op and op != "COMPARE"}
OP_OF.update(permute="TRANSPOSE", expand="EXPAND", **{method: "COMPARE" for method, _ in COMPARED})


def graph_of(calls):
    """[(operation, the nodes it reads)] of the operations that a test's calls record in its session."""
    at, graph = {}, []
    for c in calls:
        method = c.get("method")
        refs = [v["ref"] for v in c.get("values") or () if isinstance(v, dict) and isinstance(v.get("ref"), str)]
        if "on" in c or (method != "function" and method not in OP_OF):
            continue
        op = OP_OF.get(method) or "FUNCTION " + next(v["text"] for v in c["values"] if v.get("key") == "function")
        graph.append((op, [at[r] for r in refs if r in at]))
        for name in [c.get("as")] + list(c.get("also") or ()):
            if name:
                at[name] = len(graph) - 1
    return graph


class Cover:
    """What the session's composition tests cover: operations, ordered pairs of classes, the depth of the drawn programs, the passes, and
    the names of the tests that are the evidence."""

    def __init__(self, lanes, codes):
        """`codes`: `lowered_codes`, by which the words that a test of an equation states are read."""
        self.ops, self.pairs, self.passes, self.tests = set(), set(), set(), []
        self.own = set()   # the operations with a test of their own
        deep, by_name = [], {NAME + primitive_name(op): op for op in CLASS_OF}
        for x in lanes:
            name = x["lane"]
            if not name.startswith(NAME) or ".point-" in name:
                continue
            self.tests.append(name)
            words = next((stated_words(c) for c in x["calls"] if stated_words(c)), None)
            ops, pairs, depth = facts(record_graph(words, codes) if words else graph_of(x["calls"]))
            if name in by_name:
                self.own |= {by_name[name]} & ops
                continue
            if name.endswith(".optimized") and ".pass-" in name:
                self.passes |= {p for p in PASSES if "pass-" + p.replace("_", "-") in name}
            self.ops |= ops
            if ".session-" in name and name.endswith(".written") and "slopes" not in name:
                self.pairs |= pairs
                deep.append(depth)
        self.depth = min(deep, default=0)   # (each drawn program is at least so deep)

    def lacks(self, graph):
        """[what of a program's graph the tests do not cover, in words]."""
        ops, pairs, depth = facts(graph)
        out = ["the operation %s" % op for op in sorted(ops - self.ops)] + ["the operation %s by a test of its own" % op for op in sorted((ops & self.ops) - self.own)]
        out += ["%s behind %s" % (b, a) for a, b in sorted(pairs - self.pairs)]
        if depth > self.depth:
            out.append("a depth of %d (the tests' is %d)" % (depth, self.depth))
        out += ["the pass %s" % p for p in sorted(passes_of(ops) - self.passes)]
        return out


def cover(src):
    """The `Cover` of the tests in the tree; refuses a tree without them."""
    path = src / "core" / "schema" / "verify_lanes.d" / ("property_gen_%s.json" % FILE)
    if not path.is_file():
        raise Refused("%s is not there: run tools/ops/gen_property_tests.py" % path.name)
    return Cover(json.loads(path.read_text(encoding="utf-8"))["lanes"], lowered_codes(src))


# ---- the mark

def classes_of(ops):
    return {CLASS_OF[op] for op in ops if CLASS_OF.get(op, "constant") != "constant"}


def passes_of(ops):
    """The passes that may rewrite a program of these operations."""
    return {p for p, needs in PASSES.items() if any(set(n) <= ops if isinstance(n, tuple) else n in ops for n in needs)}


def record_graph(words, codes):
    """The graph of a saved program's integer words (src/autograd/program.mojo `program_words`)."""
    words, at = [int(w) for w in words], 0

    def take(n=1):
        nonlocal at
        if n < 0 or at + n > len(words):
            raise Refused("the stated program's words end early")
        part = words[at:at + n]
        at += n
        return part
    version, inputs = take(2)
    for _ in range(inputs):
        take(take()[0])
    if version >= 2:
        take(inputs)
    parameters = take()[0]
    for _ in range(parameters):
        take(take()[0])
    if version >= 3:
        take(parameters)
    graph = []
    for _ in range(take()[0]):
        code = take()[0]
        refs = take(take()[0])
        ints = take(take()[0])
        take()
        if code in (CALL, CALL_OUTPUT):
            raise Refused("the stated program calls the library (code %d): what it calls is not covered by its words" % code)
        if code not in codes:
            raise Refused("the stated program holds the operation code %d, which %s does not take" % (code, LOWERING))
        _ = ints
        graph.append((codes[code], [r - inputs for r in refs if r >= inputs]))
    return graph


def emitted(src, files):
    """The operations that a writer of programs may put, read from its sources: the record codes they name (`_OPS_ADD`, or a comptime of a code)."""
    codes = lowered_codes(src)
    names, out = set(codes.values()), set()
    for name in files:
        path = src / name
        if not path.is_file():
            raise Refused("the writer %s is not there" % name)
        text = path.read_text(encoding="utf-8")
        out |= {op for op in (re.sub(r"_N$", "", w) for w in re.findall(r"\b_?OPS_([A-Z0-9_]*[A-Z0-9])\b", text)) if op in names}
        for word, code in re.findall(r"^comptime _([A-Z_]+) = (\d+)$", text, re.M):
            op = re.sub(r"_N$", "", word)
            if op in names and codes.get(int(code)) == op:
                out.add(op)
    if not out:
        raise Refused("the writers %s name no operation" % ", ".join(files))
    return out


MARK_KEYS = {"writer", "classes", "passes"}
#: what makes a saved program's record: a node put into one, or the record itself
_MAKES = re.compile(r"\b(?:rule_node|ProgramNode|UmRecord)\((?!\s*\))")
#: an operation by its name handed to what makes an expression or a node
_PUTS = re.compile(r"\b(?:made|put|numbered|node)\(\s*_?OPS_([A-Z0-9_]*[A-Z0-9])\b")


def unnamed_writers(src, files):
    """{a file beside the writers: why it is one too}: THE LIST OF WRITERS IS CHECKED, not believed. Every file of their directories that makes a record
    itself is a writer, and one that puts an operation which the writers named do not. (The directories' own checks are in directories below.)"""
    held, names, out = emitted(src, files), set(lowered_codes(src).values()), {}
    for folder in sorted({(src / name).parent for name in files}):
        for path in sorted(folder.glob("*.mojo")):
            name = path.relative_to(src).as_posix()
            if name in files:
                continue
            text = path.read_text(encoding="utf-8")
            beyond = sorted(({re.sub(r"_N$", "", w) for w in _PUTS.findall(text)} & names) - held)
            if _MAKES.search(text):
                out[name] = "makes a program's record"
            elif beyond:
                out[name] = "puts %s" % ", ".join(beyond)
    return out


def takes_a_program(row):
    """Whether a function is handed a program of the caller's, which may bring operations that its writers never put."""
    return any("program" in str(p.get("name") if isinstance(p, dict) else p) for p in list(row.get("signature") or ()) + list(row.get("params") or ()))


# ---- the mark of a function whose BODY is a stored program (src/composed/text.mojo says how one is written; lane w1474)

BODY_KEYS = {"body", "program", "word", "classes"}
RUNNER = "composed/text.mojo"


def body_names(src):
    """{an operation's name in a stored program's text: (its operation, how many operands it takes)}, read from RUNNER's own tables; refuses a name whose
    operation has no class."""
    path = src / RUNNER
    if not path.is_file():
        raise Refused("%s is not there: the tree runs no stored body" % RUNNER)
    text = path.read_text(encoding="utf-8")

    def listed(name):
        body = text[text.index("def %s(" % name):]
        return re.findall(r'"([a-z0-9_]+)"', body[body.index("var names: List[String] = ["):body.index("]\n", body.index("= ["))])
    of_two = re.search(r"^comptime _OF_TWO = (\d+)$", text, re.M)
    names, compared = listed("_names"), listed("_compared")
    if not names or not compared or of_two is None:
        raise Refused("%s lists no operations" % RUNNER)
    out = {name: (name.upper(), 2 if k < int(of_two.group(1)) else 1) for k, name in enumerate(names)}
    out.update({name: ("COMPARE", 2) for name in compared}, where=("WHERE", 3))
    lacks = sorted(name for name, (op, _) in out.items() if op not in CLASS_OF)
    if lacks:
        raise Refused("%s takes %s, which no class of tools/ops/program_compositions.py CLASSES holds" % (RUNNER, ", ".join(lacks)))
    return out


def body_graph(text, names):
    """The graph of a stored program's text, as `facts` takes it: a line a statement, `name = operation operand ..`, an operand the value last given that
    name or a number, which is a constant."""
    graph, held, answers = [], {}, 0

    def operand(word):
        if word in held:
            return held[word]
        if not re.match(r"[-.0-9]", word):
            raise Refused("the stored program names %r, which nothing before it is" % word)
        graph.append(("FULL", []))
        held[word] = len(graph) - 1
        return held[word]
    for line in text.split("\n"):
        words = line.split()
        if not words or words[0] == "#":
            continue
        if words[0] in ("arrays", "numbers"):
            held.update(dict.fromkeys(words[1:]))   # (an input is no node)
        elif words[0] == "answer":
            answers += len([operand(word) for word in words[1:]])
        elif len(words) < 4 or words[1] != "=" or words[2] not in names or len(words) - 3 != names[words[2]][1]:
            raise Refused("the stored program's line %r is no statement" % line)
        else:
            reads = [k for k in [operand(word) for word in words[3:]] if k is not None]
            graph.append((names[words[2]][0], reads))
            held[words[0]] = len(graph) - 1
    if not answers:
        raise Refused("the stored program answers nothing")
    return graph


def stored_body(src, mark, row):
    """(the graph, the word) of the program that a marked function runs, READ FROM THE SOURCES: the text that `program` names in `body`; that the text is the one
    its ComposedText hands to a slot, and the slot's program one that the function's own entry asks the runner for; and the entry's word for it
    ("f64", "f32", or both where the call decides)."""
    if not isinstance(mark, dict) or set(mark) != BODY_KEYS or not all(isinstance(mark[k], str) and mark[k] for k in ("body", "program", "word")) or not isinstance(
            mark["classes"], list):
        raise Refused("\"composed\" of a stored body is {\"body\": .., \"program\": .., \"word\": .., \"classes\": [..]}")
    entry = str((row.get("entry") or {}).get("host") or "").partition(" ")[0]
    for name in (mark["body"], entry):
        if not name or not (src / name).is_file():
            raise Refused("the file %r of a stored body, or of its function's entry, is not there" % name)
    text, asks = (src / mark["body"]).read_text(encoding="utf-8"), (src / entry).read_text(encoding="utf-8")
    found = re.search(r'^comptime %s: StaticString = """\n(.*?)"""' % re.escape(mark["program"]), text, re.M | re.S)
    if found is None:
        raise Refused("%s holds no stored program %s" % (mark["body"], mark["program"]))
    homes = {home for home, said in re.findall(r"^struct (\w+)\(ComposedText\):\n(?:[ \t]+.*\n)*?[ \t]+return String\((\w+)\)", text, re.M) if said == mark["program"]}
    slots = {slot for slot, home in re.findall(r"^comptime (\w+) = SharedSlot\[ComposedHome\[(\w+)\]", text, re.M) if home in homes}
    gives = {name for name, slot in re.findall(r"^def (\w+)\(\) raises -> HeldPointer:\n[ \t]+return composed_held\((\w+)\.", text, re.M) if slot in slots}
    words = set()
    for asked in re.findall(r"\bComposedAsk\(((?:[^()]|\([^()]*\))*)\)", asks):
        if any(re.search(r"\b%s\(\)" % name, asked) for name in gives):
            second = (re.sub(r"\([^()]*\)", "", asked).split(",") + [""])[1].strip()
            words |= {"True": {"f64"}, "False": {"f32"}}.get(second, {"f32", "f64"})
    if not words:
        raise Refused("%s does not ask the runner for the program %s of %s" % (entry, mark["program"], mark["body"]))
    return body_graph(found.group(1), body_names(src)), "+".join(sorted(words))


def check_body(src, mark, row):
    """Refuses a stored body's mark that is not what the sources say."""
    graph, word = stored_body(src, mark, row)
    of = classes_of(facts(graph)[0])
    if sorted(mark["classes"]) != sorted(of) or mark["word"] != word:
        raise Refused("\"composed\" says %s in %s; the program %s has %s, run in %s" % (
            ", ".join(mark["classes"]) or "no class", mark["word"], mark["program"], ", ".join(sorted(of)) or "no class", word))


def body_runs(path, graph, word):
    """Why a test of a function with a stored body runs on every column. The runner's kernel is a compilation of its own (the unit `composed`), which neither the
    session's nor the point evaluator's composition tests reach, and no public function hands it a program of a test's: so nothing stands in its place."""
    ops, _, depth = facts(graph)
    return "%s runs its stored body in the unit `composed`, in %s (%s; a depth of %d), and no composition test runs through that unit" % (
        path, word, ", ".join(sorted(ops)), depth)


def check_mark(src, mark, row=None):
    """Refuses a row's "composed" that is not what its writer's sources say. {"writer": [files under src/ that put the program's
    operations], "classes": [the classes they put], "passes": [the graph passes that may rewrite such a program]}; of a function whose body is a stored
    program (`row`: its schema row) BODY_KEYS: `check_body`."""
    if isinstance(mark, dict) and "body" in mark:
        return check_body(src, mark, row or {})
    if not isinstance(mark, dict) or set(mark) != MARK_KEYS or not all(isinstance(mark[k], list) and mark[k] and all(isinstance(w, str) for w in mark[k]) for k in MARK_KEYS):
        raise Refused("\"composed\" is {\"writer\": [..], \"classes\": [..], \"passes\": [..]}, each a list of texts that is not empty")
    ops = emitted(src, mark["writer"])
    others = unnamed_writers(src, mark["writer"])
    if others:
        raise Refused("\"composed\" names the writers %s; beside them %s" % (", ".join(mark["writer"]), "; ".join("%s %s" % pair for pair in sorted(others.items()))))
    for word, of in (("classes", classes_of(ops)), ("passes", passes_of(ops))):
        if sorted(mark[word]) != sorted(of):
            raise Refused("\"composed\" says the %s %s; what %s may write has %s" % (word, ", ".join(sorted(mark[word])), ", ".join(mark["writer"]), ", ".join(sorted(of))))


#: what a test of a marked function may ask of the session beside the calls of functions: what the composition tests ask of it
SESSION_CALLS = {"tensor", "full", "capture", "save", "load_program", "run"} | set(OP_OF) - {"expand"}


def stated_words(call):
    """The program's whole-number words that a call states, or None."""
    return next((e["values"] for e in call.get("expect") or () if e.get("name") == "int_words" and e.get("values")), None)


def inherited(lane, marks, covered, codes, evidence, puts=None):
    """(the evidence: [tests], why not): whether a test's bits on a GPU column follow from others'. `lane`: the test as written. `marks`:
    {function: its mark}. `evidence`: {a function: [the tests whose digest a call of it goes into, run on every column]}. `puts`: {a marked function
    that is handed no program of the caller's: the operations its writers put}: a stated program with another operation says that the mark is not
    the function's, and is Refused. A test follows where
      1. it calls a marked function, and STATES the program's words ("int_words") in every such call: they say what ran, and the CPU column
         holds the function to them (a call that is refused states none: its test runs);
      2. each stated program lies in what the composition tests cover (`Cover.lacks`);
      3. whatever else it asks is asked of the session by the calls the composition tests make, which run the evaluator they verified, or is
         a call of a function with tests of its own on every column.
    Anything else runs on every column, and `why` says what is missing."""
    found, called = [], [c for c in lane.get("calls") or () if c.get("function") in marks]
    if not called:
        return [], "it does not run the program in a session"
    if lane["lane"].startswith(NAME):   # (never by itself: the others follow from it)
        return [], "it is one of the composition tests"
    for c in called:
        words = stated_words(c)
        if not words:
            return [], "a call of %s does not state the program's words (int_words)" % c["function"]
        try:
            graph = record_graph(words, codes)
        except Refused as why:
            return [], "%s: %s" % (c["function"], why)
        strange = {op for op, _ in graph} - (puts or {}).get(c["function"], set(CLASS_OF))
        if strange:
            raise Refused("%s: the program that the test %s states holds %s, which the writers named in its \"composed\" do not put" % (
                c["function"], lane["lane"], ", ".join(sorted(strange))))
        beyond = classes_of({op for op, _ in graph}) - set(marks[c["function"]]["classes"])
        # (a caller's own program set inside the answer may bring a class the writer never puts: it is held to the tests, not to the mark)
        lacks = covered.lacks(graph)
        if lacks:
            return [], "%s: the composition tests do not cover %s%s" % (c["function"], "; ".join(lacks), " (the caller's own part: %s)" % ", ".join(sorted(beyond)) if beyond else "")
    for c in lane["calls"]:
        if c.get("function") in marks:
            continue
        if c.get("function"):
            tests_of = [t for t in evidence.get(c["function"], ()) if t != lane["lane"]]
            if not tests_of:
                return [], "it calls %s, which no other test calls on every column" % c["function"]
            found += tests_of
        elif c.get("make") not in (None, "UserObjective") or ("make" not in c and c.get("method") not in SESSION_CALLS):
            return [], "it asks %s, which the composition tests do not" % (c.get("make") or c.get("method"))
    if lane.get("resident") or "column" in lane or lane.get("estimator") != "Session":
        return [], "it is a test of a place or of another object"
    return sorted(set(covered.tests) | set(found)), ""


def states_a_program(lane, marks):
    """Whether a test states the words of a marked function's program: one that may follow."""
    return any(c.get("function") in marks and stated_words(c) for c in lane.get("calls") or ())


def functions_of(lane):
    """The functions a test calls, by its list of calls or as its one call."""
    return [path for path in [lane.get("function")] + [c.get("function") for c in lane.get("calls") or ()] if isinstance(path, str)]


def graph_or_none(words, codes):
    """`record_graph`, [] for a record it does not read (`inherited` says why)."""
    try:
        return record_graph(words, codes)
    except Refused:
        return []


def inheritance(src, functions):
    """[(a test, whether it follows, the marked functions it calls, its programs' classes, their greatest depth, the evidence or why not)] of every
    test that calls a marked function, by name. `functions`: {path: its schema row}. Only the files that name one are read as JSON."""
    every = {path: f["composed"] for path, f in functions.items() if "composed" in f}
    if not every:
        return []
    marks = {path: mark for path, mark in every.items() if "body" not in mark}
    bodies = {path: stored_body(src, mark, functions[path]) for path, mark in every.items() if "body" in mark}
    texts = {path: path.read_text(encoding="utf-8") for path in sorted((src / "core" / "schema" / "verify_lanes.d").glob("*.json"))}

    def that_name(paths):
        """The tests of the files that call one of these functions."""
        wanted = tuple('"%s"' % p for p in paths)
        return [x for text in texts.values() if any(w in text for w in wanted) for x in json.loads(text)["lanes"]
                if any(path in paths for path in functions_of(x))]
    out = []
    for x in that_name(set(bodies)) if bodies else ():
        ran = sorted({path for path in functions_of(x) if path in bodies})
        if not set(functions_of(x)) & set(marks):   # (one that calls both kinds is judged below, and runs unless the stored body has tests of its own)
            out.append((x["lane"], False, ran, sorted(classes_of({op for path in ran for op, _ in bodies[path][0]})), max(facts(bodies[path][0])[2] for path in ran),
                        "; ".join(body_runs(path, *bodies[path]) for path in ran)))
    if not marks:
        return sorted(out, key=lambda row: row[0])
    codes, covered = lowered_codes(src), cover(src)
    named = {x["lane"]: x for x in that_name(set(marks))}
    may = {name for name, x in named.items() if states_a_program(x, marks) and not name.startswith(NAME)}
    # (the functions beside them, and the tests that run these on every column: never one that may itself be left out)
    beside = {c["function"] for name in may for c in named[name]["calls"] if c.get("function") and c["function"] not in marks}
    evidence = {}
    for x in that_name(beside) if beside else ():
        if x["lane"] in may or "column" in x or x.get("resident"):
            continue
        for path in functions_of(x):
            if path in beside:
                evidence.setdefault(path, set()).add(x["lane"])
    puts = {path: emitted(src, mark["writer"]) for path, mark in marks.items() if not takes_a_program(functions[path])}
    for name in sorted(named):
        x = named[name]
        tests_of, why = inherited(x, marks, covered, codes, {f: sorted(t) for f, t in evidence.items()}, puts)
        graphs = [graph_or_none(stated_words(c), codes) for c in x.get("calls") or () if c.get("function") in marks and stated_words(c)]
        out.append((name, not why, sorted({path for path in functions_of(x) if path in marks}),
                    sorted(classes_of({op for g in graphs for op, _ in g})), max([facts(g)[2] for g in graphs], default=0), tests_of if not why else why))
    return sorted(out, key=lambda row: row[0])

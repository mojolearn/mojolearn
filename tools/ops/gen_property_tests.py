#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GENERATED PROPERTY TESTS: for the scientific families, verify tests that state what the mathematics of a function says of its answer,
worked out here from a closed form and never from a run of the library (lane S21).

    python3 tools/ops/gen_property_tests.py                  write the tests, a file a domain, and the arms' rows; print what they cost
    python3 tools/ops/gen_property_tests.py --check          rc 1 with a line "PROPERTY <file> ..." per file that is not what this writes

WHAT IS READ     src/core/schema/property_tests.tsv, a row a test, a tab between its seven columns (# begins a comment):
  name      a word of a-z, 0-9 and "-", once; the test is identity.property.<property>.<name>
  property  a word of PROPERTIES
  function  the public function the property is of; the case calls it, and its first word is the domain
  bound     a word of BOUNDS with its numbers, "key=expression", a space between: how far rounding or truncation may take an answer
  arm       the fault arm the test must fail: the name of a row that a person wrote in tools/identity_lanes/coverage_sabotage.tsv, or
            <name>=<patch under src/> for an arm that no other test has. A ROW WITHOUT ONE IS REFUSED, and so is one whose arm or patch is not
            there: a property can hold of a wrong answer (a solver that does nothing conserves everything)
  why       which term the arm drops, and what this test then reads
  case      JSON (THE CASE, below)
WHAT IS WRITTEN  src/core/schema/verify_lanes.d/property_gen_<domain>.json   the tests; no other file of that name is kept
                 tools/identity_lanes/coverage_sabotage.tsv                  between the two marks (MARKS), a row an arm with its tests

THESE ARE TOLERANCE TESTS BESIDE THE BIT HASH. Each call that is judged is digested too, so the same bits are still required on every
column; nothing here takes the place of that.

THE PROPERTIES, what each states, and what refuses a row that could hold of a wrong answer (`PROPERTIES`):
  manufactured  the answer is the stated closed form. `law`: expressions that are 0 at every node where the closed form solves the equation;
                each is evaluated with exact derivatives (D(u, x), D2(u, x)), and a right side is an expression of them
  conserved     linear functionals of the state after the steps are what the scheme makes of those before. REFUSED unless one of them moves by
                more than its bound: a solver that does nothing keeps them all
  order         the answers at two sizes, one twice the other, are the scheme's own closed form. REFUSED unless `misses`, that form less the
                solution, falls by 2^(order +- 1/2) from one to the other, and unless the bound is under a quarter of what the finer one misses
  adjoint       <A v, w> is the stated number and <A v, w> - sum <v, A'w> is 0. REFUSED where the number is 0 within its bound
  taylor        f(x + h v) - f(x) - h <grad, v> at two steps h is the stated remainder. REFUSED unless the remainder and its slope are 0 at h = 0
                and its second derivative is not: then a gradient that is off by d leaves h d, which halving h only halves. The remainder itself is
                stated, so a forward and a rule that share a wrong derivative fail too
  sparse-dense  the answer with a sparse argument is the closed form, and less the answer without one 0. REFUSED unless one call alone is sparse
  limit         an answer is the closed form, and less the answer of the operation it must become 0
  residual      the constraint, an expression of the answer made by the session's own operations, is 0, and the answer the closed form
  recovery      numbers that made exact data are found again. REFUSED where the search starts at them

THE BOUNDS (`BOUNDS`). u is 2^-24, half the spacing of float32 at 1 (rounding64: 2^-53). None is a number that a run was fitted to.
  bits                              0: the same code on the same words
  held size                         2 u size. Every number of the test is a multiple of a power of two that float32 holds (the row says so), so
                                    nothing rounds; what is left is the spacing at the largest number
  rounding ops steps size           u (ops steps + 1) size: each of `steps` steps does `ops` operations on numbers up to `size` and does not
                                    amplify what it is given; one more for the rounding of the data
  transform points norm gain        u (14 log2(points) + 4) norm gain: a transform of 2^k points errs by at most 7 k u of the 2-norm (Higham,
                                    Accuracy and Stability, theorem 24.2), there and back; gain: what the multiplier between does to a mode
  solve n cond size growth          3 n u (1 + 2 (n^2 - n) growth) cond size: Gaussian elimination's backward error (the same book, theorem 9.5
                                    and lemma 9.6); growth 2^(n-1) at most under partial pivoting, 2 for a diagonally dominant matrix
  iteration tol cond size n         (tol + 8 n u) cond size: an iteration that stops at a relative residual of tol; cond 1 for the residual
  integrator steps rtol atol size grows   steps (atol + rtol size) grows: each step's error is held to its tolerance, and the equation makes
                                    what it is given at most `grows` times larger
  argued error                      a number that the case's "because" derives
A SUM of m numbers x_i w_i then errs by sum |w_i| (e + (m + 1) u size), e the bound of one number. A stated tolerance is the bound rounded up
to two digits.

THE CASE
  say, because  a sentence on what is run, and one on why the stated numbers are right
  let           {name: a number or an expression}
  at            {name: an expression of the indices i, j, k}: coordinates, known to every expression that is evaluated an element
  solution      {name: an expression}: a name that stands for it, whose derivatives D and D2 take
  programs      {name: {"takes": {name: shape}, "gives": an expression, "holds": {name: a list of numbers, or a matrix by rows}}}: saved
                programs; "%name" gives one. Where a shape is an expression (a program of a grid's nodes, in an order's two sizes) it is made again
                a size
  tensors       {name: {"shape", "is": a list or an expression an element, "whole": true for int32}}; "$name" gives one, "@$name" as a value
  calls         {"function", "with": its arguments, "gives": {name: which answer, or [which, its shape]}}, a node of the session;
                {"direct", "with", "arrays": {key: {"dtype", "shape", "is"}}, "states": {an output: {"is", "bound"}}}, the function itself; with
                "makes": name it is one that writes a program to its `path` (pde.method_of_lines), which "%name" then gives;
                {"reshape": "$name", "shape", "gives": name}. "=expression" in arguments is its number
  read          [{"of": "$name", "is", "shape", "bound"}]: an answer read back and stated, its bound the row's where it has none
                of taylor at the start and after each step, h among the names (0 at the start), or with "start": true at the start alone
  and the property's own words, which its function below reads.

THE COST (`cost_of`): the calls a test makes and the numbers of its arrays, as tools/ops/verify_cost_model.py counts them, printed a property; a test
of more than MOST_CALLS or MOST_NUMBERS is refused. Two sizes decide an order: no study is run.

THE COMPOSITION TESTS (lane w1473): programs drawn from a fixed number, as written and as the optimizer leaves them, in both evaluators, with their
gradients: tools/ops/program_compositions.py draws them, works their values out and names their arms. They are written by this tool too, as the
domain "composed" and in the same block of arms, and have no row: nobody plans one.

DETERMINISTIC: the order is the table's. It reads its table, the arms and the two sources the composition tests are held to, so it runs BEFORE
gen_member_schema.py, which reads what it writes. Serial: some tens of rows of a few dozen numbers, and the draws, each of which needs what the
one before it left unused."""
import argparse
import ast
import itertools
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import program_compositions  # noqa: E402  (lane w1473: the composition tests)
import verify_cost_model  # noqa: E402  (the calls and the numbers a test declares)

TABLE = "src/core/schema/property_tests.tsv"
LANES = "src/core/schema/verify_lanes.d"
PREFIX = "property_gen_"
ARMS = "tools/identity_lanes/coverage_sabotage.tsv"
MARKS = ("# BEGIN property arms, WRITTEN BY tools/ops/gen_property_tests.py; do not edit", "# END property arms")
NAME = "identity.property."
COLUMNS = ("name", "property", "function", "bound", "arm", "why", "case")
MOST_CALLS, MOST_NUMBERS = 96, 256
UNIT, WIDE = 2.0 ** -24, 2.0 ** -53


class Refused(Exception):
    """Why a row is no test."""


# ---- the expressions

class Jet:
    """A value with its first and second derivative in one variable."""
    __slots__ = ("v", "d", "e")

    def __init__(self, v, d=0.0, e=0.0):
        self.v, self.d, self.e = v, d, e

    def through(self, f, f1, f2):
        return Jet(f, f1 * self.d, f2 * self.d * self.d + f1 * self.e)


def _jets(a, b):
    return [x if isinstance(x, Jet) else Jet(x) for x in (a, b)]


def added(a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return a + b
    a, b = _jets(a, b)
    return Jet(a.v + b.v, a.d + b.d, a.e + b.e)


def times(a, b):
    if not isinstance(a, Jet) and not isinstance(b, Jet):
        return a * b
    a, b = _jets(a, b)
    return Jet(a.v * b.v, a.d * b.v + a.v * b.d, a.e * b.v + 2 * a.d * b.d + a.v * b.e)


def power(a, p):
    if isinstance(p, Jet):
        raise Refused("an exponent holds the variable of a derivative")
    if not isinstance(a, Jet):
        return a ** p

    def term(c, q):  # (0 at a base of 0 where the factor is 0)
        return 0.0 if c == 0 else c * a.v ** q
    return a.through(a.v ** p, term(p, p - 1), term(p * (p - 1), p - 2))


def _tanh(x):
    t = math.tanh(x)
    return t, 1 - t * t, -2 * t * (1 - t * t)


#: {name: x -> (the function, its first and its second derivative)}
FUNCTIONS = {
    "exp": lambda x: (math.exp(x),) * 3,
    "log": lambda x: (math.log(x), 1 / x, -1 / (x * x)),
    "sin": lambda x: (math.sin(x), math.cos(x), -math.sin(x)),
    "cos": lambda x: (math.cos(x), -math.sin(x), -math.cos(x)),
    "tanh": _tanh,
    "sqrt": lambda x: (math.sqrt(x), 0.5 / math.sqrt(x), -0.25 / math.sqrt(x) ** 3),
    "asinh": lambda x: (math.asinh(x), (1 + x * x) ** -0.5, -x * (1 + x * x) ** -1.5),
}


def parsed(text):
    try:
        return ast.parse(str(text), mode="eval").body
    except SyntaxError as error:
        raise Refused("no expression: %r (%s)" % (text, error.msg)) from None


class Words:
    """The names an expression may use: numbers, the solutions, which are expressions themselves, and the coordinates, which an element's
    indices give."""

    def __init__(self, numbers, solutions, coordinates):
        self.numbers, self.solutions, self.coordinates = dict(numbers), solutions, coordinates

    def beside(self, more):
        return Words(dict(self.numbers, **more), self.solutions, self.coordinates)

    def placed(self, place):
        """These words at the element of indices `place`."""
        here = self.beside(dict(zip("ijk", place)))
        for name, tree in self.coordinates.items():
            here = here.beside({name: evaluated(tree, here)})
        return here


def evaluated(node, words):
    """The number, or the Jet, of an expression's tree."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in words.numbers:
            return words.numbers[node.id]
        if node.id in words.solutions:
            return evaluated(words.solutions[node.id], words)
        raise Refused("no name %r is known here" % node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        x = evaluated(node.operand, words)
        return times(-1, x) if isinstance(node.op, ast.USub) else x
    if isinstance(node, ast.BinOp):
        a, b = evaluated(node.left, words), evaluated(node.right, words)
        if isinstance(node.op, ast.Add):
            return added(a, b)
        if isinstance(node.op, ast.Sub):
            return added(a, times(-1, b))
        if isinstance(node.op, ast.Mult):
            return times(a, b)
        if isinstance(node.op, ast.Div):
            return times(a, power(b, -1)) if isinstance(a, Jet) or isinstance(b, Jet) else a / b
        if isinstance(node.op, ast.Pow):
            return power(a, b)
        if isinstance(node.op, ast.FloorDiv) and isinstance(a, int) and isinstance(b, int):
            return a // b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id in ("D", "D2") and len(node.args) == 2 and isinstance(node.args[1], ast.Name):
            at = words.numbers.get(node.args[1].id)
            if at is None or isinstance(at, Jet):
                raise Refused("a derivative in %r, which is no number here" % node.args[1].id)
            got = evaluated(node.args[0], words.beside({node.args[1].id: Jet(float(at), 1.0)}))
            return 0.0 if not isinstance(got, Jet) else got.d if node.func.id == "D" else got.e
        if node.func.id in FUNCTIONS and len(node.args) == 1:
            x = evaluated(node.args[0], words)
            return x.through(*FUNCTIONS[node.func.id](x.v)) if isinstance(x, Jet) else FUNCTIONS[node.func.id](x)[0]
    raise Refused("a form no expression here has: %s" % ast.unparse(node))


def number(spec, words):
    """The number that `spec`, a number or an expression, is."""
    if type(spec) in (int, float):
        return spec
    x = evaluated(parsed(spec), words)
    if isinstance(x, Jet) or not math.isfinite(x):
        raise Refused("%r is no finite number" % spec)
    return x


def clean(x, digits=12):
    """A number as a test writes it: 0 for what cos(pi / 2) leaves, and no more digits than every machine's sine and exponential agree on, so
    that --check gives one verdict everywhere (twelve are far past float32; fifteen where a test is of float64)."""
    return 0.0 if abs(x) < 1e-15 else float("%.*g" % (digits, x))


def setting(text, words):
    """The number of an argument "=expression": a whole one where the expression is of whole numbers."""
    x = number(text[1:], words)
    return x if isinstance(x, int) else clean(x, 15)


def up(x):
    """A bound rounded up to two digits."""
    if x == 0:
        return 0
    at = math.floor(math.log10(x)) - 1
    return float("%de%d" % (math.ceil(x / 10.0 ** at - 1e-9), at))


def count(shape):
    return math.prod(shape)


# ---- the bounds

def _solve(k):
    return 3 * k["n"] * UNIT * (1 + 2 * (k["n"] ** 2 - k["n"]) * k["growth"]) * k["cond"] * k["size"]


#: {word: (its numbers, those with a default, the bound of one number, its words)}
BOUNDS = {
    "bits": ((), {}, lambda k: 0.0, "the same code on the same words: 0, to the bit"),
    "held": (("size",), {}, lambda k: 2 * UNIT * k["size"],
             "every number is a multiple of a power of two that float32 holds, so nothing rounds: the spacing at the largest, 2^-23 x {size:g}"),
    "rounding": (("ops", "steps", "size"), {}, lambda k: UNIT * (k["ops"] * k["steps"] + 1) * k["size"],
                 "{steps:g} steps of {ops:g} operations on numbers up to {size:g}, and the data's rounding: 2^-24 x ({ops:g} x {steps:g} + 1) x {size:g}"),
    "rounding64": (("ops", "steps", "size"), {}, lambda k: WIDE * (k["ops"] * k["steps"] + 1) * k["size"],
                   "{steps:g} steps of {ops:g} operations on numbers up to {size:g} in float64: 2^-53 x ({ops:g} x {steps:g} + 1) x {size:g}"),
    "transform": (("points", "norm"), {"gain": 1.0},
                  lambda k: UNIT * (14 * math.log2(k["points"]) + 4) * k["norm"] * k["gain"],
                  "a transform of {points:g} points there and back, 2^-24 x (14 log2({points:g}) + 4) of the 2-norm {norm:g}, a mode's gain at most {gain:g}"),
    "solve": (("n", "cond", "size"), {"growth": None}, _solve,
              "elimination's backward error, 3 n u (1 + 2 (n^2 - n) g) cond size at n = {n:g}, a growth of {growth:g}, the condition {cond:g}, the size {size:g}"),
    "iteration": (("tol", "size", "n"), {"cond": 1.0}, lambda k: (k["tol"] + 8 * k["n"] * UNIT) * k["cond"] * k["size"],
                  "an iteration that ends at a relative residual of {tol:g}, of the size {size:g} and the condition {cond:g}, and {n:g} numbers' rounding"),
    "integrator": (("steps", "rtol", "atol", "size"), {"grows": 1.0},
                   lambda k: k["steps"] * (k["atol"] + k["rtol"] * k["size"]) * k["grows"],
                   "at most {steps:g} steps, the error of each held to {atol:g} + {rtol:g} x {size:g} and grown at most {grows:g} times"),
    "argued": (("error",), {}, lambda k: k["error"], "{error:g}, derived above"),
}


class Bound:
    """The bound of one number: `error`, the `size` of the numbers, and its words. `keys`: what the row gave beside them."""

    def __init__(self, text, words):
        word, _, rest = str(text).strip().partition(" ")
        if word not in BOUNDS:
            raise Refused("no bound %r (%s)" % (word, ", ".join(BOUNDS)))
        needed, kept, of, said = BOUNDS[word]
        given = {}
        for part in rest.split():
            key, equals, spec = part.partition("=")
            if not equals or key in given or key not in set(needed) | set(kept) | {"size", "gsize"}:
                raise Refused("the bound %r takes %s, each once as key=expression" % (word, ", ".join(list(needed) + list(kept)) or "nothing"))
            given[key] = float(number(spec, words))
        missing = [key for key in needed if key not in given]
        if missing:
            raise Refused("the bound %r lacks %s" % (word, ", ".join(missing)))
        keys = dict(kept, **given)
        if word == "solve" and keys["growth"] is None:
            keys["growth"] = 2.0 ** (keys["n"] - 1)
        self.word, self.size = word, keys.get("size", 1.0)
        self.error, self.said = of(keys), said.format(**keys)
        #: the size of a gradient's numbers beside the answer's (taylor)
        self.slope = self.error * (keys.get("gsize", self.size) / self.size if self.size else 1.0)
        if not self.error >= 0:
            raise Refused("the bound %r is negative" % word)

    def one(self):
        return self.error

    def summed(self, weights, error=None):
        """The bound of a sum with these weights."""
        if self.word in ("bits", "held"):
            return self.error
        whole = sum(abs(w) for w in weights)
        return whole * ((self.error if error is None else error) + (len(weights) + 1) * UNIT * self.size)


# ---- the calls of a test

class Text:
    """The calls of one test. `aside`: a call that makes a program, on a second session where the test's own records (one that records takes no
    capture)."""

    def __init__(self, slug, record, digits=12):
        self.slug, self.record, self.digits, self.calls, self.made = slug, record, digits, [], 0
        self.refs = {}      # a tensor's or an answer's name -> its "$name"
        self.shapes = {}    # and its shape, where it is known
        self.data = {}      # a tensor's numbers
        self.paths = {}     # a program's name -> its file
        self.objects = {}   # and its UserObjective, once a direct call was given it

    def fresh(self, letter="z"):
        self.made += 1
        return "$%s%d" % (letter, self.made)

    def call(self, method, values=(), arrays=(), aside=False):
        name = self.fresh()
        out = {"on": 0} if aside and self.record else {}
        out["method"] = method
        if arrays:
            out["arrays"] = list(arrays)
        if values:
            out["values"] = list(values)
        self.calls.append(dict(out, **{"as": name}))
        return name

    def tensor(self, shape, numbers, grad=False, whole=False, aside=False):
        array = {"key": "x", "dtype": "I32" if whole else "F32", "shape": list(shape),
                 "data": [int(round(x)) for x in numbers] if whole else [clean(x) for x in numbers]}
        return self.call("ids" if whole else "tensor", [{"key": "requires_grad", "kind": "bool", "integer": 1}] if grad else [], [array],
                         aside)

    def full(self, shape, value, aside=False):
        return self.call("full", [{"key": "shape", "kind": "numbers", "tuple": list(shape)},
                                  {"key": "value", "kind": "float", "number": float(value)}], aside=aside)

    def unary(self, method, x, aside=False):
        return self.call(method, [{"key": "input", "ref": x}], aside=aside)

    def binary(self, method, x, y, aside=False):
        return self.call(method, [{"key": "input", "ref": x}, {"key": "other", "ref": y}], aside=aside)

    def scale(self, x, factor, aside=False):
        return self.call("scale", [{"key": "input", "ref": x}, {"key": "factor", "kind": "float", "number": clean(factor)}], aside=aside)

    def summed(self, x, weights=None, shape=None):
        """The sum of `x`, its elements weighed."""
        if weights is not None and any(w != 1 for w in weights):
            x = self.binary("mul", x, self.tensor(shape, weights))
        return self.unary("sum", x)

    def read(self, x, values, atol):
        self.calls.append({"method": "numpy", "values": [{"key": "h", "ref": x}], "digest": True,
                           "expect": [{"name": "array", "values": [clean(v, self.digits) for v in values], "atol": up(atol)}]})

    def known(self, name):
        name = str(name).removeprefix("$")
        if name not in self.refs:
            raise Refused("no tensor and no answer is named %r" % name)
        return name

    # -- an expression as operations of the session

    def operations(self, node, names, words, aside):
        """(the name, the shape) of an expression over the tensors `names` {name: (its name in the test, its shape)}; a number where it holds
        none."""
        held = {x.id for x in ast.walk(node) if isinstance(x, ast.Name)} & set(names)
        if not held:
            return evaluated(node, words)
        if isinstance(node, ast.Name):
            return names[node.id]

        def go(x):
            return self.operations(x, names, words, aside)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x, shape = go(node.operand)
            return self.scale(x, -1.0, aside), shape
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and node.func.id != "asinh":
            x, shape = go(node.args[0])
            return self.unary(node.func.id, x, aside), shape
        if isinstance(node, ast.BinOp):
            a, b = go(node.left), go(node.right)
            word = type(node.op).__name__
            if word == "MatMult" and isinstance(a, tuple) and isinstance(b, tuple) and len(a[1]) == len(b[1]) == 2 and a[1][1] == b[1][0]:
                return self.binary("matmul", a[0], b[0], aside), [a[1][0], b[1][1]]
            if word == "Pow" and b in (2, 3) and isinstance(a, tuple):
                x = self.binary("mul", a[0], a[0], aside)
                return (self.binary("mul", x, a[0], aside) if b == 3 else x), a[1]
            if word == "Mult" and not (isinstance(a, tuple) and isinstance(b, tuple)):
                x, c = (a, b) if isinstance(a, tuple) else (b, a)
                return self.scale(x[0], c, aside), x[1]
            if word == "Div" and not isinstance(b, tuple):
                return self.scale(a[0], 1.0 / b, aside), a[1]
            if word in ("Add", "Sub", "Mult", "Div"):
                shape = a[1] if isinstance(a, tuple) else b[1]
                a, b = [x if isinstance(x, tuple) else (self.full(shape, x, aside), shape) for x in (a, b)]
                if a[1] != b[1]:
                    raise Refused("%s joins the shapes %s and %s" % (ast.unparse(node), a[1], b[1]))
                return self.binary({"Add": "add", "Sub": "sub", "Mult": "mul", "Div": "div"}[word], a[0], b[0], aside), a[1]
        raise Refused("a form no program here has: %s" % ast.unparse(node))

    def program(self, name, spec, words):
        """Program `name` of a case, captured and saved."""
        names, takes = {}, []
        for word, shape in spec["takes"].items():
            shape = [int(number(e, words)) for e in shape]
            names[word] = (self.full(shape, 1.0, aside=True), shape)
            takes.append(names[word][0])
        for word, held in (spec.get("holds") or {}).items():
            shape = [len(held)] + ([len(held[0])] if isinstance(held[0], list) else [])
            names[word] = (self.tensor(shape, elements(held, shape, words), aside=True), shape)
        answer = self.operations(parsed(spec["gives"]), names, words, True)
        if not isinstance(answer, tuple):
            raise Refused("the program %r reads none of its inputs" % name)
        made = self.call("capture", [{"key": "inputs", "ref": x} for x in takes] + [{"key": "outputs", "ref": answer[0]}], aside=True)
        self.calls.append({"on": made, "method": "save", "values": [{"key": "path", "kind": "str", "text": self.path(name, sized(spec), words)}]})

    def path(self, name, of_size, words):
        """The file of program `name`, one a size where its shapes have one; an object of an earlier size is forgotten."""
        self.paths[name] = "{verify_dir}/property-%s-%s%s.prog" % (self.slug, name, "-%d" % words.numbers["n"] if of_size else "")
        self.objects.pop(name, None)
        return self.paths[name]

    def object(self, name):
        if name not in self.paths:
            raise Refused("no program is named %r" % name)
        if name not in self.objects:
            self.objects[name] = self.fresh("u")
            self.calls.append({"make": "UserObjective", "values": [{"key": "program", "kind": "str", "text": self.paths[name]}],
                               "as": self.objects[name]})
        return self.objects[name]

    # -- a case's own calls

    def argument(self, x, words, inputs):
        """An argument of a node, its tensors numbered into `inputs`."""
        if isinstance(x, dict):
            return {k: self.argument(v, words, inputs) for k, v in x.items()}
        if isinstance(x, list):
            return [self.argument(v, words, inputs) for v in x]
        if not isinstance(x, str) or not x.startswith(("$", "%", "=", "@$")):
            return x
        if x.startswith("="):
            return setting(x, words)
        if x.startswith("%"):
            if x[1:] not in self.paths:
                raise Refused("no program is named %r" % x[1:])
            return {"@make": "UserObjective", "program": self.paths[x[1:]]}
        ref = self.refs[self.known(x.removeprefix("@"))]
        if ref not in inputs:
            inputs.append(ref)
        return {"@value" if x.startswith("@") else "@input": inputs.index(ref)}

    def node(self, spec, words, more=None):
        inputs, also = [], {}
        arguments = self.argument(dict(spec["with"], **(more or {})), words, inputs)
        for name, which in spec["gives"].items():
            which, shape = which if isinstance(which, list) else (which, None)
            self.refs[name] = self.fresh("a")
            self.shapes[name] = shape
            also[self.refs[name]] = "field:outputs#%d" % which
        self.calls.append({"method": "function", "values": [
            {"key": "function", "kind": "str", "text": spec["function"]}, {"key": "arguments", "kind": "str", "text": json.dumps(arguments)}]
            + [{"key": "inputs", "ref": x} for x in inputs], "also": also})

    def direct(self, spec, words, bound):
        values = []
        for key, x in spec["with"].items():
            x = setting(x, words) if isinstance(x, str) and x.startswith("=") else x
            if isinstance(x, str) and x.startswith("%"):
                values.append({"key": key, "ref": self.object(x[1:])})
            elif isinstance(x, bool):
                values.append({"key": key, "kind": "bool", "integer": int(x)})
            elif isinstance(x, int):
                values.append({"key": key, "kind": "int", "integer": x})
            elif isinstance(x, float):
                values.append({"key": key, "kind": "float", "number": x})
            elif isinstance(x, str):
                values.append({"key": key, "kind": "str", "text": x})
            elif isinstance(x, list) and x and all(isinstance(e, str) for e in x):
                values.append({"key": key, "kind": "texts", "texts": x})
            else:
                raise Refused("%s: %s is no number and no text: a direct call's arrays stand under \"arrays\"" % (spec["direct"], key))
        arrays = []
        for key, a in spec["arrays"].items():
            shape = [int(number(e, words)) for e in a["shape"]]
            arrays.append({"key": key, "dtype": a["dtype"], "shape": shape,
                           "data": [clean(x, 15) if a["dtype"][0] == "F" else int(x) for x in elements(a["is"], shape, words)]})
        if "makes" in spec:
            values.append({"key": "path", "kind": "str", "text": self.path(spec["makes"], "n" in words.numbers, words)})
            self.calls.append({"function": spec["direct"], "values": values, "arrays": arrays})
            return
        stated = []
        for output, s in spec["states"].items():
            numbers = elements(s["is"], [] if isinstance(s["is"], list) else s["shape"], words)
            stated.append({"name": output, "values": [clean(v, self.digits) for v in numbers],
                           "atol": up((Bound(s["bound"], words) if "bound" in s else bound).one())})
        self.calls.append({"function": spec["direct"], "digest": True, "values": values, "arrays": arrays, "expect": stated})


def sized(spec):
    """Whether a program's inputs have a shape that is an expression: one program a size."""
    return any(isinstance(e, str) for shape in spec["takes"].values() for e in shape)


def elements(spec, shape, words):
    """The numbers of an array: a list (nested or not) of numbers and expressions, or one expression an element of i, j, k and the
    coordinates."""
    if isinstance(spec, list):
        flat = []
        for x in spec:
            flat += elements(x, [], words) if isinstance(x, list) else [number(x, words)]
        if shape and len(flat) != count(shape):
            raise Refused("%d numbers for the shape %s" % (len(flat), shape))
        return flat
    tree, out = parsed(spec), []
    for place in itertools.product(*map(range, shape)):
        x = evaluated(tree, words.placed(place))
        if isinstance(x, Jet) or not math.isfinite(x):
            raise Refused("%r is no finite number at %s" % (spec, place))
        out.append(x)
    return out


def words_of(case, more=None):
    """A case's words: pi, then `let` in its order."""
    trees = [{name: parsed(text) for name, text in (case.get(key) or {}).items()} for key in ("solution", "at")]
    words = Words(dict({"pi": math.pi}, **(more or {})), *trees)
    for name, spec in (case.get("let") or {}).items():
        words = words.beside({name: number(spec, words)})
    return words


# ---- the properties

def started(text, case, words, grad=()):
    """The case's programs and tensors made."""
    for name, spec in (case.get("programs") or {}).items():
        if name not in text.paths or sized(spec):
            text.program(name, spec, words)
    for name, spec in (case.get("tensors") or {}).items():
        shape = [int(number(e, words)) for e in spec["shape"]]
        text.data[name], text.shapes[name] = elements(spec["is"], shape, words), shape
        text.refs[name] = text.tensor(shape, text.data[name], name in grad, bool(spec.get("whole")))


def called(text, case, words, bound, more=()):
    """The case's calls made; `more`: {an argument: a value} a call, beside its own."""
    for k, spec in enumerate(case.get("calls") or []):
        if "direct" in spec:
            text.direct(spec, words, bound)
        elif "reshape" in spec:
            name = spec["gives"]
            text.refs[name] = text.call("reshape", [{"key": "input", "ref": text.refs[text.known(spec["reshape"])]},
                                                    {"key": "shape", "kind": "integers", "integers": list(spec["shape"])}])
            text.shapes[name] = list(spec["shape"])
        else:
            text.node(spec, words, more[k] if k < len(more) else None)


def readings(text, case, words, bound):
    """The case's readings; the numbers the last one states."""
    values = []
    for r in case.get("read") or []:
        name = text.known(r["of"])
        shape = r.get("shape") or text.shapes[name] or ([len(r["is"])] if isinstance(r["is"], list) else None)
        if shape is None:
            raise Refused("the reading of %r says no shape" % name)
        values = elements(r["is"], [int(number(e, words)) for e in shape], words)
        text.read(text.refs[name], values, (Bound(r["bound"], words) if "bound" in r else bound).one())
    return values


def manufactured(text, case, words, bound):
    for law in case["law"]:
        worst = max(abs(x) for x in elements(law, case["nodes"], words))
        if worst > 1e-9:
            raise Refused("the law %r is %g at a node: the closed form does not solve the equation" % (law, worst))
    if not case.get("solution"):
        raise Refused("no solution is stated")
    started(text, case, words)
    called(text, case, words, bound)
    if not any(readings(text, case, words, bound)):
        raise Refused("no answer is read back, or it is 0 everywhere")


def conserved(text, case, words, bound):
    started(text, case, words)
    called(text, case, words, bound)
    before, weights = {}, {}
    for f in case["functionals"]:
        name = text.known(f["before"])
        weights[f["name"]] = elements(f["weights"], text.shapes[name], words)
        before[f["name"]] = sum(w * x for w, x in zip(weights[f["name"]], text.data[name]))
    there, moved = words.beside(before), False
    for f in case["functionals"]:
        if "after" not in f:
            continue
        after, w = text.known(f["after"]), weights[f["name"]]
        # (what every step keeps to its rounding has a bound of its own beside what the integration errs in)
        becomes, error = number(f["becomes"], there), (Bound(f["bound"], words) if "bound" in f else bound).summed(w)
        moved = moved or abs(becomes - before[f["name"]]) > 2 * up(error)
        text.read(text.summed(text.refs[after], w, f.get("shape") or text.shapes[text.known(f["before"])]), [becomes], error)
    if not moved:
        raise Refused("every functional stays as it was: a solver that does nothing passes; state one that moves")


def order(text, case, words, bound):
    sizes, p = case["sizes"], case["order"]
    if len(sizes) != 2 or sizes[1] != 2 * sizes[0]:
        raise Refused("an order is read from two sizes, the second twice the first")
    misses, errors = [], []
    for n in sizes:
        here = words_of(case, {"n": n})
        own = Bound(case["bound"], here)
        misses.append(abs(number(case["misses"], here)))
        errors.append(own.one())
        started(text, case, here)
        called(text, case, here, own)
        readings(text, case, here, own)
    if not misses[1] or abs(math.log2(misses[0] / misses[1]) - p) >= 0.5:
        raise Refused("what the scheme misses, %g and %g, does not fall as the order %g says" % (misses[0], misses[1], p))
    if 4 * errors[1] > misses[1]:
        raise Refused("the bound %g hides what the finer size misses, %g" % (errors[1], misses[1]))


def adjoint(text, case, words, bound):
    started(text, case, words)
    called(text, case, words, bound)
    image, against = text.known(case["image"]), text.known(case["against"])
    left = text.summed(text.binary("mul", text.refs[image], text.refs[against]))
    error, right = bound.summed(text.data[against]), None
    value = number(case["value"], words)
    if abs(value) <= 2 * up(error):
        raise Refused("<A v, w> is 0 within its bound: two sides that are both 0 agree")
    whole = error
    for v, g in case["pairs"]:
        part = text.summed(text.binary("mul", text.refs[text.known(v)], text.refs[text.known(g)]))
        right = part if right is None else text.binary("add", right, part)
        whole = whole if bound.word == "held" else whole + bound.summed(text.data[text.known(v)])
    text.read(left, [value], error)
    text.read(text.binary("sub", left, right), [0.0], whole)


def taylor(text, case, words, bound):
    tree = parsed(case["remainder"])
    at0 = evaluated(tree, words.beside({"h": Jet(0.0, 1.0)}))
    if not isinstance(at0, Jet) or abs(at0.v) > 1e-12 or abs(at0.d) > 1e-12 or abs(at0.e) < 1e-6:
        raise Refused("the remainder %r does not begin with h^2" % case["remainder"])
    name, steps = case["of"], case["steps"]
    started(text, case, words, (name,))
    along = elements(case["along"], text.shapes[name], words)
    start = text.refs[name]
    moved = [text.tensor(text.shapes[name], [x + number(h, words) * v for x, v in zip(text.data[name], along)]) for h in steps]
    weights = elements(case["weights"], case["shape"], words) if "weights" in case else [1.0] * count(case["shape"])
    losses = []
    for k, ref in enumerate([start] + moved):  # (`read`: what holds at every one of the points, or at the first alone)
        text.refs[name] = ref
        called(text, case, words, bound)
        held = [r for r in case.get("read") or [] if k == 0 or not r.get("start")]
        readings(text, dict(case, read=held), words.beside({"h": number(steps[k - 1], words) if k else 0.0}), bound)
        losses.append(text.summed(text.refs[text.known(case["answer"])], weights, case["shape"]))
    text.calls.append({"method": "backward", "values": [{"key": "loss", "ref": losses[0]}]})
    grad = text.call("grad_tensor", [{"key": "h", "ref": start}])
    slope = text.summed(grad, along, text.shapes[name])
    if "gradient" in case:
        text.read(grad, elements(case["gradient"], text.shapes[name], words), bound.slope)
    for h, loss in zip(steps, losses[1:]):
        h = number(h, words)
        value = number(case["remainder"], words.beside({"h": h}))
        error = bound.one() if bound.word == "held" else 2 * bound.summed(weights) + abs(h) * bound.summed(along, bound.slope)
        if abs(value) <= 2 * up(error):
            raise Refused("the remainder %g at h = %g is under its bound %g" % (value, h, error))
        text.read(text.binary("sub", text.binary("sub", loss, losses[0]), text.scale(slope, h)), [value], error)


def limit(text, case, words, bound):
    started(text, case, words)
    for variant in case.get("variants") or [{}]:
        here = dict(case, read=[dict(r, **({"is": variant["is"]} if "is" in variant else {})) for r in case["read"]])
        called(text, case, words, bound, variant.get("more") or ())
        values = readings(text, here, words, bound)
        if not any(values):
            raise Refused("the answer is 0 everywhere: two calls that do nothing agree")
        one, other = (text.refs[text.known(x)] for x in case["pair"])
        text.read(text.binary("sub", one, other), [0.0] * len(values), 2 * bound.one())


def sparse_dense(text, case, words, bound):
    sparse = [any(w in json.dumps(c.get("with") or {}) for w in ("@sparse", "sparsity")) for c in case["calls"]]
    if len(sparse) != 2 or sorted(sparse) != [False, True]:
        raise Refused("one of two calls, and one alone, has a sparse argument")
    limit(text, case, words, bound)


def residual(text, case, words, bound):
    started(text, case, words)
    called(text, case, words, bound)
    names = {name: (ref, text.shapes[name]) for name, ref in text.refs.items() if text.shapes[name]}
    made = text.operations(parsed(case["residual"]), names, words, False)
    if not isinstance(made, tuple):
        raise Refused("the residual reads no answer")
    if not any(readings(text, case, words, bound)):
        raise Refused("the answer is 0 everywhere")
    text.read(made[0], [0.0] * count(made[1]), bound.one())


def recovery(text, case, words, bound):
    for name, (start, truth) in case["from"].items():
        start, truth = elements(start, [], words), elements(truth, [], words)
        if len(start) != len(truth) or max(abs(a - b) for a, b in zip(start, truth)) < 0.1 * max(map(abs, truth)):
            raise Refused("the search for %s starts at what it has to find" % name)
    started(text, case, words)
    called(text, case, words, bound)
    readings(text, case, words, bound)


#: {property: (what writes its test, what it is, in a sentence)}
PROPERTIES = {
    "manufactured": (manufactured, "a manufactured solution: the closed form solves the equation at every node, so it is the answer"),
    "conserved": (conserved, "an invariant: what the scheme does to a linear functional of the state follows from its formula"),
    "order": (order, "the order of convergence: the scheme's own closed form at two sizes, and its distance from the solution falls by the order's power"),
    "adjoint": (adjoint, "the adjoint: <A v, w> = <v, A'w> for every v and w"),
    "taylor": (taylor, "a Taylor remainder: f(x + h v) - f(x) - h <grad f, v> begins with h^2"),
    "sparse-dense": (sparse_dense, "one linear system: a matrix and the same matrix held by its entries have one answer"),
    "limit": (limit, "a limiting case: where the operation becomes another one, their answers are one"),
    "residual": (residual, "a constraint: what the answer solves, evaluated at the answer, is 0"),
    "recovery": (recovery, "recovery: data that the numbers made exactly have them for the one fit of cost 0"),
}


def cost_of(lane):
    """(the calls, the numbers of the arrays) of a test, as the cost model counts them."""
    cost = verify_cost_model.Cost(1 << 30)
    cost.calls_list(lane["lane"], lane["calls"], {}, None)
    return cost.calls, sum(n for _, _, n in cost.arrays)


def called_functions(case):
    return {c.get("function") or c.get("direct") for c in case.get("calls") or []}


def lane_of(row):
    """The test of a row {a column: its text, "case": the JSON value}."""
    case = dict(row["case"], bound=row["bound"])
    make, said = PROPERTIES[row["property"]]
    if row["function"] not in called_functions(case):
        raise Refused("the case does not call %s" % row["function"])
    record = row["property"] == "taylor"
    words = words_of(case, {"n": case["sizes"][1]} if row["property"] == "order" else None)
    bound = Bound(row["bound"], words)
    text = Text("%s-%s" % (row["property"], row["name"]), record, 15 if bound.word == "rounding64" else 12)
    make(text, case, words, bound)
    if not any(c.get("expect") for c in text.calls):
        raise Refused("it states nothing")
    at = next((k for k, c in enumerate(text.calls) if c.get("method") == "tensor" and "on" not in c), None)
    if at is None:
        at = next((k for k, c in enumerate(text.calls) if c.get("function")), None)
    if at is None:
        raise Refused("no call of it has an array that the tamper could move")
    text.calls[at] = dict(text.calls[at], tamper=True)
    arm = row["arm"].partition("=")[0]
    lane = {"lane": "%s%s.%s" % (NAME, row["property"], row["name"]), "profile": "identity",
            "note": "%s: %s Fault arm %s: %s" % (row["function"], case["say"], arm, row["why"]),
            "expect_source": "By the definition of %s. %s The bound: %s." % (said, case["because"], bound.said),
            "estimator": "Session", "construct": {"record": record}, "fit": False}
    if record:
        lane["make"] = [{"estimator": "Session", "construct": {"record": False}}]
    lane["calls"] = text.calls
    calls, numbers = cost_of(lane)
    if calls > MOST_CALLS or numbers > MOST_NUMBERS:
        raise Refused("%d calls and %d numbers: a test has at most %d and %d" % (calls, numbers, MOST_CALLS, MOST_NUMBERS))
    return lane


# ---- the table and the arms

def read_table(text):
    """([the rows], [what is wrong with a line])."""
    rows, wrong, seen = [], [], set()
    for at, line in enumerate(text.split("\n"), 1):
        if not line.strip() or line.startswith("#"):
            continue
        columns = line.split("\t")
        if len(columns) != len(COLUMNS):
            wrong.append("line %d: %d columns for %d (%s)" % (at, len(columns), len(COLUMNS), ", ".join(COLUMNS)))
            continue
        row = dict(zip(COLUMNS, columns), line=at)
        if not re.fullmatch(r"[a-z0-9-]+", row["name"]) or row["name"] in seen:
            wrong.append("line %d: the name %r is no word of a-z, 0-9 and -, or stands twice" % (at, row["name"]))
        elif row["property"] not in PROPERTIES:
            wrong.append("line %d: no property %r (%s)" % (at, row["property"], ", ".join(PROPERTIES)))
        elif not row["arm"].strip() or not row["why"].strip():
            wrong.append("line %d: %s names no fault arm, or not what it drops: a property test without one is refused" % (at, row["name"]))
        else:
            try:
                row["case"] = json.loads(row["case"])
                rows.append(row)
            except ValueError as error:
                wrong.append("line %d: the case is no JSON: %s" % (at, error))
        seen.add(row["name"])
    return rows, wrong


def without_block(text):
    start, end = text.find(MARKS[0]), text.find(MARKS[1])
    return text if start < 0 or end < 0 else text[:start] + text[end + len(MARKS[1]) + 1:]


def written_arms(text):
    """{an arm: its columns} of the rows of the arm table that are not this file's."""
    out = {}
    for line in without_block(text).split("\n"):
        columns = line.split("\t")
        if len(columns) == 6 and not line.startswith("#"):
            out.setdefault(columns[0], columns)
    return out


def arm_of(row, arms, src):
    """(the name of the row's arm in this file's block, its patch); refuses an arm that is not there or moves one column alone."""
    name, equals, patch = row["arm"].partition("=")
    if not equals:
        if name not in arms:
            raise Refused("no fault arm %r stands in %s" % (name, ARMS))
        if arms[name][3] != "cpu+gpu":
            raise Refused("the arm %r moves the column %r alone" % (name, arms[name][3]))
        name, patch = "property-" + name, arms[name][1]
    elif name in arms:
        raise Refused("the arm %r has a row of its own: name it without its patch" % name)
    if not (src / patch).is_file():
        raise Refused("the patch %r is not there" % patch)
    return name, patch


def made(table, arm_text, src):
    """({a domain: [its tests]}, [the arms' rows], [the refusals], {a property: [(calls, numbers)]})."""
    rows, wrong = read_table(table)
    arms, tests, held, cost = written_arms(arm_text), {}, {}, {}
    for row in rows:
        try:
            arm = arm_of(row, arms, src)
            lane = lane_of(row)
        except (Refused, KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as why:
            said = why if isinstance(why, Refused) else "%s: %s" % (type(why).__name__, why)
            wrong.append("line %d: %s: %s" % (row["line"], row["name"], said))
            continue
        tests.setdefault(row["function"].split(".")[0], []).append(lane)
        held.setdefault(arm, []).append((lane["lane"], row["why"]))
        cost.setdefault(row["property"], []).append(cost_of(lane))
    lines = ["\t".join((name, patch, "capi", "cpu+gpu", ",".join("core:" + test for test, _ in of),
                        " ".join("%s: %s" % (test.removeprefix(NAME), why) for test, why in of) + " WRONG or REFUSED on both columns."))
             for (name, patch), of in held.items()]
    return tests, lines, wrong, cost


def compositions(arm_text, src):
    """([the composition tests], [their arms' rows], [the refusals]) of tools/ops/program_compositions.py."""
    try:
        lanes, arms = program_compositions.tests(src)
    except program_compositions.Refused as why:
        return [], [], ["the composition tests: %s" % why]
    persons = written_arms(arm_text)
    wrong = ["the composition tests: the arm %r %s" % (name, "has a row of its own" if name in persons else "has no patch %s" % patch)
             for name, patch, *_ in arms if name in persons or not (src / patch).is_file()]
    return lanes, ["\t".join((name, patch, "capi", column, ",".join("core:" + t for t in tests), "Lane w1473: %s." % why))
                   for name, patch, column, tests, why in arms], wrong


def file_text(domain, lanes):
    """A file of verify tests: a line a member of a test, a line a call."""
    def text(value):
        return json.dumps(value, ensure_ascii=False)
    made_from = ("drawn by tools/ops/program_compositions.py" if domain == program_compositions.FILE else
                 "from the rows of `%s` in %s" % (domain, TABLE))
    out = ["{\"source\": %s," % text("GENERATED by tools/ops/gen_property_tests.py %s; do not edit. What the tests "
                                     "state and how each bound is derived: its module note." % made_from), " \"lanes\": ["]
    for k, x in enumerate(lanes):
        out.append("  {\"lane\": %s, \"profile\": %s," % (text(x["lane"]), text(x["profile"])))
        out += ["   %s: %s," % (text(key), text(x[key])) for key in x if key not in ("lane", "profile", "calls")]
        out.append(",\n".join(("   \"calls\": [" if j == 0 else "             ") + text(c) for j, c in enumerate(x["calls"]))
                   + "]}" + ("," if k + 1 < len(lanes) else ""))
    return "\n".join(out) + "\n ]}\n"


def with_rows(text, rows):
    """The arm table's text with `rows` between the two marks, at its end where it has none."""
    block = "\n".join([MARKS[0], *rows, MARKS[1]]) + "\n"
    start, end = text.find(MARKS[0]), text.find(MARKS[1])
    if start < 0 or end < 0:
        return text + ("" if text.endswith("\n") else "\n") + block
    return text[:start] + block + text[end + len(MARKS[1]) + 1:]


def main(argv=None, repo=REPO):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare the files with what would be written; writes nothing")
    args = ap.parse_args(argv)
    repo = Path(repo)
    arm_text = (repo / ARMS).read_text(encoding="utf-8")
    tests, rows, wrong, cost = made((repo / TABLE).read_text(encoding="utf-8"), arm_text, repo / "src")
    composed, composed_rows, refused = compositions(arm_text, repo / "src")
    wrong += refused
    if program_compositions.FILE in tests:
        wrong.append("the domain %r is the composition tests' own" % program_compositions.FILE)
    tests[program_compositions.FILE] = composed
    rows += composed_rows
    cost["composed"] = [cost_of(x) for x in composed] or [(0, 0)]
    for line in wrong:
        print("PROPERTY REFUSED %s %s" % (TABLE, line))
    for name, of in cost.items():
        print("gen_property_tests: %-12s %2d tests, %3d calls and %4d numbers, at most %d and %d in one" % (
            name, len(of), sum(c for c, _ in of), sum(n for _, n in of), max(c for c, _ in of), max(n for _, n in of)))
    print("gen_property_tests: %d tests of %d properties in %d domains, %d fault arms, %d refused" % (
        sum(map(len, tests.values())), len(cost), len(tests), len(rows), len(wrong)))
    if wrong:
        return 1
    files = {"%s/%s%s.json" % (LANES, PREFIX, domain): file_text(domain, lanes) for domain, lanes in tests.items()}
    files[ARMS] = with_rows(arm_text, rows)
    stale = [p for p in sorted((repo / LANES).glob(PREFIX + "*.json")) if p.relative_to(repo).as_posix() not in files]
    if args.check:
        bad = ["%s differs" % name for name, text in sorted(files.items())
               if not (repo / name).is_file() or (repo / name).read_text(encoding="utf-8") != text]
        bad += ["%s is no longer written" % p.relative_to(repo).as_posix() for p in stale]
        for line in bad:
            print("PROPERTY %s: run tools/ops/gen_property_tests.py" % line)
        return 1 if bad else 0
    for name, text in files.items():
        (repo / name).write_text(text, encoding="utf-8")
    for p in stale:
        p.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A DISTRIBUTION GIVEN BY ITS DENSITY, IN ITS ARGUMENTS (lane w1268): the methods of stats.rv_continuous, which are the functions
stats.density_*, over autograd/function_rule_state.mojo; answered by optimize/rule_rows_integrate.mojo.

THE DERIVATIVES ARE ASKED OF THE SAME FUNCTIONS over a program that answers the density's derivative (optimize/program_slopes.mojo): f the
density at loc 0 and scale 1 on [A, B], q its shape parameters (args), z = (x - loc) / scale, f' and f_q its derivatives, and
C_q(z) = the integral of f_q from A to z (density_cdf of that program), S_q(z) from z to B (density_sf):

  pdf         f(z) / scale               in z f' / scale,   in q f_q / scale,   in scale alone -pdf / scale
  logpdf      log f(z) - log scale       in z f' / f,       in q f_q / f,       in scale alone -1 / scale
  cdf, sf     F(z), 1 - F(z)             in z f, -f;        in q C_q, S_q;      their logarithms over the probability
  ppf, isf    loc + scale z, F(z) = p    dz = (dp - C_q dq) / f(z),  (S_q dq - dp) / f(z);  median p = 1/2;  interval p = (1 -+ c) / 2
  moment      E x^n                      in loc n E x^(n-1),  in scale n (E x^n - loc E x^(n-1)) / scale,  in q the moment of f_q
  mean        the moment of order 1
  var, std    scale^2 V                  in scale 2 var / scale,  in q scale^2 times the integral of (y - m)^2 f_q, m the mean of y: what m
                                         itself moves gives 0
  entropy     H + log scale              in scale; loc does not move it
  support     loc + scale A, loc + scale B
  nnlf        -sum logpdf                in x and in theta, whose entries are q, loc, scale

THE SUPPORT'S ENDS A AND B stand still (they are settings, a and b), and a point outside them has the gradient 0.
NOT SERVED: args in entropy (the logarithm of a density is no program's value), args of more than one axis, a and b as tensors, stats,
expect and fit: record moment, or nnlf and optimize.minimize, in the session. rvs draws.

CARE: once per node, output and set of shapes; the loops are over the shape parameters. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_NUMBER, JsonDoc, json_kind, json_member
from core.json_schema_value import json_number_value
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_beside
from autograd.function_rule_steps import _formula
from optimize.program_slopes import ProgramSlopes
from optimize.rule_arguments import rule_absent, rule_line, rule_numbers, rule_objective, rule_opened, rule_program_of

comptime DENSITY_RULE = 23202

comptime _FAR = 3.4e38
#: the shape parameters whose derivatives are written, each a call of its own
comptime _MOST_SHAPES = 64


def density_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    if not name.startswith("stats.density_"):
        return -1
    var word = String(name[byte=14:])
    if word == "ends" or word == "rvs" or word == "stats" or word == "expect" or word == "fit":
        return -1
    return DENSITY_RULE


def density_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if density_find(name) < 0:
        return String("")
    var word = String(name[byte=14:])
    if word == "support":
        return String(". Its rule serves loc and scale: the ends are settings")
    if word == "entropy":
        return String(". Its rule serves loc and scale: the logarithm of a density is no program's value, so args have none")
    if word == "nnlf":
        return String(". Its rule serves theta and x")
    if word == "ppf" or word == "isf":
        return String(". Its rule serves q, args, loc and scale, with args as one line of numbers")
    if word == "interval":
        return String(". Its rule serves confidence, args, loc and scale, with args as one line of numbers")
    if word == "median" or word == "mean" or word == "var" or word == "std" or word == "moment":
        return String(". Its rule serves args, loc and scale, with args as one line of numbers")
    return String(". Its rule serves x, args, loc and scale, with args as one line of numbers")


struct _Law(Movable):
    """What the rule reads of the node: the derived programs, the shape parameters, loc and scale, and the support."""
    var slopes: ProgramSlopes
    var program: String
    var shapes: Int      # how many shape parameters
    var q: Int           # them as one line that moves, -1 for none
    var loc: Int
    var scale: Int
    var low: Float64
    var high: Float64
    var ends: String     # the members a and b as the call wrote them

    def __init__(out self, program: String) raises:
        self.slopes = ProgramSlopes(program)
        self.program = program.copy()
        self.shapes = self.slopes.numbers - 1
        self.q = -1
        self.loc = -1
        self.scale = -1
        self.low = -_FAR
        self.high = _FAR
        self.ends = String("")

    def asked(self, mut s: RuleStatement, function: String, program: String, at: Int, dims: List[Int]) raises -> Int:
        """stats.density_<function> of `program` with this law's shape parameters and support, all held; `at` its array x, -1 for none."""
        var args = List[Int]()
        var members = String("\"density\": ") + rule_objective(String(""), program) + self.ends
        if at >= 0:
            args.append(s.hold(at))
            members += ", \"x\": {\"@input\": 0}"
        if self.q >= 0:
            args.append(s.hold(self.q))
            members += String(", \"args\": {\"@input\": ") + String(len(args) - 1) + "}"
        return s.p.call(String("stats.density_") + function, args, members, dims)

    def shape(self, mut s: RuleStatement, k: Int) raises -> Int:
        return s.p.narrow(self.q, 0, k, 1)


def _array(call: RuleCall, mut s: RuleStatement, doc: JsonDoc, root: Int, name: String) raises -> Int:
    """Array argument `name`: its tensor, or the numbers the call wrote; -1 for neither."""
    var given = s.arg(name)
    if given >= 0:
        return given
    var numbers = List[Float64]()
    if not rule_numbers(doc, root, name, numbers) or len(numbers) == 0:
        return -1
    return rule_line(s.p, numbers)


def _end(doc: JsonDoc, root: Int, name: String, mut number: Float64, mut members: String) raises -> Bool:
    """The support's end `name` into `number` and `members`; False: it is no number of the call."""
    if rule_absent(doc, root, name):
        return True
    var at = json_member(doc, root, name)
    if json_kind(doc, at) != JSON_NUMBER:
        return False
    number = json_number_value(doc.text[at].copy())
    members += String(", \"") + name + "\": " + doc.text[at]
    return True


def density_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The method's answer as it moves with its arguments (module note); -1: no rule for these arguments."""
    var word = String(call.name[byte=14:])
    if call.complex or call.output != 0 and word != "support" and word != "interval":
        return -1
    if word == "support":
        var ends = s.arg(String("ends"))
        if s.wants(String("ends")):
            return -1
        var doc = JsonDoc()
        var root = rule_opened(call.arguments, doc)
        if ends < 0:
            ends = _array(call, s, doc, root, String("ends"))
        if root < 0 or ends < 0 or call.output > 1:
            return -1
        var end = s.p.narrow(s.p.line(ends), 0, call.output, 1)
        var made = s.hold(s.p.line(s.answer))
        if s.arg(String("loc")) >= 0:
            made = s.along(made, s.p.line(s.arg(String("loc"))), s.constant(1.0))
        if s.arg(String("scale")) >= 0:
            made = s.along(made, s.p.line(s.arg(String("scale"))), end)
        return made
    var doc = JsonDoc()
    var root = rule_opened(call.arguments, doc)
    if root < 0:
        return -1
    var program = rule_program_of(doc, root, String("density"))
    if program.byte_length() == 0:
        return -1
    var law = _Law(program)
    if law.slopes.values != 1 or law.shapes < 0 or law.shapes > _MOST_SHAPES:
        return -1
    var low = -_FAR
    var high = _FAR
    var ends = String("")
    if not _end(doc, root, String("a"), low, ends) or not _end(doc, root, String("b"), high, ends):
        return -1
    law.low = low
    law.high = high
    law.ends = ends^
    if word == "nnlf":
        return _likelihood(call, s, law, doc, root)
    # (one number is a line of one: what a call of these answers then has at least that axis)
    var loc = _array(call, s, doc, root, String("loc"))
    var scale = _array(call, s, doc, root, String("scale"))
    law.loc = s.constant(0.0) if loc < 0 else (s.p.line(loc) if s.p.rank(loc) == 0 else loc)
    law.scale = s.constant(1.0) if scale < 0 else (s.p.line(scale) if s.p.rank(scale) == 0 else scale)
    if law.shapes > 0:
        law.q = _array(call, s, doc, root, String("args"))
        if law.q < 0 or s.p.rank(law.q) > 1 or s.p.shapes[law.q].count() != law.shapes:
            return -1
        law.q = s.p.line(law.q)
    var dims = call.out_shape.dims()
    if len(dims) == 0:
        dims.append(1)
    var known = s.hold(s.p.reshape(s.answer, dims))
    if word == "entropy":
        if s.wants(String("args")):
            return -1
        return stated_beside(s, s.along(known, law.scale, s.p.reciprocal(s.hold(law.scale))))
    if word == "moment" or word == "mean" or word == "var" or word == "std":
        return stated_beside(s, _summary(call, s, law, word, known, dims))
    if word == "ppf" or word == "isf" or word == "median" or word == "interval":
        return _quantile(call, s, law, word, known, dims, doc, root)
    var x = _array(call, s, doc, root, String("x"))
    if x < 0:
        return -1
    return stated_beside(s, _at_points(s, law, word, x, known, dims))


def _place(mut s: RuleStatement, x: Int, loc: Int, scale: Int, dims: List[Int]) raises -> Int:
    """(x - loc) / scale at every element."""
    var z = s.formula(String("(x-l)/c"), [String("x"), String("l"), String("c")], [x, loc, scale])
    return s.p.add(z, s.p.full(dims, Float32(0)))


def _inside(mut s: RuleStatement, law: _Law, z: Int, ends: Bool) raises -> Int:
    """1 where z lies within the support, with its `ends` or without them (where a distribution function already stands still)."""
    return s.hold(_formula(s.p, String("ge(z,a)*le(z,b)") if ends else String("gt(z,a)*lt(z,b)"), [String("z"), String("a"), String("b")],
                           [z, s.constant(law.low), s.constant(law.high)], List[String]())[0])


def _over(mut s: RuleStatement, text: String, inside: Int, a: Int, b: Int) raises -> Int:
    """`text` over i (the point is inside), a and b; the density's logarithm falls where it is 0."""
    return _formula(s.p, String("where(i,") + text + ",0)", [String("i"), String("a"), String("b")], [inside, a, b], List[String]())[0]


def _at_points(mut s: RuleStatement, law: _Law, word: String, x: Int, known: Int, dims: List[Int]) raises -> Int:
    var z = _place(s, x, law.loc, law.scale, dims)
    var inside = _inside(s, law, z, word == "pdf" or word == "logpdf")
    var one = s.p.full(dims, Float32(1))
    var size = s.p.mul(s.hold(law.scale), one)
    var made = known
    if word == "pdf" or word == "logpdf":
        var logs = word == "logpdf"
        if logs:
            s.loose = True  # (minus infinity outside the support, and no gradient)
        # by what the slopes are divided: the scale, or the density itself
        var under = law.asked(s, String("pdf"), law.program, z, dims) if logs else size
        made = s.along(made, z, _over(s, String("a/b"), inside, law.asked(s, String("pdf"), law.slopes.slopes(0, 0, 1), z, dims), under))
        made = s.along(made, law.scale, _over(s, String("-1/b") if logs else String("-a/b"), inside, one if logs else known, size))
        for k in range(law.shapes):  # small-loop(the shape parameters)
            var slope = law.asked(s, String("pdf"), law.slopes.slopes(0, 1 + k, 1), z, dims)
            made = s.along(made, law.shape(s, k), _over(s, String("a/b"), inside, slope, under))
        return made
    var upper = word == "sf" or word == "logsf"
    var under = one
    if word.startswith("log"):
        s.loose = True
        under = s.exp(known)
    var height = law.asked(s, String("pdf"), law.program, z, dims)
    made = s.along(made, z, _over(s, String("-a/b") if upper else String("a/b"), inside, height, under))
    for k in range(law.shapes):  # small-loop(as above)
        var slope = law.asked(s, String("sf") if upper else String("cdf"), law.slopes.slopes(0, 1 + k, 1), z, dims)
        made = s.along(made, law.shape(s, k), _over(s, String("a/b"), inside, slope, under))
    return made


def _quantile(call: RuleCall, mut s: RuleStatement, law: _Law, word: String, known: Int, dims: List[Int], doc: JsonDoc,
              root: Int) raises -> Int:
    var upper = word == "isf"
    var z = s.hold(_place(s, known, law.loc, law.scale, dims))
    var height = law.asked(s, String("pdf"), law.program, z, dims)
    var made = z
    if word != "median":
        var name = String("confidence") if word == "interval" else String("q")
        var p = _array(call, s, doc, root, name)
        if p < 0:
            return -1
        var part = 1.0
        if word == "interval":
            part = -0.5 if call.output == 0 else 0.5
        var text = String("n/f")
        made = s.along(made, p, _formula(s.p, text, [String("n"), String("f")], [s.constant(-part if upper else part), height], List[String]())[0])
    for k in range(law.shapes):  # small-loop(the shape parameters)
        var slope = law.asked(s, String("sf") if upper else String("cdf"), law.slopes.slopes(0, 1 + k, 1), z, dims)
        made = s.along(made, law.shape(s, k), s.p.div(slope if upper else s.p.scale(slope, Float32(-1)), height))
    return stated_beside(s, s.p.add(s.p.mul(made, law.scale), law.loc))


def _summary(call: RuleCall, mut s: RuleStatement, law: _Law, word: String, known: Int, dims: List[Int]) raises -> Int:
    var held = s.hold(law.scale)
    var made = known
    if word == "var" or word == "std":
        var names: List[String] = [String("v"), String("c")]
        made = s.along(made, law.scale, _formula(s.p, String("2*v/c") if word == "var" else String("v/c"), names, [known, held], List[String]())[0])
        if law.shapes == 0:
            return made
        var one: List[Int] = [1]
        var middle = law.asked(s, String("mean"), law.program, -1, List[Int]())
        var turned = s.p.reshape(s.p.scale(middle, Float32(-1)), one)
        for k in range(law.shapes):  # small-loop(the shape parameters)
            # the integral of (y - m)^2 f_q: the moment of order 2 at loc -m
            var slope = _moment(s, law, law.slopes.slopes(0, 1 + k, 1), 2, turned, s.constant(1.0), one)
            var by = _formula(s.p, String("c*c*u") if word == "var" else String("0.5*c*c*u/v"), [String("c"), String("u"), String("v")],
                              [held, slope, known], List[String]())[0]
            made = s.along(made, law.shape(s, k), by)
        return made
    var order = 1
    if word == "moment":
        order = call.whole("order", 1)
    if order == 0:
        return made
    var before = _moment(s, law, law.program, order - 1, law.loc, law.scale, dims)
    var names: List[String] = [String("m"), String("u"), String("l"), String("c"), String("n")]
    var values: List[Int] = [known, before, s.hold(law.loc), held, s.constant(Float64(order))]
    var slopes = _formula(s.p, String("n*u&n*(m-l*u)/c"), names, values, List[String]())
    made = s.along(s.along(made, law.loc, slopes[0]), law.scale, slopes[1])
    for k in range(law.shapes):  # small-loop(as above)
        made = s.along(made, law.shape(s, k), _moment(s, law, law.slopes.slopes(0, 1 + k, 1), order, law.loc, law.scale, dims))
    return made


def _moment(mut s: RuleStatement, law: _Law, program: String, order: Int, loc: Int, scale: Int, dims: List[Int]) raises -> Int:
    """stats.density_moment of `program` as a density, every array held."""
    var args: List[Int] = [s.hold(loc), s.hold(scale)]
    var members = String("\"density\": ") + rule_objective(String(""), program) + law.ends + ", \"order\": " + String(order)
    members += ", \"loc\": {\"@input\": 0}, \"scale\": {\"@input\": 1}"
    if law.q >= 0:
        args.append(s.hold(law.q))
        members += ", \"args\": {\"@input\": 2}"
    return s.p.call(String("stats.density_moment"), args, members, dims)


def _likelihood(call: RuleCall, mut s: RuleStatement, mut law: _Law, doc: JsonDoc, root: Int) raises -> Int:
    """nnlf(theta, x): the logarithms of the density at every x, as `_at_points` moves them, summed."""
    var theta = _array(call, s, doc, root, String("theta"))
    var x = _array(call, s, doc, root, String("x"))
    if theta < 0 or x < 0 or s.p.shapes[theta].count() != law.shapes + 2:
        return -1
    theta = s.p.line(theta)
    if law.shapes > 0:
        law.q = s.p.narrow(theta, 0, 0, law.shapes)
    law.loc = s.p.narrow(theta, 0, law.shapes, 1)
    law.scale = s.p.narrow(theta, 0, law.shapes + 1, 1)
    x = s.p.line(x)
    var dims = s.p.dims(x)
    var each = _at_points(s, law, String("logpdf"), x, s.p.full(dims, Float32(0)), dims)
    s.loose = False
    var total = s.total(each)
    return s.p.sub(s.hold(s.p.line(s.answer)), s.p.sub(total, s.hold(total)))

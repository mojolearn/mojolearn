# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SIMULATED PATHS AND PRICES AS FUNCTIONS OF THEIR SETTINGS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4),
over autograd/function_rule_state.mojo. With the draws fixed (one random_state) a path is a smooth function of its start, its drift, its
volatility and its horizon, and a price the mean of payoffs that are: the pathwise derivative, exact for the answer given.

  mcrisk.simulate_gbm       dS_k / S_k = dS_0 / S_0 + sum over the steps of df_j / f_j, f_j the step's factor
  mcrisk.simulate_ou        x_(k+1) = a x_k + b_k: dx_k = a^k dx_0 + sum a^(k-1-j) (da x_j + db_j), x_j the answer's own
  mcrisk.simulate_heston    the variance's recurrence step by step on the answer's own states, then the price as gbm's
  mcrisk.mc_european, mc_asian, mc_barrier   the mean payoff (and its standard error) over the paths written again; whether a path
                            has hit the barrier is constant
  mcrisk.mc_american        Longstaff and Schwartz: at each date the regression, on held numbers, says who exercises; the cash flows move
  mcrisk.monte_carlo_var    w'm + (L'w)'z, L the covariance's factor, then the k-th worst and the mean of the k worst

THE DRAWS ARE THE LIBRARY'S OWN, asked of the library: simulate_ou from 0 without a pull, with volatility 1 and steps of length 1, is
the running sum of exactly the normals every path here reads (mcrisk/streams.mojo: one stream for a path, a normal a step; Heston's
two a step are the 2 k-th and the next one); monte_carlo_var with a unit exposure, no mean and the identity answers one factor's.
Nothing here knows the generator.

A SETTING THAT IS A TENSOR ({"@value": i} in the node's arguments, a tensor of one element) is an array of the rule's under the
setting's name (autograd/function_rules.mojo `fn_rule_values`).

THE CHECK: where the formula does not give the function's own answer to 0.002 of its size, the backward is refused in words.
REFUSED in words: the barrier (the estimate jumps where a path starts to hit it), df, the confidence level, a start of 0, more than 1,024
steps of a Heston path or 512 exercise dates.

CARE: once per node, output and set of shapes; the loops are over a path's dates (Heston, American: a recurrence) and the two signs of
an antithetic pair. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE
from autograd.function_rule_parts import PATHS_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row
from autograd.function_rules_maps import _formula, _spread, _value_text

comptime PATH_NAMES: StaticString = """
mcrisk.simulate_gbm,mcrisk.simulate_ou,mcrisk.simulate_heston
mcrisk.mc_european,mcrisk.mc_asian,mcrisk.mc_barrier,mcrisk.mc_american,mcrisk.monte_carlo_var
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_HESTON = 1024
comptime _MOST_DATES = 512
comptime _MOST_FACTORS = 64


def paths_find(name: String) raises -> Int:
    var row = String("")
    return PATHS_FIRST if rule_row(PATH_NAMES, name, row) >= 0 else -1


def paths_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if paths_find(name) < 0:
        return String("")
    if name == "mcrisk.monte_carlo_var":
        return String(". Its rule serves the weights, the mean and the covariance, for at most 64 factors")
    if name == "mcrisk.mc_barrier":
        return String(". Its rule serves S, K, T, r, sigma, q and rebate; the estimate is constant in the barrier between two paths' extremes")
    return String(". Its rule serves the model's numbers (the start, the rates, the volatility, the horizon), each given as a tensor "
                  + "of one element, for a fixed random_state")


def paths_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex or s.arg(String("n_steps")) >= 0 or s.arg(String("n_paths")) >= 0 or s.arg(String("random_state")) >= 0:
        return -1
    ref name = call.name
    if name == "mcrisk.monte_carlo_var":
        return _exposed(call, s)
    if name.startswith("mcrisk.mc_"):
        return _price(call, s)
    if call.output != 0:
        return -1
    if name == "mcrisk.simulate_gbm":
        return _growth(call, s)
    return _pulled(call, s) if name == "mcrisk.simulate_ou" else _two_factors(call, s)


# ================================================================================================ steps
def _setting(call: RuleCall, mut s: RuleStatement, name: String, default: Float64) raises -> Int:
    """Setting `name` as (1, 1): the tensor it was given as, or its number."""
    var v = s.number_or(call, name, default)
    return s.p.reshape(v, [1, 1])


def _draws(call: RuleCall, mut s: RuleStatement, units: Int, steps: Int) raises -> Int:
    """(units, steps): the normals the paths of this random_state read, held."""
    var zero = s.p.full(List[Int](), Float32(0))
    var words = String("\"x0\": {\"@value\": 0}, \"kappa\": 0.0, \"theta\": 0.0, \"sigma\": 1.0, \"T\": ") + String(Float64(steps))
    words += String(", \"n_steps\": ") + String(steps) + ", \"n_paths\": " + String(units) + ", \"method\": \"euler\""
    var seed = call.at("random_state")
    if seed >= 0:
        var fine = True
        words += String(", \"random_state\": ") + _value_text(call.values[seed], fine)
    var walk = s.p.call(String("mcrisk.simulate_ou"), [zero], words, [units, steps + 1])
    var after = s.p.narrow(walk, 1, 1, steps)
    var before = s.p.narrow(walk, 1, 0, steps)
    return s.hold(s.p.sub(after, before))


def _running(mut s: RuleStatement, a: Int, axis: Int) raises -> Int:
    """The sums of a up to each place of `axis`, that place included."""
    var shape = s.p.shapes[a]
    return s.p.node(75, [a], [axis, 0, 0], List[Float32](), shape)  # (75: the session's cumsum)


def _checked(mut s: RuleStatement, made: Int, known: Int) raises:
    """Refuses where `made` is not the function's own answer `known`."""
    var a = s.p.line(made)
    var b = s.p.line(known)
    var off = s.formula(String("gt(abs(a-b),0.002*abs(b)+0.00001)"), [String("a"), String("b")], [s.hold(a), b])
    s.refuse(off, String("the simulation's formula does not give its answer in float32"))


# ================================================================================================ one-factor paths
def _growth(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var steps = call.whole("n_steps", 0)
    var paths = call.whole("n_paths", 0)
    if steps < 1 or call.out_shape.count() != paths * (steps + 1) or paths * steps > _MOST_VALUES:
        return -1
    var start = _setting(call, s, String("S0"), 0.0)
    var names: List[String] = [String("u"), String("s"), String("t"), String("n"), String("z")]
    var values: List[Int] = [_setting(call, s, String("mu"), 0.0), _setting(call, s, String("sigma"), 0.0),
                             _setting(call, s, String("T"), 1.0), s.p.full([1, 1], Float32(steps)), _draws(call, s, paths, steps)]
    var method = call.text("method", String("euler"))
    var each: Int  # the logarithm's step, and its derivative
    if method == "exact":
        each = s.formula(String("(u-0.5*s*s)*t/n+s*sqrt(t/n)*z"), names, values)
    else:
        var factor = String("1+u*t/n+s*sqrt(t/n)*z")
        if method == "milstein":
            factor += "+0.5*s*s*t/n*(z*z-1)"
        var f = s.formula(factor, names, values)
        each = s.p.div(f, s.hold(f))
    return _grown(s, s.p.reshape(s.answer, [paths, steps + 1]), start, each)


def _grown(mut s: RuleStatement, known: Int, start: Int, each: Int) raises -> Int:
    """The prices `known` (paths, steps + 1), moving with their start and with the relative step `each` (paths, steps)."""
    var part = s.p.div(start, s.hold(start))
    var moved = s.p.sub(each, s.hold(each))
    var sums = s.p.pad(_running(s, moved, 1), 1, 1, 0)
    var one = s.p.full([1, 1], Float32(1))
    var whole = s.p.add(s.p.add(one, s.p.sub(part, s.hold(part))), sums)
    return s.p.mul(known, whole)


def _pulled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var steps = call.whole("n_steps", 0)
    var paths = call.whole("n_paths", 0)
    if steps < 1 or steps > 8191 or call.out_shape.count() != paths * (steps + 1) or paths * steps > _MOST_VALUES:
        return -1
    var known = s.p.reshape(s.answer, [paths, steps + 1])
    var names: List[String] = [String("k"), String("m"), String("s"), String("t"), String("n"), String("z")]
    var values: List[Int] = [_setting(call, s, String("kappa"), 0.0), _setting(call, s, String("theta"), 0.0),
                             _setting(call, s, String("sigma"), 0.0), _setting(call, s, String("T"), 1.0),
                             s.p.full([1, 1], Float32(steps)), _draws(call, s, paths, steps)]
    var exact = call.text("method", String("euler")) == "exact"
    var kept = s.formula(String("exp(-k*t/n)") if exact else String("1-k*t/n"), names, values)
    var added: Int
    if exact:
        added = s.formula(String("A=exp(-k*t/n); m*(1-A)+s*sqrt((1-A*A)/(2*k))*z"), names, values)
    else:
        added = s.formula(String("k*m*t/n+s*sqrt(t/n)*z"), names, values)
    var before = s.p.narrow(known, 1, 0, steps)
    var push = s.p.add(s.p.mul(s.p.sub(kept, s.hold(kept)), before), s.p.sub(added, s.hold(added)))
    # a^(column - row - 1) of the held share a, 0 at and under the diagonal: what a push at one step is at a later one
    var length = steps + 1
    var row = s.p._places(length, 0)
    var column = s.p._places(length, 1)
    var text = String("P=where(lt(e,0),0,e); Q=P-2*floor(P/2); where(lt(e,0),0,where(eq(P,0),1,pow(abs(a),P))*where(lt(a,0),1-2*Q,1))")
    var share = s.hold(s.formula(text, [String("e"), String("a")], [s.p.sub(column, row), s.hold(kept)]))
    var first = s.p.narrow(share, 0, 0, 1)
    var later = s.p.narrow(share, 0, 1, steps)
    var start = _setting(call, s, String("x0"), 0.0)
    var from_start = s.p.mul(s.p.sub(start, s.hold(start)), first)
    return s.p.add(s.p.add(known, from_start), s.p.matmul(push, later))


# ================================================================================================ Heston's two factors
def _two_factors(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var steps = call.whole("n_steps", 0)
    var paths = call.whole("n_paths", 0)
    if steps < 1 or steps > _MOST_HESTON or call.out_shape.count() != 2 * paths * (steps + 1) or paths * steps > _MOST_VALUES:
        return -1
    var known = s.p.reshape(s.answer, [paths, steps + 1, 2])
    var price = s.p.reshape(s.p.narrow(known, 2, 0, 1), [paths, steps + 1])
    var level = s.p.reshape(s.p.narrow(known, 2, 1, 1), [paths, steps + 1])
    var both = s.p.reshape(_draws(call, s, paths, 2 * steps), [paths, steps, 2])
    var z1 = s.p.reshape(s.p.narrow(both, 2, 0, 1), [paths, steps])
    var z2 = s.p.reshape(s.p.narrow(both, 2, 1, 1), [paths, steps])
    var names: List[String] = [String("u"), String("k"), String("m"), String("x"), String("c"), String("t"), String("n"), String("v"),
                               String("y"), String("z")]
    var values: List[Int] = [_setting(call, s, String("mu"), 0.0), _setting(call, s, String("kappa"), 0.0),
                             _setting(call, s, String("theta"), 0.0), _setting(call, s, String("xi"), 0.0),
                             _setting(call, s, String("rho"), 0.0), _setting(call, s, String("T"), 1.0),
                             s.p.full([1, 1], Float32(steps)), s.p.narrow(level, 1, 0, steps), z1, z2]
    var milstein = call.text("method", String("euler")) == "milstein"
    # V the variance above 0, W its root, Z the variance's normal; the step of each on the answer's own states
    var head = String("V=where(gt(v,0),v,0); W=sqrt(V); Z=c*y+sqrt(1-c*c)*z; ")
    var turn = head + "k*(m-V)*t/n+x*W*sqrt(t/n)*Z"
    var grow = head + "1+u*t/n+W*sqrt(t/n)*y"
    # and their slopes in the variance they start from (0 below 0: full truncation)
    var bend = String("Z=c*y+sqrt(1-c*c)*z; where(gt(v,0),1-k*t/n+0.5*x*sqrt(t/n)*Z/sqrt(where(gt(v,0),v,1)),1)")
    var lean = String("where(gt(v,0),0.5*sqrt(t/n)*y/sqrt(where(gt(v,0),v,1)),0)")
    if milstein:
        turn += "+0.25*x*x*t/n*(Z*Z-1)"
        grow += "+0.5*V*t/n*(y*y-1)"
        lean += "+where(gt(v,0),0.5*t/n*(y*y-1),0)"
    var push = s.formula(turn, names, values)
    push = s.p.sub(push, s.hold(push))
    var factor = s.formula(grow, names, values)
    var carried = s.hold(s.formula(bend, names, values))
    var slope = s.hold(s.formula(lean, names, values))
    var start = _setting(call, s, String("v0"), 0.0)
    var moved = _spread(s.p, s.p.sub(start, s.hold(start)), [paths, 1])
    var all = List[Int]()
    all.append(moved)
    for k in range(steps):  # driver-loop: over a path's steps, each of which reads the one before it
        var share = s.p.narrow(carried, 1, k, 1)
        var kept = s.p.mul(share, moved)
        moved = s.p.add(kept, s.p.narrow(push, 1, k, 1))
        all.append(moved)
    var change = s.p.join(all, 1)  # (paths, steps + 1)
    var leaned = s.p.mul(slope, s.p.narrow(change, 1, 0, steps))
    var each = s.p.div(s.p.add(factor, leaned), s.hold(factor))
    var prices = _grown(s, price, _setting(call, s, String("S0"), 0.0), each)
    var levels = s.p.add(level, change)
    return s.p.join([s.p.reshape(prices, [paths, steps + 1, 1]), s.p.reshape(levels, [paths, steps + 1, 1])], 2)


# ================================================================================================ prices
def _price(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output > 1:
        return -1
    ref name = call.name
    var steps = 1
    if name != "mcrisk.mc_european":
        steps = call.whole("n_steps", 50)
    var paths = call.whole("n_paths", 100000)
    var paired = call.truth("antithetic", False)
    var units = paths // 2 if paired else paths
    if steps < 1 or units < 2 or paths * (steps + 1) > _MOST_VALUES:
        return -1
    var word = call.text("flag", String("c"))
    var side = s.p.full([1, 1], Float32(1) if word == "c" or word == "call" else Float32(-1))
    var start = _setting(call, s, String("S"), 0.0)
    var strike = _setting(call, s, String("K"), 0.0)
    var horizon = _setting(call, s, String("T"), 1.0)
    var rate = _setting(call, s, String("r"), 0.0)
    var names: List[String] = [String("r"), String("q"), String("s"), String("t"), String("n"), String("z")]
    var values: List[Int] = [rate, _setting(call, s, String("q"), 0.0), _setting(call, s, String("sigma"), 0.0), horizon,
                             s.p.full([1, 1], Float32(steps)), _draws(call, s, units, steps)]
    var signs = List[Int]()
    signs.append(s.formula(String("(r-q-0.5*s*s)*t/n+s*sqrt(t/n)*z"), names, values))
    if paired:
        signs.append(s.formula(String("(r-q-0.5*s*s)*t/n-s*sqrt(t/n)*z"), names, values))
    var step = s.p.join(signs, 0)  # (paths, steps), the mirrored paths after the others
    var worth: Int  # (paths, 1): each path's payoff discounted to the start
    if name == "mcrisk.mc_american":
        worth = _exercised(s, step, start, strike, rate, horizon, side)
        if worth < 0:
            return -1
    else:
        var paid = _paid(call, s, step, start, strike, side)
        if paid < 0:
            return -1
        worth = s.p.mul(paid, s.formula(String("exp(-r*t)"), names, values))
    if paired:
        var pair = s.p.add(s.p.narrow(worth, 0, 0, units), s.p.narrow(worth, 0, units, units))
        worth = s.p.scale(pair, Float32(0.5))
    var mean = s.mean(worth, [0])
    var now = -1
    if name == "mcrisk.mc_american":
        # (exercised at the start where that pays more than the mean: the price is that payoff and the error 0)
        var paid = _above(s, s.p.mul(side, s.p.sub(start, strike)))
        now = s.hold(s.p.compare(RULE_GT, paid, mean))
        mean = s.p.pick(now, paid, mean)
    var made = mean
    if call.output == 1:
        var apart = s.p.sub(worth, s.mean(worth, [0]))
        var spread = s.p.sum(s.p.mul(apart, apart), [0])
        made = s.p.sqrt(s.p.scale(spread, Float32(1.0 / (Float64(units - 1) * Float64(units)))))
        if now >= 0:
            made = s.p.pick(now, s.p.number(made, Float32(0)), made)
    _checked(s, made, s.answer)
    return made


def _above(mut s: RuleStatement, a: Int) raises -> Int:
    """a where it is above 0, else 0 (a payoff: 0 at the money)."""
    var none = s.p.number(a, Float32(0))
    return s.p.pick(s.p.compare(RULE_GT, a, none), a, none)


def _paid(call: RuleCall, mut s: RuleStatement, step: Int, start: Int, strike: Int, side: Int) raises -> Int:
    """(paths, 1): the payoff at expiry of a European, an Asian or a barrier option."""
    var steps = s.p.dim(step, 1)
    var logs = _running(s, step, 1)
    if call.name == "mcrisk.mc_asian":
        var mean: Int
        if call.text("average", String("arithmetic")) == "arithmetic":
            mean = s.p.mul(start, s.mean(s.exp(logs), [1]))
        else:
            mean = s.p.mul(start, s.exp(s.mean(logs, [1])))
        return _above(s, s.p.mul(side, s.p.sub(mean, strike)))
    var last = s.p.mul(start, s.exp(s.p.narrow(logs, 1, steps - 1, 1)))
    var paid = _above(s, s.p.mul(side, s.p.sub(last, strike)))
    if call.name == "mcrisk.mc_european":
        return paid
    if s.wants(String("barrier")):
        return -1  # (the estimate is constant in it, with a jump where a path starts to hit it)
    var level = s.hold(_setting(call, s, String("barrier"), 0.0))
    var kind = call.text("barrier_type", String(""))
    var up = kind.startswith("up")
    var ends = kind.endswith("out")
    if not (up or kind.startswith("down")) or not (ends or kind.endswith("in")):
        return -1
    var prices = s.hold(s.p.mul(start, s.exp(logs)))
    var over = RULE_GE if up else RULE_LE
    var hit = s.p.largest(s.p.compare(over, prices, level), [1])
    var at_start = s.p.compare(over, s.hold(start), level)
    hit = s.p.compare(RULE_GT, s.p.add(hit, at_start), s.p.full([1, 1], Float32(0)))
    var live = s.hold(s.p.sub(s.p.full([1, 1], Float32(1)), hit)) if ends else s.hold(hit)
    return s.p.pick(live, paid, _setting(call, s, String("rebate"), 0.0))


def _exercised(mut s: RuleStatement, step: Int, start: Int, strike: Int, rate: Int, horizon: Int, side: Int) raises -> Int:
    """(paths, 1): each path's cash flow discounted to the start, by Longstaff and Schwartz's rule (mcrisk/pricing.mojo): at each date
    before expiry the paths in the money regress what they hold on (1, x, x^2), x = S / K, and those whose payoff is above the fit take
    it. The regression reads held numbers: who exercises is constant between two decisions."""
    var steps = s.p.dim(step, 1)
    if steps < 2 or steps > _MOST_DATES:
        return -1
    var prices = s.p.mul(start, s.exp(_running(s, step, 1)))
    var names: List[String] = [String("r"), String("t"), String("n")]
    var once = s.formula(String("exp(-r*t/n)"), names, [rate, horizon, s.p.full([1, 1], Float32(steps))])
    var paid = _above(s, s.p.mul(side, s.p.sub(prices, strike)))  # (paths, steps)
    var worth = s.p.narrow(paid, 1, steps - 1, 1)
    var held_paid = s.hold(paid)
    var ratio = s.hold(s.p.div(prices, strike))
    var sums: List[String] = [String("a"), String("b"), String("c"), String("d"), String("e"), String("t"), String("u"), String("w")]
    var head = String("Z=where(ge(a,3),a,1); L=b/Z; M=c/Z; A=c-L*b; B=d-L*c; U=u-L*t; C=d-M*b; D=e-M*c; W=w-M*t; ")
    head += "F=where(ge(a,3),gt(A,0.000001*c),0); H=where(F,A,1); N=C/H; S=D-N*B; Q=W-N*U; G=where(F,gt(S,0.000001*e),0); "
    head += "X=Q/where(G,S,1); Y=(U-B*X)/H; "
    for back in range(steps - 1):  # driver-loop: over the exercise dates, each of which reads the one after it
        var k = steps - 2 - back
        worth = s.p.mul(worth, once)
        var now = s.p.narrow(held_paid, 1, k, 1)
        var none = s.p.number(now, Float32(0))
        var inside = s.p.compare(RULE_GT, now, none)
        var x = s.p.narrow(ratio, 1, k, 1)
        var square = s.p.mul(x, x)
        var rows = s.p.mul(s.p.join([s.p.full(s.p.dims(x), Float32(1)), x, square], 1), inside)  # (paths, 3)
        var turned = s.p.transpose(rows)
        var table = s.p.matmul(turned, rows)
        var right = s.p.matmul(turned, s.hold(worth))
        var given = List[Int]()
        for i in range(3):  # small-loop(the sums of x^0 .. x^2)
            given.append(s.p.narrow(s.p.narrow(table, 0, 0, 1), 1, i, 1))
        given.append(s.p.narrow(s.p.narrow(table, 0, 1, 1), 1, 2, 1))
        given.append(s.p.narrow(s.p.narrow(table, 0, 2, 1), 1, 2, 1))
        for i in range(3):  # small-loop(the sums with what the paths hold)
            given.append(s.p.narrow(right, 0, i, 1))
        # (four expressions of one table of parts, over held numbers: no call of the statement, for no gradient passes them)
        var fit = _formula(s.p, head + "G&X&Y&(t-b*Y-c*X)/Z", sums, given, List[String]())
        var line = s.p.add(s.p.add(fit[3], s.p.mul(fit[2], x)), s.p.mul(fit[1], square))
        var takes = s.p.mul(s.p.mul(inside, fit[0]), s.p.compare(RULE_GT, now, line))
        worth = s.p.pick(s.hold(takes), s.p.narrow(paid, 1, k, 1), worth)
    return s.p.mul(worth, once)


# ================================================================================================ a linear portfolio of risk factors
def _exposed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var w = s.arg(String("weights"))
    var mean = s.arg(String("mean"))
    var cov = s.arg(String("cov"))
    if w < 0 or mean < 0 or cov < 0 or call.output == 2 or call.output > 3 or s.p.rank(cov) != 2:
        return -1
    var m = s.p.dim(cov, 0)
    var n = call.whole("n_scenarios", 100000)
    if s.p.dim(cov, 1) != m or s.p.shapes[w].count() != m or s.p.shapes[mean].count() != m or m > _MOST_FACTORS or n * m > _MOST_VALUES:
        return -1
    if s.arg(String("df")) >= 0 or s.arg(String("confidence")) >= 0 or s.arg(String("n_scenarios")) >= 0:
        return -1
    var settings = String("\"n_scenarios\": ") + String(n) + ", \"return_pnl\": true"
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] == "distribution" or call.keys[k] == "df" or call.keys[k] == "random_state":
            var fine = True
            settings += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var unit = s.p.pattern(m, RULE_EQ)
    var none = s.p.full([m], Float32(0))
    var columns = List[Int]()
    for j in range(m):  # small-loop(the risk factors: at most 64)
        var one = s.p.reshape(s.p.narrow(unit, 0, j, 1), [m])
        var words = String("\"weights\": {\"@input\": 0}, \"mean\": {\"@input\": 1}, \"cov\": {\"@input\": 2}, ") + settings
        var called = s.p.call(call.name, [one, none, unit], words, List[Int]())
        columns.append(s.p.reshape(s.p.output(called, 3, [n]), [n, 1]))
    var draws = s.hold(s.p.join(columns, 1))
    var column = s.p.reshape(w, [m, 1])
    var factor = s.call(String("linalg.cholesky"), [String("a")], [cov], [m, m])  # (the upper one, R'R)
    var reach = s.p.matmul(factor, column)
    var level = s.p.matmul(s.p.reshape(mean, [1, m]), column)
    var gains = s.p.add(s.p.matmul(draws, reach), level)  # (n, 1)
    if call.output == 3:
        _checked(s, gains, s.answer)
        return gains
    # mcrisk/risk.mojo `mc_tail_count`, the same float64 statement
    var k = max(Int(Float64(n) * (1.0 - call.real("confidence", 0.99)) + 1e-9), 1)
    if k > n:
        return -1
    var ordered = s.sorted(s.p.transpose(gains))  # (1, n), ascending
    var made: Int
    if call.output == 0:
        made = s.p.scale(s.p.narrow(ordered, 1, k - 1, 1), Float32(-1))
    else:
        made = s.p.scale(s.p.sum(s.p.narrow(ordered, 1, 0, k), [1]), Float32(-1.0 / Float64(k)))
    _checked(s, made, s.answer)
    return made

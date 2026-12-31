# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PEAKS, ORDER FILTERS, RUNNING SUMS AND SPLINES AS FORMULAS OF THE SIGNAL (lane w1246, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): functions of scipy.signal that choose samples and answer what stands there. Which sample
is chosen is constant between ties; the value moves with it.

  find_peaks, peak_prominences,  a peak's height x_p; its thresholds x_p less a neighbour; its prominence x_p - max(x_l, x_r) at the bases; the
  peak_widths                    height of its width h = x_p - share * prominence, and where the line between two samples meets h:
                                 i + (h - x_i) / (x_(i + 1) - x_i) on the left, the same turned over on the right; an end at a base stands
  medfilt, medfilt2d,            each answer the sample of its window that is equal to it (equal ones share); a padded 0 takes none
  order_filter
  cusum                          between two resets the sum of x - target - k (of target - x - k below): a running sum less its value at the
                                 last place the answer was 0
  online_changepoint_detection   the recursion of Adams and MacKay itself, a column of run lengths a sample
  cspline1d_eval,                sum_j c_j B(x' - j) at the point x' = (x - x0) / dx mirrored into the samples, B the B-spline
  qspline1d_eval
  upfirdn_backward               sum of dy_t x_i over t down - i up = k: linear in each

WHAT CHOOSES A SAMPLE (find_peaks' height, threshold, distance, prominence, width and wlen, an order filter's domain, the places peaks
and bases) has no gradient and is refused by its name: signal/rules_roots.mojo `served_beside`.
THE CONVENTIONS at a tie are PyTorch's (autograd/function_rule_state.mojo THE SINGULAR POINTS): the higher of two equal bases gets half
each; a sum that is exactly 0 takes no gradient; a crossing exactly on a sample moves along the line towards the peak.
CARE: signal/rules_roots.mojo's; the loops are over a window's places and, for the change points, the samples (at most
_MOST_STEPS). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _add_at, _counting, _index
from autograd.rule_text import rule_cut, rule_row
from signal.rules_roots import given_setting, served_beside, setting
from signal.rules_signal2 import _value_text
from signal.rules_spectra import _as_lines, _axis_at, _from_lines

#: the rule's number in the family's table (signal/rule_rows_signal.mojo)
comptime FN_RULE_PICKS = 20416

#: the functions, and what a refusal says each serves (tools/ops/rule_readers.py reads the arguments from it)
comptime PICKS_SERVES: StaticString = """
signal.find_peaks|x and rel_height, for the peaks' heights, thresholds, prominences and widths
signal.peak_prominences|x, for the prominences
signal.peak_widths|x, rel_height and prominences
signal.medfilt|volume
signal.medfilt2d|input
signal.order_filter|a
signal.cusum|x, target and k
signal.online_changepoint_detection|data, lam, alpha, beta, kappa and mu, of a series of at most 256 samples
signal.cspline1d_eval|cj, newx, dx and x0
signal.qspline1d_eval|cj, newx, dx and x0
signal.upfirdn_backward|dy and x
"""

# the session's operation the kit has no method for (autograd/function_rule_state.mojo _CUMSUM)
comptime _CUMSUM = 75
#: the most places of a window, the most samples of the change points' recursion, the most numbers of a table a rule writes out
comptime _MOST_PLACES = 1024
comptime _MOST_STEPS = 256
comptime _MOST_NUMBERS = 67108864


def fn_picks_find(name: String) raises -> Int:
    """The rule of the function `name`, -1 for one without a rule here. Once per function node per session."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(PICKS_SERVES, name, row) < 0:
        return -1
    return FN_RULE_PICKS


def fn_picks_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var row = String("")
    if not name.startswith("signal.") or rule_row(PICKS_SERVES, name, row) < 0:
        return String("")
    return String(". Its rule serves ") + rule_cut(row, ord("|"))[1]


def fn_picks_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The peaks and the bases beside what is measured there: whole numbers, one a peak."""
    var line = call.out_shape.dims()
    if call.name == "signal.find_peaks" and call.output >= 4 and call.output != 8 and call.output != 9:
        outputs.append(STATED_WHOLE)
        dims.append(line.copy())
        if call.output >= 7:
            for k in range(2):  # small-loop(the two bases)
                outputs.append(STATED_WHOLE + 8 + k)
                dims.append(line.copy())
    elif call.name == "signal.peak_prominences" and call.output == 0:
        for k in range(2):  # small-loop(the two bases)
            outputs.append(STATED_WHOLE + 1 + k)
            dims.append(line.copy())


def fn_picks_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var name = String(call.name[byte=7:])
    var made = -1
    if call.complex:
        return -1
    if name == "find_peaks" or name.startswith("peak_"):
        made = _peaks(call, s, name)
    elif name == "medfilt" or name == "medfilt2d" or name == "order_filter":
        made = _ranked(call, s, name)
    elif name == "cusum":
        made = _running(call, s)
    elif name == "online_changepoint_detection":
        made = _run_lengths(call, s)
    elif name == "upfirdn_backward":
        made = _taps_back(call, s)
    else:
        made = _spline(call, s, name == "qspline1d_eval")
    return -1 if made < 0 else served_beside(s, made, PICKS_SERVES, call.name)


# ================================================================================================ peaks
def _read(mut s: RuleStatement, x: Int, places: Int) raises -> Int:
    """The samples of the line x at the whole numbers `places`, a line."""
    return _index(s.p, x, [places], [s.p.dim(places, 0)])


def _peaks(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var x = s.arg(String("x"))
    if x < 0 or s.p.rank(x) != 1:
        return -1
    var count = call.out_shape.count()
    var found = name == "find_peaks"
    # what is asked: 0 a height, 1 and 2 a threshold, 3 a prominence, 4 a width, 5 its height, 6 and 7 its ends
    var what = call.output
    if found:
        if what < 4 or what == 8 or what == 9 or what > 13:
            return -1  # (places and sizes)
        what = what - 4 if what <= 7 else what - 6
    elif name == "peak_prominences":
        if what != 0:
            return -1
        what = 3
    else:
        what += 4
    if count < 1:
        return -1
    var peaks: Int
    if found:
        peaks = s.p.line(s.others[0])
    else:
        peaks = s.hold(setting(s, call, String("peaks"), 0.0))
        if s.p.dim(peaks, 0) != count:
            return -1
    var top = _read(s, x, peaks)
    if what == 0:
        return top
    if what < 3:
        return s.p.sub(top, _read(s, x, s.p.add(peaks, s.constant(-1.0 if what == 1 else 1.0))))
    var left = -1
    var right = -1
    var rise = -1
    if found or name == "peak_prominences":
        left = s.p.line(s.others[1 if found else 0])
        right = s.p.line(s.others[2 if found else 1])
    elif given_setting(s, call, String("prominences")) or given_setting(s, call, String("left_bases")):
        rise = setting(s, call, String("prominences"), 0.0)
        left = s.hold(setting(s, call, String("left_bases"), 0.0))
        right = s.hold(setting(s, call, String("right_bases"), 0.0))
        if s.p.dim(rise, 0) != count or s.p.dim(left, 0) != count or s.p.dim(right, 0) != count:
            return -1
    else:  # (the function's own: peak_prominences at the same samples)
        var members = rule_mark(String("x"), 0) + ", \"peaks\": "
        var held: List[Int] = [s.hold(x)]
        if s.arg(String("wlen")) >= 0:
            return -1
        if s.arg(String("peaks")) < 0:
            members += _value_text(call, String("peaks"), String("[]"))
        else:  # (a tensor of whole numbers, handed on as it is)
            for k in range(len(s.array_keys)):  # small-loop(the call's arrays)
                if s.array_keys[k] == "peaks":
                    held.append(s.raw[k])
            members += String("{\"@value\": 1}")
        if call.at("wlen") >= 0:
            members += String(", \"wlen\": ") + _value_text(call, String("wlen"), String("null"))
        var line = s.p.call(String("signal.peak_prominences"), held, members, [count])
        left = s.p.values(s.p.output(line, 1, [count]), True)
        right = s.p.values(s.p.output(line, 2, [count]), True)
    if rise < 0:
        rise = s.p.sub(top, s.most_of(_read(s, x, left), _read(s, x, right)))
    if what == 3:
        return rise
    var level = s.p.sub(top, s.p.mul(rise, setting(s, call, String("rel_height"), 0.5)))
    if what == 5:
        return level
    if what == 6:
        return _crossing(s, x, peaks, left, level, 1.0)
    if what == 7:
        return _crossing(s, x, peaks, right, level, -1.0)
    return s.p.sub(_crossing(s, x, peaks, right, level, -1.0), _crossing(s, x, peaks, left, level, 1.0))


def _crossing(mut s: RuleStatement, x: Int, peaks: Int, base: Int, level: Int, inward: Float64) raises -> Int:
    """Where the signal first meets `level` on the way from the peak to its base (inward: the step back to the peak), on the line
    between that sample i and the next one inward; the base itself where the signal stays above."""
    var n = s.p.dim(x, 0)
    var count = s.p.dim(peaks, 0)
    if count > _MOST_NUMBERS // n:
        return -1
    # which sample: the one nearest to the peak, between the two, that is not above the level (held)
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var names: List[String] = [String("x"), String("h"), String("i"), String("p"), String("b"), String("w")]
    var args: List[Int] = [s.p.reshape(s.hold(x), [1, n]), s.p.reshape(s.hold(level), [count, 1]), place,
                           s.p.reshape(peaks, [count, 1]), s.p.reshape(base, [count, 1]), s.constant(inward)]
    # w i grows towards the peak; past the base there is none
    var near = s.formula(String("where(le((x-h),1e-6*(abs(x)+abs(h)))*ge(w*i,w*b)*le(w*i,w*p),w*i,w*b)"), names, args)
    var at = s.hold(s.p.scale(s.p.line(s.p.largest(near, [1])), Float32(inward)))
    var next = s.formula(String("J=i+w;where(lt(J,0),0,where(gt(J,n-1),n-1,J))"), [String("i"), String("w"), String("n")],
                         [at, s.constant(inward), s.constant(Float64(n))])
    var here = _read(s, x, at)
    var beside = _read(s, x, next)
    var by: List[String] = [String("a"), String("b"), String("h"), String("i"), String("w"), String("p")]
    return s.formula(String("D=b-a;Z=eq(D,0)+eq(i,p);where(le(a-h,1e-6*(abs(a)+abs(h)))*eq(Z,0),i+w*(h-a)/where(eq(D,0),1,D),i)"),
                     by, [here, beside, level, at, s.constant(inward), peaks])


# ================================================================================================ order filters
def _ranked(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var x = s.arg(String("a") if name == "order_filter" else (String("volume") if name == "medfilt" else String("input")))
    if x < 0 or s.p.rank(x) < 1 or call.output != 0:
        return -1
    var rank = s.p.rank(x)
    var sizes = List[Int]()
    var domain = -1
    if name == "order_filter":
        domain = s.arg(String("domain"))
        if domain < 0 or s.p.rank(domain) != rank:
            return -1
        sizes = s.p.dims(domain)
        domain = s.p.line(domain)
    else:
        sizes = call.whole_list("kernel_size")
        if s.arg(String("kernel_size")) >= 0 or len(sizes) > rank:
            return -1
        if len(sizes) == 0:
            sizes.append(3)
        while len(sizes) < rank:  # small-loop(the array's axes)
            sizes.append(sizes[0])
    var places = 1
    var wide = x
    for k in range(rank):  # small-loop(the array's axes)
        places *= sizes[k]
        wide = s.p.pad(wide, k, sizes[k] // 2, sizes[k] // 2)
    if places > _MOST_PLACES:
        return -1
    var known = s.hold(s.p.reshape(s.answer, s.p.dims(x)))
    var total = -1
    var shares = -1
    for j in range(places):  # small-loop(the window's places)
        var one = wide
        var left = j
        for back in range(rank):  # small-loop(the array's axes, the last first)
            var k = rank - 1 - back
            one = s.p.narrow(one, k, left % sizes[k], s.p.dim(x, k))
            left //= sizes[k]
        var on = s.p.compare(RULE_EQ, s.hold(one), known)
        if domain >= 0:
            var taken = s.p.reshape(s.p.sign(s.p.abs(s.p.narrow(domain, 0, j, 1))), List[Int](length=rank, fill=1))
            on = s.p.mul(on, taken)
        var part = s.p.mul(one, on)
        total = part if total < 0 else s.p.add(total, part)
        shares = on if shares < 0 else s.p.add(shares, on)
    return s.p.div(total, shares)


# ================================================================================================ running sums
def _running(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """An answer above 0 is the sum of its steps since the last 0; `on` marks where it is, `runs` counts the zeros before."""
    var x = s.arg(String("x"))
    if x < 0 or call.output > 1:
        return -1
    var dims = s.p.dims(x)
    if len(dims) == 0:
        return -1
    var axis = _axis_at(call, -1, len(dims))
    if axis < 0:
        return -1
    var line = _as_lines(s, x, axis)
    var lines = s.p.dim(line, 0)
    var n = s.p.dim(line, 1)
    var step = s.p.sub(line, setting(s, call, String("target"), 0.0))
    if call.output == 1:
        step = s.p.scale(step, Float32(-1))
    step = s.p.sub(step, setting(s, call, String("k"), 0.0))
    var known = s.hold(_as_lines(s, s.p.reshape(s.answer, dims), axis))
    var on = s.formula(String("gt(s,0)"), [String("s")], [known])
    var off = s.formula(String("1-o"), [String("o")], [on])
    var shape = s.p.shapes[step]
    var runs = s.p.node(_CUMSUM, [off], [1, 0, 0], List[Float32](), shape)
    # (what moves: the steps less their held values, so that no long sum of large ones is taken)
    var moved = s.p.sub(step, s.hold(step))
    var sums = s.p.node(_CUMSUM, [moved], [1, 0, 0], List[Float32](), shape)
    var rows = s.p.reshape(_counting(s.p, lines), [lines, 1])
    var at = s.p.add(rows, s.p.full([lines, n], Float32(0)))
    var both: List[Int] = [lines, n]
    var starts = _add_at(s.p, [lines, n + 1], [at, runs], both, s.p.mul(sums, off))
    var before = _index(s.p, starts, [at, runs], both)
    var made = s.p.add(known, s.p.mul(s.p.sub(sums, before), on))
    return _from_lines(s, made, dims, axis)


def _run_lengths(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """R by the function's own recursion (signal/changepoint.mojo `bocpd_body`): the predictive Student density of each run length, growth and
    change, each column over its sum. The density's greatest logarithm is taken off first: the column's sum takes it away again."""
    var x = s.arg(String("data"))
    if x < 0 or call.output != 0:
        return -1
    x = s.p.line(x)
    var n = s.p.dim(x, 0)
    if n < 1 or n > _MOST_STEPS:
        return -1
    var lam = setting(s, call, String("lam"), 250.0)
    var alpha = setting(s, call, String("alpha"), 0.1)
    var beta = setting(s, call, String("beta"), 0.01)
    var kappa = setting(s, call, String("kappa"), 1.0)
    var mu = setting(s, call, String("mu"), 0.0)
    var steps = _counting(s.p, n)
    var names: List[String] = [String("a"), String("r")]
    var alphas = s.formula(String("a+0.5*r"), names, [alpha, steps])
    var kappas = s.formula(String("a+r"), names, [kappa, steps])
    var gammas = s.formula(String("lgamma(a+0.5)-lgamma(a)"), [String("a")], [alphas])
    var hazard = s.p.reciprocal(lam)
    var means = mu
    var spreads = beta
    var column = s.constant(1.0)
    var columns: List[Int] = [s.p.reshape(s.p.pad(column, 0, 0, n), [n + 1, 1])]
    var by: List[String] = [String("x"), String("m"), String("k"), String("a"), String("b"), String("g")]
    for t in range(n):  # small-loop(the samples: at most _MOST_STEPS)
        var one = s.p.narrow(x, 0, t, 1)
        var a = s.p.narrow(alphas, 0, 0, t + 1)
        var k = s.p.narrow(kappas, 0, 0, t + 1)
        var g = s.p.narrow(gammas, 0, 0, t + 1)
        var args: List[Int] = [one, means, k, a, spreads, g]
        # nu = 2 a, s^2 = b (k + 1) / (a k), nu s^2 = 2 b (k + 1) / k
        var level = s.formula(String("V=2*b*(k+1)/k;Z=x-m;g-0.5*log(V)-(a+0.5)*log1p(Z*Z/V)"), by, args)
        var most = s.hold(s.p.largest(level, [0]))
        var weight = s.p.mul(column, s.exp(s.p.sub(level, most)))
        var change = s.p.mul(s.total(weight), hazard)
        var growth = s.p.mul(weight, s.p.sub(s.constant(1.0), hazard))
        column = s.p.join([change, growth], 0)
        column = s.p.div(column, s.total(column))
        var padded = s.p.pad(column, 0, 0, n - 1 - t)
        columns.append(s.p.reshape(padded, [n + 1, 1]))
        if t + 1 < n:
            var next_means = s.formula(String("(k*m+x)/(k+1)"), by, args)
            var next_spreads = s.formula(String("Z=x-m;b+0.5*k*Z*Z/(k+1)"), by, args)
            means = s.p.join([mu, next_means], 0)
            spreads = s.p.join([beta, next_spreads], 0)
    return s.p.join(columns, 1)


# ================================================================================================ splines and taps
def _spline(call: RuleCall, mut s: RuleStatement, quadratic: Bool) raises -> Int:
    var c = s.arg(String("cj"))
    var at = s.arg(String("newx"))
    if c < 0 or at < 0 or s.p.rank(c) != 1:
        return -1
    var n = s.p.dim(c, 0)
    var x = s.p.line(at)
    var names: List[String] = [String("x"), String("o"), String("d"), String("e")]
    var args: List[Int] = [x, setting(s, call, String("x0"), 0.0), setting(s, call, String("dx"), 1.0), s.constant(Float64(n - 1))]
    if n == 1:
        x = s.p.scale(s.formula(String("(x-o)/d"), names, args), Float32(0))
    else:
        # mirrored at both ends, as often as it takes
        x = s.formula(String("Y=abs((x-o)/d);P=2*e;Q=Y-P*floor(Y/P);R=where(gt(Q,e),P-Q,Q);where(gt(Y,e),R,Y)"), names, args)
    var first = s.hold(s.formula(String("floor(x-1.5)+1") if quadratic else String("floor(x)-1"), [String("x")], [x]))
    var bell = String("T=abs(x-j);U=2-T;V=1-T;where(le(U,0),0,where(lt(T,1),U*U*U/6-V*V*V/1.5,U*U*U/6))")
    if quadratic:
        bell = String("T=abs(x-j);U=1.5-T;where(le(T,0.5),0.75-T*T,where(le(U,0),0,0.5*U*U))")
    var made = -1
    for i in range(3 if quadratic else 4):  # small-loop(the splines over a point)
        var j = s.p.add(first, s.constant(Float64(i)))
        var place = s.formula(String("where(lt(j,0),0,where(gt(j,e),e,j))"), [String("j"), String("e")], [j, args[3]])
        var part = s.p.mul(_read(s, c, place), s.formula(bell, [String("x"), String("j")], [x, j]))
        made = part if made < 0 else s.p.add(made, part)
    return made


def _taps_back(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var dy = s.arg(String("dy"))
    var x = s.arg(String("x"))
    if dy < 0 or x < 0 or s.p.rank(dy) != s.p.rank(x) or s.p.rank(x) < 1:
        return -1
    var axis = _axis_at(call, -1, s.p.rank(x))
    var up = call.whole("up", 1)
    var down = call.whole("down", 1)
    var taps = call.out_shape.count()
    if axis < 0 or up < 1 or down < 1 or taps < 1:
        return -1
    var rows = _as_lines(s, dy, axis)
    var line = _as_lines(s, x, axis)
    var m = s.p.dim(rows, 1)
    var n = s.p.dim(line, 1)
    if s.p.dim(rows, 0) != s.p.dim(line, 0) or m > _MOST_NUMBERS // n:
        return -1
    var product = s.p.matmul(s.p.transpose(rows), line)
    var names: List[String] = [String("t"), String("i"), String("u"), String("d"), String("n")]
    var place = s.formula(String("K=t*d-i*u;where(ge(K,0)*lt(K,n),K,n)"), names,
                          [s.p.reshape(_counting(s.p, m), [m, 1]), s.p.reshape(_counting(s.p, n), [1, n]), s.constant(Float64(up)),
                           s.constant(Float64(down)), s.constant(Float64(taps))])
    var sums = _add_at(s.p, [taps + 1], [place], [m, n], product)
    return s.p.narrow(sums, 0, 0, taps)

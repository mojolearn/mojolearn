# SPDX-License-Identifier: Apache-2.0
"""tools/ops/located_cases.py -- a law's conformance cases at ARRAYS of loc and scale, derived from its cases at loc 0 and scale 1.

A case file (src/capi/tests/function_conformance_<lane>.json) may state

    "located": {"from": [<names of other case files>], "rows": [<entries in the form of "distributions">], "why": <text>}

`located_cases(doc, folder, problems)` then gives one case of every method of every law whose standard answers are stated: by "rows"
first (answers that stand as cases of another form already, so they are read here and become no case of their own), by the file's own
"distributions", then by those of "from" in their order (tools/ops/function_schema_file.py `expand_cases` adds the cases after the
file's own). No answer here is this library's output, and none is written by hand: each is one of those stated answers
carried over by the LOCATION-SCALE IDENTITY. With x = loc + scale z, z of the standard law (mean m, variance v, raw moments m_k):

    pdf(x) = pdf(z) / scale          logpdf(x) = logpdf(z) - log(scale)       cdf, sf, logcdf, logsf: the standard law's at z
    ppf, isf, median, interval, support, rvs = loc + scale times the standard law's (one seed draws the same uniforms)
    mean = loc + scale m             var = scale^2 v                          std = scale sqrt(v)
    skewness, kurtosis unchanged     entropy = entropy + log(scale)           E x^n = sum_k C(n, k) loc^(n - k) scale^k m_k
    expect of x^2 over the support = loc^2 + 2 loc scale m + scale^2 (v + m^2)
    a discrete law has no scale: pmf, logpmf, cdf, sf at loc + k, ppf and mean moved by loc, the rest unchanged

and one bound that holds for every law: THE MEAN OF x GIVEN lb < x <= ub LIES BETWEEN lb AND ub. `expect` is asked for it on a
narrow interval about a point of positive density (lb, ub, conditional and func at once), and answers the middle to half the width.

A law's fit is asked from starting guesses and over censored data by `_fit_cases`' two identities.

THE POINTS. loc and scale hold two elements, against one point each, so an argument read at its first element alone is wrong in
the second. A scale is a power of two, and for the methods of x loc is minus the power of two below |scale z|: then scale z, x and
x - loc are exact in float64 (Sterbenz), and the law is asked at the very z whose answer is known.

THE TOLERANCE is the stated answer's own, carried through the identity, with 2^-44 of the terms' size for the identity's roundings.

Several files may state one law at one set of shapes: their rows are read together. Shapes of ordinary size (`_tame`) are taken
before extreme ones, which the accuracy grids are for. A law and method for which no file states an answer gets no case:
tools/ops/parameter_coverage.py names it.
"""
import json
import math
from pathlib import Path

#: the two elements; loc where no point has to be exact
SCALES = (2.0, 0.5)
LOCS = (1.0, -3.0)
#: a discrete law's loc
SHIFTS = (2.0, -3.0)
SLOP = 2.0 ** -44
KEYS = {"from", "rows", "why"}
#: half the width of expect's narrow interval, of the standard law
HALF = 2.0 ** -7


def _num(value):
    """A stated answer as a float ("inf", "-inf" and "nan" are texts in a case file)."""
    return float(value)


def _word(value):
    """A float as a case file's number."""
    return value if math.isfinite(value) else "nan" if value != value else "inf" if value > 0 else "-inf"


def _error(tolerance, value):
    """What a row's tolerance allows of `value`."""
    if not math.isfinite(value):
        return 0.0
    if isinstance(tolerance, dict):
        return tolerance.get("atol", 0) + tolerance.get("rtol", 0) * abs(value)
    return float(tolerance)


def _shapes(at):
    return [x for v in at.values() for x in (v if isinstance(v, list) else [v])]


def _tame(at):
    return all(x == 0 or 0.05 <= abs(x) <= 400 for x in map(_num, _shapes(at)))


class _Law:
    """What the files state of one law at one set of shapes."""

    def __init__(self, name, at):
        self.name, self.at, self.rows, self.discrete = name, at, {}, False

    def points(self, method):
        """[(argument, answer, error)] of a method's rows."""
        out = []
        for row in self.rows.get(method, []):
            xs, answers = row[0], row[1]
            if not isinstance(xs, list):
                xs, answers = [xs], [answers]
            out += [(_num(x), _num(a), _error(row[2], _num(a))) for x, a in zip(xs, answers)]
        return out

    def plain(self, method):
        """(answer, error) of mean, var, std, median or entropy; None when nothing states it."""
        for row in self.rows.get(method, []):
            return _num(row[0]), _error(row[1], _num(row[0]))
        letter = {"mean": "m", "var": "v"}.get(method)
        for row in self.rows.get("stats", []) if letter else []:
            for c, answer in zip(row[0], row[1]):
                if c == letter:
                    return _num(answer), _error(row[2], _num(answer))
        if method == "std":
            var = self.plain("var")
            if var is not None and not var[0] <= 0:
                root = math.sqrt(var[0]) if math.isfinite(var[0]) else var[0]
                return root, var[1] / root if math.isfinite(root) else 0.0
        if method == "median" and not self.discrete:
            for q, answer, error in self.points("ppf") + self.points("isf"):
                if q == 0.5:
                    return answer, error
        return None

    def moments(self):
        """{k: (E z^k, error)} from the mean, the variance, and the moment and expect rows."""
        out = {0: (1.0, 0.0)}
        mean, var = self.plain("mean"), self.plain("var")
        if mean is not None:
            out[1] = mean
        if mean is not None and var is not None:
            (m, dm), (v, dv) = mean, var
            out[2] = (v + m * m if math.isfinite(m) else m, dv + 2 * abs(m) * dm if math.isfinite(m) else 0.0)
        for asked, answer, error in self.points("moment"):
            out.setdefault(int(asked), (answer, error))
        for row in self.rows.get("expect", []):
            k = {"{}": 1, '{"func": "square"}': 2}.get(json.dumps(row[0]))
            if k is not None:
                out.setdefault(k, (_num(row[1]), _error(row[2], _num(row[1]))))
        return out


def _strict(x, answer):
    """A point that decides something: not far out, its answer neither an end of the range nor extreme."""
    return (x == 0 or 1e-6 <= abs(x) <= 1e6) and math.isfinite(answer) and answer not in (0.0, 1.0) and 1e-9 <= abs(answer) <= 1e7


def _exact_loc(y, other):
    """loc with loc + y and (loc + y) - loc exact (module note); `other` at y = 0."""
    return -math.copysign(math.ldexp(1.0, math.frexp(y)[1] - 1), y) if y else other


def _raw(moments, order, loc, scale):
    """(E (loc + scale z)^order, its error), or None; an infinite moment is allowed as the highest one alone."""
    if any(k not in moments for k in range(order + 1)) or any(not math.isfinite(moments[k][0]) for k in range(order)):
        return None
    top = moments[order][0]
    if not math.isfinite(top):
        return top, 0.0
    terms = [math.comb(order, k) * loc ** (order - k) * scale ** k for k in range(order + 1)]
    return (math.fsum(t * moments[k][0] for k, t in enumerate(terms)),
            sum(abs(t) * (moments[k][1] + SLOP * abs(moments[k][0])) for k, t in enumerate(terms)))


def _pairs(answers):
    """([two answers], their tolerance) of [(answer, error)]."""
    return [_word(a) for a, _e in answers], max(e for _a, e in answers)


def _moved(z, error, locs=LOCS, scales=SCALES):
    """loc + scale z for the two elements."""
    return [(l + s * z, s * error + SLOP * (abs(l) + abs(s * z)) if math.isfinite(z) else 0.0) for l, s in zip(locs, scales)]


#: {method: why}: the identity, as the case says it
WHY = {"pdf": "pdf(z) / scale", "logpdf": "logpdf(z) - log(scale)", "mean": "loc + scale m", "var": "scale^2 v",
       "std": "scale sqrt(v)", "entropy": "entropy + log(scale)", "moment": "the binomial sum of loc^(n - k) scale^k E z^k",
       "stats": "loc + scale m and scale^2 v", "rvs": "loc + scale times the draw of the same uniform",
       "expect": "loc^2 + 2 loc scale m + scale^2 (v + m^2)"}


def _point_case(law, method, sharp):
    """(the argument, loc, scale, [(answer, error)]) of a method of x or q."""
    quantile = method in ("ppf", "isf")
    for x, a, e in law.points(method):
        if not math.isfinite(x) or not math.isfinite(a) or (quantile and not 0 < x < 1):
            continue
        if sharp and not (1e-6 <= x <= 1 - 1e-6 and abs(a) <= 1e7 if quantile else _strict(x, a)):
            continue
        if law.discrete:
            if quantile:
                return x, SHIFTS, None, [(l + a, e) for l in SHIFTS]
            return [l + x for l in SHIFTS], SHIFTS, None, [(a, e + SLOP * abs(a))] * 2
        if quantile:
            return x, LOCS, SCALES, _moved(a, e)
        locs = [_exact_loc(s * x, l) for s, l in zip(SCALES, LOCS)]
        if method == "pdf":
            answers = [(a / s, e / s + SLOP * abs(a / s)) for s in SCALES]
        elif method == "logpdf":
            answers = [(a - math.log(s), e + SLOP * (abs(a) + 1)) for s in SCALES]
        else:
            answers = [(a, e + SLOP * abs(a))] * 2
        return [l + s * x for l, s in zip(locs, SCALES)], locs, SCALES, answers
    return None


def _centre(law):
    """A point of the standard law with a density of ordinary size about it, or its median."""
    for x, a, _e in law.points("pdf"):
        if (x == 0 or 1e-3 <= abs(x) <= 100) and 0.01 <= a <= 100:
            return x
    median = law.plain("median")
    return median[0] if median is not None and math.isfinite(median[0]) and abs(median[0]) <= 100 else None


def _cases(law, method, F, sharp):
    """[(arrays beside the shapes, values, expectations, why)] of one method, [] when this law's rows do not answer it."""
    def moved(loc=LOCS, scale=SCALES):
        pair = [F._case_array("loc", list(SHIFTS if law.discrete else loc))]
        return pair if law.discrete else pair + [F._case_array("scale", list(scale))]

    def expects(name, answers):
        return F._case_expect(name, *_pairs(answers))

    if method in F.CASE_POINTS:
        found = _point_case(law, method, sharp)
        if found is None:
            return []
        x, locs, _scales, answers = found
        key = "k" if law.discrete and F.CASE_POINTS[method] == "x" else F.CASE_POINTS[method]
        why = "the same at loc + k" if law.discrete else WHY.get(method, "the same at z = (x - loc) / scale")
        if method in ("ppf", "isf"):
            why = "loc + k" if law.discrete else "loc + scale z"
        return [([F._case_array(key, x)], moved(locs), [], [expects("result", answers)], why)]
    if method in ("mean", "var", "std", "median", "entropy"):
        known = law.plain(method)
        if known is None or (sharp and not math.isfinite(known[0])):
            return []
        a, e = known
        if law.discrete:
            answers = [(l + a, e + SLOP * (abs(l) + abs(a))) for l in SHIFTS] if method == "mean" else [(a, e + SLOP * abs(a))] * 2
        elif method in ("mean", "median"):
            answers = _moved(a, e)
        elif method == "entropy":
            answers = [(a + math.log(s), e + SLOP * (abs(a) + 1)) for s in SCALES]
        else:
            by = [s * s if method == "var" else s for s in SCALES]
            answers = [(b * a, b * e + SLOP * abs(b * a) if math.isfinite(a) else 0.0) for b in by]
        return [([], moved(), [], [expects("result", answers)], WHY.get(method, "loc + scale z"))]
    if method == "stats":
        mean, var = law.plain("mean"), law.plain("var")
        if mean is None or var is None or (sharp and not (math.isfinite(mean[0]) and math.isfinite(var[0]))):
            return []
        by = (1.0, 1.0) if law.discrete else [s * s for s in SCALES]
        means = [(l + mean[0], mean[1] + SLOP * (3 + abs(mean[0]))) for l in SHIFTS] if law.discrete else _moved(*mean)
        finite = math.isfinite(var[0])
        return [([], moved(), [{"key": "moments", "kind": "str", "text": "mv"}],
                 [expects("mean", [(a, e if math.isfinite(a) else 0.0) for a, e in means]),
                  expects("variance", [(b * var[0], b * var[1] + SLOP * abs(b * var[0]) if finite else 0.0) for b in by])],
                 WHY[method])]
    if law.discrete:
        return []
    if method == "support":
        for low, high in [row[:2] for row in law.rows.get(method, [])]:
            return [([], moved(), [], [expects("low", _moved(_num(low), 0.0)), expects("high", _moved(_num(high), 0.0))],
                     "loc + scale times each end")]
    if method == "interval":
        for c, low, high, tolerance in sorted((row[:4] for row in law.rows.get(method, [])), key=lambda row: row[0] in (0.0, 1.0)):
            low, high = _num(low), _num(high)
            return [([F._case_array("confidence", c)], moved(), [],
                     [expects("low", _moved(low, _error(tolerance, low))), expects("high", _moved(high, _error(tolerance, high)))],
                     "loc + scale times each end")]
        upper = {q: (a, e) for q, a, e in law.points("isf")}
        for q, a, e in law.points("ppf"):
            if 1e-3 <= q <= 0.4 and q in upper and math.isfinite(a) and math.isfinite(upper[q][0]):
                # (1 - 2 q is rounded: the quantile's tail is q to 1e-15, which 1e-9 of its size covers)
                b, d = upper[q]
                return [([F._case_array("confidence", 1 - 2 * q)], moved(), [],
                         [expects("low", _moved(a, e + 1e-9 * abs(a))), expects("high", _moved(b, d + 1e-9 * abs(b)))],
                         "loc + scale ppf(q) and isf(q), q = (1 - confidence) / 2")]
    if method == "rvs":
        for seed, answer, tolerance in [row[:3] for row in law.rows.get(method, [])]:
            a = _num(answer)
            if not isinstance(seed, int) or not math.isfinite(a):
                continue
            known = _moved(a, _error(tolerance, a), LOCS[:1], SCALES[:1])
            return [([], [F._case_array("loc", [LOCS[0]]), F._case_array("scale", [SCALES[0]])],
                     [{"key": "size", "kind": "numbers", "tuple": [1]}, {"key": "random_state", "kind": "int", "integer": seed}],
                     [expects("result", known)], WHY[method])]
    if method == "moment":
        moments, best = law.moments(), None
        for order in (1, 2, 3):
            answers = [_raw(moments, order, l, s) for l, s in zip(LOCS, SCALES)]
            if None in answers:
                break
            best = (order, answers)
        if best is not None:
            return [([F._case_array("order", float(best[0]))], moved(), [], [expects("result", best[1])], WHY[method])]
    if method == "expect":
        moments = law.moments()
        square = [_raw(moments, 2, l, s) for l, s in zip(LOCS, SCALES)]
        if None not in square and not any(a != a for a, _e in square):
            return [([], moved(), [{"key": "func", "kind": "str", "text": "square"}], [expects("result", square)], WHY[method])]
    if method == WITHIN:
        centre = _centre(law)
        if centre is not None:
            ends = [F._case_array(key, [l + s * (centre + side * HALF) for l, s in zip(LOCS, SCALES)])
                    for key, side in (("lb", -1), ("ub", 1))]
            return [(ends, moved(), [{"key": "func", "kind": "str", "text": "identity"},
                                     {"key": "conditional", "kind": "bool", "integer": 1}],
                     [expects("result", _moved(centre, HALF))],
                     "a mean given lb < x <= ub lies between them: the middle, to half the width")]
    return []


#: expect on the narrow interval, a case of its own (another law's shapes may state what it needs)
WITHIN = "expect within"
#: every method, in the order the cases stand
METHODS = ("pdf", "logpdf", "pmf", "logpmf", "cdf", "logcdf", "sf", "logsf", "ppf", "isf", "mean", "var", "std", "median", "support",
           "interval", "stats", "moment", "entropy", "expect", WITHIN, "rvs")


#: the censored fit: the value both of its rows end at, and the scale it holds
CENSORED_AT, CENSORED_SCALE = 3.0, 2.0


def _fit_cases(laws, F):
    """[(data array, values, expectations, why)]: a law's fits that take what no stated fit takes.
    GUESSES: a stated fit again from starting guesses, each shape parameter's, loc's and scale's. A guess says where the search for a
    maximum (or for the root of the moments' equations) begins, never what is fitted, so the estimate is the stated one: a held
    parameter's guess is its held value, a free scale or shape starts a quarter above its estimate, a free loc beside it.
    CENSORED: two values of which one is known to lie below c and the other above it, the rows (-inf, c) and (c, inf). Their
    likelihood F (1 - F), F the distribution function at c, is largest where F = 1/2: c is the median. With the shape parameters
    and the scale held, loc is c less scale times the standard law's stated median, for every law; with loc held in place of the
    scale (asked of the laws no stated fit holds loc for), the scale is c - loc over that median."""
    out = []
    rows = [row for law in laws for row in law.rows.get("fit", []) if isinstance(row[2], dict)]
    if rows:
        data, held, answer, tolerance = min(rows, key=lambda row: not {"floc", "fscale"} & set(row[1]))[:4]
        shapes = [k for k in answer if k not in ("loc", "scale")]
        fixed = {k for i, k in enumerate(shapes) if "f%d" % i in held} | {k for k in ("loc", "scale") if "f" + k in held}
        guesses = {}
        for k, v in answer.items():
            v = float(v)
            guesses[k] = v if k in fixed else v + float(answer["scale"]) / 64 if k == "loc" else 1.25 * v if v else 0.125
        values = {k: v for k, v in held.items() if k not in guesses}
        out.append((F._case_array("data", data), [F._case_word(k, v) for k, v in dict(values, **guesses).items()],
                    [F._case_expect(k, v, tolerance) for k, v in answer.items()],
                    "a stated fit from starting guesses, which change where its search begins and not what it finds"))
    medians = [(law, law.plain("median")) for law in laws if not law.discrete]
    medians = [(law, known) for law, known in medians if known is not None and math.isfinite(known[0])]
    for law, (m, e) in medians[:1]:
        c, s = CENSORED_AT, 1.0 if law.name == "vonmises" else CENSORED_SCALE  # (angles in radians: no other scale is taken)
        at = {k: float(v) for k, v in law.at.items()}
        values = dict({"f%d" % i: v for i, v in enumerate(at.values())}, fscale=s, loc=c - s * m + s / 64, censored=True)
        expect = dict(at, loc=c - s * m, scale=s)
        out.append((F._call_array("data", [["-inf", c], [c, "inf"]]), [F._case_word(k, v) for k, v in values.items()],
                    [F._case_expect(k, v, 1e-3 + s * e if k == "loc" else 0) for k, v in expect.items()],
                    "one value below 3 and one above it: F (1 - F) is largest at the median, so loc = 3 - scale median"))
    if not any("floc" in row[1] for row in rows):
        # no stated fit holds loc: the same likelihood with loc held and the scale free, where the median is not at loc
        for law, (m, e) in [known for known in medians if abs(known[1][0]) >= 0.05][:1]:
            loc, s = 1.0, CENSORED_SCALE
            c = loc + s * m
            at = {k: float(v) for k, v in law.at.items()}
            values = dict({"f%d" % i: v for i, v in enumerate(at.values())}, floc=loc, scale=1.25 * s, censored=True)
            out.append((F._call_array("data", [["-inf", c], [c, "inf"]]), [F._case_word(k, v) for k, v in values.items()],
                        [F._case_expect(k, v, 1e-3 + s * e / abs(m) if k == "scale" else 0) for k, v in dict(at, loc=loc, scale=s).items()],
                        "one value below c and one above it, loc held: c is the median, so scale = (c - loc) / the standard median"))
    return out


def _laws(docs, F):
    """{name: [_Law]}: the rows of every file at loc 0 and scale 1, a law's tame shapes first."""
    found = {}
    for doc in docs:
        for d in doc.get("distributions") or []:
            at = d.get("at") or {}
            if "loc" in at or "scale" in at:
                continue
            law = found.setdefault((d["name"], json.dumps(at, sort_keys=True)), _Law(d["name"], at))
            listed = [(method, rows) for method, rows in d.items() if method not in ("name", "at", "why", "grid")]
            if "grid" in d:
                law.discrete = law.discrete or "k" in d["grid"]
                listed += [(method, [row]) for method, row in F.grid_rows(d, doc.get("grid") or {})]
            for method, rows in listed:
                law.rows.setdefault(method, []).extend(rows)
    by_name = {}
    for law in found.values():
        by_name.setdefault(law.name, []).append(law)
    return {name: sorted(laws, key=lambda law: not _tame(law.at)) for name, laws in by_name.items()}


def located_cases(doc, folder, problems):
    """The cases of a file's "located" (module note); what is wrong is appended to `problems`."""
    import function_schema_file as F
    said = doc["located"]
    if not isinstance(said, dict) or not set(said) <= KEYS or not isinstance(said.get("from"), list) \
            or not isinstance(said.get("why"), str) or not isinstance(said.get("rows", []), list):
        problems.append("located is {\"from\": [case files], \"rows\": [distributions entries], \"why\": text}")
        return []
    docs = [{"distributions": said.get("rows", [])}, doc]
    for name in said["from"]:
        path = Path(folder) / str(name)
        if not path.is_file():
            problems.append("located: there is no case file %s" % name)
            continue
        docs.append(json.loads(path.read_text(encoding="utf-8")))
    cases = []
    for name, laws in sorted(_laws(docs, F).items()):
        discrete = any(law.discrete for law in laws)
        for method in METHODS:
            if (method in ("pmf", "logpmf")) != discrete and method in ("pmf", "logpmf", "pdf", "logpdf"):
                continue
            # a row that decides something, of any shapes; else any row at all
            law, made = next(((law, made) for sharp in (True, False) for law in laws
                              for made in [_cases(law, method, F, sharp)] if made), (None, []))
            for first, moved, values, expect, why in made:
                at = json.dumps(law.at, sort_keys=True) if law.at else "no shapes"
                cases.append({"function": "stats.%s.%s" % (name, method.split()[0]),
                              "fixture": "%s: %s, from the standard law's stated answers at %s (%s)" % (
                                  said["why"], why, at, "tools/ops/located_cases.py"),
                              "values": values, "arrays": first + [F._case_array(k, v) for k, v in law.at.items()] + moved,
                              "expect": expect, "refusal": None})
        for data, values, expect, why in _fit_cases(laws, F):
            cases.append({"function": "stats.%s.fit" % name, "fixture": "%s (tools/ops/located_cases.py)" % why, "values": values,
                          "arrays": [data], "expect": expect, "refusal": None})
    return cases

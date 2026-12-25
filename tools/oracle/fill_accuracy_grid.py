#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fill the reference answers of lane w831's accuracy grid from references independent of this library (lane w832).

    python -I tools/oracle/fill_accuracy_grid.py --write [--workers 4]     compute what is missing, rewrite the case files
    python -I tools/oracle/fill_accuracy_grid.py --check                   recompute every filled answer and compare

The five case files (src/capi/tests/function_conformance_w831_{laws,laws_discrete,special,interp_signal}.json and
function_conformance_w834.json; every function row of the five has a form in agrid_special.py since lane w832d) hold
answers that are the text 'FILL scipy' or 'FILL mpmath' (~/mojolearn-evidence/r35-fails/w831-oracle-requests.json says
how a row is read as a call). This tool puts numbers in their place and nothing else: the JSON's formatting is kept,
only the 'FILL ..' texts (and, where SciPy itself misses a row's tolerance, that row's "why") are replaced.

WHERE AN ANSWER COMES FROM
  'FILL scipy'   SciPy's own number, the call as the request file states it, its warnings recorded. Where the law is
                 also in this tool's table, the mpmath value is formed too: a SciPy value that misses the row's
                 tolerance against it is reported 'SciPy inaccurate here' and the answer is mpmath's (we follow a
                 reference's meaning, never its defects); the row's "why" says so.
  'FILL mpmath'  the definition: agrid_laws.py (the continuous laws, each with its docstring's line), agrid_discrete.py,
                 agrid_special.py. Every value is worked twice, at mp.dps 50 and at 80 with every integral's split
                 doubled, from the binary64 arguments exactly; the two must agree to 1e-16 (of the law's width for a
                 mean, of 1 for a skewness, kurtosis or entropy, which pass through 0) or the answer stays 'FILL' and
                 the report lists both workings. Closed forms are worked at rising precision inside each working
                 (agrid_core.stable), so a difference of near numbers cannot agree with itself by accident. At
                 extreme parameters (a shape of 1e6, an order of 1e6, n = 1e6) the forms are agrid_forms.py's:
                 expansions and fixed rules with a stated error bound, in place of a quadrature of the density a
                 value (lane w832c: those were the units over the time limit).
  the words      above float64's range "inf" / "-inf"; below it 0.0; a moment that does not exist "nan", or the
                 infinity of the side that alone diverges (core/contin_moments.mojo's rule), from each law's `tails`.

WHAT IS NEVER FILLED, ONLY REPORTED (~/mojolearn-evidence/r35-fails/w831-oracle-report.tsv)
  - two workings that differ; a value over the time limit; a form this tool does not have;
  - DEFINITION SUSPECT: an mpmath answer no point of which is within 1e-4 of SciPy's finite value. That is how a
    mistake in this tool's own table would look, so it is shown to a reader first; `--accept REGEX` (on
    'row id::method') fills it once the reader has held the table's row against SciPy's documentation. The rows a
    reader HAS held (lane w832d: the 95 of fill run 5, each against SciPy's documentation and source) are in
    agrid_accepted.py with one line of proof each, the closed form or the limit SciPy's number misses; they are
    filled without a flag and the report carries the proof;
  - a quantile of a discrete law whose q sits on a step of the cdf to 1e-12 (the answer would turn on a last place);

PARALLEL (hard rule): the rows' points are independent units (one x of a law: its six methods together; one q; one
law's moments; one point of a function row). They run on worker processes (`run_pool`), min(os.cpu_count(),
--workers) of them, the cheap units first (`unit_weight`); a unit's cost is bounded by construction (finite
integration windows found by a capped walk, capped precision, closed moments where a law has them: agrid_core.py's
note) and, behind that, by a time limit that HOLDS (--time-limit, 300 s): an alarm inside the worker ends the unit
where the interpreter still runs, and a unit that has not answered 20 s after its limit is killed WITH ITS PROCESS by
the parent, reported 'over the time limit', and a new process takes the worker's place (a long call inside the
integer arithmetic never comes back to the alarm; the alarm's exception is not an Exception, so no `except Exception`
of a form can swallow it: before lane w832b one such did, and three units ran one to two hours). Each unit is cached
by its content (~/mojolearn-evidence/r35-fails/w831-oracle-cache/results.jsonl, appended as each unit ends), so a
rerun computes only what is missing, what carried a problem (--keep-reported leaves those as they are) and what a
form's revision names (FORM_REV: one law or function whose mathematics changed; CACHE_REV only when everything must
go). SciPy 1.18.1, mpmath 1.3.0, numpy.

The tool test (tools/tests/test_fill_accuracy_grid.py) runs three rows in-process. Lanes do not run this tool."""
import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import signal
import sys
import time
import warnings
from fractions import Fraction
from multiprocessing.connection import wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the script's directory off the path

from agrid_accepted import ACCEPTED  # noqa: E402  (no mpmath in it: the parent process reads it to decide)

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path.home() / "mojolearn-evidence" / "r35-fails"
FILES = ["src/capi/tests/function_conformance_w831_%s.json" % stem
         for stem in ("laws", "laws_discrete", "special", "interp_signal")] + [
             "src/capi/tests/function_conformance_w834.json"]  # lane w834's grid: the same two forms in one file
CACHE_REV = 2  # 2: finite integration windows, closed raw moments (a unit that timed out at 1 is computed again)
#: The revision of ONE form ('kind:name') whose mathematics changed: its units are computed again, every other cached
#: unit keeps its key. Lane w832b: beta, betaprime and f take the incomplete beta function on the side whose
#: argument is below 1/2 (an argument that was 1 to the working precision answered 1 in both workings);
#: powerlognorm and powernorm take log(1 - Phi) on z's own side (the same failure).
#: Lane w832d: landau is SciPy's code, the stable law S1(1, 1), not its docstring's integral in x (every answer of
#: the row moves); jf_skew_t's tails take the incomplete beta function on the side whose argument is below 1/2 (the
#: same failure as beta's: a tail of 0.875 answered 1).
FORM_REV = {"law:beta": 1, "law:betaprime": 1, "law:f": 1, "law:powerlognorm": 1, "law:powernorm": 1,
            "law:landau": 1, "law:jf_skew_t": 1,
            # lanes w866 and w869 (2026-12-25), the forms the first run against the product showed wrong: Student's
            # excess kurtosis is +inf where the fourth moment diverges over a variance that exists (Law fourth_inf);
            # pbvv is V(-v - 1/2, x); ndtri_exp far below 0; betaincinv's root between 0 and 1; cubic_spline by the
            # exact rationals
            "law:t": 1, "call:special.pbvv": 1, "call:special.ndtri_exp": 1, "call:special.betaincinv": 1,
            # lane w871 (2026-12-25, box round r41): cubic_spline 2: the answer filled at 1 was binary64's (a natural end's
            # bend 1.16e-4 for 0, the first piece's cubic coefficient 2.3e-10 off); the form now makes its operands
            # rationals itself and refuses an answer that is not exact. tukeylambda 1: the density at an end of the
            # support is its limit from inside (1/2 for the uniform law of lam = 1), not SciPy's mask
            "call:interpolate.cubic_spline": 2, "law:tukeylambda": 1,
            # a response that is real and negative takes the phase the row comes from as w rises (run 6: +180 at
            # w = 0 where SciPy's row begins at -180)
            "call:signal.bode": 1}
TIME_LIMIT = 300
#: seconds past its limit after which a unit that has not answered is killed with its process
GRACE = 20
LEVELS = ((50, 1), (80, 2))
GRID_X = ("pdf", "logpdf", "cdf", "logcdf", "sf", "logsf")
GRID_K = ("pmf", "logpmf", "cdf", "sf")
GRID_Q = ("ppf", "isf")
GRID_PLAIN = ("mean", "var", "entropy")
SUSPECT = 1e-4


class TimeLimit(BaseException):
    """The alarm of a unit's time limit. Not an Exception: a form's `except Exception` must not swallow it."""


# ---- the case files' text: where each value stands ---------------------------------------------------------------------
def spans(text):
    """{path: (start, end)} of every value of a JSON text; a path is the tuple of keys and indexes that leads to it."""
    out = {}
    decoder = json.JSONDecoder()
    blank = re.compile(r"\s*")

    def skip(pos):
        return blank.match(text, pos).end()

    def value(pos, path):
        pos = skip(pos)
        start = pos
        if text[pos] == "{":
            pos = skip(pos + 1)
            while text[pos] != "}":
                key, pos = decoder.raw_decode(text, pos)
                pos = skip(pos)
                assert text[pos] == ":", "a JSON object without ':' at %d" % pos
                pos = skip(value(pos + 1, path + (key,)))
                if text[pos] == ",":
                    pos = skip(pos + 1)
            pos += 1
        elif text[pos] == "[":
            pos = skip(pos + 1)
            index = 0
            while text[pos] != "]":
                pos = skip(value(pos, path + (index,)))
                index += 1
                if text[pos] == ",":
                    pos = skip(pos + 1)
            pos += 1
        else:
            _, pos = decoder.raw_decode(text, pos)
        out[path] = (start, pos)
        return pos

    value(0, ())
    return out


def unfilled(value):
    return isinstance(value, str) and value.startswith("FILL")


def law_methods(entry, discrete):
    grid = entry["grid"]
    points = GRID_K if discrete else GRID_X
    every = points + (GRID_Q[:1] if discrete else GRID_Q) + (GRID_PLAIN[:2] if discrete else GRID_PLAIN) + ("sk",)
    return [m for m in points + GRID_Q + GRID_PLAIN + ("sk",) if m in grid.get("only", every)]


def row_units(rel, doc, include_filled):
    """The units of one case file: (spec, [(method or output, place in the unit's answer)])."""
    units = []
    common = doc.get("grid") or {}
    discrete = rel.endswith("laws_discrete.json")
    for index, entry in enumerate(doc.get("distributions") or []):
        if "grid" not in entry:
            continue
        grid = entry["grid"]
        answers = grid.get("answers")
        methods = law_methods(entry, discrete)
        want = [m for m in methods if include_filled or unfilled(answers) or unfilled((answers or {}).get(m))]
        if not want:
            continue
        reference = "scipy" if "scipy" in (answers if isinstance(answers, str) else "".join(
            str(answers.get(m)) for m in want if unfilled(answers.get(m)))) else "mpmath"
        row_id = "%s(%s)" % (entry["name"], json.dumps(entry.get("at") or {}))
        base = {"file": rel, "kind": "dlaw" if discrete else "law", "row": row_id, "index": index,
                "name": entry["name"], "at": entry.get("at") or {}, "reference": reference}
        xs = grid.get("k" if discrete else "x") or []
        qs = grid.get("q", common.get("q")) or []
        point_methods = [m for m in want if m in (GRID_K if discrete else GRID_X)]
        if point_methods:
            units += [dict(base, unit="x%d" % j, x=x, want=point_methods) for j, x in enumerate(xs)]
        q_methods = [m for m in want if m in GRID_Q]
        if q_methods:
            units += [dict(base, unit="q%d" % j, q=q, want=q_methods) for j, q in enumerate(qs)]
        plain = [m for m in want if m in GRID_PLAIN + ("sk",)]
        if plain:
            units.append(dict(base, unit="moments", want=plain))
    for index, row in enumerate(doc.get("calls") or []):
        if not (isinstance(row, list) and len(row) == 6 and isinstance(row[4], dict)):
            continue
        want = [key for key, answer in row[4].items() if include_filled or unfilled(answer)]
        if not want:
            continue
        texts = "".join(str(row[4][key]) for key in want if unfilled(row[4][key]))
        base = {"file": rel, "kind": "call", "row": "%s: %s" % (row[0], row[1]), "index": index, "name": row[0],
                "arrays": row[2], "settings": row[3], "outputs": list(row[4]), "want": want,
                "reference": "scipy" if "scipy" in texts else "mpmath"}
        from agrid_special import EACH
        lengths = {len(v) for v in row[2].values() if isinstance(v, list)}
        if row[0] in EACH and len(lengths) == 1 and all(
                isinstance(v, list) and not any(isinstance(item, list) for item in v) for v in row[2].values()):
            units += [dict(base, unit="e%d" % j, element=j) for j in range(lengths.pop())]
        else:
            units.append(dict(base, unit="whole"))
    return units


def unit_key(spec):
    core = {k: v for k, v in spec.items() if k != "index"}
    form = FORM_REV.get("%s:%s" % (spec["kind"], spec["name"]), 0)
    return hashlib.sha1(json.dumps([CACHE_REV, core] + ([form] if form else []), sort_keys=True).encode()).hexdigest()


# ---- one unit, in a worker -------------------------------------------------------------------------------------------
def as_words(value):
    """Nested lists of binary64 numbers or the words, from mp numbers, rationals, numpy or Python numbers."""
    from agrid_core import to_word
    if isinstance(value, (list, tuple)):
        return [as_words(item) for item in value]
    if hasattr(value, "tolist") and not isinstance(value, (Fraction,)):
        return as_words(value.tolist())
    if isinstance(value, complex):
        return as_words(value.real) if value.imag == 0 else "nan"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else ("inf" if value == math.inf else "-inf" if value == -math.inf else value)
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return to_word(value)


def flat(value):
    return [w for item in value for w in flat(item)] if isinstance(value, list) else [value]


def rel_diff(a, b):
    """The largest relative difference of two answers in words; inf where a word meets a number or another word."""
    fa, fb = flat(a), flat(b)
    if len(fa) != len(fb):
        return math.inf
    worst = 0.0
    for p, q in zip(fa, fb):
        if isinstance(p, str) or isinstance(q, str):
            worst = worst if p == q else math.inf
        elif p != q:
            worst = max(worst, abs(p - q) / max(abs(p), abs(q)))
    return worst


#: Laws SciPy is not asked at these shapes: its own call does not come back, and it runs below the interpreter, where
#: the unit's alarm cannot end it (the unit was killed with its process and its mpmath form never ran: lane w832c).
SCIPY_SKIP = {
    "irwinhall": (lambda at: float(at.get("n", 0)) > 5000,
                  "SciPy not asked: its irwinhall builds the spline of n + 1 knots and does not come back at this n"),
}


def _by_position(call, arrays):
    """A SciPy ufunc takes its arguments by position only (special.ive(v=.., z=..) is a TypeError, which left every
    row of the special functions without SciPy's number beside it): the row's arrays in the order of the names on
    the first line of the function's docstring ('ive(v, z, out=None)'), or in the row's own order where that line
    does not name them."""
    first = (getattr(call, "__doc__", "") or "").lstrip().split("\n", 1)[0]
    found = re.match(r"\w+\(([^)]*)\)", first)
    names = [part.strip() for part in found.group(1).split(",") if "=" not in part] if found else []
    if sorted(names) == sorted(arrays):
        return [arrays[name] for name in names]
    return list(arrays.values())


def _scipy_value(spec):
    """SciPy's own numbers for a unit, {method or output: words}, and the warnings it raised."""
    import numpy as np
    import scipy
    out, notes = {}, []
    skip = SCIPY_SKIP.get(spec["name"]) if spec["kind"] in ("law", "dlaw") else None
    if skip is not None and skip[0](spec["at"]):
        return out, [skip[1]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            if spec["kind"] in ("law", "dlaw"):
                at = {k: (float(v) if isinstance(v, str) else v) for k, v in spec["at"].items()}
                frozen = getattr(scipy.stats, spec["name"])(**at)
                for method in spec["want"]:
                    try:
                        if "x" in spec:
                            out[method] = as_words(float(getattr(frozen, method)(spec["x"])))
                        elif "q" in spec:
                            out[method] = as_words(float(getattr(frozen, method)(spec["q"])))
                        elif method == "sk":
                            out[method] = as_words([float(v) for v in frozen.stats(moments="sk")])
                        else:
                            out[method] = as_words(float(getattr(frozen, method)()))
                    except Exception as problem:  # SciPy's failure is a fact of the row, recorded beside it
                        notes.append("SciPy %s: %s" % (method, str(problem)[:120]))
            else:
                from agrid_special import NO_SCIPY, SCIPY, _scipy_calls
                if spec["name"] in NO_SCIPY:
                    return out, [NO_SCIPY[spec["name"]]]
                if not SCIPY:
                    SCIPY.update(_scipy_calls())
                arrays = {}
                for key, data in spec["arrays"].items():
                    if isinstance(data, dict):
                        arrays[key] = [np.asarray(item, float) for item in data["list"]]
                    elif "element" in spec:
                        arrays[key] = data[spec["element"]]
                    else:
                        arrays[key] = np.asarray(data, float)
                module, _, name = spec["name"].partition(".")
                __import__("scipy." + module)
                call = SCIPY.get(spec["name"]) or getattr(getattr(scipy, module), name)
                if isinstance(call, np.ufunc):
                    result = call(*_by_position(call, arrays), **spec["settings"])
                else:
                    result = call(**arrays, **spec["settings"])
                if not isinstance(result, dict):
                    result = dict(zip(spec["outputs"], result if isinstance(result, tuple) else (result,)))
                out = {key: as_words(result[key]) for key in spec["want"] if key in result}
    notes += ["SciPy warns: %s" % str(w.message)[:120] for w in caught]
    return out, notes


def _exact(data):
    if isinstance(data, dict):
        return [_exact(item) for item in data["list"]]
    if isinstance(data, list):
        return [_exact(item) for item in data]
    return Fraction(data)


def _mp_level(spec):
    """The unit's mpmath answers at the context's precision: ({method: mp numbers / rationals}, scales, notes)."""
    from mpmath import mp, mpf
    from agrid_core import F, NotReached, stable
    scales, notes = {}, []
    if spec["kind"] == "law":
        from agrid_laws import Frozen
        at = dict(spec["at"])
        loc, scale = F(at.pop("loc", 0.0)), F(at.pop("scale", 1.0))
        frozen = Frozen(spec["name"], at)
        if "x" in spec:
            got = frozen.xpoint((F(spec["x"]) - loc) / scale)
            got["pdf"] = got["pdf"] / scale
            got["logpdf"] = got["logpdf"] - mp.log(scale)
        elif "q" in spec:
            got = {m: loc + scale * frozen.quantile(F(spec["q"]), upper=(m == "isf")) for m in spec["want"]}
        else:
            got = frozen.moments(spec["want"])
            width = got.pop("_scale") * scale
            scales = {"mean": width, "sk": 1, "entropy": 1}
            if "mean" in got:
                got["mean"] = loc + scale * got["mean"]
            if "var" in got:
                got["var"] = got["var"] * scale ** 2
            if "entropy" in got:
                got["entropy"] = got["entropy"] + mp.log(scale)
        notes = frozen.notes
    elif spec["kind"] == "dlaw":
        from agrid_discrete import DFrozen
        frozen = DFrozen(spec["name"], spec["at"])
        if "x" in spec:
            got = frozen.kpoint(F(spec["x"]))
        elif "q" in spec:
            got = {"ppf": frozen.ppf(F(spec["q"]))}
        else:
            got = frozen.moments(spec["want"])
            got.pop("_scale")
            scales = {"sk": 1}
        notes = frozen.notes
    else:
        from agrid_special import EACH, NO_FORM, ONCE, WHOLE
        name = spec["name"]
        if "element" in spec:
            args = {key: F(data[spec["element"]]) for key, data in spec["arrays"].items()}
            args.update({key: (F(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                         for key, v in spec["settings"].items()})
            form = EACH[name]
            result = form(**args) if name in ONCE else None
            if result is None:
                probe = form(**args)
                if isinstance(probe, tuple):
                    result = tuple(stable(lambda i=i: form(**args)[i]) for i in range(len(probe)))
                else:
                    result = stable(lambda: form(**args))
            got = dict(zip(spec["outputs"], result if isinstance(result, tuple) else (result,)))
        else:
            if name not in WHOLE:
                raise NotReached("no form in this tool: " + NO_FORM.get(name, "the function is not in agrid_special.py"))
            got = WHOLE[name]({key: _exact(data) for key, data in spec["arrays"].items()}, spec["settings"])
    return {m: got[m] for m in spec["want"] if m in got}, scales, notes


def unit_weight(spec):
    """The order of the pool: what is known to be cheap first, so the report is useful early. 0 a point of a law or
    of a function, 1 a quantile, 2 a whole function row, 3 the moments; 4 more for a law whose forms are integrals."""
    rank = {"x": 0, "e": 0, "q": 1, "w": 2, "m": 3}[spec["unit"][0]]
    if spec["kind"] == "law":
        from agrid_laws import LAWS
        row = LAWS.get(spec["name"])
        if row is not None and (row.direct or row.cdf is None):
            rank += 4
    return rank


def run_unit(spec, time_limit=TIME_LIMIT):
    """One unit: SciPy's numbers, the mpmath answers at both levels, their agreement. Never raises."""
    from mpmath import mp, mpf
    from agrid_core import NotReached, agree
    from agrid_laws import LEVEL
    start = time.time()
    out = {"key": unit_key(spec), "row": spec["row"], "unit": spec["unit"], "file": spec["file"], "values": {},
           "workings": {}, "scipy": {}, "problems": {}, "notes": []}

    def alarm(signum, frame):
        raise TimeLimit()

    armed = False
    try:
        signal.signal(signal.SIGALRM, alarm)
        signal.setitimer(signal.ITIMER_REAL, time_limit)
        armed = True
    except (ValueError, AttributeError):  # not the main thread, or no alarm on this system: no limit
        pass
    try:
        try:
            out["scipy"], notes = _scipy_value(spec)
            out["notes"] += notes
        except TimeLimit:
            raise
        except Exception as problem:
            out["notes"].append("SciPy: %s: %s" % (type(problem).__name__, str(problem)[:160]))
        levels = []
        for dps, split in LEVELS:
            mp.dps, LEVEL["split"], LEVEL["dps"] = dps, split, dps
            got, scales, notes = _mp_level(spec)
            levels.append(got)
            out["notes"] += [n for n in notes if n not in out["notes"]]
        for method in spec["want"]:
            if method not in levels[0] or method not in levels[1]:
                out["problems"][method] = "the form gives no such answer"
                continue
            a, b = levels[0][method], levels[1][method]
            pairs = list(zip(flat(a if isinstance(a, list) else [a]), flat(b if isinstance(b, list) else [b])))
            show = lambda v: str(v) if isinstance(v, Fraction) and v.denominator == 1 else mp.nstr(  # noqa: E731
                mpf(v.numerator) / v.denominator if isinstance(v, Fraction) else v, 20)
            out["workings"][method] = [[show(p) for p, _ in pairs], [show(q) for _, q in pairs]]
            scale = scales.get(method)
            exact = lambda v: mpf(v.numerator) / v.denominator if isinstance(v, Fraction) else v  # noqa: E731
            if len(flat(a if isinstance(a, list) else [a])) != len(flat(b if isinstance(b, list) else [b])) or not all(
                    agree(exact(p), exact(q), 1e-16, scale) for p, q in pairs):
                out["problems"][method] = "the two workings differ"
                continue
            words = as_words(b)
            if scale is not None:  # a value below 1e-30 of its scale is the 0 it stands for
                snap = lambda w, v: 0.0 if (not isinstance(w, str) and abs(exact(v)) <= mpf(10) ** -30 * scale) else w  # noqa: E731
                words = [snap(w, v) for w, v in zip(words, b)] if isinstance(b, list) else snap(words, b)
            out["values"][method] = words
    except TimeLimit:
        out["problems"]["*"] = "over the time limit of %d s" % time_limit
    except NotReached as problem:
        out["problems"]["*"] = str(problem)
    except Exception as problem:  # a unit never takes the pool down: its failure is its report
        out["problems"]["*"] = "%s: %s" % (type(problem).__name__, str(problem)[:200])
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
    out["seconds"] = round(time.time() - start, 2)
    return out


# ---- the workers -----------------------------------------------------------------------------------------------------
def _failed(spec, problem, seconds=0.0):
    return {"key": unit_key(spec), "row": spec["row"], "unit": spec["unit"], "file": spec["file"], "values": {},
            "workings": {}, "scipy": {}, "notes": [], "seconds": round(seconds, 2), "problems": {"*": problem}}


def _worker(pipe, time_limit, work):
    """One worker process: a unit from its pipe, its result back, until the parent sends None or goes away."""
    while True:
        try:
            spec = pipe.recv()
        except (EOFError, OSError):
            return
        if spec is None:
            return
        pipe.send(work(spec, time_limit))


def run_pool(todo, workers, time_limit, keep, tell=None, work=run_unit):
    """The units of `todo`, in its order, on `workers` processes; keep(result) is called in the parent as each ends.
    The units are independent and each process works one at a time, so the cores given are all busy while units
    remain. A unit has until time_limit + GRACE seconds after it was handed out: past that its process is killed
    (the alarm inside run_unit has then failed to end it: a single long call below the interpreter), the unit is
    kept as 'over the time limit', and a new process takes the place. A process that dies of itself is replaced
    the same way and its unit kept as 'the worker ended'. No unit can hold a worker."""
    context = multiprocessing.get_context("spawn")
    waiting = list(reversed(todo))
    busy, ended = {}, []

    def start():
        ours, theirs = context.Pipe()
        process = context.Process(target=_worker, args=(theirs, time_limit, work), daemon=True)
        process.start()
        theirs.close()
        return ours, process

    def hand(pipe, process):
        if waiting:
            spec = waiting.pop()
            pipe.send(spec)
            busy[pipe] = (process, spec, time.time(), time.time() + time_limit + GRACE)
        else:
            try:
                pipe.send(None)
            except OSError:
                pass
            pipe.close()
            ended.append(process)

    for _ in range(min(workers, len(waiting))):
        hand(*start())
    count = 0
    while busy:
        nearest = min(deadline for _, _, _, deadline in busy.values())
        ready = wait(list(busy), timeout=max(0.0, nearest - time.time()) + 0.05)
        for pipe in ready:
            process, spec, began, _ = busy.pop(pipe)
            try:
                result = pipe.recv()
            except (EOFError, OSError):
                process.join(5)
                result = _failed(spec, "the worker ended (exit code %s)" % process.exitcode, time.time() - began)
                pipe.close()
                pipe, process = start()
            keep(result)
            count += 1
            hand(pipe, process)
        now = time.time()
        for pipe in [p for p, (_, _, _, deadline) in busy.items() if deadline <= now]:
            process, spec, began, _ = busy.pop(pipe)
            process.kill()
            process.join()
            pipe.close()
            keep(_failed(spec, "over the time limit of %d s: its process was killed" % time_limit, now - began))
            count += 1
            hand(*start())
        if tell is not None:
            tell(count, len(busy))
    for process in ended:
        process.join(30)
        if process.is_alive():
            process.kill()


# ---- deciding and writing ----------------------------------------------------------------------------------------------
def tolerance(doc, spec, method):
    if spec["kind"] == "call":
        tol = doc["calls"][spec["index"]][5]
        return (tol.get("rtol", 0), tol.get("atol", 0)) if isinstance(tol, dict) else (0, tol)
    own = dict((doc.get("grid") or {}).get("rtol") or {}, **doc["distributions"][spec["index"]]["grid"].get("rtol", {}))
    return own.get(method, 0), own.get("atol_" + method, 0)


def within(a, b, rtol, atol):
    fa, fb = flat(a), flat(b)
    if len(fa) != len(fb):
        return False
    return all(p == q if (isinstance(p, str) or isinstance(q, str)) else abs(p - q) <= atol + rtol * abs(q)
               for p, q in zip(fa, fb))


def suspect(mine, theirs):
    """No point of the mpmath answer is within SUSPECT of SciPy's finite value there (and there is one to compare)."""
    pairs = [(p, q) for p, q in zip(flat(mine), flat(theirs))
             if not isinstance(p, str) and not isinstance(q, str) and (p != 0 or q != 0)]
    return bool(pairs) and len(flat(mine)) == len(flat(theirs)) and all(
        abs(p - q) > SUSPECT * max(abs(p), abs(q)) for p, q in pairs)


def assemble(doc, specs, results):
    """One file's rows from their units: {(index, method): {"mp", "scipy", "problem", "notes", "seconds"}}."""
    table = {}
    for spec in specs:
        result = results.get(unit_key(spec))
        for method in spec["want"]:
            cell = table.setdefault((spec["index"], method), {"spec": spec, "parts": {}, "seconds": 0.0})
            cell["parts"][spec["unit"]] = result
            cell["seconds"] += (result or {}).get("seconds", 0.0)
    out = {}
    for (index, method), cell in table.items():
        order = sorted(cell["parts"], key=lambda u: (u[0], int(u[1:]) if u[1:].isdigit() else 0))
        pointwise = order[0][0] in "xqe"
        mine, theirs, problems, notes = [], [], [], []
        for unit in order:
            result = cell["parts"][unit]
            if result is None:
                problems.append("%s: not computed" % unit)
                continue
            notes += [n for n in result["notes"] if n not in notes]
            problem = result["problems"].get(method) or result["problems"].get("*")
            if problem:
                workings = result["workings"].get(method)
                problems.append("%s: %s%s" % (unit, problem, (" " + json.dumps(workings)) if workings else ""))
            if method in result["values"]:
                mine.append(result["values"][method])
            if method in result["scipy"]:
                theirs.append(result["scipy"][method])
        whole = len(order)
        out[(index, method)] = {
            "spec": cell["spec"], "seconds": cell["seconds"], "notes": notes, "problems": problems,
            "mp": (mine if pointwise else mine[0]) if len(mine) == whole and not problems else None,
            "scipy": (theirs if pointwise else theirs[0]) if len(theirs) == whole else None}
    return out


def decide(doc, cells, accept):
    """What each (row, method) is filled with, and its report line: (value or None, reference, note)."""
    verdicts = {}
    for (index, method), cell in cells.items():
        spec, mine, theirs = cell["spec"], cell["mp"], cell["scipy"]
        rtol, atol = tolerance(doc, spec, method)
        ident = "%s::%s" % (spec["row"], method)
        notes = list(cell["notes"])
        diff = rel_diff(mine, theirs) if mine is not None and theirs is not None else None
        value, used = None, ""
        doubtful = mine is not None and theirs is not None and suspect(mine, theirs)
        if doubtful and ident in ACCEPTED:  # a reader has held this row against SciPy's documentation and source
            doubtful = False
            notes.append("SciPy wrong here, accepted: " + ACCEPTED[ident])
        elif doubtful and any(re.search(pattern, ident) for pattern in accept):
            doubtful = False
        if spec["reference"] == "scipy":
            if theirs is None:
                notes.append("SciPy gave no value: left unfilled")
            elif mine is None or within(theirs, mine, rtol, atol):
                value, used = theirs, "scipy"
                if mine is None:
                    notes.append("SciPy is the only reference of this row")
            elif doubtful:
                value, used = theirs, "scipy"
                notes.append("mpmath's value is nowhere near SciPy's: this tool's table is the suspect, SciPy's kept")
            else:
                value, used = mine, "mpmath"
                notes.append("SciPy inaccurate here: beyond the row's tolerance of the definition")
        elif mine is None:
            notes.append("LEFT UNFILLED: " + "; ".join(cell["problems"] or ["no value"]))
        elif doubtful:
            notes.append("DEFINITION SUSPECT: no point within %g of SciPy's; hold the table's row against SciPy's "
                         "documentation, then --accept '%s'" % (SUSPECT, re.escape(ident)))
        else:
            value, used = mine, "mpmath"
            if theirs is not None and not within(theirs, mine, rtol, atol):
                notes.append("SciPy misses the row's tolerance here")
        verdicts[(index, method)] = {"value": value, "used": used, "notes": notes, "diff": diff, "cell": cell}
    return verdicts


def rewrite(text, doc, verdicts):
    """The case file's text with every decided answer in the place of its 'FILL ..' (formatting kept)."""
    where = spans(text)
    edits = {}
    # A row is a law's OR a function's: a file that holds both (lane w834's) counts each list from 0, and grouped by
    # the count alone a function row took the kind of the law of its count and none of its answers was written
    # (run 6: signal.bode's twelve modes were answered in the report and stayed 'FILL' in the file; lane w832d).
    by_row = {}
    for (index, method), verdict in verdicts.items():
        by_row.setdefault((verdict["cell"]["spec"]["kind"] == "call", index), {})[method] = verdict
    for (_, index), methods in by_row.items():
        spec = next(iter(methods.values()))["cell"]["spec"]
        if spec["kind"] == "call":
            for method, verdict in methods.items():
                path = ("calls", index, 4, method)
                if verdict["value"] is not None and unfilled(doc["calls"][index][4][method]):
                    edits[where[path]] = json.dumps(verdict["value"])
            why_path, why = ("calls", index, 1), doc["calls"][index][1]
        else:
            entry = doc["distributions"][index]
            answers = entry["grid"]["answers"]
            path = ("distributions", index, "grid", "answers")
            if isinstance(answers, str):
                if any(v["value"] is not None for v in methods.values()):
                    discrete = spec["kind"] == "dlaw"
                    filled = {m: (methods[m]["value"] if m in methods and methods[m]["value"] is not None else answers)
                              for m in law_methods(entry, discrete)}
                    edits[where[path]] = json.dumps(filled)
            else:
                for method, verdict in methods.items():
                    if verdict["value"] is not None and unfilled(answers.get(method)):
                        edits[where[path + (method,)]] = json.dumps(verdict["value"])
            why_path, why = ("distributions", index, "why"), entry["why"]
        swapped = sorted(m for m, v in methods.items() if v["used"] == "mpmath" and spec["reference"] == "scipy")
        if swapped and "SciPy misses" not in why:
            edits[where[why_path]] = json.dumps(why + " (SciPy misses the tolerance at %s: the answer there is the "
                                                "definition's, in 80 digits)" % ", ".join(swapped), ensure_ascii=False)
    for (start, end), new in sorted(edits.items(), reverse=True):
        text = text[:start] + new + text[end:]
    return text, len(edits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="the pool's cap (the laptop allows 4); 0: in-process")
    parser.add_argument("--time-limit", type=int, default=TIME_LIMIT, help="seconds a unit may take")
    parser.add_argument("--only", default="", help="a regular expression on the row id")
    parser.add_argument("--accept", action="append", default=[], help="fill a DEFINITION SUSPECT 'row id::method'")
    parser.add_argument("--forget", default="", help="recompute cached rows whose id matches")
    parser.add_argument("--keep-reported", action="store_true",
                        help="do not compute again a cached unit that carries a problem (by default it is)")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--files", nargs="*", default=FILES)
    parser.add_argument("--cache", default=str(EVIDENCE / "w831-oracle-cache"))
    parser.add_argument("--report", default=str(EVIDENCE / "w831-oracle-report.tsv"))
    args = parser.parse_args(argv)

    root = Path(args.root)
    docs, texts, specs = {}, {}, {}
    for rel in args.files:
        texts[rel] = (root / rel).read_text(encoding="utf-8")
        docs[rel] = json.loads(texts[rel])
        specs[rel] = [s for s in row_units(rel, docs[rel], args.check)
                      if not args.only or re.search(args.only, s["row"])]
    cache_dir = Path(args.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    store = cache_dir / "results.jsonl"
    results = {}
    if store.exists() and not args.check:
        for line in store.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not (args.forget and re.search(args.forget, item["row"])):
                results[item["key"]] = item  # a later line of one key stands for the earlier ones
    wanted = {unit_key(s) for rel in args.files for s in specs[rel]}
    reported = sum(1 for key, item in results.items() if key in wanted and item.get("problems"))
    if not args.keep_reported:  # a unit that carried a problem is computed again: its form may have been repaired
        results = {key: item for key, item in results.items() if not item.get("problems")}
    todo = sorted((s for rel in args.files for s in specs[rel] if unit_key(s) not in results), key=unit_weight)
    late = [0]
    workers = min(os.cpu_count() or 1, args.workers)
    print("units: %d to compute, %d cached (%d cached with a problem are%s computed again); workers: %d of %d cores; "
          "time limit %d s a unit, enforced by killing the unit's process %d s past it"
          % (len(todo), sum(len(v) for v in specs.values()) - len(todo), reported,
             " not" if args.keep_reported else "", workers, os.cpu_count() or 1, args.time_limit, GRACE))
    started = time.time()

    def keep(result):
        results[result["key"]] = result
        late[0] += "time limit" in result["problems"].get("*", "")
        if not args.check:
            with store.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result) + "\n")

    if workers <= 0:
        for spec in todo:
            keep(run_unit(spec, args.time_limit))
    else:
        told = [0]

        def tell(count, busy):
            if count != told[0] and (count % 100 == 0 or count == len(todo)):
                told[0] = count
                print("  %d of %d units, %d over the time limit, %d workers busy, %.0f s"
                      % (count, len(todo), late[0], busy, time.time() - started), flush=True)

        run_pool(todo, workers, args.time_limit, keep, tell)

    lines = ["row id\tmethod\treference used\tvalue(s)\tSciPy value\trelative difference\tseconds\tnote"]
    filled = left = wrong = 0
    for rel in args.files:
        cells = assemble(docs[rel], specs[rel], results)
        verdicts = decide(docs[rel], cells, args.accept)
        for (index, method), verdict in sorted(verdicts.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            cell = verdict["cell"]
            if args.check:
                spec = cell["spec"]
                stored = (docs[rel]["calls"][index][4][method] if spec["kind"] == "call"
                          else docs[rel]["distributions"][index]["grid"]["answers"][method]
                          if isinstance(docs[rel]["distributions"][index]["grid"]["answers"], dict) else "FILL")
                if unfilled(stored):
                    continue
                same = [name for name, value in (("mpmath", cell["mp"]), ("scipy", cell["scipy"]))
                        if value is not None and within(stored, value, 4e-16, 0)]
                verdict["notes"].insert(0, "check: equals " + " and ".join(same) if same else
                                        "CHECK FAILED: the stored answer is neither reference's recomputed value")
                wrong += not same
                verdict["value"] = stored
            filled += verdict["value"] is not None
            left += verdict["value"] is None
            lines.append("\t".join([cell["spec"]["row"], method, verdict["used"], json.dumps(verdict["value"]),
                                    json.dumps(cell["scipy"]), "" if verdict["diff"] is None else "%.3g" % verdict["diff"],
                                    "%.1f" % cell["seconds"], " | ".join(verdict["notes"] + (
                                        cell["problems"] if verdict["value"] is not None else []))]))
        if args.write:
            new, count = rewrite(texts[rel], docs[rel], verdicts)
            if new != texts[rel]:
                json.loads(new)  # the rewritten text must still be the JSON it was
                (root / rel).write_text(new, encoding="utf-8")
            print("%s: %d answers written" % (rel, count))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("%d row methods answered, %d left unfilled%s; %.0f s; report: %s"
          % (filled, left, (", %d CHECK FAILED" % wrong) if args.check else "", time.time() - started, args.report))
    return 1 if (args.check and wrong) else 0


if __name__ == "__main__":
    sys.exit(main())

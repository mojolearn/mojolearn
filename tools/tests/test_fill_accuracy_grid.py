# SPDX-License-Identifier: Apache-2.0
"""tools/oracle/fill_accuracy_grid.py (lane w832) over a three-row fixture, in-process: a 'FILL scipy' row takes SciPy's
number, a 'FILL mpmath' row its closed form in mpmath, and a row whose two workings differ is reported and left as it
was; the file's other text is not touched and a second run computes nothing."""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "oracle"))

import fill_accuracy_grid as tool  # noqa: E402
from agrid_core import to_word  # noqa: E402
from agrid_laws import LAWS, Law  # noqa: E402

REL = "function_conformance_w831_laws.json"
FIXTURE = """{
  "source": "a fixture: 'FILL ..' in this text is not an answer",
  "grid": {"q": [0.5], "rtol": {"pdf": 1e-9, "cdf": 1e-9, "sf": 1e-9, "mean": 1e-12, "var": 1e-11, "entropy": 1e-12, "sk": 1e-10}},
  "distributions": [
    {"name": "expon", "at": {}, "why": "closed raw moments", "grid": {"x": [1.0], "only": ["mean", "var", "entropy", "sk"], "answers": "FILL mpmath"}},
    {"name": "gumbel_r", "at": {}, "why": "integrated moments", "grid": {"x": [0.0], "only": ["mean", "var"], "answers": "FILL mpmath"}},
    {"name": "expon", "at": {"loc": -3.7, "scale": 0.013}, "why": "SciPy's own", "grid": {"x": [-3.69], "only": ["pdf", "cdf"], "answers": "FILL scipy"}},
    {"name": "expon", "at": {}, "why": "a closed form",   "grid": {"x": [0.7, 800.0], "only": ["cdf", "sf"], "answers": "FILL mpmath"}},
    {"name": "w832_two_workings", "at": {}, "why": "differs", "grid": {"x": [0.5], "only": ["cdf"], "answers": "FILL mpmath"}}
  ]
}
"""


def run(tmp_path, capsys, *more):
    code = tool.main(["--write", "--workers", "0", "--root", str(tmp_path), "--files", REL,
                      "--cache", str(tmp_path / "cache"), "--report", str(tmp_path / "report.tsv"), *more])
    return code, capsys.readouterr().out


def hang_or_answer(spec, time_limit):
    """A unit's work for test_pool_kills (the workers import it by name): one unit never ends."""
    if spec["unit"] == "hang":
        time.sleep(3600)
    return {"key": tool.unit_key(spec), "row": spec["row"], "unit": spec["unit"], "problems": {}}


def test_pool_kills_a_unit_over_its_limit(monkeypatch):
    """The time limit holds: a unit that does not answer is killed with its process, kept as over the limit, and
    the units behind it are worked by the process that takes its place (lane w832b: three units had held their
    workers for one to two hours)."""
    monkeypatch.setattr(tool, "GRACE", 1)
    specs = [{"kind": "law", "name": "fixture", "row": "fixture", "file": REL, "unit": unit}
             for unit in ("hang", "after", "last")]
    kept = []
    began = time.time()
    tool.run_pool(specs, 1, 1, kept.append, work=hang_or_answer)
    assert time.time() - began < 60
    assert [item["unit"] for item in kept] == ["hang", "after", "last"], kept
    assert "over the time limit" in kept[0]["problems"]["*"] and "killed" in kept[0]["problems"]["*"], kept[0]
    assert kept[1]["problems"] == {} and kept[2]["problems"] == {}, kept


def test_three_rows(tmp_path, capsys):
    from mpmath import mp, mpf
    # a law whose lower tail depends on the working precision: its two workings cannot agree
    LAWS["w832_two_workings"] = Law(doc="fixture", direct=True, pdf=lambda x: mpf(1),
                                    cdf=lambda x: mpf(1) / 3 + mpf(10) ** -(mp.dps // 5), sf=lambda x: mpf(2) / 3)
    try:
        (tmp_path / REL).write_text(FIXTURE, encoding="utf-8")
        code, said = run(tmp_path, capsys)
        assert code == 0 and "units: 6 to compute" in said, said
        text = (tmp_path / REL).read_text(encoding="utf-8")
        doc = json.loads(text)
        moments, integrated, scipy_row, closed, differs = (entry["grid"]["answers"] for entry in doc["distributions"])
        # The moments are bounded by construction, not by the time limit. expon: its raw moments n! and its entropy 1
        # are closed; each of the five is held against one integral at 30 digits and nothing is integrated at 50 and
        # 80 digits. gumbel_r has no closed raw moments in the table: mean and variance at both precisions, 4
        # integrals. An integral is at most agrid_core.window's caps in probes (5 + 2 * 12 + 2 * (30 + 200) + 60 +
        # 6 * 40 and its seeds, six quantile cuts) and then mpmath's rule on at most 2 * (13 + 1) finite pieces;
        # the density is one exp. (The first version probed a fixed grid out to u = 2^43 and never returned.)
        assert moments["mean"] == 1.0 and moments["var"] == 1.0 and moments["sk"] == [2.0, 6.0], moments
        assert abs(moments["entropy"] - 1.0) <= 1e-15, moments
        assert abs(integrated["mean"] - 0.5772156649015329) <= 1e-15, integrated
        assert abs(integrated["var"] - math.pi ** 2 / 6) <= 1e-15, integrated
        # the SciPy row: e^-z / scale at z = 0.01 / 0.013
        z = (-3.69 + 3.7) / 0.013
        assert abs(scipy_row["pdf"][0] - math.exp(-z) / 0.013) <= 1e-9 * scipy_row["pdf"][0], scipy_row
        assert abs(scipy_row["cdf"][0] + math.expm1(-z)) <= 1e-9, scipy_row
        # the closed form, to the last place, and the word below float64's range
        assert list(closed) == ["cdf", "sf"] and closed["cdf"][1] == 1.0 and closed["sf"][1] == 0.0, closed
        assert abs(closed["cdf"][0] + math.expm1(-0.7)) <= 3e-16 and abs(closed["sf"][0] - math.exp(-0.7)) <= 3e-16
        # the row whose workings differ stays as it was, and the report says why
        assert differs == "FILL mpmath", differs
        report = (tmp_path / "report.tsv").read_text(encoding="utf-8")
        assert "the two workings differ" in report and "LEFT UNFILLED" in report, report
        # nothing else of the text moved
        assert text.count("\n") == FIXTURE.count("\n") and '"why": "a closed form",   "grid"' in text, text
        assert "'FILL ..' in this text is not an answer" in text
        # a second run computes again the one unit that carried a problem (its form may have been repaired since),
        # and nothing at all when it is told to keep what was reported
        code, said = run(tmp_path, capsys)
        assert code == 0 and "units: 1 to compute, 0 cached (1 cached with a problem are computed again)" in said, said
        code, said = run(tmp_path, capsys, "--keep-reported")
        assert code == 0 and "units: 0 to compute, 1 cached" in said, said
    finally:
        del LAWS["w832_two_workings"]


def test_spans_and_words():
    text = '{"a": [1, {"b": "FILL x"}],  "c": "t"}'
    where = tool.spans(text)
    start, end = where[("a", 1, "b")]
    assert text[start:end] == '"FILL x"' and text[slice(*where[("c",)])] == '"t"'
    from mpmath import mpf
    assert to_word(mpf(10) ** 400) == "inf" and to_word(-mpf(10) ** 400) == "-inf"
    assert to_word(mpf(10) ** -400) == 0.0 and to_word(mpf("0.1")) == 0.1


# ---- lane w832c: the forms at extreme parameters, each held against a definition or a closed value ---------------------
def _at(digits):
    """The context for a form test: `digits` digits, the first working's step (a tool run leaves the second's)."""
    from mpmath import mp
    from agrid_core import LEVEL
    LEVEL["split"] = 1
    LEVEL.pop("dps", None)
    return mp.workdps(digits)


def _near(a, b, tol):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def test_temme_and_the_continued_fraction():
    """Temme's expansion of the incomplete gamma function (its coefficients from the exact series) against mpmath's
    own function at a shape of 3000, both tails on both sides of the mean; the incomplete beta function's continued
    fraction against mpmath's on both sides of the mean."""
    from mpmath import mp, mpf
    from agrid_forms import beta_big, temme_tail, _temme_series
    rows = _temme_series()
    assert rows[0][:3] == [tool.Fraction(-1, 3), tool.Fraction(1, 12), tool.Fraction(-2, 135)], rows[0][:3]
    assert rows[1][0] == tool.Fraction(-1, 540) and rows[2][0] == tool.Fraction(25, 6048), (rows[1][0], rows[2][0])
    with _at(30):
        a = mpf(3000)
        for x in (2900, 3000, 3150):
            lower = mp.gammainc(a, 0, x, regularized=True)
            upper = mp.gammainc(a, x, mp.inf, regularized=True)
            assert _near(temme_tail(a, mpf(x), False), lower, 1e-24), x
            assert _near(temme_tail(a, mpf(x), True), upper, 1e-24), x
        assert temme_tail(a, mpf(9000), True) is None  # beyond |eta| = 0.3: the caller integrates
        # a whole first shape closes the function: I_x(2, b) = 1 - (1 - x)^b (1 + b x), here at b = 1e6
        b = mpf(10) ** 6
        for x in ("1e-150", "2e-6", "7e-4"):
            x = mpf(x)
            with mp.workdps(700):  # 1 less a number that is 1 to 288 digits at x = 1e-150
                rest = mp.exp(b * mp.log1p(-x)) * (1 + b * x)
                lower = 1 - rest
            assert _near(beta_big(mpf(2), b, x, 1 - x), lower, 1e-24), x
            assert _near(beta_big(b, mpf(2), 1 - x, x), rest, 1e-24), x
        for x in ("0.01", "0.05"):
            x = mpf(x)
            assert _near(beta_big(mpf("7.5"), mpf(300), x, 1 - x), mp.betainc(mpf("7.5"), 300, 0, x, regularized=True),
                         1e-24), x
            assert _near(beta_big(mpf(300), mpf("7.5"), 1 - x, x), mp.betainc(mpf("7.5"), 300, x, 1, regularized=True),
                         1e-24), x


def test_gamma_quantiles_at_a_large_shape():
    """The quantile taken in the law's standard deviations: put back into the INTEGRAL of the density (the tail's
    definition, not the expansion that found it); pearson3's is the same root with no difference formed."""
    from mpmath import mp, mpf
    from agrid_core import to_word
    from agrid_laws import Frozen, _gamma_tail
    with _at(30):
        a = mpf(20000)
        gamma = Frozen("gamma", {"a": 20000.0})
        for q, upper in ((mpf("0.3"), False), (mpf("1e-40"), False), (mpf("1e-9"), True)):
            y = gamma.quantile(q, upper)
            assert _near(_gamma_tail(a, y, upper), q, 1e-18), (q, upper)
        pearson = Frozen("pearson3", {"skew": 0.01})  # alpha = 40000, beta = 200
        x = pearson.quantile(mpf("0.9"))
        assert _near(_gamma_tail(mpf(40000), 40000 + 200 * x, True), mpf("0.1"), 1e-17), x
        mirror = Frozen("pearson3", {"skew": -0.01}).quantile(mpf("0.9"), upper=True)
        assert _near(mirror, -x, 1e-20), (mirror, x)
        double = Frozen("dgamma", {"a": 20000.0})
        y = double.quantile(mpf("0.2"))
        assert y < 0 and _near(_gamma_tail(a, -y, True), mpf("0.4"), 1e-18), y
        # a root past the bracket's reach is the support's end, not a failure
        assert to_word(Frozen("pearson3", {"skew": 1000.0}).quantile(mpf(1e-300))) == -0.002


def test_bessel_forms():
    """log K_v: orders 0 and 1 by their series and their descending series, a large order by the uniform expansion,
    each against mpmath's K; the densities that use them against the docstrings' formulas as they stand."""
    from mpmath import mp, mpf
    from agrid_forms import _uk_polys, lbk, lbk_const, lbk_integral
    from agrid_laws import _gh_pdf, _nig_pdf
    assert _uk_polys(2)[1] == [0, tool.Fraction(1, 8), 0, tool.Fraction(-5, 24)]
    with _at(30):
        for order in (0, 1):
            for z in ("0.3", "7", "40", "200"):
                z = mpf(z)
                assert _near(lbk(order, z), mp.log(mp.besselk(order, z)), 1e-24), (order, z)
                assert abs(lbk(order, z, True) - (mp.log(mp.besselk(order, z)) + z)) <= 1e-22, (order, z)
        for v, z in (("600.25", "250"), ("600.25", "3"), ("600.25", "40000")):
            v, z = mpf(v), mpf(z)
            want = mp.log(mp.besselk(v, z))
            assert abs(lbk(v, z) - want) <= 1e-20 * abs(want), (v, z)
            assert abs(lbk_integral(v, z) - want) <= 1e-18 * abs(want), (v, z)
            assert abs(lbk(v, z, True) - (want + z)) <= 1e-17 * abs(want), (v, z)
        assert abs(lbk_const(mpf(-1000), mpf(1000)) - mp.log(mp.besselk(1000, 1000))) <= 1e-17  # and it is held
        x, a, b = mpf("0.7"), mpf(2), mpf(1)
        r = mp.sqrt(1 + x * x)
        direct = a * mp.besselk(1, a * r) / (mp.pi * r) * mp.exp(mp.sqrt(a * a - b * b) + b * x)
        assert _near(_nig_pdf(x, a, b), direct, 1e-24)
        for p, a, b, x in (("0.5", "2", "-0.7", "1.2"), ("600.75", "2", "0.5", "30"), ("-3.5", "1.5", "1", "-4")):
            p, a, b, x = mpf(p), mpf(a), mpf(b), mpf(x)
            g, r = mp.sqrt(a * a - b * b), mp.sqrt(1 + x * x)
            direct = mp.exp(p * mp.log(g) - mp.log(mp.besselk(p, g)) - mp.log(2 * mp.pi) / 2 - (p - 0.5) * mp.log(a)
                            + b * x + mp.log(mp.besselk(p - 0.5, a * r)) + (p - 0.5) * mp.log(r))
            assert _near(_gh_pdf(x, p, a, b), direct, 1e-19), (p, a, b, x)


def test_kolmogorov_forms():
    """kstwo by the matrix in whole numbers against the exact values of ~/mojolearn-evidence/r36-fails/w841-kstwo-
    exact.txt (Marsaglia, Tsang and Wang's matrix in mpmath at 80 digits); a long finite sum by Euler and Maclaurin's
    formula against the sum; ksone past the loop's bound against the loop."""
    from mpmath import mp, mpf
    from agrid_core import SPAN_EDGE, span_sum
    from agrid_laws import _ks1_big, _ks1_loop, _ks2_form
    exact = ((51, 0.2, "0.0290004136192648266"), (141, 0.1, "0.111284496663527449"),
             (1000, 0.03, "0.3226902464132999"), (1000, 0.06, "0.00142859788746611781"),
             (3000, 0.025, "0.0462461270579779169"))
    with _at(30):
        for n, d, upper in exact:
            got = _ks2_form(mpf(d), mpf(n), 2)
            assert _near(got, mpf(upper), 1e-13), (n, d, got)
            assert _near(_ks2_form(mpf(d), mpf(n), 1), 1 - mpf(upper), 1e-13), (n, d)
        # the density is the lower tail's slope
        d, step = mpf("0.0605"), mpf(10) ** -12
        slope = (_ks2_form(d + step, mpf(300), 1) - _ks2_form(d - step, mpf(300), 1)) / (2 * step)
        assert _near(_ks2_form(d, mpf(300), 0), slope, 1e-9), slope
        count = 5 * SPAN_EDGE
        assert _near(span_sum(lambda k: 1 / (k * k), 1, count), mp.fsum(1 / mpf(k) ** 2 for k in range(1, count + 1)),
                     1e-25)
        x, n = mpf("0.01"), 20001
        for deriv in (False, True):
            assert _near(_ks1_big(x, n, deriv), _ks1_loop(x, n, deriv), 1e-18), deriv


def test_studentized_range_rule():
    """The trapezoid rule against the one closed case: of two variables the range is |Z1 - Z2|, so its law is
    erf(w / 2), and the studentized range over sqrt(2) is the absolute value of Student's t."""
    from mpmath import mp, mpf
    from agrid_laws import _sr_inner, _sr_rule
    with _at(30):
        w = mpf("1.3")
        assert _near(2 * _sr_inner(w, mpf(2), "cdf"), mp.erf(w / 2), 1e-25)
        assert _near(2 * _sr_inner(w, mpf(2), "pdf"), mp.exp(-w * w / 4) / mp.sqrt(mp.pi), 1e-25)
        x, nu = mpf("1.7"), mpf(10)
        t = x / mp.sqrt(2)
        outside = mp.betainc(nu / 2, mpf(1) / 2, 0, nu / (nu + t * t), regularized=True)  # P(|T| > t)
        lower, upper = _sr_rule(x, mpf(2), nu, "cdf")
        assert _near(lower, 1 - outside, 1e-20) and _near(upper, outside, 1e-20), (lower, upper)
        density = mp.sqrt(2) * mp.exp(mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2)) / mp.sqrt(nu * mp.pi) * (
            1 + t * t / nu) ** (-(nu + 1) / 2)
        assert _near(_sr_rule(x, mpf(2), nu, "pdf"), density, 1e-20)
        lower, upper = _sr_rule(mpf(3), mpf(3), nu, "cdf")
        assert abs(lower + upper - 1) <= mpf(10) ** -25


def test_the_repairs_of_lane_w832c():
    """betanbinom's upper tail as its sum of n beta functions against the masses; irwinhall's inversion integral and
    its quantile against the exact spline; wrapcauchy's quantile at 1e-300 (its tail had a pole at the support's
    middle); levy_stable skewed to its end; special.ive and lpmv where mpmath's own form gives up (the fallback's
    name was taken by another function); butter's sections against its own b and a; SciPy's ufuncs by position."""
    from mpmath import mp, mpf
    from agrid_discrete import DLAWS, _bnb_upper
    from agrid_laws import Frozen, _ih_exact, _ih_line, _ls
    from agrid_special import EACH, WHOLE
    with _at(30):
        n, a, b = mpf(5), mpf("4.001"), mpf("0.5")
        masses = mp.fsum(DLAWS["betanbinom"].pmf(mpf(k), n=n, a=a, b=b) for k in range(4))
        assert _near(_bnb_upper(mpf(3), n, a, b), 1 - masses, 1e-24)
        assert _bnb_upper(mpf(3), mpf("5.5"), a, b) is None
        x, count = mpf(190), mpf(400)
        lower = _ih_exact(x, count, 1)
        assert _near(_ih_line(x, count, 1), lower, 1e-18), lower
        hall = Frozen("irwinhall", {"n": 400.0})
        assert _near(hall.quantile(lower), x, 1e-15)
        assert hall.moments(["mean", "var", "sk"])["sk"] == [0, -mpf(6) / 2000]
        wrapped = Frozen("wrapcauchy", {"c": 0.001})
        low, high = wrapped.quantile(mpf(1e-300)), wrapped.quantile(mpf(1e-300), upper=True)
        assert _near(low, 2 * mp.pi * mpf(1e-300) * mpf("0.999") / mpf("1.001"), 1e-12), low
        assert abs(high - 2 * mp.pi) <= mpf(10) ** -25, high
        assert _ls(mpf(5), mpf("1.999"), mpf(-1), 0) > 0
        assert EACH["special.ive"](mpf(1e6), mpf(1e6)) > 0
        assert mp.isfinite(EACH["special.lpmv"](mpf(50), mpf(60), mpf("0.999999")))
    with _at(20):
        sections = WHOLE["signal.butter"]({}, {"N": 4, "Wn": 0.2, "output": "sos"})["sos"]
        plain = WHOLE["signal.butter"]({}, {"N": 4, "Wn": 0.2})
        product = lambda p, q: [sum(p[i] * q[j - i] for i in range(len(p)) if 0 <= j - i < len(q))  # noqa: E731
                                for j in range(len(p) + len(q) - 1)]
        for key, part in (("b", slice(0, 3)), ("a", slice(3, 6))):
            got = product(sections[0][part], sections[1][part])
            assert all(_near(g, w, 1e-15) for g, w in zip(got, plain[key])), (key, got, plain[key])
        assert sections[0][5] < sections[1][5]  # the pair nearest the unit circle last

    def ive(v, z):
        """ive(v, z, out=None)"""

    assert tool._by_position(ive, {"z": 2.0, "v": 1.0}) == [1.0, 2.0]
    assert tool._by_position(len, {"z": 2.0, "v": 1.0}) == [2.0, 1.0]

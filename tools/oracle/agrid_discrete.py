# SPDX-License-Identifier: Apache-2.0
"""THE TABLE OF THE DISCRETE LAWS for tools/oracle/fill_accuracy_grid.py (lane w832): each law of the grid as
scipy.stats' docstring states its mass function, in mpmath. A row is

    dlaw(name, doc=<the docstring's line>, support=.., pmf=.., cdf=.., sf=.., ...)

  pmf      the mass at k from the docstring's formula
  cdf, sf  P(X <= k) and P(X > k), each by its own closed form (incomplete beta or gamma, expm1) or integral; a row
           without them is summed: the masses over that tail's own side
  table    the whole finite law at once (the masses from the lower end), where one mass costs as much as all
  tail     the order from which the upper tail's moments diverge (inf: all exist)
  smooth   the mass is analytic in k and its upper tail long: sums over it are closed by Euler and Maclaurin's
           formula (agrid_core.tail_sum), not term by term
  mode     about where the masses are largest (a sum runs out from there until its terms no longer count)

Nothing here is run by a lane."""
from mpmath import mp, mpf

from agrid_core import F, NotReached, auto_quad, stable, tail_sum
from agrid_laws import I, LEVEL, P, Q, om

DLAWS = {}
MAX_TERMS = 4_000_000
exp, log, log1p, expm1, lg = mp.exp, mp.log, mp.log1p, mp.expm1, mp.loggamma


class DLaw:
    def __init__(self, doc, support, pmf=None, cdf=None, sf=None, table=None, tail=None, smooth=False, mode=None,
                 note=""):
        self.doc, self.support, self.pmf, self.cdf, self.sf, self.table = doc, support, pmf, cdf, sf, table
        self.tail = tail or (lambda **s: mp.inf)
        self.smooth, self.note = smooth, note
        self.mode = mode or (lambda **s: None)


def dlaw(name, **row):
    DLAWS[name] = DLaw(**row)


def lbinom(n, k):
    return lg(n + 1) - lg(k + 1) - lg(n - k + 1)


def lbeta(a, b):
    return lg(a) + lg(b) - lg(a + b)


dlaw("binom", doc="f(k) = C(n, k) p^k (1-p)^(n-k), k = 0 .. n", support=lambda n, p: (0, int(n)),
     mode=lambda n, p: (n + 1) * p, pmf=lambda k, n, p: exp(lbinom(n, k) + k * log(p) + (n - k) * log1p(-p)),
     cdf=lambda k, n, p: I(n - k, k + 1, 1 - p), sf=lambda k, n, p: I(k + 1, n - k, p))
dlaw("bernoulli", doc="f(0) = 1 - p, f(1) = p", support=lambda p: (0, 1), pmf=lambda k, p: p if k == 1 else 1 - p,
     cdf=lambda k, p: 1 - p, sf=lambda k, p: p)
dlaw("poisson", doc="f(k) = exp(-mu) mu^k / k!, k >= 0", support=lambda mu: (0, mp.inf), mode=lambda mu: mu,
     pmf=lambda k, mu: exp(k * log(mu) - mu - lg(k + 1)), cdf=lambda k, mu: Q(k + 1, mu),
     sf=lambda k, mu: P(k + 1, mu))
dlaw("geom", doc="f(k) = (1-p)^(k-1) p, k >= 1", support=lambda p: (1, mp.inf), smooth=True,
     pmf=lambda k, p: p * exp((k - 1) * log1p(-p)), cdf=lambda k, p: om(-k * log1p(-p)),
     sf=lambda k, p: exp(k * log1p(-p)))
dlaw("nbinom", doc="f(k) = C(k+n-1, n-1) p^n (1-p)^k, k >= 0", support=lambda n, p: (0, mp.inf), smooth=True,
     pmf=lambda k, n, p: exp(lg(k + n) - lg(n) - lg(k + 1) + n * log(p) + k * log1p(-p)),
     cdf=lambda k, n, p: I(n, k + 1, p), sf=lambda k, n, p: I(k + 1, n, 1 - p))
dlaw("hypergeom", doc="f(k) = C(n, k) C(M-n, N-k) / C(M, N), max(0, N-M+n) <= k <= min(n, N)",
     support=lambda M, n, N: (max(0, int(N - M + n)), int(min(n, N))),
     pmf=lambda k, M, n, N: exp(lbinom(n, k) + lbinom(M - n, N - k) - lbinom(M, N)))
dlaw("nhypergeom", doc="f(k) = C(k+r-1, k) C(M-r-k, n-k) / C(M, n), 0 <= k <= n", support=lambda M, n, r: (0, int(n)),
     pmf=lambda k, M, n, r: exp(lbinom(k + r - 1, k) + lbinom(M - r - k, n - k) - lbinom(M, n)))
dlaw("randint", doc="f(k) = 1 / (high - low), k = low .. high - 1", support=lambda low, high: (int(low), int(high) - 1),
     pmf=lambda k, low, high: 1 / (high - low), cdf=lambda k, low, high: (k - low + 1) / (high - low),
     sf=lambda k, low, high: (high - 1 - k) / (high - low))
dlaw("betabinom", doc="f(k) = C(n, k) B(k+a, n-k+b) / B(a, b), k = 0 .. n", support=lambda n, a, b: (0, int(n)),
     pmf=lambda k, n, a, b: exp(lbinom(n, k) + lbeta(k + a, n - k + b) - lbeta(a, b)))


def _bnb_tail(k, n, a, b, upper):
    """betanbinom is the negative binomial law at a success probability drawn from Beta(a, b) (the docstring): each
    tail is that law's own tail (an incomplete beta) averaged over p, an integral of one sign."""
    norm = exp(-lbeta(a, b))

    def h_end(piece, side, d):
        weight = d ** (a - 1) * (1 - d) ** (b - 1) if side == 0 else (1 - d) ** (a - 1) * d ** (b - 1)
        if upper:
            inner = I(k + 1, n, 1 - d) if side == 0 else I(k + 1, n, d)
        else:
            inner = I(n, k + 1, d) if side == 0 else I(n, k + 1, 1 - d)
        return weight * inner

    return norm * auto_quad(lambda p: mpf(0), 0, 1, h_end=h_end, split=LEVEL["split"])


dlaw("betanbinom", doc="f(k) = C(n+k-1, k) B(a+n, b+k) / B(a, b), k >= 0", support=lambda n, a, b: (0, mp.inf),
     smooth=True, tail=lambda n, a, b: a,
     pmf=lambda k, n, a, b: exp(lg(n + k) - lg(k + 1) - lg(n) + lbeta(a + n, b + k) - lbeta(a, b)),
     cdf=lambda k, n, a, b: _bnb_tail(k, n, a, b, False), sf=lambda k, n, a, b: _bnb_tail(k, n, a, b, True))
dlaw("boltzmann", doc="f(k) = (1 - exp(-lambda)) exp(-lambda k) / (1 - exp(-lambda N)), k = 0 .. N-1",
     support=lambda lambda_, N: (0, int(N) - 1),
     pmf=lambda k, lambda_, N: om(lambda_) * exp(-lambda_ * k) / om(lambda_ * N),
     cdf=lambda k, lambda_, N: om(lambda_ * (k + 1)) / om(lambda_ * N),
     sf=lambda k, lambda_, N: exp(-lambda_ * (k + 1)) * om(lambda_ * (N - k - 1)) / om(lambda_ * N))
dlaw("planck", doc="f(k) = (1 - exp(-lambda)) exp(-lambda k), k >= 0", support=lambda lambda_: (0, mp.inf),
     smooth=True, pmf=lambda k, lambda_: om(lambda_) * exp(-lambda_ * k), cdf=lambda k, lambda_: om(lambda_ * (k + 1)),
     sf=lambda k, lambda_: exp(-lambda_ * (k + 1)))
dlaw("dlaplace", doc="f(k) = tanh(a/2) exp(-a |k|), every whole k", support=lambda a: (-mp.inf, mp.inf),
     mode=lambda a: 0, pmf=lambda k, a: mp.tanh(a / 2) * exp(-a * abs(k)),
     cdf=lambda k, a: exp(a * (k + 1)) / (exp(a) + 1) if k < 0 else 1 - exp(-a * k) / (exp(a) + 1),
     sf=lambda k, a: exp(-a * k) / (exp(a) + 1) if k >= 0 else 1 - exp(a * (k + 1)) / (exp(a) + 1),
     note="the tail through 0 is 1 less the far one, a number of at most 1/2")


def _logser_tail(k, p, upper):
    """sum_(j>k) p^j / j = int_0^p t^k / (1-t) dt, and sum_(j<=k) p^j / j = int_0^p (1 - t^k) / (1-t) dt."""
    form = (lambda t: exp(k * log(t)) / (1 - t)) if upper else (lambda t: om(-k * log(t)) / (1 - t))
    return auto_quad(form, 0, p, split=LEVEL["split"]) / -log1p(-p)


dlaw("logser", doc="f(k) = -p^k / (k log(1-p)), k >= 1", support=lambda p: (1, mp.inf), smooth=True,
     pmf=lambda k, p: -exp(k * log(p)) / (k * log1p(-p)), cdf=lambda k, p: _logser_tail(k, p, False),
     sf=lambda k, p: _logser_tail(k, p, True))
dlaw("skellam", doc="the difference of two Poisson counts of means mu1 and mu2: "
     "f(k) = exp(-(mu1+mu2)) (mu1/mu2)^(k/2) I_|k|(2 sqrt(mu1 mu2))", support=lambda mu1, mu2: (-mp.inf, mp.inf),
     mode=lambda mu1, mu2: mu1 - mu2,
     pmf=lambda k, mu1, mu2: exp(-(mu1 + mu2) + k / 2 * log(mu1 / mu2)) * mp.besseli(abs(k), 2 * mp.sqrt(mu1 * mu2)))
dlaw("yulesimon", doc="f(k) = alpha B(k, alpha+1), k >= 1", support=lambda alpha: (1, mp.inf), smooth=True,
     tail=lambda alpha: alpha, pmf=lambda k, alpha: alpha * mp.beta(k, alpha + 1),
     sf=lambda k, alpha: k * mp.beta(k, alpha + 1), cdf=lambda k, alpha: 1 - k * mp.beta(k, alpha + 1),
     note="the masses telescope: P(X > k) = k B(k, alpha+1); the lower tail is 1 less it at rising precision")
dlaw("zipf", doc="f(k, a) = 1 / (zeta(a) k^a), k >= 1", support=lambda a: (1, mp.inf), smooth=True,
     tail=lambda a: a - 1, pmf=lambda k, a: exp(-a * log(k)) / mp.zeta(a),
     sf=lambda k, a: mp.zeta(a, k + 1) / mp.zeta(a), cdf=lambda k, a: 1 - mp.zeta(a, k + 1) / mp.zeta(a),
     note="P(X > k) is Hurwitz' zeta(a, k+1) / zeta(a); the lower tail is 1 less it at rising precision")


def _zipfian_table(a, n):
    weights = [exp(-a * log(mpf(k))) for k in range(1, int(n) + 1)]
    total = mp.fsum(weights)
    return [w / total for w in weights]


def _poisson_binom_table(p):
    masses = [mpf(1)]
    for chance in p:
        masses = [(masses[k] * (1 - chance) if k < len(masses) else 0) + (masses[k - 1] * chance if k else 0)
                  for k in range(len(masses) + 1)]
    return masses


def _fisher_table(M, n, N, odds):
    lo, hi = max(0, int(N - (M - n))), int(min(N, n))
    weights = [exp(lbinom(n, mpf(x)) + lbinom(M - n, N - x) + x * log(odds)) for x in range(lo, hi + 1)]
    total = mp.fsum(weights)
    return [w / total for w in weights]


def _wallenius_table(M, n, N, odds):
    lo, hi = max(0, int(N - (M - n))), int(min(N, n))
    masses = []
    for x in range(lo, hi + 1):
        D = odds * (n - x) + ((M - n) - (N - x))

        def h_end(piece, side, d, x=x, D=D):
            lt = log(d) if side == 0 else log1p(-d)
            return om(-odds / D * lt) ** x * om(-lt / D) ** int(N - x)

        integral = auto_quad(lambda t: mpf(0), 0, 1, h_end=h_end, split=LEVEL["split"])
        masses.append(exp(lbinom(n, mpf(x)) + lbinom(M - n, N - x)) * integral)
    return masses


_NCH = lambda M, n, N, odds: (max(0, int(N - (M - n))), int(min(N, n)))  # noqa: E731
dlaw("zipfian", doc="f(k, a, n) = 1 / (H_(n,a) k^a), k = 1 .. n", support=lambda a, n: (1, int(n)), table=_zipfian_table)
dlaw("poisson_binom", doc="f(k) = sum over the sets A of k trials of prod_(i in A) p_i prod_(j not in A) (1 - p_j)",
     support=lambda p: (0, len(p)), table=_poisson_binom_table)
dlaw("nchypergeom_fisher", doc="p(x) = C(n, x) C(M-n, N-x) omega^x / P_0, P_0 the sum of the numerators",
     support=_NCH, table=_fisher_table)
dlaw("nchypergeom_wallenius", doc="p(x) = C(n, x) C(M-n, N-x) int_0^1 (1 - t^(omega/D))^x (1 - t^(1/D))^(N-x) dt, "
     "D = omega (n-x) + ((M-n) - (N-x))", support=_NCH, table=_wallenius_table)


class DFrozen:
    """One discrete law at its shape values (loc 0)."""

    def __init__(self, name, shapes):
        if name not in DLAWS:
            raise NotReached("the law %s is not in the table" % name)
        self.name, self.law = name, DLAWS[name]
        self.shapes = {key: F(value) for key, value in shapes.items()}
        self.lo, self.hi = self.law.support(**self.shapes)
        self._table = {}
        self.notes = []

    def table(self):
        key = (mp.prec, LEVEL["split"])
        if key not in self._table:
            self._table = {key: self.law.table(**self.shapes)}
        return self._table[key]

    def pmf(self, k):
        if k < self.lo or k > self.hi or k != int(k):
            return mpf(0)
        if self.law.table:
            return self.table()[int(k) - self.lo]
        return stable(lambda: self.law.pmf(mpf(k), **self.shapes))

    def _run(self, start, step, fun=None):
        """The sum of fun(j) pmf(j) from start on by step, to the support's end or until, past the mode, a term no
        longer counts."""
        mode = self.law.mode(**self.shapes)
        mode = start if mode is None else mode
        end = self.hi if step > 0 else self.lo
        total, j, count = mpf(0), int(start), 0
        floor_ = mpf(10) ** -(mp.dps + 12)
        while (j <= end) if step > 0 else (j >= end):
            term = self.law.pmf(mpf(j), **self.shapes)
            if fun is not None:
                term *= fun(mpf(j))
            total += term
            past = (j - mode) * step > 0
            if past and count > 8 and abs(term) <= floor_ * abs(total) and mp.isinf(mpf(end)):
                return total
            if past and count > 8 and term == 0:
                return total
            j += step
            count += 1
            if count > MAX_TERMS:
                raise NotReached("a sum of more than %d masses" % MAX_TERMS)
        return total

    def tail(self, which, k):
        """cdf: P(X <= k); sf: P(X > k)."""
        k = int(mp.floor(k))
        if k < self.lo:
            return mpf(which == "sf")
        if k >= self.hi:
            return mpf(which == "cdf")
        if self.law.table:
            masses = self.table()
            cut = k - self.lo + 1
            return mp.fsum(masses[:cut] if which == "cdf" else masses[cut:])
        form = getattr(self.law, which)
        if form is not None:
            return stable(lambda: form(mpf(k), **self.shapes))
        if which == "cdf":
            return self._run(k, -1)
        if self.law.smooth:
            return tail_sum(lambda t: self.law.pmf(t, **self.shapes), k + 1, split=LEVEL["split"])
        return self._run(k + 1, 1)

    def kpoint(self, k):
        pmf, cdf, sf = self.pmf(k), self.tail("cdf", k), self.tail("sf", k)
        return {"pmf": pmf, "logpmf": -mp.inf if pmf == 0 else log(pmf), "cdf": cdf, "sf": sf}

    def ppf(self, q):
        """The least k with P(X <= k) >= q, judged on q's own side; a q that sits on a step of the cdf to 1e-12 is
        not answered (the quantile would turn on the last place of the tail)."""
        q = mpf(q)
        small = 2 * q <= 1

        def reached(k):
            return self.tail("cdf", k) >= q if small else self.tail("sf", k) <= 1 - q

        lo = self.lo - 1
        if mp.isinf(mpf(lo)):
            lo, step = -1, 1
            while reached(lo):
                lo -= step
                step *= 2
        hi, step = lo + 1, 1
        while not reached(hi):
            hi += step
            step *= 2
            if hi >= self.hi:
                hi = int(self.hi)
                break
            if step > 2 ** 5000:
                return mp.inf
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if reached(mid):
                hi = mid
            else:
                lo = mid
        for k in (hi, hi - 1):
            if small:
                gap = abs(self.tail("cdf", k) - q) / q
            else:
                gap = abs(self.tail("sf", k) - (1 - q)) / (1 - q)
            if gap <= mpf(10) ** -12:
                raise NotReached("q = %s is the cdf at %d to 1e-12: the quantile turns on the tail's last place"
                                 % (mp.nstr(q, 17), k))
        return mpf(hi)

    def _mean_of(self, fun):
        if self.law.table:
            return mp.fsum(fun(mpf(self.lo + i)) * m for i, m in enumerate(self.table()))
        if not mp.isinf(mpf(self.hi)) and not mp.isinf(mpf(self.lo)):
            return self._run(self.lo, 1, fun)
        if self.law.smooth:
            return tail_sum(lambda t: fun(t) * self.law.pmf(t, **self.shapes), self.lo, split=LEVEL["split"])
        mode = self.law.mode(**self.shapes)
        mid = int(mp.floor(mode if mode is not None else self.lo))
        mid = max(mid, self.lo) if not mp.isinf(mpf(self.lo)) else mid
        upper = self._run(mid, 1, fun)
        return upper + (self._run(mid - 1, -1, fun) if mid - 1 >= self.lo else 0)

    def moments(self, want):
        tail = mpf(self.law.tail(**self.shapes))
        out = {"_scale": mpf(1)}
        mean = mp.inf if tail <= 1 else self._mean_of(lambda k: k)
        if "mean" in want:
            out["mean"] = mean
        if "var" in want or "sk" in want:
            var = mp.inf if tail <= 2 else self._mean_of(lambda k: (k - mean) ** 2)
            if "var" in want:
                out["var"] = var
            if "sk" in want:
                skew = mp.nan if tail <= 3 else self._mean_of(lambda k: (k - mean) ** 3) / var ** (mpf(3) / 2)
                kurt = mp.nan if tail <= 4 else self._mean_of(lambda k: (k - mean) ** 4) / var ** 2 - 3
                out["sk"] = [skew, kurt]
        return out

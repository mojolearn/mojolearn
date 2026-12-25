# SPDX-License-Identifier: Apache-2.0
"""THE ROWS OF THE ACCURACY GRID WHERE SCIPY IS WRONG AND THE DEFINITION'S ANSWER STANDS (lane w832d), for
tools/oracle/fill_accuracy_grid.py: its `decide` fills a 'row id::method' named here though no point of the mpmath
answer is within 1e-4 of SciPy's (what it otherwise reports as DEFINITION SUSPECT and leaves to a reader).

Each row was held against scipy.stats' documentation and source (SciPy 1.18.1) and against a closed form or a limit
worked by hand; the one line beside it is that proof, and the fill report carries it. The file of all 95 verdicts of
fill run 5, with the six where this tool's table was the wrong side (landau), is
~/mojolearn-evidence/r35-fails/w832d-suspects.tsv; the product's differences note cites
~/mojolearn-evidence/r35-fails/w832d-scipy-wrong.txt. A row is added here only with its proof. No mpmath is imported:
the tool's parent process reads this to decide."""

_CANCEL = "SciPy forms it from raw moments or tails that agree to 1e-12 and more: a difference of binary64 numbers"
_QUAD = "SciPy's generic quadrature (its own warning is in the report)"
_PELZ = ("SciPy answers Pelz and Good's four terms in 1 / sqrt n at z = x sqrt n = 0.043 to 0.05, where the second term "
         "is (pi^2/4 - z^2) / (6 z^3 sqrt n) = 11 to 14.5 times the first: they are 1 + u + u^2/2 + u^3/6 of the factor "
         "e^u by which the limit law's exponent pi^2 n / (8 (n x)^2) is too large (the 1/3 beside 2 n x), a factor of "
         "135 to 1650 short. The density is the same sum's slope")

_ROWS = [
    ('weibull_min({"c": 1000000.0})', ("var", "sk"),
     "X = E^(1/c): var = Gamma(1+2/c) - Gamma(1+1/c)^2 = (pi^2/6)/c^2 (1 - 2.616/c) = 1.6449298e-12; skewness and "
     "kurtosis tend to the Gumbel law's -12 sqrt(6) zeta(3)/pi^3 = -1.13955 and 12/5. " + _CANCEL),
    ('truncnorm({"a": 1000.0, "b": 1001.0})', ("var", "sk"),
     "1000 deviations out the law is exponential of rate a: var = 1/a^2 (1 - 6/a^2) = 9.99994e-7, skewness 2, "
     "kurtosis 6. SciPy's variance is negative"),
    ('truncnorm({"a": -1000001.0, "b": -1000000.0})', ("mean", "var"),
     "the mirror of an exponential tail of rate 1e6 at b: mean b - 1/|b| = -1000000.000001, var 1/b^2 = 1e-12. "
     "SciPy's mean is outside the support and its variance negative"),
    ('fisk({"c": 1000000.0})', ("sk",),
     "log X is a logistic variable over c: skewness of the order 1/c (8.7e-6), kurtosis the logistic law's 6/5. "
     + _CANCEL),
    ('chi({"df": 1000000.0})', ("sk",),
     "skewness 1/sqrt(2k) (1 + O(1/k)) = 7.07107e-4, excess kurtosis 3/(4 k^2) = 7.5e-13 (nakagami's 3/(16 nu^2) at "
     "nu = k/2 is the same number). " + _CANCEL),
    ('exponweib({"a": 0.001, "c": 1000.0})', ("mean", "var", "sk"),
     "F = (1 - exp(-x^c))^a is x^(a c) = x below 1 and the mass above 1 is of the order a: the law is uniform on "
     "(0, 1) to 1e-3: mean 1/2, var 1/12, kurtosis -6/5. " + _QUAD),
    ('exponweib({"a": 1.0, "c": 1000000.0})', ("var", "sk"),
     "a = 1 is weibull_min(c): the same var 1.6449298e-12, skewness -1.13954, kurtosis 2.39997 as that row. "
     + _CANCEL),
    ('exponpow({"b": 0.001})', ("entropy",),
     "Y = X^b has the density exp(1 + y - e^y): h(X) = h(Y) - log b + (1/b - 1) E log Y, and 999 E log Y is about "
     "-896 (E log Y = -0.897): the density is x^(b-1) at 0. " + _QUAD),
    ('gompertz({"c": 1e-06})', ("sk",),
     "X + log c = log(E + c), E exponential: to first order in c with L = log(1/c) - gamma the third central "
     "moment is -2 zeta(3) + 3 c (L^3/3 + ..) and the skewness -1.138398 (worked by hand to 4e-6; the limit is "
     "-1.13955); SciPy's -1.138528 is 1.3e-4 off: central moments from its quadrature of the raw ones"),
    ('gompertz({"c": 1000.0})', ("sk",),
     "at a large c the law is exponential of rate c with corrections of the order 1/c: skewness 2 - 6/c = 1.994, "
     "kurtosis 6 - 48/c = 5.952. SciPy's 1.886 and 5.059 are its quadrature's"),
    ('vonmises({"kappa": 0.001})', ("mean",),
     "the density is even about 0: the mean is 0 exactly. SciPy's 1e-18 is the rounding of its quadrature"),
    ('vonmises({"kappa": 4.0})', ("mean",),
     "the density is even about 0: the mean is 0 exactly. SciPy's 6e-16 is the rounding of its quadrature"),
    ('vonmises({"kappa": 1000000.0})', ("mean", "sk"),
     "even about 0: mean and skewness 0 exactly; exp(kappa (cos x - 1)) = exp(-y^2/2 + y^4/(24 kappa) - ..) in "
     "y = x sqrt(kappa) gives the excess kurtosis 1/kappa + 2/kappa^2 = 1.000002e-6. " + _QUAD + " gives -0.045"),
    ('vonmises_line({"kappa": 1000.0})', ("mean", "sk"),
     "even about 0: mean and skewness 0 exactly; excess kurtosis 1/kappa + 2/kappa^2 + O(kappa^-3) = 0.001002005 "
     "(SciPy's 0.001000982 misses the second term). " + _QUAD),
    ('ncx2({"df": 0.001, "nc": 0.001})', ("entropy",),
     "beside chi2 of 0.001 degrees, the gamma law of shape a = 0.0005 and scale 2: a + log Gamma(a) + (1 - a) "
     "psi(a) + log 2 = -1991.3: the density is x^(a-1) at 0. " + _QUAD),
    ('ncf({"dfn": 0.001, "dfd": 1000.0, "nc": 1.0})', ("entropy",),
     "the Poisson mixture's weight e^(-1/2) = 0.607 is on the central F of 0.001 degrees (entropy about -1980) "
     "and the rest on ordinary laws: 0.607 (-1980) + O(1) = -1200. " + _QUAD),
    ('johnsonsb({"a": 0.0, "b": 0.05})', ("entropy",),
     "X = 1/(1 + e^-Y), Y normal of deviation 20: h = log(20 sqrt(2 pi e)) - E|Y| - 2 E log(1 + e^-|Y|) = "
     "4.4146 - 15.9577 - 0.0656 = -11.6087. " + _QUAD),
    ('johnsonsb({"a": -2.0, "b": 1000.0})', ("var", "sk"),
     "X = 1/(1 + exp(-(Z + 2)/1000)): var = (1/4)^2 / 1000^2 (1 - ..) = 6.24998e-8 and the law is normal to "
     "1e-6: skewness and kurtosis of that order. " + _CANCEL),
    ('t({"df": 0.001})', ("ppf", "isf"),
     "the upper tail is (1/2) nu^(nu/2) x^-nu (1 + O(nu)): at q = 0.3 x = 1.1166e220, and at 0.001 and below "
     "(498)^1000 and more, past float64. SciPy returns 2.12e152 at every q: the end of its root's bracket"),
    ('alpha({"a": 1000.0})', ("entropy",),
     "X = 1/(a - Z) is 1/a + Z/a^2 to 1e-3: h = log sqrt(2 pi e) - 2 log a = -12.3966. SciPy returns 0.0"),
    ('argus({"chi": 1000.0})', ("entropy", "sk"),
     "1 - X is G/chi^2, G a gamma variable of shape 3/2: skewness -2/sqrt(3/2) = -1.63299, kurtosis 6/(3/2) = 4, "
     "entropy h(G) - 2 log chi = 1.36097 - 13.81551 = -12.4545. SciPy returns 0.0 and -7e5"),
    ('betaprime({"a": 0.001, "b": 4.001})', ("entropy",),
     "the closed entropy log B(a,b) - (a-1) psi(a) - (b+1) psi(b) + (a+b) psi(a+b): -(a-1) psi(a) is -999.6 and "
     "log B is 6.9. " + _QUAD),
    ('bradford({"c": 1e-06})', ("mean", "var", "sk", "entropy"),
     "c -> 0 is the uniform law: mean 1/2 - c/12, var 1/12, kurtosis -6/5, entropy -c^2/24 = -4.17e-14. SciPy's "
     "variance is -82: its closed forms divide differences of log(1 + c) by c^2 and c^3"),
    ('burr({"c": 1000000.0, "d": 2.0})', ("var", "sk"),
     "c (X - 1) tends to -log(U^(-1/d) - 1), a generalized logistic variable: var (psi'(1) + psi'(2))/c^2 = "
     "2.28987e-12. " + _CANCEL),
    ('fatiguelife({"c": 0.001})', ("entropy",),
     "X = 1 + c Z to 1e-3: h = log sqrt(2 pi e) + log c = -5.48882. SciPy returns 8e-14"),
    ('fatiguelife({"c": 1000.0})', ("entropy",),
     "half the mass is (c Z)^2 and half 1/(c Z)^2: h = log 2 + (h(chi2_1) + 2 log c + h(1/chi2_1) - 2 log c)/2 = "
     "0.6931 + (0.7837 + 3.3245)/2 = 2.747 (2.7448 with the order 1/c). " + _QUAD),
    ('foldcauchy({"c": 1000000.0})', ("entropy",),
     "at a large c the fold is no fold: the Cauchy law's log(4 pi) = 2.531024. " + _QUAD),
    ('foldnorm({"c": 1000.0})', ("entropy",),
     "at a large c the fold is no fold: the normal law's log sqrt(2 pi e) = 1.4189385. SciPy returns 0.0"),
    ('gengamma({"a": 2.0, "c": 1000000.0})', ("var", "sk"),
     "X = G^(1/c): var psi'(2)/c^2 = 6.44934e-13, skewness psi''(2)/psi'(2)^(3/2) = -0.78024. " + _CANCEL),
    ('genhalflogistic({"c": 1000.0})', ("var", "sk"),
     "1/c - X = u/c with u = ((1-F)/(1+F))^c = e^(-2cF), F uniform: E u^n = 1/(2nc), so var = (1/(4c) - 1/(4c^2))"
     "/c^2 = 2.4975e-10 and the skewness -42.13. SciPy's 3.71e-10 and -70.5 are its quadrature's"),
    ('invweibull({"c": 1000000.0})', ("sk",),
     "X = E^(-1/c): the mirror of weibull_min: skewness +1.13955, kurtosis 12/5. " + _CANCEL),
    ('jf_skew_t({"a": 0.001, "b": 0.001})', ("entropy", "isf"),
     "a = b is Student's t of 2a = 0.002 degrees: entropy (nu+1)/2 (psi((nu+1)/2) - psi(nu/2)) + log(nu)/2 + log "
     "B(nu/2, 1/2) = 500.31 - 3.107 + 6.909 = 504.11; the upper tail 0.4969 x^-0.002 puts isf(0.3) at 1.88e109 "
     "and the quantiles beyond the median's side past float64. " + _QUAD),
    ('kappa3({"a": 1000.0})', ("mean", "var", "sk"),
     "F = x (a + x^a)^(-1/a) is 0.99312 x below 1: uniform on (0, 1) but for 0.7% of the mass just above 1: mean "
     "0.5035, var 0.0845, kurtosis -1.2. " + _QUAD),
    ('kappa4({"h": -1000.0, "k": 0.0})', ("entropy",),
     "F = (1 + 1000 e^-x)^(-1/1000): below log 1000 the law is 6.9 less an exponential variable of scale 1000 "
     "(99.93% of the mass): h = 1 + log 1000 = 7.908. SciPy's 3.67 is its quadrature over a scale of 1000"),
    ('loguniform({"a": 1.0, "b": 1.000001})', ("var",),
     "b/a -> 1 is the uniform law on (a, b): var (b - a)^2/12 = 8.3333e-14. SciPy's variance is negative"),
    ('mielke({"k": 0.001, "s": 2.01})', ("entropy",),
     "the density is k x^(k-1) at 0 (mass x^k): like powerlaw(k), whose entropy is 1 - 1/k - log k = -992.1. "
     + _QUAD),
    ('nakagami({"nu": 1000000.0})', ("sk",),
     "skewness 1/(2 sqrt(nu)) = 5e-4, excess kurtosis 3/(16 nu^2) = 1.875e-13 (chi's 3/(4 k^2) at k = 2 nu). "
     + _CANCEL),
    ('pearson3({"skew": 1000.0})', ("entropy",),
     "a gamma law of shape alpha = 4e-6 over beta = 0.002: alpha + log Gamma(alpha) + (1 - alpha) psi(alpha) - "
     "log beta = -250000.58 + 12.43 + 6.21 + 1 = -249980.9. " + _QUAD),
    ('powerlognorm({"c": 0.001, "s": 0.5})', ("entropy",),
     "X = exp(s W) with Phi(-W)^c uniform: W is sqrt(2000 E) less log terms, h = h(W) + log s + s E W = 4.40 - "
     "0.69 + 19.8 - 0.06 = 23.45. " + _QUAD + " gives 23.63"),
    ('rdist({"c": 0.001})', ("entropy",),
     "the beta law of both shapes c/2 = 0.0005 on (-1, 1): its closed entropy plus log 2 = -1990.01. " + _QUAD),
    ('rdist({"c": 1000000.0})', ("sk",),
     "the symmetric beta law's excess kurtosis -6/(c + 3) = -5.999982e-6 exactly. " + _CANCEL),
    ('recipinvgauss({"mu": 0.001})', ("entropy",),
     "1/X is inverse Gaussian of mean mu and deviation mu^(3/2): X is 1000 +- 31.62, normal to 3%: h = log sqrt(2 "
     "pi e) + log 31.62 = 4.873. SciPy returns 0.0"),
    ('rel_breitwigner({"rho": 1000000.0})', ("entropy",),
     "beside x = rho the density is Cauchy's of half width 1/2: h = log(2 pi) = 1.837877. " + _QUAD),
    ('rice({"b": 1000.0})', ("entropy",),
     "at a large b the law is normal of deviation 1 about b: log sqrt(2 pi e) = 1.4189385 (less 1/(4 b^2)). "
     "SciPy returns 0.0"),
    ('truncexpon({"b": 1e-06})', ("var",),
     "b -> 0 is the uniform law on (0, b): var b^2/12 = 8.3333e-14. SciPy's variance is negative"),
    ('truncpareto({"b": 1e-06, "c": 2.0})', ("entropy",),
     "b -> 0 is the log-uniform law on (1, 2): h = (log 2)/2 + log(log 2) = -0.0199394. SciPy's -0.0199288 is "
     "5e-4 off"),
    ('truncweibull_min({"c": 1000.0, "a": 0.0, "b": 0.4})', ("ppf", "isf"),
     "the cdf is (x/b)^c to 1e-398: ppf(q) = b q^(1/c) (0.2005 at q = 1e-300). SciPy returns 0.0 at every q: "
     "b^c = 0.4^1000 underflows in its form"),
    ('geninvgauss({"p": 0.5, "b": 1000000.0})', ("entropy", "sk"),
     "X = 1 + Z/sqrt(b) to 1e-3: h = log sqrt(2 pi e) - log(b)/2 = -5.48882, skewness 3/sqrt(b) = 0.003, kurtosis "
     "15/b. SciPy returns 8e-14 and a kurtosis of -6e-4"),
    ('genhyperbolic({"p": 1.0, "a": 1000000.0, "b": 999000.0})', ("entropy", "ppf", "isf"),
     "the mixture b W + sqrt(W) Z with W = 2.2366e-5 +- 1.06e-7: mean 22.34, var a^2/g^3 = 0.011189: normal to "
     "1e-2, h = log sqrt(2 pi e) + log 0.10578 = -0.8275, the median 22.344. SciPy returns 0.0 and 1073.7 at every "
     "q (its kve overflows)"),
    ('genhyperbolic({"p": -1000.0, "a": 3.0, "b": 1.0})', ("logsf",),
     "SciPy returns cdf = sf = 1 and logsf = 0 at every x of the row (its kve overflows at the order 1000.5); the "
     "definition's tails sum to 1"),
    ('dpareto_lognorm({"u": 0.0, "s": 0.001, "a": 4.05, "b": 0.001})', ("entropy",),
     "the lower tail's index b = 0.001 puts the mass at 0 like x^b: entropy of the order 1 - 1/b - log b = -992. "
     + _QUAD),
    ('zipf({"a": 60.0})', ("sf", "var"),
     "sf(1) = (zeta(60) - 1)/zeta(60) = 2^-60 = 8.6736e-19 and the variance is that mass times (2 - 1)^2. SciPy's "
     "1 - cdf and E k^2 - (E k)^2 are 0.0 in binary64"),
    ('zipfian({"a": 60.0, "n": 5.0})', ("var",),
     "the mass at 2 is 2^-60 and the variance that times (2 - 1)^2 = 8.6736e-19. SciPy's E k^2 - (E k)^2 is 0.0"),
    ("signal.ss2tf: a numerator far below the denominator", ("num",),
     "the chain's transfer function is 1e-5^3 over the denominator: the numerator is [0, 0, 0, 1e-15] exactly "
     "(exact rationals); SciPy's other coefficients are the 1e-15 rounding of its two characteristic polynomials"),
    ("signal.cont2discrete: eight poles sampled fast, the input held: the gain is the last power of the step; "
     "kappa 2^8", ("gain",),
     "the leading coefficient is dt^8/8! (1 + O(dt)) = 2.47e-29; SciPy's 1.4e-14 is the rounding of a sum of "
     "residues of the size 1"),
    ("signal.cont2discrete: the same by the bilinear transform", ("gain",),
     "k (2/dt - z) / prod (2/dt - p_i) = 2 (2000 + 1.5) / prod (2000 + i) = 1.536e-23; SciPy's -4.3e-14 is rounding"),
    ('t({"df": 5.0})', ("logcdf", "logsf"),
     "the tail at |x| = 1e62 is C |x|^-5: its logarithm is -711.55; SciPy's tail underflows to 0 before the "
     "logarithm is taken (-inf)"),
    ('chi2({"df": 7.0})', ("logcdf", "logsf"),
     "the tails' logarithms are finite (the upper one at 1500 is -734.65, the lower at 1e-200 is (7/2) log x + c); "
     "SciPy's tails underflow to 0 before the logarithm is taken"),
    ('nct({"df": 1000.0, "nc": -40.0})', ("logcdf", "logsf"),
     "X is N(-40, 1) over s = 1 +- 0.022: P(X > 0) = Phi(-40), log -804.61, and P(X > 5) minimizes 1000 d^2 + "
     "(45 + 5 d)^2/2 at d = -0.111: -1005. SciPy returns -641 at 5 and -58 at 50 (a tail of 4.9e-26 at 67 "
     "deviations)"),
    ('ncf({"dfn": 5.0, "dfd": 9.0, "nc": 4.0})', ("logcdf", "logsf"),
     "the upper tail is (9/(10 x))^4.5 E U^4.5 / Gamma(5.5), U the noncentral chi-square: log sf(1e70) = 7.2561 - "
     "4.5 log(1e70) = -718.0583 (the Poisson sum by hand); SciPy's -718.167 is 1.5e-4 off and its other tails "
     "underflow"),
    # ---- fill run 6 (lane w832d, second pass): eight more, each held the same way
    ('ncx2({"df": 1000.0, "nc": 1000000.0})', ("entropy",),
     "the law is normal to 3e-3 (skewness 0.003) with var 2 (k + 2 lambda) = 4002000: h = log sqrt(2 pi e) + "
     "log(4002000)/2 = 1.41894 + 7.60115 = 9.0201. SciPy returns 0.0"),
    ('gausshyper({"a": 0.001, "b": 0.001, "c": 1.0, "z": 5.0})', ("entropy",),
     "h = log N - (a-1) E log X - (b-1) E log(1-X) + c E log(1+zX), N = 1000 + 1000/6: the mass is 6/7 at 0 and "
     "1/7 at 1 with E log of each end -1000: 7.06 - 856.3 - 142.7 + 0.26 = -991.7 (-992.96 exactly). " + _QUAD),
    ("interpolate.linear_nd_interpolator: a cluster of 1e-7 in space among far points: the simplices are "
     "Delaunay's by the exact determinant (mpmath)", ("y",),
     "in units of 1e-8 from point 5 the cluster is 6 = (10,0,2), 7 = (0,10,3), 8 = (3,2,10), 9 = (6,7,5) and the "
     "first place (4,4,4): SciPy's value 1.2409 is the simplex (5,6,7,8), whose sphere (centre (4.518, 4.427, "
     "3.409), r^2 = 51.64) holds point 9 at 11.35: not Delaunay's (Qhull's rounding at 1e-7 of the far points); "
     "the place is in (5,6,8,9), whose sphere leaves 7 out, weights 0.299, 0.041, 0.124, 0.536: -1.742"),
    ("interpolate.rbf: two near directions by their cosine and a third across", ("f",),
     "two nodes A, B at the distance e = 5e-15 with values 2 and 3: the weights are +-(1 + 2e-7)/(2e), and at a "
     "place P beside them f = (dA + dB)/2 + (dB - dA)(r_PA - r_PB)/(2e) = 2.5 + (2e-16 - 3.2e-15)/1e-14 = 2.2 "
     "(2.200000008 with the next order). SciPy's cdist forms e in binary64, a few units of 1.1e-16: 2.2045"),
    ("interpolate.rbf: the same by 'correlation', three coordinates", ("f",),
     "the same two near nodes: f = 2.5 + (0.09 e - 0.49 e)/(2e) = 2.3 (the place is 0.3 of the way from A to B "
     "and the distance is quadratic in the angle). SciPy's 2.5 is its solve at rcond 1e-16 (its own warning)"),
    ("interpolate.rbf: and by 'jensenshannon'", ("f",),
     "the same two near nodes, the distance linear in the step: f = 2.5 + (0.3 e - 0.7 e)/(2e) = 2.3. SciPy's "
     "2.2918 is the rounding of the near distance"),
    ('genhyperbolic({"p": -1000.0, "a": 3.0, "b": 1.0})', ("ppf", "isf"),
     "the row's own tails are 0.0864 at -0.03, 0.4911 at 0 and 0.9064 at 0.03: every quantile between 0.09 and "
     "0.9 lies in (-0.03, 0.03) and the median at 0.0005. SciPy returns -206.25 at every q (its kve overflows)"),
    ('kstwo({"n": 131072.0})', ("cdf", "logcdf", "pdf", "logpdf"),
     "lane w861, at n x = 15.5: the lower tail is sqrt(2 pi n) (1 + cos h) / (cos h P) e^(-n f(b)) at the first zero "
     "b = pi / (2 n x + 1/3) = 0.100264 of the law's generating function, f = b^2/2 + b^4/36: n f = 659.19 and the "
     "factor 57.95, so log F = -655.13 (the matrix in 60 digits: -655.15). " + _PELZ),
    ('kstwo({"n": 100001.0})', ("cdf", "logcdf", "pdf", "logpdf"),
     "lane w861, at n x = 15.50: b = 0.100263, n f = 502.92, the factor 50.61: log F = -499.00 (the matrix: -498.99; "
     "SciPy -503.89, the same four terms of e^10.6). " + _PELZ),
]

ACCEPTED ={"%s::%s" % (row, method): proof for row, methods, proof in _ROWS for method in methods}

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SIX STANDARD LAWS AND THE SEVEN FIRST LAWS ON WHOLE NUMBERS (codes 0 .. 12 of core/law_codes.mojo; out of
core/special_tails_eval.mojo unchanged, lane w969, 2026-12-27, which reads them from here): norm, t, chi2, f, beta and gamma over
core/tails_d64.mojo's and core/special_d64.mojo's functions, the domain, the support, both tails, their logarithms, the quantiles
and the log density of the standardized law; and `SixLaws`, the table of them that a row reads (core/law_table.mojo). The laws on
whole numbers are core/discrete_d64.mojo's, by its own rows.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel."""
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, deq, dgt, dlog, dlt, dmul, dneg, dsub,
)
from core.discrete_d64 import (
    DISC_BERNOULLI, DISC_BINOM, DISC_CDF, DISC_COUNT, DISC_FIRST, DISC_GEOM, DISC_HYPERGEOM, DISC_LOGPMF, DISC_NBINOM, DISC_POISSON,
    DISC_RANDINT,
    disc_eval, disc_eval_inlined, disc_lower, disc_ok, disc_upper,
)
from core.law_codes import (
    COUNT_FIRST, COUNT_ROWS, ST_BERNOULLI, ST_BETA, ST_BINOM, ST_CDF, ST_CHI2, ST_F, ST_GAMMA, ST_GEOM, ST_HYPERGEOM, ST_LOGPDF,
    ST_MORE, ST_NBINOM, ST_NORM, ST_POISSON, ST_RANDINT, ST_T,
)
from core.law_kinds import disc_row
from core.law_table import _FAR_LEAST, _std_far_done, LawTable
from core.special_d64 import sd_log1p  # audit w656a: the special functions' one log1p (logcdf / logsf)
from core.special_d64 import sd_ndtr_held, sd_ndtri  # lane w530-t1's normal CDF and quantile (stats.norm)
from core.tails_d64 import (
    d_beta_logpdf, d_betaincinv, d_betainccinv, d_chdtr, d_chdtrc, d_chdtri, d_chi2_logpdf, d_f_logpdf, d_fdtri, d_fdtri_c,
    d_gamma_logpdf, d_gammainc, d_gammaincc, d_gammainccinv, d_gammaincinv, d_log_ndtr, d_norm_logpdf, d_stdtr, d_stdtrit,
    d_t_logpdf,
)
# lane w953 round 3: the laws' one-site arms (`_std_tail_ask`) and the three asks of the incomplete beta's site
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_FRONT, D_BETA_VALUE, d_beta_law_ask, d_f_ask, d_gamma_side, d_log_gamma_tail_of, d_student_ask,
    d_student_side_ask,
)


@always_inline
def six_ok[DIST: Int](s1: D64, s2: D64) -> Bool:
    """The shape parameters are in their domain (false for NaN: a word comparison)."""
    comptime if DIST == ST_NORM:
        return True
    elif DIST == ST_T:
        return dgt(s1, D64_ZERO)
    elif DIST == ST_CHI2 or DIST == ST_GAMMA:
        return dgt(s1, D64_ZERO) and not deq(s1, D64_INF)
    else:
        return dgt(s1, D64_ZERO) and dgt(s2, D64_ZERO) and not deq(s1, D64_INF) and not deq(s2, D64_INF)


@always_inline
def six_lower[DIST: Int]() -> D64:
    """The lower end of the standardized support."""
    comptime if DIST == ST_NORM or DIST == ST_T:
        return D64_NEG_INF
    else:
        return D64_ZERO


@always_inline
def six_upper[DIST: Int]() -> D64:
    """The upper end of the standardized support."""
    comptime if DIST == ST_BETA:
        return D64_ONE
    else:
        return D64_INF


def six_cdf[DIST: Int](z: D64, s1: D64, s2: D64) -> D64:
    """The standardized CDF (0 below a support that starts at 0, 1 at and past the beta's 1)."""
    return _std_tail_ask[DIST](z, s1, s2, False, D_BETA_VALUE)


def six_sf[DIST: Int](z: D64, s1: D64, s2: D64) -> D64:
    """The standardized survival function, formed directly (never 1 - cdf)."""
    return _std_tail_ask[DIST](z, s1, s2, True, D_BETA_VALUE)


@always_inline
def _std_tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
    """THE SIX STANDARD LAWS (DIST below ST_MORE), ONE ARM for what a kernel reads of a law at a point (lane w953 round 3;
    core/tails_d64.mojo's note at its imports):
      D_BETA_VALUE  the standardized CDF (0 below a support that starts at 0, 1 at and past the beta's 1), or for `upper`
                    the survival function, formed directly;
      D_BETA_FAR    the logarithm of that tail where it is below 1e-300 (lane w834: -inf from 1e-324 on before); -inf at and
                    past the support's end; never asked of the normal law;
      D_BETA_FRONT  the standardized log density (`six_logpdf`'s value; `upper` is not read).
    Everywhere but in an Apple kernel `upper` and `ask` are compile-time words (`six_cdf`, `six_sf`, `_far_log_tail`) and
    each is the call it was. In an Apple kernel, where the Mojo compiler's Metal path inlines every call, a caller that
    reads several of them an element calls this ONCE with run-time words: Student's, F's and the beta's incomplete beta
    then stands once (`d_student_side_ask`, `d_f_ask`, `d_beta_law_ask`)."""
    comptime if DIST == ST_NORM:
        if ask == D_BETA_FRONT:
            return d_norm_logpdf(z)
        return sd_ndtr_held(dneg(z) if upper else z)
    elif DIST == ST_T:
        if ask == D_BETA_FRONT:
            return d_t_logpdf(s1, z)
        var far = ask == D_BETA_FAR
        if far and deq(z, D64_INF if upper else D64_NEG_INF):
            return D64_NEG_INF
        comptime if is_apple_gpu():
            return d_student_side_ask(s1, dneg(z) if upper else z, far)
        else:
            if far:
                return d_student_ask(s1, z, True)  # (at |z|: the tail asked for is the small one)
            return d_stdtr(s1, dneg(z) if upper else z)
    else:
        if ask != D_BETA_FRONT:
            if ask == D_BETA_FAR and deq(z, D64_INF if upper else D64_NEG_INF):
                return D64_NEG_INF
            if not dgt(z, D64_ZERO):
                if ask == D_BETA_FAR:
                    return D64_NEG_INF
                return D64_ONE if upper else D64_ZERO
        comptime if DIST == ST_CHI2:
            if ask == D_BETA_FRONT:
                return d_chi2_logpdf(s1, z)
            if ask == D_BETA_FAR:
                return d_log_gamma_tail_of(dmul(D64_HALF, s1), dmul(D64_HALF, z), upper)
            comptime if is_apple_gpu():
                return d_gamma_side(dmul(D64_HALF, s1), dmul(D64_HALF, z), upper)
            else:
                return d_chdtrc(s1, z) if upper else d_chdtr(s1, z)
        elif DIST == ST_F:
            # (finite degrees of freedom here, `six_ok`: `d_fdtr` / `d_fdtrc` without their infinite ones)
            return d_f_ask(s1, s2, z, upper and ask != D_BETA_FRONT, ask)
        elif DIST == ST_BETA:
            if ask == D_BETA_FAR:
                if not dgt(dsub(D64_ONE, z), D64_ZERO):
                    return D64_NEG_INF
            elif ask == D_BETA_VALUE:
                if not dlt(z, D64_ONE):
                    return D64_ZERO if upper else D64_ONE
            return d_beta_law_ask(s1, s2, z, upper and ask != D_BETA_FRONT, ask)
        else:
            if ask == D_BETA_FRONT:
                return d_gamma_logpdf(s1, z)
            if ask == D_BETA_FAR:
                return d_log_gamma_tail_of(s1, z, upper)
            comptime if is_apple_gpu():
                return d_gamma_side(s1, z, upper)
            else:
                return d_gammaincc(s1, z) if upper else d_gammainc(s1, z)


def six_ppf[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """0 < q < 1."""
    comptime if DIST == ST_NORM:
        return sd_ndtri(q)
    elif DIST == ST_T:
        return d_stdtrit(s1, q)
    elif DIST == ST_CHI2:
        return dmul(D64_TWO, d_gammaincinv(dmul(D64_HALF, s1), q))
    elif DIST == ST_F:
        return d_fdtri(s1, s2, q)
    elif DIST == ST_BETA:
        return d_betaincinv(s1, s2, q)
    else:
        return d_gammaincinv(s1, q)


def six_isf[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """0 < q < 1: the ppf of 1 - q, the complement never formed."""
    comptime if DIST == ST_NORM:
        return dneg(sd_ndtri(q))
    elif DIST == ST_T:
        return dneg(d_stdtrit(s1, q))
    elif DIST == ST_CHI2:
        return d_chdtri(s1, q)
    elif DIST == ST_F:
        return d_fdtri_c(s1, s2, q)
    elif DIST == ST_BETA:
        return d_betainccinv(s1, s2, q)
    else:
        return d_gammainccinv(s1, q)


def six_logpdf[DIST: Int](z: D64, s1: D64, s2: D64) -> D64:
    """The standardized log density."""
    comptime if DIST == ST_NORM:
        return d_norm_logpdf(z)
    elif DIST == ST_T:
        return d_t_logpdf(s1, z)
    elif DIST == ST_CHI2:
        return d_chi2_logpdf(s1, z)
    elif DIST == ST_F:
        return d_f_logpdf(s1, s2, z)
    elif DIST == ST_BETA:
        return d_beta_logpdf(s1, s2, z)
    else:
        return d_gamma_logpdf(s1, z)


def _far_log_tail[DIST: Int, UPPER: Bool](z: D64, s1: D64, s2: D64) -> D64:
    """The logarithm of the lower or UPPER tail of t, chi2, f, beta or gamma at z where the tail is below `_FAR_LEAST` (lane w834:
    -inf from 1e-324 on before); -inf at and past the support's end."""
    # (lane w953 round 3: the statements stand in `_std_tail_ask`, the laws' one arm. For t, f and beta the far logarithm is
    # `d_log_beta_far`, with no incomplete beta formed first: `d_log_beta_lower`'s last branch, which that function took wherever
    # its own value was at most 1e-300. BITS CHANGE only where it did not: f at dfn x past 1e300 or below 1e-300, whose value at
    # the octaves' x is larger, and a tail of exactly 1e-300; there the prefix and the fraction hold the logarithm to 1e-16 too.)
    return _std_tail_ask[DIST](z, s1, s2, UPPER, D_BETA_FAR)


def six_log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64) -> D64:
    """The standardized log CDF (LOWER) or log survival function: the normal's is scipy.special.log_ndtr of z (of -z for the
    survival function: _continuous_distns.py `_norm_logcdf` / `_norm_logsf`). Every other standard law's keeps the digits
    of the tail that is small: the tail asked for is read first; at most a half, its logarithm (`_far_log_tail`'s where it
    is below 1e-300); above a half, log1p of minus the other tail (through that tail's far logarithm where it is below
    1e-300). Outside the support the tails are 0 or 1: -inf and 0 come out as SciPy's wrapper places them.
    BITS CHANGE (lane w953 round 3, every column and the host together): SciPy's rv_continuous._logcdf / _logsf choose the
    tail by the law's median, `_ppf(0.5)`, and so did this function until now: a solved inverse (tens of incomplete betas or
    gammas) for every value, to decide which of two formulas that agree to rounding is taken. The tail read first decides it
    now; the answer differs, in its last place, only for a z within the inverse's error of the median."""
    comptime if DIST == ST_NORM:
        comptime if LOWER:
            return d_log_ndtr(z)
        else:
            return d_log_ndtr(dneg(z))
    else:
        comptime if is_apple_gpu():
            # the tail, the other one and a far logarithm are turns at the one site of `_std_tail_ask`
            var upper = not LOWER
            var other = False
            var ask = D_BETA_VALUE
            var v = D64_ZERO
            for _ in range(3):  # small-loop(at most three reads of one scalar)
                v = _std_tail_ask[DIST](z, s1, s2, upper, ask)
                if ask == D_BETA_FAR:
                    break
                if not other and dgt(v, D64_HALF):
                    other = True
                    upper = not upper
                    continue
                if not dlt(v, _FAR_LEAST):
                    break
                ask = D_BETA_FAR
            if ask == D_BETA_FAR:
                return _std_far_done(v, other)
            return sd_log1p(dneg(v)) if other else dlog(v)
        else:
            var v = _std_tail_ask[DIST](z, s1, s2, not LOWER, D_BETA_VALUE)
            if not dgt(v, D64_HALF):
                return _std_log_of_tail[DIST](v, False, z, s1, s2, not LOWER)
            return _std_log_of_tail[DIST](_std_tail_ask[DIST](z, s1, s2, LOWER, D_BETA_VALUE), True, z, s1, s2, LOWER)


@always_inline
def _std_log_of_tail[DIST: Int](v: D64, other: Bool, z: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """`six_log_tail`'s answer from v, the tail of side `upper` at z: its own logarithm, or for `other` (v is the complement
    of the tail asked for) log1p of minus it; below 1e-300 through the far logarithm of v's side."""
    if dlt(v, _FAR_LEAST):
        return _std_far_done(_std_tail_ask[DIST](z, s1, s2, upper, D_BETA_FAR), other)
    return sd_log1p(dneg(v)) if other else dlog(v)


# ================================================================ the table


@always_inline
def check_count_rows():
    """core/law_codes.mojo's numbers of the laws on whole numbers are core/discrete_d64.mojo's own (no code at run time)."""
    comptime assert COUNT_FIRST == DISC_FIRST and COUNT_ROWS == DISC_COUNT, (
        "core/law_codes.mojo: COUNT_FIRST and COUNT_ROWS are core/discrete_d64.mojo's DISC_FIRST and DISC_COUNT")
    comptime assert DISC_CDF == ST_CDF and DISC_LOGPMF == ST_LOGPDF, (
        "core/law_codes.mojo: the methods have the numbers core/discrete_d64.mojo gives them (x_prep/stats_rows.mojo names them)")
    comptime assert (disc_row(ST_BINOM) == DISC_BINOM and disc_row(ST_BERNOULLI) == DISC_BERNOULLI
                     and disc_row(ST_POISSON) == DISC_POISSON and disc_row(ST_GEOM) == DISC_GEOM
                     and disc_row(ST_NBINOM) == DISC_NBINOM and disc_row(ST_HYPERGEOM) == DISC_HYPERGEOM
                     and disc_row(ST_RANDINT) == DISC_RANDINT), (
        "core/law_codes.mojo: the codes of the first laws on whole numbers follow core/discrete_d64.mojo's rows")


struct SixLaws(LawTable):
    """Codes 0 .. 12. The reads that the further laws alone answer are named by no caller here (`DIST < ST_MORE` is asked first)."""
    comptime FIRST = 0
    comptime END = ST_MORE

    @staticmethod
    @always_inline
    def ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
        return six_ok[DIST](s1, s2)

    @staticmethod
    @always_inline
    def lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return six_lower[DIST]()

    @staticmethod
    @always_inline
    def upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
        return six_upper[DIST]()

    @staticmethod
    @always_inline
    def cdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_cdf[DIST](z, s1, s2)

    @staticmethod
    @always_inline
    def sf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_sf[DIST](z, s1, s2)

    @staticmethod
    @always_inline
    def ppf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_ppf[DIST](q, s1, s2)

    @staticmethod
    @always_inline
    def isf[DIST: Int](q: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_isf[DIST](q, s1, s2)

    @staticmethod
    @always_inline
    def logpdf[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_logpdf[DIST](z, s1, s2)

    @staticmethod
    @always_inline
    def log_tail[DIST: Int, LOWER: Bool](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return six_log_tail[DIST, LOWER](z, s1, s2)

    @staticmethod
    @always_inline
    def tail_ask[DIST: Int](z: D64, s1: D64, s2: D64, upper: Bool, ask: Int) -> D64:
        return _std_tail_ask[DIST](z, s1, s2, upper, ask)

    @staticmethod
    @always_inline
    def tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return False

    @staticmethod
    @always_inline
    def beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return False

    @staticmethod
    @always_inline
    def word[DIST: Int](s1: D64, s2: D64) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def shape_of_word[DIST: Int](word: D64) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return D64_NAN

    @staticmethod
    @always_inline
    def site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
        comptime assert DIST >= ST_MORE, "core/law_six.mojo: a further law's read"
        return False

    @staticmethod
    @always_inline
    def count_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
        check_count_rows()
        return disc_ok[disc_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_end[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if UPPER:
            return disc_upper[disc_row(DIST)](s1, s2, s3)
        else:
            return disc_lower[disc_row(DIST)](s1, s2, s3)

    @staticmethod
    @always_inline
    def count_eval[DIST: Int, METHOD: Int, INLINED: Bool](x: D64, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
        comptime if INLINED:
            return disc_eval_inlined[disc_row(DIST), METHOD](x, s1, s2, s3, loc)
        else:
            return disc_eval[disc_row(DIST), METHOD](x, s1, s2, s3, loc)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TAIL TABLE'S OPERATION CODES AND METHOD FAMILIES (out of core/special_tails_eval.mojo unchanged, lane w1434, 2027-01-01; that
file's module note says what the codes and the families are). A LEAF: numbers and questions asked of a number, no law's body, so a
file that reads a code (an entry's admission, a run's steps) is not rebuilt by an edit of a law: core/special_tails_eval.mojo
compiles every one of them."""
from core.law_codes import (
    ST_CDF, ST_DIST_ROOM, ST_ISF, ST_LOGCDF, ST_LOGPDF, ST_LOGSF, ST_METHOD_COUNT, ST_PDF, ST_PPF, ST_SF,
)
from core.law_kinds import dist_discrete

comptime ST_BETAINC = 0
comptime ST_BETAINCC = 1
comptime ST_BETAINCINV = 2
comptime ST_BETAINCCINV = 3
comptime ST_GAMMAINC = 4
comptime ST_GAMMAINCC = 5
comptime ST_GAMMAINCINV = 6
comptime ST_GAMMAINCCINV = 7
comptime ST_STDTR = 8
comptime ST_STDTRIT = 9
comptime ST_CHDTR = 10
comptime ST_CHDTRC = 11
comptime ST_CHDTRI = 12
comptime ST_FDTR = 13
comptime ST_FDTRC = 14
comptime ST_FDTRI = 15
comptime ST_GDTR = 16
comptime ST_GDTRC = 17
#: the special functions are codes 0 .. ST_SPECIAL_COUNT - 1 (log_ndtr, once 18, is the elementwise table's since lane w792: it takes
#: a complex argument there)
comptime ST_SPECIAL_COUNT = 18
#: the distribution functions are ST_DIST_BASE + 8 d + m
comptime ST_DIST_BASE = 32
#: the quantile family's two further methods, no operations of this table (core/stats_dist_entry.mojo's median, support and
#: interval at q = c0 + c1 v, and its rvs)
comptime ST_AFFINE = 8
comptime ST_RVS = 9
#: the method families (core/special_tails_eval.mojo THE METHOD FAMILIES)
comptime TF_TAIL = 0
comptime TF_QUANTILE = 1
comptime TF_DENSITY = 2
comptime TF_COUNT = 3
#: the most methods a family has
comptime TF_METHODS = 4
#: one past the last code. Not a dense operation table (the special functions are 0 .. ST_SPECIAL_COUNT - 1, the
#: distributions ST_DIST_BASE + 8 d + m), so it is a limit, not an operation count (tools/ops/check_hand_numbers.py).
#: Of the codes' room, not of the laws there are (lane w1434): the table that holds the laws refuses a code it has none for.
comptime ST_CODE_LIMIT = ST_DIST_BASE + 8 * (ST_DIST_ROOM - 1) + ST_METHOD_COUNT


def method_family(method: Int) -> Int:
    """The family of a method (once per call)."""
    if method == ST_PDF or method == ST_LOGPDF:
        return TF_DENSITY
    if method == ST_PPF or method == ST_ISF or method == ST_AFFINE or method == ST_RVS:
        return TF_QUANTILE
    return TF_TAIL


def family_method(dist: Int, family: Int, k: Int) -> Int:
    """(compile time) Method k < TF_METHODS of a family of distribution `dist`, -1 for none. The discrete distributions have
    the methods `disc_method` names and no draws here."""
    var m = -1
    if family == TF_TAIL:
        m = ST_CDF if k == 0 else (ST_SF if k == 1 else (ST_LOGCDF if k == 2 else ST_LOGSF))
    elif family == TF_QUANTILE:
        m = ST_PPF if k == 0 else (ST_ISF if k == 1 else (ST_AFFINE if k == 2 else ST_RVS))
    elif k < 2:
        m = ST_PDF if k == 0 else ST_LOGPDF
    if dist_discrete(dist) and not disc_method(m):
        return -1
    return m


def disc_method(method: Int) -> Bool:
    """A method the discrete distributions serve (host side, once per call): cdf, sf, ppf, pmf, logpmf."""
    return method == ST_CDF or method == ST_SF or method == ST_PPF or method == ST_PDF or method == ST_LOGPDF


def tails_op_known(op: Int) -> Bool:
    """An operation code of the table (host side, once per call)."""
    if op >= 0 and op < ST_SPECIAL_COUNT:
        return True
    if op >= ST_DIST_BASE and dist_discrete((op - ST_DIST_BASE) // 8):
        return disc_method((op - ST_DIST_BASE) % 8)
    return op >= ST_DIST_BASE and op < ST_CODE_LIMIT and (op - ST_DIST_BASE) % 8 < ST_METHOD_COUNT

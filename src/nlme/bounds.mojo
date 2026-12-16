# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THETA BOUNDS AND FIXED PARAMETERS (lane pmx-gaps-2): the map from the vector the outer optimiser moves (x) to the
outer parameter vector phi every backend reads (nlme/layout.mojo). Typed Mojo, host driver arithmetic only (at most
30 entries; nothing here runs per subject or per record).

Each phi entry is one of:

    FREE_IDENTITY  phi = x                          (an unbounded entry: exactly the optimisation without this map)
    FREE_FIXED     phi held at its initial value; not in x, not in the covariance step, no standard error
    FREE_LOWER     v = lo + exp(x)                  (a lower bound only)
    FREE_UPPER     v = hi - exp(x)                  (an upper bound only)
    FREE_BOTH      v = lo + (hi - lo) / (1 + exp(-x))   (both bounds: the scaled logistic)

with phi = log(v) for a structural THETA (phi holds log THETA; its natural lower bound is 0, so (0, init) is
FREE_IDENTITY and (0, init, hi) is FREE_BOTH with lo = 0) and phi = v for a covariate THETA. This is the
unconstrained transform of bounded parameters that nlmixr2 uses (`expit(x, lo, hi)`, its bounded THETA); NONMEM's own
internal transform of a bounded THETA is described only in its Users Guides (not public), and it is also a smooth
one-to-one map of the open interval onto the line. The maximum of the likelihood inside the bounds does not depend on
which such map is used; only the path of the optimiser does.

A fit with no bound and nothing fixed has `mapped == False`: nlme/driver.mojo `nlme_optimize` and `nlme_covariance`
then run the code they ran before this map existed (a compile-time variant, chosen once per fit).
"""
from checks.numerics import identical_mul64, identical_exp64, identical_log64

comptime FREE_IDENTITY = 0
comptime FREE_FIXED = 1
comptime FREE_LOWER = 2
comptime FREE_UPPER = 3
comptime FREE_BOTH = 4


struct NlmeFree(Copyable, Movable):
    """Per phi entry its transform code, bounds and whether phi is the log of the bounded value; `idx` the free
    entries in x order; `hold` the starting phi (the value of every fixed entry)."""
    var mapped: Bool
    var p: Int
    var code: List[Int]
    var lo: List[Float64]
    var hi: List[Float64]
    var log_out: List[Bool]
    var hold: List[Float64]
    #: the structural THETAs' initial values as the settings give them (lane SFIX-BIO): a FIXED THETA reports this
    #: value exactly (theta_fixed's contract: "keeps its initial value"); exp(log(v)) of `hold` rounds (20.0 came back
    #: 19.999999999999996). Empty without a map
    var given: List[Float64]
    var idx: List[Int]

    def __init__(out self):
        """No map: every phi entry free and unbounded."""
        self.mapped = False
        self.p = 0
        self.code = List[Int]()
        self.lo = List[Float64]()
        self.hi = List[Float64]()
        self.log_out = List[Bool]()
        self.hold = List[Float64]()
        self.given = List[Float64]()
        self.idx = List[Int]()

    def n_free(self) -> Int:
        return len(self.idx)


@always_inline
def _logistic(x: Float64) -> Float64:
    """1 / (1 + exp(-x)) without overflow."""
    if x >= Float64(0.0):
        return Float64(1.0) / (Float64(1.0) + identical_exp64(-x))
    var e = identical_exp64(x)
    return e / (Float64(1.0) + e)


@always_inline
def _value(fr: NlmeFree, i: Int, x: Float64) -> Float64:
    """The bounded value v of phi entry i at free coordinate x."""
    var c = fr.code[i]
    if c == FREE_LOWER:
        return fr.lo[i] + identical_exp64(x)
    if c == FREE_UPPER:
        return fr.hi[i] - identical_exp64(x)
    if c == FREE_BOTH:
        return fr.lo[i] + identical_mul64(fr.hi[i] - fr.lo[i], _logistic(x))
    return x


@always_inline
def _dvalue(fr: NlmeFree, i: Int, x: Float64) -> Float64:
    """dv / dx of phi entry i at free coordinate x."""
    var c = fr.code[i]
    if c == FREE_LOWER:
        return identical_exp64(x)
    if c == FREE_UPPER:
        return -identical_exp64(x)
    if c == FREE_BOTH:
        var s = _logistic(x)
        return identical_mul64(fr.hi[i] - fr.lo[i], identical_mul64(s, Float64(1.0) - s))
    return Float64(1.0)


def nlme_free_x(fr: NlmeFree, phi: List[Float64]) -> List[Float64]:
    """The free coordinates x of a phi whose bounded entries lie strictly inside their bounds (nlme/settings.mojo
    checks the initial estimates)."""
    var x = List[Float64](capacity=len(fr.idx))
    for j in range(len(fr.idx)):  # driver-loop: over the free outer parameters
        var i = fr.idx[j]
        var c = fr.code[i]
        var v = identical_exp64(phi[i]) if fr.log_out[i] and c != FREE_IDENTITY else phi[i]
        if c == FREE_LOWER:
            x.append(identical_log64(v - fr.lo[i]))
        elif c == FREE_UPPER:
            x.append(identical_log64(fr.hi[i] - v))
        elif c == FREE_BOTH:
            x.append(identical_log64((v - fr.lo[i]) / (fr.hi[i] - v)))
        else:
            x.append(phi[i])
    return x^


def nlme_free_phi(fr: NlmeFree, x: List[Float64]) -> List[Float64]:
    """phi at free coordinates x: fixed entries at their held values, the others through their transforms."""
    var phi = fr.hold.copy()
    for j in range(len(fr.idx)):  # driver-loop: over the free outer parameters
        var i = fr.idx[j]
        if fr.code[i] == FREE_IDENTITY:
            phi[i] = x[j]
        else:
            var v = _value(fr, i, x[j])
            phi[i] = identical_log64(v) if fr.log_out[i] else v
    return phi^


def nlme_free_chain(fr: NlmeFree, x: List[Float64], g_phi: List[Float64], mut g: List[Float64]):
    """dOFV/dx from dOFV/dphi (the chain rule through each entry's transform)."""
    for j in range(len(fr.idx)):  # driver-loop: over the free outer parameters
        var i = fr.idx[j]
        if fr.code[i] == FREE_IDENTITY:
            g[j] = g_phi[i]
        else:
            var d = _dvalue(fr, i, x[j])
            if fr.log_out[i]:
                d = d / _value(fr, i, x[j])
            g[j] = identical_mul64(g_phi[i], d)



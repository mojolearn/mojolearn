# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One subject's predictions, residuals and simulation (lane nlme-1): the
bodies the post-fit diagnostics, `predict` and `simulate` run, one device
thread or one host task per subject, as the objective (nlme/subject.mojo).

PER RECORD (every record, dose and observation alike; a dose record's f includes its own bolus, as NONMEM's):
    PRED   f(t; THETA, eta = 0), the population prediction
    IPRED  f(t; THETA, eta-hat), the individual prediction
PER OBSERVATION (NaN on other records):
    IWRES  (DV - IPRED) / sqrt(V(IPRED))
    CWRES  the conditional weighted residuals (Hooker, Staatz and Karlsson,
           Pharm Res 2007): C^(-1/2) (y - f(eta-hat) + G eta-hat) with
           C = G OMEGA G' + diag(V) and C^(1/2) its Cholesky factor; V at
           IPRED for FOCEI, at PRED for FO and FOCE.

THE CHOLESKY FACTOR WITHOUT AN n x n MATRIX. C = D^(1/2) (I + U U') D^(1/2)
with D = diag V and U = D^(-1/2) G L (L the factor of OMEGA, q columns). The
factor of I + U U' is the product of q factors of identity-plus-rank-one
matrices, each applied in one ordered pass over the subject's observations:
for I + u u', L_jj = r_j = sqrt(1 + (u_j pi_j)^2) and L_jk = u_j beta_k (k < j)
with pi_j = 1 / prod_{k<j} r_k and beta_k = u_k pi_k^2 / r_k (the rank-one
update of the identity's factor, solved forward: x_j = (b_j - u_j acc) / r_j,
acc += beta_j x_j). The residual vector and the remaining columns of U go
through each factor in turn. O(n q^2) per subject, no n x n storage.

SIMULATION draws eta = L z and DV = f + sqrt(V(f)) eps with z, eps standard
normal from a counter-based generator (splitmix64 of seed, subject, index;
Box-Muller in the family's float32 arithmetic), so every column and every
vendor draws the same numbers for the same seed whatever the launch shape.
"""
from nlme.arith import ml, ad, lg, sq, sqr, is_finite32
from nlme.layout import DG_IWRES, DG_STRIDE
from nlme.spec import NF, NI
from nlme.subject import _is_obs
from checks.numerics import identical_cos

# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: `nlme_subject_diagnostics`, `nlme_subject_ebv`, `nlme_subject_simulate` over K-jets: the predictions, residuals, EBV variances and simulation are tasks of nlme/passes.mojo's subject stage and its value-only simulation stage; code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


def nlme_subject_stats(ri: NI, dg: NF, r0: Int, r1: Int, eta: NF, q: Int, dst: NF):
    """The shrinkage sums of one subject into dst[0 .. 3 + 2q): sum IWRES,
    sum IWRES^2 and the count over its observations (record order), then
    eta_a and eta_a^2."""
    var s1 = Float32(0.0)
    var s2 = Float32(0.0)
    var cnt = Float32(0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var w = dg[unsafe_offset=r * DG_STRIDE + DG_IWRES]
        if not is_finite32(w):
            continue
        s1 = ad(s1, w)
        s2 = ad(s2, sqr(w))
        cnt = ad(cnt, Float32(1.0))
    dst[unsafe_offset=0] = s1
    dst[unsafe_offset=1] = s2
    dst[unsafe_offset=2] = cnt
    for a in range(q):
        dst[unsafe_offset=3 + a] = eta[unsafe_offset=a]
        dst[unsafe_offset=3 + q + a] = sqr(eta[unsafe_offset=a])


@always_inline
def _mix64(x0: UInt64) -> UInt64:
    """splitmix64's finaliser (integer arithmetic: exact on every column)."""
    var z = x0 + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def _uniform(seed: UInt64, stream: UInt64, idx: UInt64) -> Float32:
    """A uniform in (0, 1): 24 bits of the mixed counter, plus half a step."""
    var h = _mix64(_mix64(seed ^ (stream * UInt64(0xD1B54A32D192ED03))) + idx)
    var top = Float32(Int((h >> 40) & UInt64(0xFFFFFF)))
    return ad(ml(top, Float32(5.9604644775390625e-08)), Float32(2.98023223876953125e-08))


@always_inline
def nlme_normal(seed: UInt64, stream: UInt64, idx: UInt64) -> Float32:
    """A standard normal (Box-Muller, the cosine branch)."""
    var u1 = _uniform(seed, stream, idx * UInt64(2))
    var u2 = _uniform(seed, stream, idx * UInt64(2) + UInt64(1))
    var rad = sq(ml(Float32(-2.0), lg(u1)))
    return ml(rad, identical_cos(ml(Float32(6.2831854820251465), u2)))

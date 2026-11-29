# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OUTER ESTIMATION (lane nlme-1): the driver loop over outer iterations,
the covariance step and the reported estimates. Host code over the outer
parameters only (at most 30): every pass over subjects or records is one call
of the backend (`NlmeBackend`: one launch per pass on the device column, one
parallel split on the host column), and the backend returns the subject sums
already reduced in the fixed tree of nlme/reduce.mojo.

OPTIMISER. BFGS on the inverse Hessian with exact gradients (the subject
bodies), a backtracking Armijo line search (c = 1e-4, halving, at most 30
trials; a non-finite objective is a rejected trial), the first direction
scaled so its largest component is 0.1 and the first update scaled by
y's / y'y (Nocedal and Wright 6.20). An update with y's <= 1e-10 |s| |y| is
skipped. Stops (status): 0 the OFV changed by at most tol (1 + |OFV|) on two
accepted steps in a row; 1 the largest gradient component times
max(1, |phi_i|) is at most tol (1 + |OFV|); 2 max_iter reached; 3 the line
search found no decrease. The etas of each accepted point warm-start the next
evaluation (the backend's `accept`).

The driver arithmetic is float64 with pinned products (checks/numerics.mojo
identical_mul64), portable exp / log (identical_exp64, identical_log64) and
IEEE division and square root: the same bits on every host. The device
column and the host column hand it the same float32 sums.

COVARIANCE STEP. NONMEM's $COV MATRIX=S: cov(phi) = 4 S^-1 with
S = sum_i g_i g_i' over the subjects' exact OFV gradients at the estimate
(the subject sums of the backend's `cross_products`). The covariance of the
reported THETA, OMEGA and SIGMA (variances) is J cov(phi) J' with J the
Jacobian of the reported values in phi; standard errors are its diagonal's
square roots. The R matrix (the OFV Hessian) and the sandwich R^-1 S R^-1 need
third derivatives of the predictions and are NOT DONE (lane RESULT).
"""
from std.math import sqrt
from checks.numerics import identical_mul64, identical_exp64, identical_log64
from nlme.layout import MQ, OUT_STRIDE, ERROR_ADDITIVE, ERROR_PROPORTIONAL


trait NlmeObjective(Movable):
    """What the outer optimiser `nlme_optimize` calls: an objective and its
    gradient over phi, and the acceptance of a point. Every `NlmeBackend`
    is one; the SAEM M-step's complete-data objective (nlme/saem_driver.mojo
    `SaemBackend`, lane saem-1) is another."""

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        """The subject sums of [OFV_i, dOFV_i/dphi] (OUT_STRIDE words); the
        etas found are kept as the trial etas."""
        ...

    def accept(mut self) raises:
        """The trial etas of the last evaluation become the warm start."""
        ...


trait NlmeBackend(NlmeObjective):
    """One column's passes over the subjects (nlme/host_backend.mojo,
    nlme/device_backend.mojo)."""

    def cross_products(mut self, p: Int) raises -> List[Float32]:
        """sum_i g_i g_i' (p x p, row-major) of the last evaluation's
        per-subject gradients."""
        ...

    def diagnostics(mut self, phi: List[Float32], posthoc: Bool, residuals: Bool) raises -> List[Float32]:
        """PRED, IPRED, IWRES, CWRES of every sorted record (DG_STRIDE words)
        at the accepted etas (searched first when `posthoc`)."""
        ...

    def stats(mut self, q: Int) raises -> List[Float32]:
        """Subject sums of [sum IWRES, sum IWRES^2, observation count, eta_a
        (q), eta_a^2 (q)] of the last diagnostics."""
        ...

    def etas(mut self) raises -> List[Float32]:
        """The accepted etas (n_sub x MQ)."""
        ...

    def set_etas(mut self, eta: List[Float32]) raises:
        """Replace the accepted etas (n_sub x MQ)."""
        ...

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        """Simulated DV of every sorted record (NaN off observations), n_rep replicates one after another
        (replicate r at [r n_rec, (r + 1) n_rec)); replicate 0's
        drawn etas become the accepted etas."""
        ...


@always_inline
def _m(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


def _phi32(phi: List[Float64]) -> List[Float32]:
    var out = List[Float32](capacity=len(phi))
    for i in range(len(phi)):  # driver-loop: over the outer parameters
        out.append(Float32(phi[i]))
    return out^


@fieldwise_init
struct NlmeOptions(Copyable, Movable):
    var max_iter: Int
    var tol: Float64
    var covariance: Bool


struct NlmeFitResult(Movable):
    var phi: List[Float64]
    var ofv: Float64
    var grad: List[Float64]
    var n_iter: Int
    var n_eval: Int
    var status: Int
    var rep: List[Float64]
    var se: List[Float64]
    var cov_rep: List[Float64]
    var cov_ok: Bool
    var eta: List[Float32]
    var dg: List[Float32]
    var eta_shrinkage: List[Float64]
    var eps_shrinkage: Float64

    def __init__(out self):
        self.phi = List[Float64]()
        self.ofv = Float64(0.0)
        self.grad = List[Float64]()
        self.n_iter = 0
        self.n_eval = 0
        self.status = 2
        self.rep = List[Float64]()
        self.se = List[Float64]()
        self.cov_rep = List[Float64]()
        self.cov_ok = False
        self.eta = List[Float32]()
        self.dg = List[Float32]()
        self.eta_shrinkage = List[Float64]()
        self.eps_shrinkage = Float64(0.0)


def _eval[B: NlmeObjective](mut be: B, phi: List[Float64], p: Int, mut g: List[Float64]) raises -> Float64:
    var sums = be.evaluate(_phi32(phi), True)
    for i in range(p):  # driver-loop: over the outer parameters
        g[i] = Float64(sums[1 + i])
    return Float64(sums[0])


@always_inline
def _finite64(x: Float64) -> Bool:
    return (x - x) == Float64(0.0)


def nlme_optimize[B: NlmeObjective](mut be: B, phi0: List[Float64], p: Int, opts: NlmeOptions,
                                  mut res: NlmeFitResult) raises:
    """Minimise the OFV over phi from phi0 (module note); fills phi, ofv,
    grad, n_iter, n_eval and status of `res`."""
    var phi = phi0.copy()
    var g = List[Float64](length=p, fill=Float64(0.0))
    var f = _eval(be, phi, p, g)
    var n_eval = 1
    if not _finite64(f):
        raise Error("ValueError: the objective is not finite at the initial estimates; check THETA, OMEGA, "
                    "SIGMA and the data")
    be.accept()
    var h = List[Float64](length=p * p, fill=Float64(0.0))
    var gmax = Float64(0.0)
    for i in range(p):  # driver-loop: over the outer parameters
        gmax = max(gmax, abs(g[i]))
    var h0 = Float64(0.1) / max(gmax, Float64(1e-12))
    for i in range(p):  # driver-loop: over the outer parameters
        h[i * p + i] = h0
    var first_update = True
    var small = 0
    var status = 2
    var it = 0
    var gn = List[Float64](length=p, fill=Float64(0.0))
    var d = List[Float64](length=p, fill=Float64(0.0))
    var trial = List[Float64](length=p, fill=Float64(0.0))
    while it < opts.max_iter:  # driver-loop: over outer iterations
        it += 1
        # gradient test
        var gscaled = Float64(0.0)
        for i in range(p):  # driver-loop: over the outer parameters
            gscaled = max(gscaled, _m(abs(g[i]), max(Float64(1.0), abs(phi[i]))))
        if gscaled <= _m(opts.tol, Float64(1.0) + abs(f)):
            status = 1
            it -= 1
            break
        # direction d = -H g; a non-descent direction restarts H
        var slope = Float64(0.0)
        for i in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for j in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(h[i * p + j], g[j])
            d[i] = -acc
            slope = slope + _m(g[i], d[i])
        if not (slope < Float64(0.0)):
            gmax = Float64(0.0)
            for i in range(p):  # driver-loop: over the outer parameters
                gmax = max(gmax, abs(g[i]))
            h0 = Float64(0.1) / max(gmax, Float64(1e-12))
            slope = Float64(0.0)
            for i in range(p):  # driver-loop: over the outer parameters
                for j in range(p):  # driver-loop: over the outer parameters
                    h[i * p + j] = h0 if i == j else Float64(0.0)
                d[i] = -_m(h0, g[i])
                slope = slope + _m(g[i], d[i])
            first_update = True
        var t = Float64(1.0)
        var accepted = False
        var fn = f
        for _ in range(30):  # driver-loop: over one line search's halvings
            for i in range(p):  # driver-loop: over the outer parameters
                trial[i] = phi[i] + _m(t, d[i])
            fn = _eval(be, trial, p, gn)
            n_eval += 1
            if _finite64(fn) and fn <= f + _m(Float64(1e-4), _m(t, slope)):
                accepted = True
                break
            t = _m(t, Float64(0.5))
        if not accepted:
            status = 3
            break
        be.accept()
        # BFGS update of H with s = t d, y = gn - g
        var sy = Float64(0.0)
        var ss = Float64(0.0)
        var yy = Float64(0.0)
        var s = List[Float64](length=p, fill=Float64(0.0))
        var y = List[Float64](length=p, fill=Float64(0.0))
        for i in range(p):  # driver-loop: over the outer parameters
            s[i] = trial[i] - phi[i]
            y[i] = gn[i] - g[i]
            sy = sy + _m(s[i], y[i])
            ss = ss + _m(s[i], s[i])
            yy = yy + _m(y[i], y[i])
        if sy > _m(Float64(1e-10), sqrt(_m(ss, yy))):
            if first_update:
                var scale = sy / yy
                for i in range(p):  # driver-loop: over the outer parameters
                    for j in range(p):  # driver-loop: over the outer parameters
                        h[i * p + j] = scale if i == j else Float64(0.0)
                first_update = False
            var rho = Float64(1.0) / sy
            var hy = List[Float64](length=p, fill=Float64(0.0))
            var yhy = Float64(0.0)
            for i in range(p):  # driver-loop: over the outer parameters
                var acc = Float64(0.0)
                for j in range(p):  # driver-loop: over the outer parameters
                    acc = acc + _m(h[i * p + j], y[j])
                hy[i] = acc
                yhy = yhy + _m(y[i], acc)
            var c = _m(_m(rho, rho), yhy) + rho
            for i in range(p):  # driver-loop: over the outer parameters
                for j in range(p):  # driver-loop: over the outer parameters
                    var upd = _m(rho, _m(s[i], hy[j]) + _m(hy[i], s[j]))
                    h[i * p + j] = h[i * p + j] - upd + _m(c, _m(s[i], s[j]))
        var change = abs(f - fn)
        for i in range(p):  # driver-loop: over the outer parameters
            phi[i] = trial[i]
            g[i] = gn[i]
        f = fn
        if change <= _m(opts.tol, Float64(1.0) + abs(f)):
            small += 1
            if small >= 2:
                status = 0
                break
        else:
            small = 0
    res.phi = phi^
    res.ofv = f
    res.grad = g^
    res.n_iter = it
    res.n_eval = n_eval
    res.status = status


def _chol64(mut a: List[Float64], p: Int) -> Bool:
    for j in range(p):  # driver-loop: over the outer parameters
        var dd = a[j * p + j]
        for k in range(j):  # driver-loop: over the outer parameters
            dd = dd - _m(a[j * p + k], a[j * p + k])
        if not (dd > Float64(0.0)) or not _finite64(dd):
            return False
        var l = sqrt(dd)
        a[j * p + j] = l
        for i in range(j + 1, p):  # driver-loop: over the outer parameters
            var s = a[i * p + j]
            for k in range(j):  # driver-loop: over the outer parameters
                s = s - _m(a[i * p + k], a[j * p + k])
            a[i * p + j] = s / l
    return True


def _chol64_inverse(l: List[Float64], p: Int) -> List[Float64]:
    var inv = List[Float64](length=p * p, fill=Float64(0.0))
    var y = List[Float64](length=p, fill=Float64(0.0))
    var x = List[Float64](length=p, fill=Float64(0.0))
    for c in range(p):  # driver-loop: over the outer parameters
        for i in range(p):  # driver-loop: over the outer parameters
            var s = Float64(1.0) if i == c else Float64(0.0)
            for k in range(i):  # driver-loop: over the outer parameters
                s = s - _m(l[i * p + k], y[k])
            y[i] = s / l[i * p + i]
        for ii in range(p):  # driver-loop: over the outer parameters
            var i = p - 1 - ii
            var s = y[i]
            for k in range(i + 1, p):  # driver-loop: over the outer parameters
                s = s - _m(l[k * p + i], x[k])
            x[i] = s / l[i * p + i]
        for r in range(p):  # driver-loop: over the outer parameters
            inv[r * p + c] = x[r]
    return inv^


@fieldwise_init
struct NlmeShape(Copyable, Movable):
    var k: Int
    var c: Int
    var q: Int
    var full: Bool
    var error: Int
    var nom: Int
    var nsig: Int
    var p: Int


def _omega_index(sh: NlmeShape, pi: Int) -> Tuple[Int, Int]:
    """(row, column) of OMEGA parameter pi (phi order, relative to the OMEGA block)."""
    if pi < sh.q:
        return (pi, pi)
    var idx = sh.q
    for a in range(1, sh.q):  # driver-loop: over OMEGA's rows
        for b in range(a):  # driver-loop: over OMEGA's columns
            if idx == pi:
                return (a, b)
            idx += 1
    return (0, 0)


def nlme_omega_factor(sh: NlmeShape, phi: List[Float64]) -> List[Float64]:
    """OMEGA's Cholesky factor L (MQ x MQ, row-major) in float64."""
    var l = List[Float64](length=MQ * MQ, fill=Float64(0.0))
    var om = sh.k + sh.c
    for pi in range(sh.nom):  # driver-loop: over the OMEGA parameters
        var at = _omega_index(sh, pi)
        var a = at[0]
        var b = at[1]
        if a == b:
            l[a * MQ + a] = identical_exp64(phi[om + pi])
        else:
            l[a * MQ + b] = phi[om + pi]
    return l^


def nlme_omega(sh: NlmeShape, phi: List[Float64]) -> List[Float64]:
    """OMEGA = L L' (q x q, row-major)."""
    var l = nlme_omega_factor(sh, phi)
    var om = List[Float64](length=sh.q * sh.q, fill=Float64(0.0))
    for a in range(sh.q):  # driver-loop: over OMEGA's rows
        for b in range(sh.q):  # driver-loop: over OMEGA's columns
            var acc = Float64(0.0)
            for c in range(min(a, b) + 1):  # driver-loop: over L's columns
                acc = acc + _m(l[a * MQ + c], l[b * MQ + c])
            om[a * sh.q + b] = acc
    return om^


def nlme_reported(sh: NlmeShape, phi: List[Float64], mut jac: List[Float64]) -> List[Float64]:
    """The reported estimates (THETA, the covariate THETAs, the OMEGA entries
    of phi's OMEGA block (diagonal, then the strict lower entries of a full
    block), the SIGMA variances) and their Jacobian in phi (p x p) into `jac`."""
    var p = sh.p
    var rep = List[Float64](length=p, fill=Float64(0.0))
    for i in range(p * p):  # driver-loop: over the Jacobian's entries (p <= 30)
        jac[i] = Float64(0.0)
    for k in range(sh.k):  # driver-loop: over the structural parameters
        var th = identical_exp64(phi[k])
        rep[k] = th
        jac[k * p + k] = th
    for c in range(sh.c):  # driver-loop: over the covariate effects
        rep[sh.k + c] = phi[sh.k + c]
        jac[(sh.k + c) * p + sh.k + c] = Float64(1.0)
    var l = nlme_omega_factor(sh, phi)
    var om = sh.k + sh.c
    for ri in range(sh.nom):  # driver-loop: over the reported OMEGA entries
        var at = _omega_index(sh, ri)
        var a = at[0]
        var b = at[1]
        var acc = Float64(0.0)
        for c in range(min(a, b) + 1):  # driver-loop: over L's columns
            acc = acc + _m(l[a * MQ + c], l[b * MQ + c])
        rep[om + ri] = acc
        for pi in range(sh.nom):  # driver-loop: over the OMEGA parameters
            var xy = _omega_index(sh, pi)
            var x = xy[0]
            var yy = xy[1]
            var e = l[x * MQ + x] if x == yy else Float64(1.0)
            var dd = Float64(0.0)
            if a == x:
                dd = dd + l[b * MQ + yy]
            if b == x:
                dd = dd + l[a * MQ + yy]
            jac[(om + ri) * p + om + pi] = _m(e, dd)
    var sg = om + sh.nom
    for si in range(sh.nsig):  # driver-loop: over the residual parameters
        var v = identical_exp64(_m(Float64(2.0), phi[sg + si]))
        rep[sg + si] = v
        jac[(sg + si) * p + sg + si] = _m(Float64(2.0), v)
    return rep^


def nlme_covariance[B: NlmeBackend](mut be: B, sh: NlmeShape, mut res: NlmeFitResult) raises:
    """The covariance step at res.phi (module note): re-evaluates the
    gradients at the estimate, forms S, and fills rep, se, cov_rep, cov_ok."""
    var p = sh.p
    var g = List[Float64](length=p, fill=Float64(0.0))
    _ = _eval(be, res.phi, p, g)
    be.accept()
    var jac = List[Float64](length=p * p, fill=Float64(0.0))
    res.rep = nlme_reported(sh, res.phi, jac)
    res.se = List[Float64](length=p, fill=Float64(0.0))
    res.cov_rep = List[Float64](length=p * p, fill=Float64(0.0))
    var s32 = be.cross_products(p)
    var s = List[Float64](length=p * p, fill=Float64(0.0))
    for i in range(p * p):  # driver-loop: over S's entries (p <= 30)
        s[i] = Float64(s32[i])
    var nan = Float64(0.0) / Float64(0.0)
    if not _chol64(s, p):
        res.cov_ok = False
        for i in range(p):  # driver-loop: over the outer parameters
            res.se[i] = nan
        for i in range(p * p):  # driver-loop: over the covariance's entries
            res.cov_rep[i] = nan
        return
    var sinv = _chol64_inverse(s, p)
    # cov(phi) = 4 S^-1; cov(rep) = J cov(phi) J'
    var jc = List[Float64](length=p * p, fill=Float64(0.0))
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(jac[i * p + k], _m(Float64(4.0), sinv[k * p + j]))
            jc[i * p + j] = acc
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(jc[i * p + k], jac[j * p + k])
            res.cov_rep[i * p + j] = acc
        var v = res.cov_rep[i * p + i]
        res.se[i] = sqrt(v) if v >= Float64(0.0) else nan
    res.cov_ok = True


def nlme_shrinkage(sums: List[Float32], q: Int, n_sub: Int, omega: List[Float64], mut res: NlmeFitResult):
    """ETA shrinkage 1 - sd(eta-hat_a) / sqrt(OMEGA_aa) (sd over the subjects,
    divisor n) and EPS shrinkage 1 - sd(IWRES) (over the observations)."""
    res.eta_shrinkage = List[Float64](length=q, fill=Float64(0.0))
    var n = Float64(n_sub)
    for a in range(q):  # driver-loop: over the etas
        var mean = Float64(sums[3 + a]) / n
        var m2 = Float64(sums[3 + q + a]) / n
        var var_ = max(Float64(0.0), m2 - _m(mean, mean))
        res.eta_shrinkage[a] = Float64(1.0) - sqrt(var_) / sqrt(omega[a * q + a])
    var nobs = Float64(sums[2])
    if nobs > Float64(0.0):
        var mean = Float64(sums[0]) / nobs
        var m2 = Float64(sums[1]) / nobs
        res.eps_shrinkage = Float64(1.0) - sqrt(max(Float64(0.0), m2 - _m(mean, mean)))

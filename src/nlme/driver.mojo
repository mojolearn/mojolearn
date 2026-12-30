# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
max(1, |phi_i|) is at most tol (1 + |OFV|), or (also 0) the line search found
no decrease where the step's predicted decrease is within twice the OFV's
resolution max(tol, NLME_OFV_FLOOR) (1 + |OFV|); 2 max_iter reached; 3 the line
search found no decrease of a predicted decrease above that. The etas of each accepted point warm-start the next
evaluation (the backend's `accept`).

The driver arithmetic is float64 with pinned products (checks/numerics.mojo
identical_mul64), portable exp / log (identical_exp64, identical_log64) and
IEEE division and square root: the same bits on every host. The device
column and the host column hand it the same float32 sums.

COVARIANCE STEP (lanes nlme-1, nlme-2), NONMEM's $COV forms: the default
sandwich R^-1 S R^-1, MATRIX=R 2 R^-1, MATRIX=S 4 S^-1. S = sum_i g_i g_i'
over the subjects' exact OFV gradients at the estimate (the subject sums of
the backend's `cross_products`); R = d2 OFV / dphi2, the central difference of
the exact gradient (`NLME_R_STEP`). The covariance of the reported THETA,
OMEGA and SIGMA (variances) is J cov(phi) J' with J the Jacobian of the
reported values in phi; standard errors are its diagonal's square roots; the
correlation matrix, its eigenvalues and condition number follow. A form whose
matrix is not positive definite fails with NONMEM's message, never replaced.

OFV RESOLUTION (lane nlme-2). Each subject's OFV is a compensated float32 sum
with its low word; the subject tree carries the low word and the tree's own
rounding errors (nlme/reduce.mojo), so the OFV the driver sees has no rounding
from the sums over records and subjects: what is left is each subject's
float32 evaluation (about 1e-7 of its own terms, independent across
subjects). The default tol 1e-6 is ten times that floor.
"""
from std.math import sqrt
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from checks.numerics import identical_mul64, identical_exp64, identical_log64
from cholesky.chol_cell import chol_factor64, chol_inverse64  # lane w886: the one small float64 Cholesky
from core.sym_jacobi64 import sym_jacobi64
from nlme.layout import MQ, OUT_STRIDE, OUT_LO, ERROR_ADDITIVE, ERROR_PROPORTIONAL, COVMAT_SANDWICH, COVMAT_R, COVMAT_S
from nlme.layout import DG_DATA_BASE, DG_DATA_DIFF  # lane w1120c: the data run's words (`nlme_data_derivative`)
from nlme.arith import is_over32
from nlme.bounds import NlmeFree, nlme_free_phi, nlme_free_chain
from nlme.records import NlmeRecords  # the records a fit hands on (`NlmeFitResult.records`)


#: the OFV's relative resolution (the module note's OFV RESOLUTION: each subject's float32 evaluation, about 1e-7 of
#: its own terms); the line search's no-decrease test reads it (lane w612a)
comptime NLME_OFV_FLOOR = Float64(1.0e-7)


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

    def ebv(mut self, phi: List[Float32], q: Int) raises -> List[Float32]:
        """Lane pmx-gaps-2, once per fit after `stats`: subject sums of the conditional variances of the q random
        effects at the accepted etas (nlme/diagnostics.mojo `nlme_subject_ebv`), for NONMEM's EBV shrinkage."""
        ...

    def set_etas(mut self, eta: List[Float32]) raises:
        """Replace the accepted etas (n_sub x MQ)."""
        ...

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        """Simulated DV of every sorted record (NaN off observations), n_rep replicates one after another
        (replicate r at [r n_rec, (r + 1) n_rec)); replicate 0's
        drawn etas become the accepted etas."""
        ...

    def overflow_id(self) -> Float64:
        """Lane w802: the ID of the first subject (ID order) whose dosing queue overflowed in the first of this
        backend's objective evaluations whose sum was the overflow word (nlme/arith.mojo `over32`); NaN while no
        evaluation's was. The backend notes it in `evaluate`, from the sum it returns anyway."""
        ...

    def data_stage(mut self, word: Int, minus: Bool, scale: Float32) raises:
        """Lane w1120c, the data run alone (`nlme_data_derivative`): d OFV / d DV of every record at the point of the
        last `evaluate` WITH the gradient, read at that evaluation's own etas (so before any `accept`), into word
        `word` of the records' diagnostics words; with `minus` the word takes (what it held - this point's value)
        times `scale` (nlme/passes.mojo `pas_stage_data`, nlme/laplace_hd.mojo `lap_stage_data`). One pass over the
        subjects; nothing is read."""
        ...

    def data_words(mut self) raises -> List[Float32]:
        """The records' diagnostics words as the data stages left them (DG_STRIDE words a sorted record; nlme/
        layout.mojo DG_DATA_*): one read."""
        ...

    def fo_tangent(mut self, word: Int, along: List[Float32]) raises -> List[Float32]:
        """Audit w1120d, the data run of a first-order fit alone: the derivative of every record's d OFV / d DV along
        the direction `along` of phi, in closed form (nlme/passes.mojo `pas_stage_fo_tangent`), at the point of the last
        `evaluate`, into word `word` of the records' diagnostics words; then those words, as `data_words`."""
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
    var matrix: Int              # COVMAT_* (nlme/layout.mojo; lane nlme-2)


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
    var corr: List[Float64]      # lane nlme-2: correlation of the reported estimates
    var eig: List[Float64]       # its eigenvalues, ascending
    var cond: Float64            # largest / smallest eigenvalue
    var cov_message: String      # "" when the step succeeded or was not run
    var n_est: Int               # lane pmx-gaps-2: estimated parameters (the free ones); -1: all p of the shape
    # lane pmx-gaps-2: NONMEM's shrinkage forms beside eta_shrinkage (ETASHRINKSD) and eps_shrinkage (EPSSHRINKSD)
    var eta_shrinkage_vr: List[Float64]   # ETASHRINKVR
    var ebv_shrinkage: List[Float64]      # EBVSHRINKSD
    var ebv_shrinkage_vr: List[Float64]   # EBVSHRINKVR
    var eps_shrinkage_vr: Float64         # EPSSHRINKVR
    # lane w802: the ID of the subject whose dosing queue overflowed at a point the search tried and rejected (the
    # backend's `overflow_id`), NaN for none: the fit's one notice (nlme/fit_entry.mojo `_pack`)
    var queue_id: Float64
    # lane w1116c: what the covariance step computed on its way and a gradient through the fit reads, kept as they are
    # (moves, no arithmetic): R^-1, the inverse of the OFV's Hessian in phi over the free entries (n x n; empty when
    # the step computed no R: MATRIX=S, a failed or absent step), and J = d reported / d phi (p x p). The member
    # makes ofv_hessian_inverse_ = J R^-1 J' from them at its first read (nlme/nlme_member.mojo `_ofv_hinv_export`)
    var r_inv: List[Float64]
    var r_jac: List[Float64]
    # audit w1120d: the records this fit read, back from the backend that held them (a move: the fit dropped them there
    # before), for the member's data run (nlme/fit_entry.mojo `nlme_data_run`); empty after a SAEM fit
    var records: NlmeRecords
    # lane w1120c, THE DATA RUN's answer (`nlme_data_derivative`; empty after a fit): the records' diagnostics words
    # after the stage at the estimates (word DG_DATA_BASE: d OFV / d DV) and, one list per free estimate, after the
    # stage or the pair of stages along it (word DG_DATA_DIFF: d2 OFV / d(that estimate) d DV), each DG_STRIDE words a
    # SORTED record as the backend answered it (moves, no arithmetic on the host); `data_idx`: which estimate each is
    var data_base: List[Float32]
    var data_rows: List[List[Float32]]
    var data_idx: List[Int]

    def __init__(out self):
        self.records = NlmeRecords()
        self.data_base = List[Float32]()
        self.data_rows = List[List[Float32]]()
        self.data_idx = List[Int]()
        self.r_inv = List[Float64]()
        self.r_jac = List[Float64]()
        self.queue_id = nan_f64()
        self.n_est = -1
        self.eta_shrinkage_vr = List[Float64]()
        self.ebv_shrinkage = List[Float64]()
        self.ebv_shrinkage_vr = List[Float64]()
        self.eps_shrinkage_vr = Float64(0.0)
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
        self.corr = List[Float64]()
        self.eig = List[Float64]()
        self.cond = nan_f64()
        self.cov_message = String("")


def nlme_first_over(rows: List[Float32], n_sub: Int) -> Int:
    """Lane w802: the first subject (ID order) whose objective word is the overflow word (nlme/arith.mojo `over32`)
    among the subjects' rows of one evaluation, -1 for none. Serial by nature and never on a fit's usual path: a
    backend calls it once per fit, after the first evaluation whose SUM was the overflow word, to name the
    subject."""
    for t in range(n_sub):  # driver-loop: over the subjects' objective words (once per fit, on the overflow path)
        if is_over32(rows[t * OUT_STRIDE]):
            return t
    return -1


def _id_text(subject: Float64) -> String:
    """A subject's ID as the data gave it: a whole number without its fraction."""
    if subject == Float64(Int(subject)):
        return String(Int(subject))
    return String(subject)


def nlme_overflow_cause(subject: Float64) -> String:
    """Lane w802: the one sentence that names the subject and the cause of the overflow word (the refusal at the
    initial estimates, nlme/fit.mojo `nlme_fit_on`; the fit's notice says the same of a rejected point,
    core/member_notice_text.mojo)."""
    return ("subject " + _id_text(subject) + "'s infusions overlap beyond what the dosing engine holds (more than 32 "
            + "running, or 32 dose series pending, at once): the modelled duration D1 or rate R1, or the "
            + "bioavailability F1, makes each infusion last many dosing intervals (ADDL / II)")


def saem_queue_refusal(it: Int, subject: Float64) -> String:
    """Lane w802: SAEM's refusal where a subject's dosing queue overflowed at the chains' parameters, in the words
    the other methods' refusal has, with the subject (`nlme_overflow_cause`). Raised by the X variant's SAEM
    backends from their own simulation step (nlme/saem_host.mojo, nlme/saem_device.mojo `mcmc`), on that path
    alone."""
    return ("ValueError: SAEM: at the chains' parameters (iteration " + String(it) + ") "
            + nlme_overflow_cause(subject) + "; check their initial estimates and bounds")


def _eval[B: NlmeObjective](mut be: B, phi: List[Float64], p: Int, mut g: List[Float64]) raises -> Float64:
    var sums = be.evaluate(_phi32(phi), True)
    for i in range(p):  # driver-loop: over the outer parameters
        g[i] = Float64(sums[1 + i])
    return nlme_sum_ofv(sums)


@always_inline
def nlme_sum_ofv(sums: List[Float32]) -> Float64:
    """The OFV of a backend's subject sums: the high word plus the low word
    (the compensation of every subject's sum and of the subject tree, lane
    nlme-2), added in float64."""
    return Float64(sums[0]) + Float64(sums[OUT_LO])


@always_inline
def _finite64(x: Float64) -> Bool:
    return (x - x) == Float64(0.0)


@always_inline
def _eval_on[B: NlmeObjective, MAPPED: Bool](mut be: B, fr: NlmeFree, x: List[Float64], p: Int,
                                             mut g: List[Float64]) raises -> Float64:
    """The objective and its gradient at the optimiser's point: phi itself (MAPPED False: `_eval`, the code that ran
    before bounds existed), or the free coordinates x of nlme/bounds.mojo (lane pmx-gaps-2: phi = map(x), the
    gradient chained back to x)."""
    comptime if MAPPED:
        var phi = nlme_free_phi(fr, x)
        var gp = List[Float64](length=fr.p, fill=Float64(0.0))
        var f = _eval(be, phi, fr.p, gp)
        nlme_free_chain(fr, x, gp, g)
        return f
    else:
        return _eval(be, x, p, g)


def nlme_optimize[B: NlmeObjective](mut be: B, phi0: List[Float64], p: Int, opts: NlmeOptions,
                                  mut res: NlmeFitResult) raises:
    """Minimise the OFV over phi from phi0 (module note); fills phi, ofv,
    grad, n_iter, n_eval and status of `res`. Every phi entry is free and
    unbounded (the SAEM M-step's numerical part calls this too)."""
    nlme_optimize_on[B, False](be, NlmeFree(), phi0, p, opts, res)


def nlme_optimize_on[B: NlmeObjective, MAPPED: Bool](mut be: B, fr: NlmeFree, phi0: List[Float64], p: Int,
                                                     opts: NlmeOptions, mut res: NlmeFitResult) raises:
    """The optimiser of the module note over phi itself (MAPPED False), or (lane pmx-gaps-2, MAPPED True) over the
    p free coordinates x of nlme/bounds.mojo from x0 = phi0 (the caller's `nlme_free_x`): THETA bounds and fixed
    parameters. The same steps in both; at the end res.phi is the full phi and res.grad dOFV/dx of the free
    entries (MAPPED) or dOFV/dphi."""
    var phi = phi0.copy()
    var g = List[Float64](length=p, fill=Float64(0.0))
    var f = _eval_on[B, MAPPED](be, fr, phi, p, g)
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
        var f_new = f
        for _ in range(30):  # driver-loop: over one line search's halvings
            for i in range(p):  # driver-loop: over the outer parameters
                trial[i] = phi[i] + _m(t, d[i])
            f_new = _eval_on[B, MAPPED](be, fr, trial, p, gn)
            n_eval += 1
            if _finite64(f_new) and f_new <= f +_m(Float64(1e-4), _m(t, slope)):
                accepted = True
                break
            t = _m(t, Float64(0.5))
        if not accepted:
            # lane w612a: a line search that finds no decrease where the full step's predicted decrease -slope is
            # within the OFV's resolution (the module note: about NLME_OFV_FLOOR of the OFV, each subject's float32
            # evaluation) is at the minimum to the objective's resolution: converged (status 0), as the change
            # test would have said on the next step. Before, the outcome there was decided by the last bits of the
            # subjects' float32 sums: lane w530-t6's fused substitution step (e2bda1de65, nlme/small_linalg.mojo
            # chol_solve: the inner solve's eta-hat and Lambda) moved them, and the checks' FOCEI fits at tol 1e-7
            # (the floor itself) ended at status 3 one step before the change test. A predicted decrease above
            # the floor that no halving attains is still status 3.
            var noise = _m(max(opts.tol, NLME_OFV_FLOOR), Float64(1.0) + abs(f))
            status = 0 if -slope <= _m(Float64(2.0), noise) else 3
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
        var change = abs(f - f_new)
        for i in range(p):  # driver-loop: over the outer parameters
            phi[i] = trial[i]
            g[i] = gn[i]
        f = f_new
        if change <= _m(opts.tol, Float64(1.0) + abs(f)):
            small += 1
            if small >= 2:
                status = 0
                break
        else:
            small = 0
    comptime if MAPPED:
        # the full phi, and the gradient laid out over phi's entries (0 at a fixed entry, dOFV/dx at a free one)
        res.phi = nlme_free_phi(fr, phi)
        var gf = List[Float64](length=fr.p, fill=Float64(0.0))
        for j in range(p):  # driver-loop: over the free outer parameters
            gf[fr.idx[j]] = g[j]
        res.grad = gf^
    else:
        res.phi = phi^
        res.grad = g^
    res.ofv = f
    res.n_iter = it
    res.n_eval = n_eval
    res.status = status


def _chol64(mut a: List[Float64], p: Int) -> Bool:
    """The lower Cholesky factor in place (cholesky/chol_cell.mojo `chol_factor64`); False when a pivot is not above 0 or not
    finite."""
    if chol_factor64(a, p, p) != 0:
        return False
    for j in range(p):  # driver-loop: over the outer parameters (an infinite pivot leaves its root on the diagonal)
        if not _finite64(a[j * p + j]):
            return False
    return True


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


#: The R matrix's step (lane nlme-2): R = d2 OFV / dphi2 is the central
#: difference of the EXACT gradient, column i from phi +- h_i e_i with
#: h_i = NLME_R_STEP max(1, |phi_i|) (phi is on the log scale for THETA, OMEGA's
#: diagonal and SIGMA), divided by the float32 step actually taken, then
#: symmetrised. Truncation error O(h^2) ~ 1e-5 relative; the float32
#: gradient's rounding divided by 2h stays below that for unit-scale curvature.
comptime NLME_R_STEP = Float64(1.0e-2)


def _matmul64(a: List[Float64], b: List[Float64], p: Int) -> List[Float64]:
    var c = List[Float64](length=p * p, fill=Float64(0.0))
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(a[i * p + k], b[k * p + j])
            c[i * p + j] = acc
    return c^


def _r_matrix[B: NlmeBackend, SUB: Bool = False](mut be: B, phi: List[Float64], p: Int, mut r: List[Float64],
                                                 idx: List[Int]) raises -> Bool:
    """R by central differences of the exact gradient (NLME_R_STEP). Each of
    the 2p evaluations is one parallel pass over the subjects, warm-started
    at the estimate's etas; none is accepted, so the estimate's etas stay the
    accepted ones. False when a perturbed gradient is not finite.

    SUB (lane pmx-gaps-2, fixed parameters): R over the n = len(idx) free
    entries of phi only (n x n into r; the evaluations still take the whole
    phi of p entries); without SUB `idx` is not read."""
    var trial = phi.copy()
    var gu = List[Float64](length=p, fill=Float64(0.0))
    var gd = List[Float64](length=p, fill=Float64(0.0))
    var n = p
    comptime if SUB:
        n = len(idx)
    for a in range(n):  # driver-loop: over the outer parameters (one column of R each)
        var i = a
        comptime if SUB:
            i = idx[a]
        var h = _m(NLME_R_STEP, max(Float64(1.0), abs(phi[i])))
        var up = Float64(Float32(phi[i] + h))
        var dn = Float64(Float32(phi[i] - h))
        trial[i] = up
        var fu = _eval(be, trial, p, gu)
        trial[i] = dn
        var fd = _eval(be, trial, p, gd)
        trial[i] = phi[i]
        if not _finite64(fu) or not _finite64(fd):
            return False
        var den = up - dn
        for b in range(n):  # driver-loop: over the outer parameters
            var j = b
            comptime if SUB:
                j = idx[b]
            if not _finite64(gu[j]) or not _finite64(gd[j]):
                return False
            r[b * n + a] = (gu[j] - gd[j]) / den
    for i in range(n):  # driver-loop: over the outer parameters
        for j in range(i + 1, n):  # driver-loop: over the outer parameters
            var avg = _m(Float64(0.5), r[i * n + j] + r[j * n + i])
            r[i * n + j] = avg
            r[j * n + i] = avg
    return True


def _cov_fail(mut res: NlmeFitResult, p: Int, message: String):
    var nan = nan_f64()
    res.cov_ok = False
    res.cov_message = message
    for i in range(p):  # driver-loop: over the outer parameters
        res.se[i] = nan
    for i in range(p * p):  # driver-loop: over the covariance's entries
        res.cov_rep[i] = nan
        res.corr[i] = nan
    for i in range(len(res.eig)):  # driver-loop: over the eigenvalues (p, or the free entries: lane pmx-gaps-2)
        res.eig[i] = nan
    res.cond = nan


def nlme_sym_eigenvalues(a_in: List[Float64], n: Int) -> List[Float64]:
    """The eigenvalues (ascending) of a symmetric n x n matrix (n <= 30) by
    cyclic Jacobi rotations in float64 (row-major pivots (i, j), i < j, in a
    fixed order; at most 100 sweeps, stopping when the off-diagonal sum of
    squares is at most 1e-30 times the matrix's): the same bits on every host."""
    var a = a_in.copy()
    var total = Float64(0.0)
    for i in range(n * n):  # driver-loop: over the matrix's entries (n <= 30)
        total = total + _m(a[i], a[i])
    var none = List[Float64]()
    sym_jacobi64(a, n, none, 100, _m(Float64(1e-30), total))
    var ev = List[Float64](length=n, fill=Float64(0.0))
    for i in range(n):  # driver-loop: over the diagonal
        ev[i] = a[i * n + i]
    for i in range(1, n):  # driver-loop: insertion sort of n <= 30 eigenvalues
        var x = ev[i]
        var j = i - 1
        while j >= 0 and ev[j] > x:  # driver-loop: insertion sort's shift
            ev[j + 1] = ev[j]
            j -= 1
        ev[j + 1] = x
    return ev^


def nlme_covariance[B: NlmeBackend](mut be: B, sh: NlmeShape, matrix: Int, mut res: NlmeFitResult) raises:
    """The covariance step at res.phi (module note), in NONMEM's forms
    ($COVARIANCE MATRIX=): the default sandwich R^-1 S R^-1, MATRIX=R 2 R^-1,
    MATRIX=S 4 S^-1, with R the OFV's Hessian in phi (`_r_matrix`) and S the
    sum of the subjects' gradient cross products at the estimate. Fills rep,
    se, cov_rep, corr (correlation of the reported estimates), eig (its
    eigenvalues, ascending) and cond (largest / smallest), cov_ok, and on
    failure cov_message with NONMEM's words (the step is aborted, never
    replaced by another form)."""
    nlme_covariance_on[B, False](be, sh, matrix, res, List[Int]())


def nlme_covariance_on[B: NlmeBackend, SUB: Bool](mut be: B, sh: NlmeShape, matrix: Int, mut res: NlmeFitResult,
                                                  idx: List[Int]) raises:
    """`nlme_covariance`'s step; with SUB (lane pmx-gaps-2: fixed parameters) R and S over the n = len(idx) free
    entries of phi only. A fixed entry has no variance: its rows and columns of cov(phi) are zero, its reported
    standard error, covariance row and correlation row are NaN, and the correlation's eigenvalues and condition
    number are those of the free entries (n of them), as NONMEM leaves a FIXED parameter out of its covariance step."""
    var p = sh.p
    var n = p
    comptime if SUB:
        n = len(idx)
    var g = List[Float64](length=p, fill=Float64(0.0))
    _ = _eval(be, res.phi, p, g)
    be.accept()
    var jac = List[Float64](length=p * p, fill=Float64(0.0))
    res.rep = nlme_reported(sh, res.phi, jac)
    res.se = List[Float64](length=p, fill=Float64(0.0))
    res.cov_rep = List[Float64](length=p * p, fill=Float64(0.0))
    res.corr = List[Float64](length=p * p, fill=Float64(0.0))
    res.eig = List[Float64](length=n, fill=Float64(0.0))
    var nan = nan_f64()
    # S first: the cross products read the per-subject gradients of the
    # evaluation at the estimate, which R's evaluations overwrite
    var s = List[Float64](length=n * n, fill=Float64(0.0))
    if matrix != COVMAT_R:
        var s32 = be.cross_products(p)
        comptime if SUB:
            for a in range(n):  # driver-loop: over the free outer parameters
                for b in range(n):  # driver-loop: over the free outer parameters
                    s[a * n + b] = Float64(s32[idx[a] * p + idx[b]])
        else:
            for i in range(p * p):  # driver-loop: over S's entries (p <= 30)
                s[i] = Float64(s32[i])
    var cov_phi = List[Float64](length=n * n, fill=Float64(0.0))
    if matrix == COVMAT_S:
        var sl = s.copy()
        if not _chol64(sl, n):
            _cov_fail(res, p, "S MATRIX ALGORITHMICALLY SINGULAR. COVARIANCE STEP ABORTED")
            return
        var sinv = chol_inverse64(sl, n)
        for i in range(n * n):  # driver-loop: over the covariance's entries
            cov_phi[i] = _m(Float64(4.0), sinv[i])
    else:
        var r = List[Float64](length=n * n, fill=Float64(0.0))
        if not _r_matrix[B, SUB](be, res.phi, p, r, idx):
            _cov_fail(res, p, "R MATRIX NOT FINITE AT A PERTURBED ESTIMATE. COVARIANCE STEP ABORTED")
            return
        var rl = r.copy()
        if not _chol64(rl, n):
            _cov_fail(res, p, "R MATRIX ALGORITHMICALLY NON-POSITIVE-SEMIDEFINITE. COVARIANCE STEP ABORTED")
            return
        var rinv = chol_inverse64(rl, n)
        if matrix == COVMAT_R:
            for i in range(n * n):  # driver-loop: over the covariance's entries
                cov_phi[i] = _m(Float64(2.0), rinv[i])
        else:
            cov_phi = _matmul64(_matmul64(rinv, s, n), rinv, n)
        res.r_inv = rinv^  # lane w1116c: kept for ofv_hessian_inverse_ (its last use here was the line above)
    comptime if SUB:
        # the free block back in phi's p x p layout, zero at the fixed entries
        var full = List[Float64](length=p * p, fill=Float64(0.0))
        for a in range(n):  # driver-loop: over the free outer parameters
            for b in range(n):  # driver-loop: over the free outer parameters
                full[idx[a] * p + idx[b]] = cov_phi[a * n + b]
        cov_phi = full^
    # cov(rep) = J cov(phi) J'
    var jc = _matmul64(jac, cov_phi, p)
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            var acc = Float64(0.0)
            for k in range(p):  # driver-loop: over the outer parameters
                acc = acc + _m(jc[i * p + k], jac[j * p + k])
            res.cov_rep[i * p + j] = acc
        var v = res.cov_rep[i * p + i]
        res.se[i] = sqrt(v) if v >= Float64(0.0) else nan
    comptime if SUB:
        _correlation_free(res, p, idx)
    else:
        nlme_correlation(res, p)
    res.r_jac = jac^  # lane w1116c: kept beside r_inv (its last use here was cov(rep) above)
    res.cov_ok = True


def _correlation_free(mut res: NlmeFitResult, p: Int, idx: List[Int]):
    """`nlme_correlation` over the free entries (lane pmx-gaps-2): a fixed entry's standard error, covariance and
    correlation rows and columns are NaN; the eigenvalues and condition number are those of the free entries'
    correlation matrix (the same operations as nlme_correlation on that n x n block)."""
    var nan = nan_f64()
    var n = len(idx)
    var free = List[Bool](length=p, fill=False)
    for a in range(n):  # driver-loop: over the free outer parameters
        free[idx[a]] = True
    for i in range(p):  # driver-loop: over the outer parameters
        if not free[i]:
            res.se[i] = nan
            for j in range(p):  # driver-loop: over the outer parameters
                res.cov_rep[i * p + j] = nan
                res.cov_rep[j * p + i] = nan
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            res.corr[i * p + j] = res.cov_rep[i * p + j] / _m(res.se[i], res.se[j])
    var sub = List[Float64](length=n * n, fill=Float64(0.0))
    for a in range(n):  # driver-loop: over the free outer parameters
        for b in range(n):  # driver-loop: over the free outer parameters
            sub[a * n + b] = res.corr[idx[a] * p + idx[b]]
    res.eig = nlme_sym_eigenvalues(sub, n)
    res.cond = res.eig[n - 1] / res.eig[0] if res.eig[0] > Float64(0.0) else nan


def nlme_correlation(mut res: NlmeFitResult, p: Int):
    """corr (the correlation of the reported estimates), eig (its eigenvalues,
    ascending) and cond (largest / smallest, NaN unless the smallest is
    positive) from res.cov_rep and res.se; res.corr holds p x p words on entry.
    nlme_covariance's tail (lane nlme-2), shared with SAEM's Fisher-information
    covariance (nlme/saem_driver.mojo saem_fit_on, merge-wave-5): the same
    operations in the same order."""
    var nan = nan_f64()
    for i in range(p):  # driver-loop: over the outer parameters
        for j in range(p):  # driver-loop: over the outer parameters
            res.corr[i * p + j] = res.cov_rep[i * p + j] / _m(res.se[i], res.se[j])
    res.eig = nlme_sym_eigenvalues(res.corr, p)
    res.cond = res.eig[p - 1] / res.eig[0] if res.eig[0] > Float64(0.0) else nan


def nlme_shrinkage_forms(ebv: List[Float32], q: Int, n_sub: Int, omega: List[Float64], mut res: NlmeFitResult):
    """Lane pmx-gaps-2: the shrinkage forms NONMEM reports beside the SD forms of `nlme_shrinkage` (run first):
    ETASHRINKVR = 1 - var(eta-hat_a) / OMEGA_aa = 1 - (1 - ETASHRINKSD)^2; EPSSHRINKVR = 1 - var(IWRES)
    = 1 - (1 - EPSSHRINKSD)^2; EBVSHRINKVR = mean_i V_ia / OMEGA_aa and EBVSHRINKSD = 1 - sqrt(1 - EBVSHRINKVR),
    with V_ia subject i's conditional variance of eta_a at its EBE (`ebv`: their subject sums). By the law of total
    variance OMEGA = var(E[eta | y]) + E[var(eta | y)], so the EBV form is the eta form with the EBEs' spread
    replaced by their conditional variances (NONMEM's own defining text is not public; DEFINITIONS.md)."""
    res.eta_shrinkage_vr = List[Float64](length=q, fill=Float64(0.0))
    res.ebv_shrinkage = List[Float64](length=q, fill=Float64(0.0))
    res.ebv_shrinkage_vr = List[Float64](length=q, fill=Float64(0.0))
    var n = Float64(n_sub)
    for a in range(q):  # driver-loop: over the etas
        var r = Float64(1.0) - res.eta_shrinkage[a]
        res.eta_shrinkage_vr[a] = Float64(1.0) - _m(r, r)
        var vr = Float64(ebv[a]) / n / omega[a * q + a]
        res.ebv_shrinkage_vr[a] = vr
        res.ebv_shrinkage[a] = Float64(1.0) - sqrt(max(Float64(0.0), Float64(1.0) - vr))
    var re = Float64(1.0) - res.eps_shrinkage
    res.eps_shrinkage_vr = Float64(1.0) - _m(re, re)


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


# ---------------------------------------------------------------- the data run (lane w1120c)


def _inverse64(a: List[Float64], n: Int, mut inv: List[Float64]) -> Bool:
    """The inverse of a general n x n matrix (row-major, n <= 30) into `inv`, by Gauss-Jordan elimination with partial
    pivoting (the first row of largest |pivot| in row order, so the order of every operation depends on the values
    alone), in float64 with the driver's pinned products: the same bits on every host. False when a pivot is zero or
    not finite. Once per data run, over the outer parameters."""
    var m = a.copy()
    for i in range(n * n):  # driver-loop: over the matrix's entries (n <= 30)
        inv[i] = Float64(0.0)
    for i in range(n):  # driver-loop: over the outer parameters
        inv[i * n + i] = Float64(1.0)
    for c in range(n):  # driver-loop: over the outer parameters (one pivot each)
        var piv = c
        var best = abs(m[c * n + c])
        for i in range(c + 1, n):  # driver-loop: over the rows below the pivot
            var v = abs(m[i * n + c])
            if v > best:
                best = v
                piv = i
        if not (best > Float64(0.0)) or not _finite64(best):
            return False
        if piv != c:
            for k in range(n):  # driver-loop: over one row's entries
                var tm = m[c * n + k]
                m[c * n + k] = m[piv * n + k]
                m[piv * n + k] = tm
                var ti = inv[c * n + k]
                inv[c * n + k] = inv[piv * n + k]
                inv[piv * n + k] = ti
        var d = m[c * n + c]
        for k in range(n):  # driver-loop: over one row's entries
            m[c * n + k] = m[c * n + k] / d
            inv[c * n + k] = inv[c * n + k] / d
        for i in range(n):  # driver-loop: over the other rows
            if i == c:
                continue
            var f = m[i * n + c]
            if f == Float64(0.0):
                continue
            for k in range(n):  # driver-loop: over one row's entries
                m[i * n + k] = m[i * n + k] - _m(f, m[c * n + k])
                inv[i * n + k] = inv[i * n + k] - _m(f, inv[c * n + k])
    return True


#: how much of the OFV a search that its stopping rule ended may have left, twice over, in units of the rule's own tolerance
#: tol (1 + |OFV|) (`nlme_decrement_bound`)
comptime NLME_LEFT = Float64(20.0)


def nlme_decrement_bound(tol: Float64, ofv: Float64) -> Float64:
    """The most ofv_newton_decrement_ a fit that its own stopping rule ended has (audit w1120d): with e = max(tol,
    NLME_OFV_FLOOR) (1 + |OFV|), 20 e. The decrement g' R^-1 g is twice what a Newton step would still gain. The search
    ends (`nlme_optimize_on`) when two steps in a row gained at most e each: one whose gains shrink by nine tenths a step,
    as slowly as a search that converges at all, has at most (9/10 + (9/10)^2 + ..) e = 9 e left, a decrement of 18 e; when
    a full step's predicted decrease g' H g is at most 2 e, a decrement of 2 e with H for R^-1; or when the gradient's
    largest scaled component is at most e, a decrement of the order of e^2. A fit that max_iter ended has met none of the
    three, and its decrement says how far it stopped."""
    return _m(NLME_LEFT, _m(max(tol, NLME_OFV_FLOOR), Float64(1.0) + abs(ofv)))


def nlme_data_derivative[B: NlmeBackend](mut be: B, sh: NlmeShape, mapped: Bool, idx: List[Int], closed: Bool,
                                         mut res: NlmeFitResult) raises:
    """THE DATA RUN at the estimates res.phi (lane w1120c; no part of a fit: the member asks for it at the first read of
    ofv_data_gradient_ or ofv_mixed_derivative_, nlme/nlme_member.mojo `_data_made`), on the backend of a fit's own
    column, its accepted etas the fit's (the caller's `set_etas`):

      g(rho)[r] = d OFV / d DV_r    of every record, at given parameters: the backend's data stage after one evaluation
                                    with the gradient (exact through each method's own approximation: nlme/passes.mojo
                                    `pas_stage_data`, nlme/laplace_hd.mojo `lap_stage_data`)
      D[i][r] = d g[r] / d rho_i    for each FREE reported estimate rho_i (THETA, covariate THETAs, OMEGA's entries,
                                    SIGMA's variances: covariance_'s order), along the direction of phi that moves
                                    rho_i alone, column i of (d rho / d phi)^-1.
        `closed` (the first-order method): in closed form, exact (nlme/passes.mojo `pas_stage_fo_tangent`): the method's
                                    model is linear in the random effects, so nothing past D_s D_t f enters.
        else (FOCE, FOCEI, Laplace): A CENTRAL DIFFERENCE OF THE EXACT GRADIENT g by the covariance step's own step h
                                    (NLME_R_STEP: the largest component moves h = 1e-2 max(1, |phi_j|)). The error is
                                    of order h^2 (h^2 / 6 times g's third derivative along the step, about 2e-5 of it)
                                    plus g's float32 rounding over 2 h. The analytic form holds a third derivative of
                                    the structural model, which no number of the engine carries. The step's R matrix is
                                    made from the exact gradient in phi at the SAME points, so the two carry the same
                                    truncation error, and what cancels between them in H^-1 D cancels here too. For an
                                    estimate whose direction is one entry of phi (every one but a full OMEGA block's)
                                    the divisor is the float32 step actually taken, as R's is.
    Either way the operations and their order are the same on the host and on every device: the same bits.

    The evaluations at the moved points are not accepted, so every one starts its inner searches at the estimate's
    etas. Fills res.grad (d OFV / d phi at the estimates, a fixed entry's included), res.ofv, res.rep, res.data_base,
    res.data_rows and res.data_idx. `mapped`, `idx`: the fit's free entries (nlme/bounds.mojo; every entry without a map).
    A fixed entry gets no row: the estimate does not move.

    COST: 1 + 2 (free estimates) evaluations with the gradient, each followed by one data stage (a pass over the
    subjects); `closed`: one evaluation, one data stage and one tangent stage a free estimate. Then 1 + (free estimates)
    reads of the records' words. The host arithmetic is over the outer parameters."""
    var p = sh.p
    var g = List[Float64](length=p, fill=Float64(0.0))
    var f = _eval(be, res.phi, p, g)
    if not _finite64(f):
        raise Error("ValueError: NonlinearMixedEffects: the objective is not finite at the fitted estimates, so its "
                    + "gradient in the observations is not defined")
    be.data_stage(DG_DATA_BASE, False, Float32(1.0))
    be.accept()
    res.ofv = f
    res.data_base = be.data_words()
    var jac = List[Float64](length=p * p, fill=Float64(0.0))
    res.rep = nlme_reported(sh, res.phi, jac)
    var jinv = List[Float64](length=p * p, fill=Float64(0.0))
    if not _inverse64(jac, p, jinv):
        raise Error("RuntimeError: mojolearn core: NonlinearMixedEffects: the Jacobian of the reported estimates in "
                    + "the fit's own parameters is singular at the estimates")
    var held = List[Bool](length=p, fill=mapped)
    if mapped:
        for a in range(len(idx)):  # driver-loop: over the free outer parameters
            held[idx[a]] = False
    var trial = res.phi.copy()
    var gt = List[Float64](length=p, fill=Float64(0.0))
    for i in range(p):  # driver-loop: over the reported estimates (one row of the mixed derivative each)
        if held[i]:
            continue
        # the direction: column i of (d rho / d phi)^-1 over the free entries; its largest relative component
        var worst = Float64(0.0)
        var hits = 0
        var only = -1
        for j in range(p):  # driver-loop: over the outer parameters
            if held[j] or jinv[j * p + i] == Float64(0.0):
                continue
            hits += 1
            only = j
            worst = max(worst, abs(jinv[j * p + i]) / max(Float64(1.0), abs(res.phi[j])))
        if hits == 0 or not _finite64(worst):
            raise Error("RuntimeError: mojolearn core: NonlinearMixedEffects: reported estimate " + String(i)
                        + " moves with no free parameter of the fit")
        if closed:
            var along = List[Float32](length=p, fill=Float32(0.0))
            for j in range(p):  # driver-loop: over the outer parameters
                if not held[j]:
                    along[j] = Float32(jinv[j * p + i])
            res.data_rows.append(be.fo_tangent(DG_DATA_DIFF, along))
            res.data_idx.append(i)
            continue
        var step = NLME_R_STEP / worst
        var den = _m(Float64(2.0), step)
        for j in range(p):  # driver-loop: over the outer parameters
            if not held[j] and jinv[j * p + i] != Float64(0.0):
                trial[j] = Float64(Float32(res.phi[j] + _m(step, jinv[j * p + i])))
        var up = trial[only]
        var fu = _eval(be, trial, p, gt)
        be.data_stage(DG_DATA_DIFF, False, Float32(1.0))
        for j in range(p):  # driver-loop: over the outer parameters
            if not held[j] and jinv[j * p + i] != Float64(0.0):
                trial[j] = Float64(Float32(res.phi[j] - _m(step, jinv[j * p + i])))
        if hits == 1:
            den = (up - trial[only]) / jinv[only * p + i]
        var fd = _eval(be, trial, p, gt)
        be.data_stage(DG_DATA_DIFF, True, Float32(Float64(1.0) / den))
        for j in range(p):  # driver-loop: over the outer parameters
            trial[j] = res.phi[j]
        if not _finite64(fu) or not _finite64(fd):
            raise Error("ValueError: NonlinearMixedEffects: the objective is not finite at an estimate moved by the "
                        + "covariance step's own step, so the derivative of its data gradient along that estimate is "
                        + "not defined")
        res.data_rows.append(be.data_words())
        res.data_idx.append(i)
    res.grad = g^

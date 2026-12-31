# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed operations of the nonlinear mixed-effects family (lane nlme-1):
fit, predict and simulate over one column's backend. The C library's member
(nlme/nlme_member.mojo) builds an `NlmeRequest` and the records from the call's
words and runs nlme/fit_entry.mojo over a column (`NlmeColumn`): the host column
nlme/host_column.mojo `NlmeHostColumn` in a CPU library, the device column
nlme/device_column.mojo `NlmeDeviceColumn` in a GPU library (lane caps2-core: the
old door's routes and units, nlme/route_*.mojo and nlme/unit_*.mojo, were deleted
by lane caps-behind-c; recoverable at fb7dc9295a). The same columns serve the
native checks. Typed Mojo only."""
from nlme.layout import MQ, METHOD_FO, DG_STRIDE
from nlme.layout import COVMAT_DATA  # lane w1120c: the data run's word (`nlme_fit_on`)
from nlme.driver import nlme_data_derivative
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from nlme.records import NlmeRecordInput, NlmeRecords
from nlme.driver import (
    NlmeBackend, NlmeOptions, NlmeFitResult, NlmeShape, nlme_optimize, nlme_covariance, nlme_reported,
    nlme_omega, nlme_shrinkage, _phi32, nlme_optimize_on, nlme_covariance_on, nlme_shrinkage_forms,
    nlme_overflow_cause,
)
from nlme.bounds import NlmeFree, nlme_free_x
from nlme.saem_types import SaemSettings, SaemFitResult


@fieldwise_init
struct NlmeRequest(Copyable, Movable):
    var spec: List[Int32]
    var fs: List[Float32]
    var phi: List[Float64]       # the starting estimates (fit) or the estimates (predict, simulate)
    var sh: NlmeShape
    var method: Int
    var opts: NlmeOptions
    var eta: List[Float32]       # predict: n_sub x MQ etas (zeros for a subject not fitted)
    var seed: UInt64
    var pred_only: Bool          # predict: PRED and IPRED only, no residuals
    var n_rep: Int               # simulate: replicates in the one launch (lane nlme-sim-1)
    var free: NlmeFree           # fit: THETA bounds and fixed parameters (lane pmx-gaps-2; unmapped without them)


trait NlmeColumn:
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        ...

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        ...

    @staticmethod
    def predict_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest, ids: List[Float32],
                       etas: List[Float32], word: Int, into: Int) raises -> List[Float32]:
        """`predict` of records whose ID and TIME are a slot of this column's device (`x_word`, negative), at the etas
        of the fitted subjects `ids`: the diagnostics' word `word` in input order (lane w839); left in the slot a
        negative `into` names, the list answered empty (audit w1041a)."""
        ...

    @staticmethod
    def fit_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest) raises -> NlmeFitResult:
        """`fit` of records whose ID and TIME are a slot of this column's device (`x_word`, negative; lane w1180c), DV
        the word of a slot or a host address in `input.dv`. The result's per-record words are in input order, and its
        `records` holds the counts and the subjects' IDs alone."""
        ...

    @staticmethod
    def fit_saem_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest,
                        st: SaemSettings) raises -> SaemFitResult:
        """`fit_saem` of such records; `base.records` as `fit_handed`'s."""
        ...

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        ...

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        """method='saem' (lane saem-1; nlme/saem_driver.mojo)."""
        ...


def nlme_fit_on[B: NlmeBackend](mut be: B, req: NlmeRequest, n_sub: Int) raises -> NlmeFitResult:
    """Estimate, the covariance step (when asked), the diagnostics at the
    estimate (FO: after a posthoc eta search) and the shrinkage."""
    var res = NlmeFitResult()
    if req.opts.matrix == COVMAT_DATA:
        # lane w1120c: THE DATA RUN, not a fit (the member asks for it at the first read of ofv_data_gradient_ or
        # ofv_mixed_derivative_, nlme/fit_entry.mojo `nlme_data_run`): at the fitted estimates req.phi and the fitted
        # etas req.eta, on the backend this column's fit builds. One compare per fit for every other call
        be.set_etas(req.eta)
        res.phi = req.phi.copy()
        nlme_data_derivative(be, req.sh, req.free.mapped, req.free.idx, req.method == METHOD_FO, res)
        return res^
    # lane pmx-gaps-2: one Bool per fit picks the variant; a fit with no bound and nothing fixed runs the code it ran
    var mapped = req.free.mapped
    try:
        if mapped:
            res.n_est = req.free.n_free()
            nlme_optimize_on[B, True](be, req.free, nlme_free_x(req.free, req.phi), res.n_est, req.opts, res)
        else:
            nlme_optimize(be, req.phi, req.sh.p, req.opts, res)
    except e:
        # lane w802: the optimiser refuses an objective that is not finite at the initial estimates; where the cause
        # was a subject's dosing queue (the backend noted it from that evaluation's sum) the refusal says so
        var text = String(e)
        var first = be.overflow_id()
        if first == first and text.find("not finite at the initial estimates") >= 0:
            raise Error("ValueError: the objective is not defined at the initial estimates: "
                        + nlme_overflow_cause(first) + "; check their initial estimates")
        raise Error(text)
    # the same cause at a point the search tried and rejected (a rejected trial, as every point whose objective is
    # not finite): the fit's one notice names the subject (nlme/fit_entry.mojo `_pack`)
    res.queue_id = be.overflow_id()
    # an evaluation with every parameter fixed (max_iter 0) has no estimate to give a standard error for
    if req.opts.covariance and not (mapped and res.n_est == 0):
        if mapped:
            nlme_covariance_on[B, True](be, req.sh, req.opts.matrix, res, req.free.idx)
        else:
            nlme_covariance(be, req.sh, req.opts.matrix, res)
    else:
        var jac = List[Float64](length=req.sh.p * req.sh.p, fill=Float64(0.0))
        res.rep = nlme_reported(req.sh, res.phi, jac)
        var nan = nan_f64()
        res.se = List[Float64](length=req.sh.p, fill=nan)
        res.cov_rep = List[Float64](length=req.sh.p * req.sh.p, fill=nan)
        res.corr = List[Float64](length=req.sh.p * req.sh.p, fill=nan)
        res.eig = List[Float64](length=req.sh.p, fill=nan)
    res.dg = be.diagnostics(_phi32(res.phi), req.method == METHOD_FO, True)
    res.eta = be.etas()
    var st = be.stats(req.sh.q)
    var omega = nlme_omega(req.sh, res.phi)
    nlme_shrinkage(st, req.sh.q, n_sub, omega, res)
    # lane pmx-gaps-2: NONMEM's VR and EBV shrinkage forms (one more pass over the subjects, once per fit)
    var eb = be.ebv(_phi32(res.phi), req.sh.q)
    nlme_shrinkage_forms(eb, req.sh.q, n_sub, omega, res)
    return res^


def nlme_predict_on[B: NlmeBackend](mut be: B, req: NlmeRequest) raises -> List[Float32]:
    be.set_etas(req.eta)
    return be.diagnostics(_phi32(req.phi), False, not req.pred_only)


def nlme_simulate_on[B: NlmeBackend](mut be: B, req: NlmeRequest) raises -> List[Float32]:
    return be.simulate(_phi32(req.phi), req.seed, req.n_rep)

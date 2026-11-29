# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed operations of the nonlinear mixed-effects family (lane nlme-1):
fit, predict and simulate over one column's backend. The door
(bindings/nlme_native_door.mojo) builds an `NlmeRequest` and the records from
the Python arguments and calls a column (`NlmeColumn`): the host column
(nlme/host_column.mojo, in `_mojolearn_nlme_host`) or the device column
(nlme/device_column.mojo, in `_mojolearn_nlme`). Typed Mojo only."""
from nlme.layout import MQ, METHOD_FO, DG_STRIDE
from nlme.records import NlmeRecords
from nlme.driver import (
    NlmeBackend, NlmeOptions, NlmeFitResult, NlmeShape, nlme_optimize, nlme_covariance, nlme_reported,
    nlme_omega, nlme_shrinkage, _phi32,
)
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


trait NlmeColumn:
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        ...

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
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
    nlme_optimize(be, req.phi, req.sh.p, req.opts, res)
    if req.opts.covariance:
        nlme_covariance(be, req.sh, req.opts.matrix, res)
    else:
        var jac = List[Float64](length=req.sh.p * req.sh.p, fill=Float64(0.0))
        res.rep = nlme_reported(req.sh, res.phi, jac)
        var nan = Float64(0.0) / Float64(0.0)
        res.se = List[Float64](length=req.sh.p, fill=nan)
        res.cov_rep = List[Float64](length=req.sh.p * req.sh.p, fill=nan)
        res.corr = List[Float64](length=req.sh.p * req.sh.p, fill=nan)
        res.eig = List[Float64](length=req.sh.p, fill=nan)
    res.dg = be.diagnostics(_phi32(res.phi), req.method == METHOD_FO, True)
    res.eta = be.etas()
    var st = be.stats(req.sh.q)
    nlme_shrinkage(st, req.sh.q, n_sub, nlme_omega(req.sh, res.phi), res)
    return res^


def nlme_predict_on[B: NlmeBackend](mut be: B, req: NlmeRequest) raises -> List[Float32]:
    be.set_etas(req.eta)
    return be.diagnostics(_phi32(req.phi), False, not req.pred_only)


def nlme_simulate_on[B: NlmeBackend](mut be: B, req: NlmeRequest) raises -> List[Float32]:
    return be.simulate(_phi32(req.phi), req.seed, req.n_rep)

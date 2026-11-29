# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column's operations (lane nlme-1; `_mojolearn_nlme`)."""
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.device_backend import NlmeDevice


struct NlmeDeviceColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var n_sub = rec.n_sub
        var be = NlmeDevice(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        var res = nlme_fit_on(be, req, n_sub)
        _ = be^
        return res^

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var be = NlmeDevice(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        var dg = nlme_predict_on(be, req)
        _ = be^
        return dg^

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var be = NlmeDevice(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        var dv = nlme_simulate_on(be, req)
        _ = be^
        return dv^

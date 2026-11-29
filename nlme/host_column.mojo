# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column's operations (lane nlme-1; `_mojolearn_nlme_host`)."""
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.host_backend import NlmeHost


struct NlmeHostColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var n_sub = rec.n_sub
        var be = NlmeHost(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        return nlme_fit_on(be, req, n_sub)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var be = NlmeHost(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        return nlme_predict_on(be, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var be = NlmeHost(req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
        return nlme_simulate_on(be, req)

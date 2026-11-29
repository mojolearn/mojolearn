# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column's operations (lane nlme-1; `_mojolearn_nlme_host`).

Lane pmx-gaps-1: every operation picks the backend's derivative width once per public call from the model code
(nlme/layout.mojo `model_width`: MK for the one- and two-compartment models, MK3 for the three-compartment ones) and
runs that instantiation; the width is never tested inside a pass."""
from nlme.layout import SP_METHOD, SP_MODEL, METHOD_FOCEI, MK, MK3, model_width, MKX, SP_EXT, SP_ALAG_K, SP_F_K
from nlme.records import NlmeRecords, nlme_dose_param_check
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.host_backend import NlmeHost
from nlme.saem_types import SaemSettings, SaemFitResult, saem_classes, saem_words, saem_check
from nlme.saem_driver import saem_fit_on, saem_seed, SAEM_TAG_MCMC, SAEM_TAG_IS
from nlme.saem_host import SaemHost


@always_inline
def _three(req: NlmeRequest) -> Bool:
    return model_width(Int(req.spec[SP_MODEL])) == MK3


@always_inline
def _ext(req: NlmeRequest) -> Bool:
    """Lane pmx-gaps-2: the extended width MKX (nlme/layout.mojo SP_EXT), tested once per public call."""
    return req.spec[SP_EXT] != Int32(0)


def _ext_records(rec: NlmeRecords, req: NlmeRequest) raises:
    """The extended width's admission (ALAG1 / F1: boluses into CMT 1 only)."""
    if Int(req.spec[SP_ALAG_K]) >= 0 or Int(req.spec[SP_F_K]) >= 0:
        nlme_dose_param_check(rec)


def _host_fit[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
    var n_sub = rec.n_sub
    var be = NlmeHost[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return nlme_fit_on(be, req, n_sub)


def _host_predict[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeHost[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return nlme_predict_on(be, req)


def _host_simulate[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeHost[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return nlme_simulate_on(be, req)


def _host_fit_saem[K: Int](var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
    # lane saem-1: SAEM's passes on their own backend (a copy of the records), the linearisation,
    # conditional modes and diagnostics on the family's FOCEI backend (the records themselves)
    var n_sub = rec.n_sub
    var n_obs = rec.n_obs
    saem_check(st, n_sub)
    var cls = saem_classes(req.spec, req.sh)
    var sb = SaemHost[K](req.spec.copy(), req.fs.copy(), saem_words(cls, st, n_sub), rec, req.sh.p, cls.bmask.copy(),
                         st.n_chains, saem_seed(st.seed, SAEM_TAG_MCMC), saem_seed(st.seed, SAEM_TAG_IS))
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var be = NlmeHost[K](spec^, req.fs.copy(), rec^, req.sh.q, req.sh.p)
    return saem_fit_on(sb, be, req, st, cls, n_sub, n_obs)


struct NlmeHostColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if _ext(req):
            _ext_records(rec, req)
            return _host_fit[MKX](rec^, req)
        if _three(req):
            return _host_fit[MK3](rec^, req)
        return _host_fit[MK](rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if _ext(req):
            _ext_records(rec, req)
            return _host_predict[MKX](rec^, req)
        if _three(req):
            return _host_predict[MK3](rec^, req)
        return _host_predict[MK](rec^, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if _ext(req):
            _ext_records(rec, req)
            return _host_simulate[MKX](rec^, req)
        if _three(req):
            return _host_simulate[MK3](rec^, req)
        return _host_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if _ext(req):
            _ext_records(rec, req)
            return _host_fit_saem[MKX](rec^, req, st)
        if _three(req):
            return _host_fit_saem[MK3](rec^, req, st)
        return _host_fit_saem[MK](rec^, req, st)

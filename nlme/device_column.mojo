# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column's operations (lane nlme-1; `_mojolearn_nlme`).

Lane pmx-gaps-1: every operation picks the backend's derivative width once per public call from the model code
(nlme/layout.mojo `model_width`) and runs that instantiation of the backend and its kernels."""
from nlme.layout import SP_METHOD, SP_MODEL, METHOD_FOCEI, MK, MK3, model_width, MKX, SP_EXT, SP_ALAG_K, SP_F_K
from nlme.records import NlmeRecords, nlme_dose_param_check
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest, nlme_fit_on, nlme_predict_on, nlme_simulate_on
from nlme.device_backend import NlmeDevice
from nlme.saem_types import SaemSettings, SaemFitResult, saem_classes, saem_words, saem_check
from nlme.saem_driver import saem_fit_on, saem_seed, SAEM_TAG_MCMC, SAEM_TAG_IS
from nlme.saem_device import SaemDevice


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


def _device_fit[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
    var n_sub = rec.n_sub
    var be = NlmeDevice[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var res = nlme_fit_on(be, req, n_sub)
    _ = be^
    return res^


def _device_predict[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeDevice[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var dg = nlme_predict_on(be, req)
    _ = be^
    return dg^


def _device_simulate[K: Int](var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
    var be = NlmeDevice[K](req.spec.copy(), req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var dv = nlme_simulate_on(be, req)
    _ = be^
    return dv^


def _device_fit_saem[K: Int](var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
    # lane saem-1: SAEM's passes on their own device backend, the linearisation, conditional modes and
    # diagnostics on the family's FOCEI device backend. Lane devices-gaps-b: the records are uploaded ONCE, by
    # the FOCEI backend; SAEM's backend reads them through handles onto its buffers (one context, one queue).
    var n_sub = rec.n_sub
    var n_obs = rec.n_obs
    var ncov = rec.ncov
    saem_check(st, n_sub)
    var cls = saem_classes(req.spec, req.sh)
    var spec = req.spec.copy()
    spec[SP_METHOD] = Int32(METHOD_FOCEI)
    var be = NlmeDevice[K](spec^, req.fs.copy(), rec^, req.sh.q, req.sh.p)
    var sb = SaemDevice[K](req.spec.copy(), req.fs.copy(), saem_words(cls, st, n_sub), n_sub, ncov, req.sh.p,
                           cls.bmask.copy(), st.n_chains, saem_seed(st.seed, SAEM_TAG_MCMC),
                           saem_seed(st.seed, SAEM_TAG_IS), be.d_rf.copy(), be.d_ri.copy(), be.d_off.copy(),
                           be.d_cov.copy())
    var res = saem_fit_on(sb, be, req, st, cls, n_sub, n_obs)
    _ = be^
    _ = sb^
    return res^


struct NlmeDeviceColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if _ext(req):
            _ext_records(rec, req)
            return _device_fit[MKX](rec^, req)
        if _three(req):
            return _device_fit[MK3](rec^, req)
        return _device_fit[MK](rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if _ext(req):
            _ext_records(rec, req)
            return _device_predict[MKX](rec^, req)
        if _three(req):
            return _device_predict[MK3](rec^, req)
        return _device_predict[MK](rec^, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if _ext(req):
            _ext_records(rec, req)
            return _device_simulate[MKX](rec^, req)
        if _three(req):
            return _device_simulate[MK3](rec^, req)
        return _device_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if _ext(req):
            _ext_records(rec, req)
            return _device_fit_saem[MKX](rec^, req, st)
        if _three(req):
            return _device_fit_saem[MK3](rec^, req, st)
        return _device_fit_saem[MK](rec^, req, st)

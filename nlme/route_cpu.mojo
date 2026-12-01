# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`device='cpu'` in the GPU door binary `_mojolearn_nlme` (lane nlme-light-1; nlme/unit_abi.mojo).

Every instantiation runs in the host binaries' units (the vendor word 0 tables): the base one in
`_mojolearn_nlme_host` (nlme/unit_base_host.mojo), the others in `_mojolearn_nlme_three_laplace_host`, `_mojolearn_nlme_ext_host`,
`_mojolearn_nlme_ext_laplace_host`. So the GPU binary compiles no host body (before this lane it compiled the whole host
column beside its kernels); the host bits are the host binaries' own, the CPU column's. The choice is the all-in-one
column's (nlme/column_route.mojo), once per public call; one native call runs it. python/mojolearn/_pmx_estimator.py
loads the host units at import on a GPU installation for this route."""
from nlme.layout import MK, MK3, MKX, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.column_route import nlme_three, nlme_ext, nlme_laplace, nlme_ext_records
from nlme.unit_abi import (
    nlme_unit_fit, nlme_unit_predict, nlme_unit_simulate, nlme_unit_fit_saem, NLME_UNIT_BASE_HOST, NLME_UNIT_K3L_HOST,
    NLME_UNIT_KX_HOST, NLME_UNIT_KXL_HOST, NLME_VENDOR_CPU,
)


struct NlmeCpuRoute(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var lap = nlme_laplace(req)
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_unit_fit[NLME_UNIT_KXL_HOST](NLME_VENDOR_CPU, MKX, True, rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_unit_fit[NLME_UNIT_KX_HOST](NLME_VENDOR_CPU, MKX, False, rec^, req)
        if nlme_three(req):
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_unit_fit[NLME_UNIT_K3L_HOST](NLME_VENDOR_CPU, MK3, True, rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_unit_fit[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK3, False, rec^, req)
        return nlme_unit_fit[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK, lap, rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_predict[NLME_UNIT_KX_HOST](NLME_VENDOR_CPU, MKX, rec^, req)
        if nlme_three(req):
            return nlme_unit_predict[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK3, rec^, req)
        return nlme_unit_predict[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK, rec^, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_simulate[NLME_UNIT_KX_HOST](NLME_VENDOR_CPU, MKX, rec^, req)
        if nlme_three(req):
            return nlme_unit_simulate[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK3, rec^, req)
        return nlme_unit_simulate[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK, rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_fit_saem[NLME_UNIT_KX_HOST](NLME_VENDOR_CPU, MKX, rec^, req, st)
        if nlme_three(req):
            return nlme_unit_fit_saem[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK3, rec^, req, st)
        return nlme_unit_fit_saem[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, MK, rec^, req, st)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The BASE host unit (lane nlme-light-1; nlme/unit_abi.mojo): the instantiations `_mojolearn_nlme_host` runs itself
(MK every method; MK3 FO / FOCE / FOCEI / SAEM fit, predict, simulate; nlme/route_host.mojo), published so the GPU
binary's `device='cpu'` route (nlme/route_cpu.mojo) runs them here instead of compiling the host column again.
The same functions the host binary's own route calls: no second instantiation in this binary."""
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from nlme.layout import MK, MK3, NLME_OBJ_PLAIN, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.unit_abi import (
    NlmeUnitBody, nlme_unit_dispatch, nlme_unit_publish, nlme_unit_unserved, NLME_UNIT_BASE_HOST, NLME_VENDOR_CPU,
)
from nlme.host_ops import nlme_host_fit, nlme_host_predict, nlme_host_simulate, nlme_host_fit_saem


struct _NlmeBaseHost(NlmeUnitBody):
    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if k == MK:
            if laplace:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_host_fit[MK, NLME_OBJ_LAPLACE](rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_host_fit[MK, NLME_OBJ_PLAIN](rec^, req)
        if k == MK3 and not laplace:
            return nlme_host_fit[MK3, NLME_OBJ_PLAIN](rec^, req)
        raise nlme_unit_unserved("base (host)", "this fit", k)

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k == MK:
            return nlme_host_predict[MK](rec^, req)
        if k == MK3:
            return nlme_host_predict[MK3](rec^, req)
        raise nlme_unit_unserved("base (host)", "predict", k)

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k == MK:
            return nlme_host_simulate[MK](rec^, req)
        if k == MK3:
            return nlme_host_simulate[MK3](rec^, req)
        raise nlme_unit_unserved("base (host)", "simulate", k)

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if k == MK:
            return nlme_host_fit_saem[MK](rec^, req, st)
        if k == MK3:
            return nlme_host_fit_saem[MK3](rec^, req, st)
        raise nlme_unit_unserved("base (host)", "SAEM", k)


struct NlmeBaseHostOwner(Defaultable, Movable):
    """The image-lifetime publisher word of this unit's table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER = SharedSlot[NlmeBaseHostOwner, "MojolearnNlmeBaseHostOwnerV1"]


def nlme_unit_base_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nlme_unit_dispatch[_NlmeBaseHost](operation, aa, na, pp, np, ff, nf, result, context, sink)


def nlme_unit_base_host_publish() raises:
    """At `_mojolearn_nlme_host`'s module init."""
    nlme_unit_publish[NLME_UNIT_BASE_HOST](NLME_VENDOR_CPU, Int(_OWNER.get_or_create_ptr()), nlme_unit_base_host_v1)

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The KX host unit (lane nlme-light-1; nlme/unit_abi.mojo): the extended width MKX (ALAG1 / F1, error='combined1')
FO / FOCE / FOCEI and SAEM fits, predict and simulate, the binding `_mojolearn_nlme_ext_host`. The route ran the
extended width's admission (nlme/column_route.mojo `nlme_ext_records`) before the call."""
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from nlme.layout import MKX, NLME_OBJ_PLAIN
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.unit_abi import (
    NlmeUnitBody, nlme_unit_dispatch, nlme_unit_publish, nlme_unit_unserved, NLME_UNIT_KX_HOST, NLME_VENDOR_CPU,
)
from nlme.host_ops import nlme_host_fit, nlme_host_predict, nlme_host_simulate, nlme_host_fit_saem


struct _NlmeKXHost(NlmeUnitBody):
    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if k != MKX or laplace:
            raise nlme_unit_unserved("KX (host)", "this fit", k)
        return nlme_host_fit[MKX, NLME_OBJ_PLAIN](rec^, req)

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k != MKX:
            raise nlme_unit_unserved("KX (host)", "predict", k)
        return nlme_host_predict[MKX](rec^, req)

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k != MKX:
            raise nlme_unit_unserved("KX (host)", "simulate", k)
        return nlme_host_simulate[MKX](rec^, req)

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if k != MKX:
            raise nlme_unit_unserved("KX (host)", "SAEM", k)
        return nlme_host_fit_saem[MKX](rec^, req, st)


struct NlmeKXHostOwner(Defaultable, Movable):
    """The image-lifetime publisher word of this unit's table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER = SharedSlot[NlmeKXHostOwner, "MojolearnNlmeKXHostOwnerV1"]


def nlme_unit_kx_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                         context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nlme_unit_dispatch[_NlmeKXHost](operation, aa, na, pp, np, ff, nf, result, context, sink)


def nlme_unit_kx_host_publish() raises:
    """At `_mojolearn_nlme_ext_host`'s module init."""
    nlme_unit_publish[NLME_UNIT_KX_HOST](NLME_VENDOR_CPU, Int(_OWNER.get_or_create_ptr()), nlme_unit_kx_host_v1)

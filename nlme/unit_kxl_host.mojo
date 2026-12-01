# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The KXL host unit (lane nlme-light-1; nlme/unit_abi.mojo): the extended width MKX Laplace fit, the binding
`_mojolearn_nlme_ext_laplace_host`. Its third-order instantiation (nlme/subject.mojo `_laplace_trace` at width MKX, the
family's heaviest) is compiled here only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from nlme.layout import MKX, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.unit_abi import (
    NlmeUnitBody, nlme_unit_dispatch, nlme_unit_publish, nlme_unit_unserved, NLME_UNIT_KXL_HOST, NLME_VENDOR_CPU,
)
from nlme.host_ops import nlme_host_fit


struct _NlmeKXLHost(NlmeUnitBody):
    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if k != MKX or not laplace:
            raise nlme_unit_unserved("KXL (host)", "this fit", k)
        # built only with -D MOJOLEARN_NLME_LAPLACE (nlme/layout.mojo NLME_LAPLACE_BUILT); the unit is in no build list
        comptime if NLME_LAPLACE_BUILT:
            return nlme_host_fit[MKX, NLME_OBJ_LAPLACE](rec^, req)
        else:
            raise Error(NLME_LAPLACE_REFUSAL)

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        raise nlme_unit_unserved("KXL (host)", "predict", k)

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        raise nlme_unit_unserved("KXL (host)", "simulate", k)

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        raise nlme_unit_unserved("KXL (host)", "SAEM", k)


struct NlmeKXLHostOwner(Defaultable, Movable):
    """The image-lifetime publisher word of this unit's table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER = SharedSlot[NlmeKXLHostOwner, "MojolearnNlmeKXLHostOwnerV1"]


def nlme_unit_kxl_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nlme_unit_dispatch[_NlmeKXLHost](operation, aa, na, pp, np, ff, nf, result, context, sink)


def nlme_unit_kxl_host_publish() raises:
    """At `_mojolearn_nlme_ext_laplace_host`'s module init."""
    nlme_unit_publish[NLME_UNIT_KXL_HOST](NLME_VENDOR_CPU, Int(_OWNER.get_or_create_ptr()), nlme_unit_kxl_host_v1)

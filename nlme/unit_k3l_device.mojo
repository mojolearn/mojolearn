# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The K3L device unit (lane nlme-light-1; nlme/unit_abi.mojo): the MK3 (three-compartment) Laplace fit on the GPU,
the binding `_mojolearn_nlme_three_laplace`. Its Laplace objective kernel at width MK3 is compiled here only; it launches on
the family's DeviceContext slot (nlme/device_backend.mojo `_NLME_CTX_SLOT`), as the door's own kernels do."""
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from nlme.layout import MK3, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.unit_abi import (
    NlmeUnitBody, nlme_unit_dispatch, nlme_unit_publish, nlme_unit_unserved, nlme_vendor_word, NLME_UNIT_K3L_DEVICE,
)
from nlme.device_ops import nlme_device_fit


struct _NlmeK3LDevice(NlmeUnitBody):
    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if k != MK3 or not laplace:
            raise nlme_unit_unserved("K3L (device)", "this fit", k)
        # built only with -D MOJOLEARN_NLME_LAPLACE (nlme/layout.mojo NLME_LAPLACE_BUILT); the unit is in no build list
        comptime if NLME_LAPLACE_BUILT:
            return nlme_device_fit[MK3, NLME_OBJ_LAPLACE](rec^, req)
        else:
            raise Error(NLME_LAPLACE_REFUSAL)

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        raise nlme_unit_unserved("K3L (device)", "predict", k)

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        raise nlme_unit_unserved("K3L (device)", "simulate", k)

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        raise nlme_unit_unserved("K3L (device)", "SAEM", k)


struct NlmeK3LDeviceOwner(Defaultable, Movable):
    """The image-lifetime publisher word of this unit's table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER = SharedSlot[NlmeK3LDeviceOwner, "MojolearnNlmeK3LDeviceOwnerV1"]


def nlme_unit_k3l_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nlme_unit_dispatch[_NlmeK3LDevice](operation, aa, na, pp, np, ff, nf, result, context, sink)


def nlme_unit_k3l_device_publish() raises:
    """At `_mojolearn_nlme_three_laplace`'s module init, under this build's vendor word."""
    nlme_unit_publish[NLME_UNIT_K3L_DEVICE](nlme_vendor_word(COMPILED_VENDOR), Int(_OWNER.get_or_create_ptr()),
                                            nlme_unit_k3l_device_v1)

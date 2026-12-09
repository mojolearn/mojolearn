# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The KX device unit (lane nlme-light-1; nlme/unit_abi.mojo): the extended width MKX (ALAG1 / F1,
error='combined1') FO / FOCE / FOCEI and SAEM fits, predict and simulate on the GPU, the binding `_mojolearn_nlme_ext`.
The route ran the extended width's admission (nlme/column_route.mojo `nlme_ext_records`) before the call. Launches on
the family's DeviceContext slot (nlme/device_backend.mojo `_NLME_CTX_SLOT`)."""
from checks.vendor import COMPILED_VENDOR
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from nlme.layout import MKX, NLME_OBJ_PLAIN
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.unit_abi import (
    NlmeUnitBody, nlme_unit_dispatch, nlme_unit_publish, nlme_unit_unserved, nlme_vendor_word, NLME_UNIT_KX_DEVICE,
)
from nlme.device_ops import nlme_device_fit, nlme_device_predict, nlme_device_simulate, nlme_device_fit_saem


struct _NlmeKXDevice(NlmeUnitBody):
    @staticmethod
    def fit(k: Int, laplace: Bool, var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        if k != MKX or laplace:
            raise nlme_unit_unserved("KX (device)", "this fit", k)
        return nlme_device_fit[MKX, NLME_OBJ_PLAIN](rec^, req)

    @staticmethod
    def predict(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k != MKX:
            raise nlme_unit_unserved("KX (device)", "predict", k)
        return nlme_device_predict[MKX](rec^, req)

    @staticmethod
    def simulate(k: Int, var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if k != MKX:
            raise nlme_unit_unserved("KX (device)", "simulate", k)
        return nlme_device_simulate[MKX](rec^, req)

    @staticmethod
    def fit_saem(k: Int, var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if k != MKX:
            raise nlme_unit_unserved("KX (device)", "SAEM", k)
        return nlme_device_fit_saem[MKX](rec^, req, st)


struct NlmeKXDeviceOwner(Defaultable, Movable):
    """The image-lifetime publisher word of this unit's table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _OWNER = SharedSlot[NlmeKXDeviceOwner, "MojolearnNlmeKXDeviceOwnerV1"]


from core.device_work_lock import DeviceWorkHold, device_work_entry


def nlme_unit_kx_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _nlme_unit_kx_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _nlme_unit_kx_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                           context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return nlme_unit_dispatch[_NlmeKXDevice](operation, aa, na, pp, np, ff, nf, result, context, sink)


def nlme_unit_kx_device_publish() raises:
    """At `_mojolearn_nlme_ext`'s module init, under this build's vendor word."""
    nlme_unit_publish[NLME_UNIT_KX_DEVICE](nlme_vendor_word(COMPILED_VENDOR), Int(_OWNER.get_or_create_ptr()),
                                           nlme_unit_kx_device_v1)

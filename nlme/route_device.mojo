# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the GPU door binary `_mojolearn_nlme` (lane nlme-light-1; nlme/unit_abi.mojo).

The same choice the all-in-one column makes (nlme/device_column.mojo; nlme/column_route.mojo: width, then the
objective variant, once per public call), and the same bodies (nlme/device_ops.mojo). The base unit's kernels (MK every
method; MK3 FO / FOCE / FOCEI / SAEM, predict, simulate) are compiled here and launched directly: such a call runs
what it ran before this lane, launch for launch. The others run in their unit binaries (`_mojolearn_nlme_three_laplace`,
`_mojolearn_nlme_ext`, `_mojolearn_nlme_ext_laplace`, this build's vendor word) through one native call each, on the family's
one DeviceContext slot."""
from checks.vendor import COMPILED_VENDOR
from nlme.layout import MK, MK3, MKX, NLME_OBJ_PLAIN, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.column_route import nlme_three, nlme_ext, nlme_laplace, nlme_ext_records
from nlme.device_ops import nlme_device_fit, nlme_device_predict, nlme_device_simulate, nlme_device_fit_saem
from nlme.unit_abi import (
    nlme_unit_fit, nlme_unit_predict, nlme_unit_simulate, nlme_unit_fit_saem, nlme_vendor_word, NLME_UNIT_K3L_DEVICE,
    NLME_UNIT_KX_DEVICE, NLME_UNIT_KXL_DEVICE,
)


struct NlmeDeviceRoute(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var lap = nlme_laplace(req)
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            var vendor = nlme_vendor_word(COMPILED_VENDOR)
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_unit_fit[NLME_UNIT_KXL_DEVICE](vendor, MKX, True, rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_unit_fit[NLME_UNIT_KX_DEVICE](vendor, MKX, False, rec^, req)
        if nlme_three(req):
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_unit_fit[NLME_UNIT_K3L_DEVICE](nlme_vendor_word(COMPILED_VENDOR), MK3, True, rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_device_fit[MK3, NLME_OBJ_PLAIN](rec^, req)
        if lap:
            comptime if NLME_LAPLACE_BUILT:
                return nlme_device_fit[MK, NLME_OBJ_LAPLACE](rec^, req)
            else:
                raise Error(NLME_LAPLACE_REFUSAL)
        return nlme_device_fit[MK, NLME_OBJ_PLAIN](rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_predict[NLME_UNIT_KX_DEVICE](nlme_vendor_word(COMPILED_VENDOR), MKX, rec^, req)
        if nlme_three(req):
            return nlme_device_predict[MK3](rec^, req)
        return nlme_device_predict[MK](rec^, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_simulate[NLME_UNIT_KX_DEVICE](nlme_vendor_word(COMPILED_VENDOR), MKX, rec^, req)
        if nlme_three(req):
            return nlme_device_simulate[MK3](rec^, req)
        return nlme_device_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_unit_fit_saem[NLME_UNIT_KX_DEVICE](nlme_vendor_word(COMPILED_VENDOR), MKX, rec^, req, st)
        if nlme_three(req):
            return nlme_device_fit_saem[MK3](rec^, req, st)
        return nlme_device_fit_saem[MK](rec^, req, st)

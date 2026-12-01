# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column's operations, every instantiation in one binary (lane nlme-1; lane nlme-light-1: the native
checks' column).

Lane pmx-gaps-1: every operation picks the backend's derivative width once per public call from the model code
(nlme/layout.mojo `model_width`) and runs that instantiation of the backend and its kernels.

Lane nlme-light-1: the bodies are nlme/device_ops.mojo's, at the objective variant the method word names
(nlme/column_route.mojo), so this column runs exactly what the binaries' units run. The bindings do not use this
column: `_mojolearn_nlme` runs nlme/route_device.mojo `NlmeDeviceRoute` (the same choice, its heavy instantiations
in their own binaries); this column compiles all of them into one program for the native checks
(checks/native_tests/nlme_device_check.mojo, nlme_saem_device_check.mojo)."""
from nlme.layout import MK, MK3, MKX, NLME_OBJ_PLAIN, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, NLME_LAPLACE_REFUSAL
from nlme.records import NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.column_route import nlme_three, nlme_ext, nlme_laplace, nlme_ext_records
from nlme.device_ops import nlme_device_fit, nlme_device_predict, nlme_device_simulate, nlme_device_fit_saem


struct NlmeDeviceColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var lap = nlme_laplace(req)
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_device_fit[MKX, NLME_OBJ_LAPLACE](rec^, req)
                else:
                    raise Error(NLME_LAPLACE_REFUSAL)
            return nlme_device_fit[MKX, NLME_OBJ_PLAIN](rec^, req)
        if nlme_three(req):
            if lap:
                comptime if NLME_LAPLACE_BUILT:
                    return nlme_device_fit[MK3, NLME_OBJ_LAPLACE](rec^, req)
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
            return nlme_device_predict[MKX](rec^, req)
        if nlme_three(req):
            return nlme_device_predict[MK3](rec^, req)
        return nlme_device_predict[MK](rec^, req)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_device_simulate[MKX](rec^, req)
        if nlme_three(req):
            return nlme_device_simulate[MK3](rec^, req)
        return nlme_device_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        if nlme_ext(req):
            nlme_ext_records(rec, req)
            return nlme_device_fit_saem[MKX](rec^, req, st)
        if nlme_three(req):
            return nlme_device_fit_saem[MK3](rec^, req, st)
        return nlme_device_fit_saem[MK](rec^, req, st)

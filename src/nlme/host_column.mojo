# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column's operations, every instantiation in one binary (lane nlme-1; lane nlme-light-1: the native
checks' column).

Lane pmx-gaps-1: every operation picks the backend's derivative width once per public call from the model code
(nlme/layout.mojo `model_width`: MK for the one- and two-compartment models, MK3 for the three-compartment ones) and
runs that instantiation; the width is never tested inside a pass.

Lane nlme-light-1: the bodies are nlme/host_ops.mojo's, at the objective variant the method word names
(nlme/column_route.mojo). It is the C library's CPU column (nlme/nlme_member.mojo runs nlme/fit_entry.mojo over it)
and the native checks' (checks/native_tests/nlme_*check.mojo); the old binding route nlme/route_host.mojo
`NlmeHostRoute` and its units were deleted by lane caps-behind-c.

Lane w802: every operation also picks the pass variant once per public call from the admitted records
(nlme/column_route.mojo `nlme_dose_x`; nlme/pk.mojo `HdWords`), beside the width: a call whose records the
estimators served before the lane runs the instantiation it ran then (X False, the default of the operations), and
only a call with the lane's dose records runs the stages that hold them (X True). Nothing tests the variant after
this choice."""
from nlme.layout import MK, MK3, MKX, NLME_OBJ_PLAIN
from nlme.records import NlmeRecordInput, NlmeRecords
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.column_route import nlme_three, nlme_ext, nlme_laplace, nlme_dose_x
from nlme.host_ops import nlme_host_fit, nlme_host_predict, nlme_host_simulate, nlme_host_fit_saem


struct NlmeHostColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var lap = nlme_laplace(req)
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_host_fit[MKX, NLME_OBJ_PLAIN, True](rec^, req)
            return nlme_host_fit[MKX, NLME_OBJ_PLAIN](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_host_fit[MK3, NLME_OBJ_PLAIN, True](rec^, req)
            return nlme_host_fit[MK3, NLME_OBJ_PLAIN](rec^, req)
        if x:
            return nlme_host_fit[MK, NLME_OBJ_PLAIN, True](rec^, req)
        return nlme_host_fit[MK, NLME_OBJ_PLAIN](rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_host_predict[MKX, True](rec^, req)
            return nlme_host_predict[MKX](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_host_predict[MK3, True](rec^, req)
            return nlme_host_predict[MK3](rec^, req)
        if x:
            return nlme_host_predict[MK, True](rec^, req)
        return nlme_host_predict[MK](rec^, req)

    @staticmethod
    def predict_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest, ids: List[Float32],
                       etas: List[Float32], word: Int, into: Int) raises -> List[Float32]:
        # the host column has no device and answers no capability that lets a caller hand it a slot
        raise Error("TypeError: a NonlinearMixedEffects member of a CPU library takes no slot of a device")

    @staticmethod
    def fit_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest) raises -> NlmeFitResult:
        raise Error("TypeError: a NonlinearMixedEffects member of a CPU library takes no slot of a device")

    @staticmethod
    def fit_saem_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest,
                        st: SaemSettings) raises -> SaemFitResult:
        raise Error("TypeError: a NonlinearMixedEffects member of a CPU library takes no slot of a device")

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_host_simulate[MKX, True](rec^, req)
            return nlme_host_simulate[MKX](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_host_simulate[MK3, True](rec^, req)
            return nlme_host_simulate[MK3](rec^, req)
        if x:
            return nlme_host_simulate[MK, True](rec^, req)
        return nlme_host_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_host_fit_saem[MKX, True](rec^, req, st)
            return nlme_host_fit_saem[MKX](rec^, req, st)
        if nlme_three(req):
            if x:
                return nlme_host_fit_saem[MK3, True](rec^, req, st)
            return nlme_host_fit_saem[MK3](rec^, req, st)
        if x:
            return nlme_host_fit_saem[MK, True](rec^, req, st)
        return nlme_host_fit_saem[MK](rec^, req, st)

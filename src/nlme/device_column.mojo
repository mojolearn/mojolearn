# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column's operations, every instantiation in one binary (lane nlme-1; lane nlme-light-1: the native
checks' column).

Lane pmx-gaps-1: every operation picks the backend's derivative width once per public call from the model code
(nlme/layout.mojo `model_width`) and runs that instantiation of the backend and its kernels.

Lane nlme-light-1: the bodies are nlme/device_ops.mojo's, at the objective variant the method word names
(nlme/column_route.mojo). It is the C library's GPU column (nlme/nlme_member.mojo runs nlme/fit_entry.mojo over it)
and the native checks' (checks/native_tests/nlme_device_check.mojo, nlme_saem_device_check.mojo); the old binding
route nlme/route_device.mojo `NlmeDeviceRoute` and its units were deleted by lane caps-behind-c.

Lane w802: every operation also picks the pass variant once per public call from the admitted records
(nlme/column_route.mojo `nlme_dose_x`; nlme/pk.mojo `HdWords`), beside the width: a call whose records the
estimators served before the lane runs the instantiation it ran then (X False, the default of the operations), and
only a call with the lane's dose records runs the kernels that hold them (X True). Nothing tests the variant after
this choice."""
from core.neural_context import process_ctx
from nlme.layout import MK, MK3, MKX, NLME_OBJ_PLAIN
from nlme.records import NlmeRecordInput, NlmeRecords
from nlme.records_device import nlme_records_handed
from nlme.driver import NlmeFitResult
from nlme.fit import NlmeColumn, NlmeRequest
from nlme.saem_types import SaemSettings, SaemFitResult
from nlme.column_route import nlme_three, nlme_ext, nlme_laplace, nlme_dose_x, nlme_records_x
from nlme.device_backend import _NLME_CTX_SLOT
from nlme.device_ops import (
    nlme_device_fit, nlme_device_predict, nlme_device_predict_handed, nlme_device_simulate, nlme_device_fit_saem,
    nlme_device_fit_handed, nlme_device_fit_saem_handed,
)


struct NlmeDeviceColumn(NlmeColumn):
    @staticmethod
    def fit(var rec: NlmeRecords, req: NlmeRequest) raises -> NlmeFitResult:
        var lap = nlme_laplace(req)
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_device_fit[MKX, NLME_OBJ_PLAIN, True](rec^, req)
            return nlme_device_fit[MKX, NLME_OBJ_PLAIN](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_device_fit[MK3, NLME_OBJ_PLAIN, True](rec^, req)
            return nlme_device_fit[MK3, NLME_OBJ_PLAIN](rec^, req)
        if x:
            return nlme_device_fit[MK, NLME_OBJ_PLAIN, True](rec^, req)
        return nlme_device_fit[MK, NLME_OBJ_PLAIN](rec^, req)

    @staticmethod
    def predict(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_device_predict[MKX, True](rec^, req)
            return nlme_device_predict[MKX](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_device_predict[MK3, True](rec^, req)
            return nlme_device_predict[MK3](rec^, req)
        if x:
            return nlme_device_predict[MK, True](rec^, req)
        return nlme_device_predict[MK](rec^, req)

    @staticmethod
    def predict_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest, ids: List[Float32],
                       etas: List[Float32], word: Int, into: Int) raises -> List[Float32]:
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        var h = nlme_records_handed(ctx, input, x_word)
        # `nlme_dose_x`, whose pass over the records at the extended width the gather kernel made
        var x = nlme_records_x(h.words, req)
        if nlme_ext(req):
            if x or h.depot:
                return nlme_device_predict_handed[MKX, True](h, req, ids, etas, word, into)
            return nlme_device_predict_handed[MKX](h, req, ids, etas, word, into)
        if nlme_three(req):
            if x:
                return nlme_device_predict_handed[MK3, True](h, req, ids, etas, word, into)
            return nlme_device_predict_handed[MK3](h, req, ids, etas, word, into)
        if x:
            return nlme_device_predict_handed[MK, True](h, req, ids, etas, word, into)
        return nlme_device_predict_handed[MK](h, req, ids, etas, word, into)

    @staticmethod
    def fit_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest) raises -> NlmeFitResult:
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        var h = nlme_records_handed[True](ctx, input, x_word)
        var x = nlme_records_x(h.words, req)  # (`fit`'s choice, as `predict_handed` makes it)
        if nlme_ext(req):
            if x or h.depot:
                return nlme_device_fit_handed[MKX, NLME_OBJ_PLAIN, True](ctx, h, req)
            return nlme_device_fit_handed[MKX, NLME_OBJ_PLAIN](ctx, h, req)
        if nlme_three(req):
            if x:
                return nlme_device_fit_handed[MK3, NLME_OBJ_PLAIN, True](ctx, h, req)
            return nlme_device_fit_handed[MK3, NLME_OBJ_PLAIN](ctx, h, req)
        if x:
            return nlme_device_fit_handed[MK, NLME_OBJ_PLAIN, True](ctx, h, req)
        return nlme_device_fit_handed[MK, NLME_OBJ_PLAIN](ctx, h, req)

    @staticmethod
    def fit_saem_handed(input: NlmeRecordInput, x_word: Int, req: NlmeRequest,
                        st: SaemSettings) raises -> SaemFitResult:
        var ctx = process_ctx[_NLME_CTX_SLOT]()
        var h = nlme_records_handed[True](ctx, input, x_word)
        var x = nlme_records_x(h.words, req)
        if nlme_ext(req):
            if x or h.depot:
                return nlme_device_fit_saem_handed[MKX, True](ctx, h, req, st)
            return nlme_device_fit_saem_handed[MKX](ctx, h, req, st)
        if nlme_three(req):
            if x:
                return nlme_device_fit_saem_handed[MK3, True](ctx, h, req, st)
            return nlme_device_fit_saem_handed[MK3](ctx, h, req, st)
        if x:
            return nlme_device_fit_saem_handed[MK, True](ctx, h, req, st)
        return nlme_device_fit_saem_handed[MK](ctx, h, req, st)

    @staticmethod
    def simulate(var rec: NlmeRecords, req: NlmeRequest) raises -> List[Float32]:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_device_simulate[MKX, True](rec^, req)
            return nlme_device_simulate[MKX](rec^, req)
        if nlme_three(req):
            if x:
                return nlme_device_simulate[MK3, True](rec^, req)
            return nlme_device_simulate[MK3](rec^, req)
        if x:
            return nlme_device_simulate[MK, True](rec^, req)
        return nlme_device_simulate[MK](rec^, req)

    @staticmethod
    def fit_saem(var rec: NlmeRecords, req: NlmeRequest, st: SaemSettings) raises -> SaemFitResult:
        var x = nlme_dose_x(rec, req)
        if nlme_ext(req):
            if x:
                return nlme_device_fit_saem[MKX, True](rec^, req, st)
            return nlme_device_fit_saem[MKX](rec^, req, st)
        if nlme_three(req):
            if x:
                return nlme_device_fit_saem[MK3, True](rec^, req, st)
            return nlme_device_fit_saem[MK3](rec^, req, st)
        if x:
            return nlme_device_fit_saem[MK, True](rec^, req, st)
        return nlme_device_fit_saem[MK](rec^, req, st)

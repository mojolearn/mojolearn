# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The mixed-models binding's typed operations table ("mojolearn.mixedmodels.v1"), device image (GPU-gap round, lane
cov-nf-b, 2026-12-01). GEE runs on the device column
(mixedmodels/gee_device.mojo).
The operations and their words are mixedmodels/plan.mojo's; the public door (bindings/mixedmodels_gee_door.mojo)
hands two List[Int] and one List[Float64] to the table with the GIL released (the shared native descriptor
transport, core/native_descriptor_abi.mojo; astro/native.mojo's form). Typed Mojo only, no Python import."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from mixedmodels.common import F64P, MmLayout
from mixedmodels.plan import (
    GA_CODES, GA_TIME, GA_BETA0, GA_PARAMS, GA_ROBUST, GA_NAIVE, GA_MU, GA_RESID, GA_SCALARS, GA_COUNTS,
    MM_NATIVE_ABI_NAME, MM_NATIVE_OP_NUMERIC_MODE, MM_NATIVE_OP_GEE_FIT, MM_NATIVE_FLOATS, GA_Y, GA_X, GA_OFF, GW_N, GW_P,
    GW_FAMILY, GW_COV, GW_UPDATE_DEP, GW_MAXITER, GW_DDOF, GF_CTOL, GF_SCALING, gee_native_check, gee_native_layout,
    gee_native_beta0, gee_native_publish, MM_NATIVE_OP_LMM_FIT, LA_Y, LA_X, LA_Z, LA_CODES, LW_N, LW_P, LW_Q,
    LW_GROUPS, LW_REML, LW_MAXITER, LF_XATOL, LF_FATOL, lmm_native_check, lmm_native_publish, mm_native_codes,
    mm_native_layout, MM_NATIVE_OP_GLMM_FIT, GLW_FAMILY, glmm_native_publish, GA_EXPOSURE, GW_HAS_OFFSET,
    GW_HAS_EXPOSURE, GW_START, GW_DEP_EVERY, GW_DEP_FIRST, MM_NATIVE_OP_CONF_INT, MM_NATIVE_OP_PREDICT, CA_PARAMS, CA_BSE, CA_OUT, PA_X, PA_OFFSET,
    PA_EXPOSURE, PA_PARAMS, PA_OUT, PA_BAD, PW_N, PW_P, PW_FAMILY, PW_HAS_OFFSET, PW_HAS_EXPOSURE,
    reads_native_check, mm_native_beta, MM_NATIVE_OP_GEE_GENERAL, MM_NATIVE_OP_LMM_GENERAL,
)
from mixedmodels.glmm_device import glmm_fit_device
from mixedmodels.lmm_device import lmm_fit_device
from mixedmodels.gee_device import gee_fit_device
from mixedmodels.reads_device import mm_predict_device, mm_conf_int_device
from mixedmodels.gee_general import GeePlainRequest, gee_rows_long
from mixedmodels.gee_general_device import gee_general_device
from mixedmodels.lmm_general_device import lmm_general_device
# lane w1116: the Jacobian of GEE's estimating equations at a fit's answer (asked at an attribute's first read)
from mixedmodels.plan import (
    MM_NATIVE_OP_GEE_JOINT, JA_Y, JA_X, JA_OFF, JA_EXPOSURE, JA_PARAMS, JA_OUT, JW_N, JW_P, JW_FAMILY, JW_COV,
    JW_ESTIMATED, JW_DDOF, JW_HAS_OFFSET, JW_HAS_EXPOSURE, JF_ALPHA, gee_joint_native_check, gee_joint_native_layout,
)
from mixedmodels.gee_joint_device import gee_joint_device
# lane w1116: MixedGLM's objective derivatives at a fit's answer, and MixedLM's objective gradient at its theta
from mixedmodels.plan import (
    MM_NATIVE_OP_GLMM_CURVATURE, MM_NATIVE_OP_LMM_SLOPE, KA_Y, KA_X, KA_Z, KA_CODES, KA_OUT, KW_N, KW_P, KW_Q, KW_GROUPS,
    KW_FAMILY, KF_STEP, glmm_curvature_native_check, glmm_curvature_native_point,
)
from mixedmodels.glmm_curvature_device import glmm_curvature_device
from mixedmodels.lmm_general_device import lmm_general_slope_device


def mixedmodels_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == MM_NATIVE_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("mixedmodels native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    if op == MM_NATIVE_OP_GEE_FIT:
        gee_native_check(a, p, f)
        var layout = gee_native_layout(a, p)
        if gee_rows_long(layout.starts, layout.max_size, p[GW_P]):
            var r = GeePlainRequest(a[GA_Y], a[GA_X], a[GA_OFF], a[GA_EXPOSURE], a[GA_CODES], a[GA_TIME], a[GA_BETA0],
                                    a[GA_PARAMS], a[GA_ROBUST], a[GA_NAIVE], a[GA_MU], a[GA_RESID], a[GA_SCALARS],
                                    a[GA_COUNTS], p, f[GF_CTOL], f[GF_SCALING])
            gee_general_device(r.a, r.i, r.f, layout)
            _ = len(r.basis)
            _ = len(r.rest)
            return 0
        var fit = gee_fit_device(F64P(unsafe_from_address=a[GA_Y]), F64P(unsafe_from_address=a[GA_X]),
                        F64P(unsafe_from_address=a[GA_OFF]), p[GW_HAS_OFFSET] != 0,
                        F64P(unsafe_from_address=a[GA_EXPOSURE]), p[GW_HAS_EXPOSURE] != 0, p[GW_N], p[GW_P], layout,
                        p[GW_FAMILY], p[GW_COV], p[GW_UPDATE_DEP] != 0, p[GW_MAXITER], f[GF_CTOL],
                        gee_native_beta0(a, p), p[GW_DDOF], f[GF_SCALING], p[GW_START] != 0, p[GW_DEP_EVERY],
                        p[GW_DEP_FIRST])
        gee_native_publish(a, p, fit)
        return 0
    if op == MM_NATIVE_OP_LMM_FIT:
        lmm_native_check(a, p, f)
        var lay = mm_native_layout(a[LA_CODES], p[LW_N], p[LW_GROUPS])
        var lfit = lmm_fit_device(F64P(unsafe_from_address=a[LA_Y]), F64P(unsafe_from_address=a[LA_X]),
                            F64P(unsafe_from_address=a[LA_Z]), mm_native_codes(a[LA_CODES]), p[LW_N], p[LW_P],
                            p[LW_Q], lay, p[LW_REML] != 0, p[LW_MAXITER], f[LF_XATOL], f[LF_FATOL])
        lmm_native_publish(a, p, lfit)
        return 0
    if op == MM_NATIVE_OP_GLMM_FIT:
        lmm_native_check(a, p, f)
        var glay = mm_native_layout(a[LA_CODES], p[LW_N], p[LW_GROUPS])
        var gfit = glmm_fit_device(F64P(unsafe_from_address=a[LA_Y]), F64P(unsafe_from_address=a[LA_X]),
                             F64P(unsafe_from_address=a[LA_Z]), mm_native_codes(a[LA_CODES]), p[LW_N], p[LW_P],
                             p[LW_Q], glay, p[GLW_FAMILY], p[LW_MAXITER], f[LF_XATOL], f[LF_FATOL])
        glmm_native_publish(a, p, gfit)
        return 0
    if op == MM_NATIVE_OP_GEE_GENERAL:
        gee_general_device(a, p, f, MmLayout())
        return 0
    if op == MM_NATIVE_OP_LMM_GENERAL:
        lmm_general_device(a, p, f)
        return 0
    if op == MM_NATIVE_OP_GEE_JOINT:
        gee_joint_native_check(a, p, f)
        var jlay = gee_joint_native_layout(a, p)
        gee_joint_device(F64P(unsafe_from_address=a[JA_Y]), F64P(unsafe_from_address=a[JA_X]),
                         F64P(unsafe_from_address=a[JA_OFF]), p[JW_HAS_OFFSET] != 0,
                         F64P(unsafe_from_address=a[JA_EXPOSURE]), p[JW_HAS_EXPOSURE] != 0, p[JW_N], p[JW_P], jlay,
                         p[JW_FAMILY], p[JW_COV], p[JW_ESTIMATED] != 0, p[JW_DDOF],
                         mm_native_beta(a[JA_PARAMS], p[JW_P]), f[JF_ALPHA], a[JA_OUT])
        return 0
    if op == MM_NATIVE_OP_GLMM_CURVATURE:
        glmm_curvature_native_check(a, p, f)
        var klay = mm_native_layout(a[KA_CODES], p[KW_N], p[KW_GROUPS])
        glmm_curvature_device(F64P(unsafe_from_address=a[KA_Y]), F64P(unsafe_from_address=a[KA_X]),
                              F64P(unsafe_from_address=a[KA_Z]), mm_native_codes(a[KA_CODES]), p[KW_N], p[KW_P],
                              p[KW_Q], klay, p[KW_FAMILY], glmm_curvature_native_point(a, p), f[KF_STEP], a[KA_OUT])
        return 0
    if op == MM_NATIVE_OP_LMM_SLOPE:
        lmm_general_slope_device(a, p, f)
        return 0
    if op == MM_NATIVE_OP_CONF_INT:
        reads_native_check(op, a, p, f)
        var out = mm_conf_int_device(F64P(unsafe_from_address=a[CA_PARAMS]), F64P(unsafe_from_address=a[CA_BSE]), p[0], f[0])
        var dst = F64P(unsafe_from_address=a[CA_OUT])
        for k in range(2 * p[0]):  # small-loop(the interval words)
            dst[unsafe_offset=k] = out[k]
        return 0
    if op == MM_NATIVE_OP_PREDICT:
        reads_native_check(op, a, p, f)
        var mu = List[Float64]()
        var bad = mm_predict_device(F64P(unsafe_from_address=a[PA_X]), F64P(unsafe_from_address=a[PA_OFFSET]),
                                    p[PW_HAS_OFFSET] != 0, F64P(unsafe_from_address=a[PA_EXPOSURE]),
                                    p[PW_HAS_EXPOSURE] != 0, p[PW_N], p[PW_P], mm_native_beta(a[PA_PARAMS], p[PW_P]),
                                    p[PW_FAMILY], mu)
        var flag = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[PA_BAD])
        flag[unsafe_offset=0] = 1 if bad else 0
        if not bad:
            var dst = F64P(unsafe_from_address=a[PA_OUT])
            for i in range(p[PW_N]):  # data-loop: one copy of each row's mean (publication, no arithmetic)
                dst[unsafe_offset=i] = mu[i]
        return 0
    raise Error("mixedmodels native ABI: unknown operation " + String(op))


def mixedmodels_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(mixedmodels_native_operation, "mixedmodels", MM_NATIVE_FLOATS, op, aa, na, pp, np, ff, nf,
                                   result, context, sink)


struct MixedModelsNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MM_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(mixedmodels_native_v1)


comptime MIXEDMODELS_NATIVE_TABLE = SharedSlot[MixedModelsNativeTable, ("MojolearnMixedModelsNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMixedModelsNativeTableFastV1")]

"""THE PREP LANE'S GPU BINDING (preprocessing additions, naive Bayes and
discriminant analysis). One entry runs a program of units on the device
(x_prep/common.mojo); the host binding runs the same units on the CPU."""
from core.experiment_guards_base import BASE_GUARDS_OK
from core.classical_identical_controls.shared_controls import C08_DICTIONARY, C08_TARGET_CODES
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from x_prep.cat_cls2 import CAT_CLS2_PACK, CAT_CLS2_PRESENT
from std.os import abort
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): door-level, inside every GIL release here
from bindings.py_device_work_released import DeviceWorkReleased
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor
from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu
from core.shared_slot import SharedSlot
from core.scaler_native_api import PrepProgramAPI
from x_prep.transport_device import publish_x_prep_transport_device
from x_prep.prep_program_native_device import PrepProgramDeviceKernels
from bindings.neural_descriptor_pyapi_door import neural_descriptor_capsule
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from x_prep.device import run_program_device, run_program_device_ranges, X_PREP_POOL_ARENA
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE
from x_prep.folds import I32P
from x_prep.fastnb_csr import NB_TEXT_CSR, IDN_NB_CSR
from bindings.x_prep_fastnb_csr_pyapi_pack import nb_csr_fit_py, nb_csr_jll_py, nb_csr_fit_int_py, nb_csr_jll_chk_py
from x_prep.blocked import IDN_NB_ONEPASS, IDN_NB_CSR_DENSE
from x_prep.blocked import IDN_STATS_BLOCKED, IDN_CLASS_ONEPASS
from x_prep.select_blocked import IDN_SELECT_BLOCKED
from x_prep.pt_blocked import IDN_PT_BLOCKED
from x_prep.host.rr_eigh_host import IDN_RR_EIGH
from x_prep.fam2 import IDN_WDRAW, IDN_PERM_DRAW, IDN_WPICK, IDN_PARTIAL_CODES, IDN_LABEL_INV
from x_prep.gram_blocked import IDN_GRAM_BLOCKED, IDN_GRAM_ROWS
from x_prep.proba64 import PROBA64
from x_prep.prep3 import PREP3_MAXABS
from x_prep.fastmaxabs import maxabs_fit_direct

from x_prep.fastpt import PTIMPUTE_FLAGS
from x_prep.label_fast import LABEL_PRESENT, IDN_LABEL
# lane sc-scrublet-1: the doublet detector's table (published once, at import)
from x_prep.scrublet_device import SCRUBLET_OPS_DEVICE_API, scrublet_ops_device_v1
from x_prep.scrublet_table import db_ops_publish
from core.neighbors_entry_table import NeighborsEntryKey, neighbors_vendor_word
from bindings.py_balanced import py_setattr
# lane scorecard-1: the scorecard operations' table (published once, at import)
from x_prep.scorecard_device import SCORECARD_OPS_DEVICE_API, scorecard_ops_device_v1
from x_prep.scorecard_table import sc_ops_publish


def run_binding(arena_addr: PythonObject, arena_len: PythonObject, prog_addr: PythonObject,
                stages: PythonObject) raises -> PythonObject:
    var fa = Int(py=arena_addr)
    var n = Int(py=arena_len)
    var qa = Int(py=prog_addr)
    var s = Int(py=stages)
    if fa == 0 or qa == 0 or n < 0 or s < 0:
        raise Error("x_prep: invalid program buffers")
    with DeviceWorkReleased():
        run_program_device(fa, n, qa, s)
    return PythonObject(s)


def run_scratch_binding(arena_addr: PythonObject, arena_len: PythonObject, scratch_len: PythonObject,
                        prog_addr: PythonObject, stages: PythonObject) raises -> PythonObject:
    """x_prep_run with scratch_len device-only words after the arena (lane prep-apple2)."""
    var fa = Int(py=arena_addr)
    var n = Int(py=arena_len)
    var sc = Int(py=scratch_len)
    var qa = Int(py=prog_addr)
    var s = Int(py=stages)
    if fa == 0 or qa == 0 or n < 0 or sc < 0 or s < 0:
        raise Error("x_prep: invalid program buffers")
    with DeviceWorkReleased():
        run_program_device(fa, n, qa, s, sc)
    return PythonObject(s)


def run_out_binding(arena_addr: PythonObject, prog_addr: PythonObject, out_addr: PythonObject,
                    sizes: PythonObject) raises -> PythonObject:
    """x_prep_run_scratch plus one OUTPUT region after the scratch, zeroed on
    the device and copied back into the host buffer at out_addr (lane
    prep-apple2). sizes = (arena_len, scratch_len, out_len, stages)."""
    var fa = Int(py=arena_addr)
    var qa = Int(py=prog_addr)
    var oa = Int(py=out_addr)
    var n = Int(py=sizes[0])
    var sc = Int(py=sizes[1])
    var on = Int(py=sizes[2])
    var s = Int(py=sizes[3])
    if fa == 0 or qa == 0 or n < 0 or sc < 0 or on < 0 or s < 0 or (on > 0 and oa == 0):
        raise Error("x_prep: invalid program buffers")
    with DeviceWorkReleased():
        run_program_device(fa, n, qa, s, sc, oa, on)
    return PythonObject(s)


def run_ranges_binding(arena_addr: PythonObject, prog_addr: PythonObject, out_addr: PythonObject,
                       sizes: PythonObject, ranges: PythonObject) raises -> PythonObject:
    """x_prep_run_out whose host arena crosses by ranges (lane py-shared,
    core/arena_io.mojo). sizes = (arena_len, scratch_len, out_len, stages);
    ranges = (ins_addr, nins, outs_addr, nouts): Int32 triples [lo, hi, src]
    and quads [lo, hi, CNT, mult] inside the host arena."""
    var fa = Int(py=arena_addr)
    var qa = Int(py=prog_addr)
    var oa = Int(py=out_addr)
    var n = Int(py=sizes[0])
    var sc = Int(py=sizes[1])
    var on = Int(py=sizes[2])
    var s = Int(py=sizes[3])
    var ia = Int(py=ranges[0])
    var ni = Int(py=ranges[1])
    var ra = Int(py=ranges[2])
    var no = Int(py=ranges[3])
    if fa == 0 or qa == 0 or n < 0 or sc < 0 or on < 0 or s < 0 or (on > 0 and oa == 0) or ni < 0 or no < 0:
        raise Error("x_prep: invalid program buffers")
    with DeviceWorkReleased():
        run_program_device_ranges(fa, n, qa, s, sc, oa, on, ia, ni, ra, no)
    return PythonObject(s)


def dev_put_binding(addr: PythonObject, n_words: PythonObject) raises -> PythonObject:
    """A resident copy of n_words host words (core/device_store.mojo); its id."""
    var a = Int(py=addr)
    var n = Int(py=n_words)
    var id: Int
    with DeviceWorkReleased():
        id = X_PREP_STORE.get_or_create_ptr()[].put(x_prep_ctx(), a, n)
    return PythonObject(id)


def dev_free_binding(id: PythonObject) raises -> PythonObject:
    var i = Int(py=id)
    with DeviceWorkReleased():
        X_PREP_STORE.get_or_create_ptr()[].free(x_prep_ctx(), i)
    return PythonObject(None)


def dev_take_rows_binding(
    src_id: PythonObject, row_words: PythonObject, idx_addr: PythonObject, n_idx: PythonObject
) raises -> PythonObject:
    """A new resident slot: rows `idx` (n_idx host int64 words) of slot
    src_id, gathered on the device (core/device_store.mojo `take_rows`,
    lane cpu4-misc device-rows input); its id."""
    var s = Int(py=src_id)
    var w = Int(py=row_words)
    var a = Int(py=idx_addr)
    var n = Int(py=n_idx)
    var id: Int
    with DeviceWorkReleased():
        id = X_PREP_STORE.get_or_create_ptr()[].take_rows(x_prep_ctx(), s, w, a, n)
    return PythonObject(id)


def dev_live_binding() raises -> PythonObject:
    return PythonObject(X_PREP_STORE.get_or_create_ptr()[].live_count())


def _seed(v: PythonObject) raises -> UInt64:
    """(lo, hi) 32-bit halves -> the 64-bit seed."""
    return (UInt64(Int(py=v[1])) << 32) | UInt64(Int(py=v[0]))


# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_prep.patch


# lane/apple-fast-prep3 (FAST on Apple; registered under PREP3_MAXABS only, so
# Python's `_optional_prep_entry` probe finds it in no other build and takes
# main's route there).
def maxabs_fit_direct_binding(x_addr: PythonObject, out_addr: PythonObject, ints: PythonObject) raises -> PythonObject:
    """PREP3_MAXABS (FAST + Apple default, -D MOJOLEARN_PREP3_MAXABS_OFF
    reverts; M3 A/B prep3-maxabs-istella-x-m3 121.7 -> 104.2 ms): MaxAbsScaler's max_abs_ then
    scale_ (2 d words at out_addr) from the n x d float32 X at x_addr
    (x_prep/fastmaxabs.mojo). ints = (n, d). Returns 2 d."""
    var xa = Int(py=x_addr)
    var oa = Int(py=out_addr)
    var n = Int(py=ints[0])
    var d = Int(py=ints[1])
    if xa == 0 or oa == 0 or n <= 0 or d <= 0 or n > (2 ** 31 - 1) // d:
        raise Error("x_prep maxabs_fit_direct: invalid buffers or shape")
    with DeviceWorkReleased():
        maxabs_fit_direct(xa, n, d, oa)
    return PythonObject(2 * d)


#: lane/apple-fast-prep (2026-10-02): the encoders' category fit takes the
#: chunked per-column run scan (uniq_count / uniq_scan / uniq_write, existing
#: units) in place of the one-thread-per-column `unique_cols` on the FAST
#: tier on Apple. DEFAULT since the M3 A/B (lane/apple-fast-prep 387211293,
#: n=1, output digests identical: onehot taxi 69.7 -> 30.4 ms, ordinal taxi
#: 67.2 -> 25.3 ms). It was the env switch MOJOLEARN_X_PREP_FAST_UNIQUE=1;
#: now `x_prep_fast_unique` is registered only when this is on, the Python
#: side probes it once per binding (no env read). The old env name stays
#: harmless; `unique_cols` stays the path of every other build.
# TOMBSTONE: MOJOLEARN_X_PREP_FAST_UNIQUE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at c370817612.
# Restore: git apply experiments/removed/MOJOLEARN_X_PREP_FAST_UNIQUE_OFF.patch; record in docs/TOMBSTONES.md.
comptime X_PREP_FAST_UNIQUE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU


#: lane apple-fast-gap-kapprox2 (2026-10-03), the FAST + Apple default since
#: the M3 A/B kap2-spl-fused-{istella,taxi} (spline istella 48.1 -> 11.6 ms,
#: taxi 34.2 -> 10.8 ms, output digests identical): MOJOLEARN_SPLINE_FAST_FUSED registers `x_prep_spline_fused`
#: in the FAST + Apple build only. SplineTransformer.fit then allocates no
#: n*d arena block when nothing sorts (main's is never written and comes back
#: from the device unread: 64 MB at the board's 1M x 16) and takes the count /
#: min / max rows from the blocked units; fit_transform runs ONE program (X up
#: once, stats, knots, apply). Same knots, same output words.
# TOMBSTONE: MOJOLEARN_SPLINE_FAST_FUSED_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at a9826a67a5.
# Restore: git apply experiments/removed/MOJOLEARN_SPLINE_FAST_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime SPLINE_FAST_FUSED = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU


def spline_fused_binding() raises -> PythonObject:
    """Present only under SPLINE_FAST_FUSED (the Python probe)."""
    return PythonObject(1)


def fast_unique_binding() raises -> PythonObject:
    """Lane apple-fast-prep: present only under X_PREP_FAST_UNIQUE."""
    return PythonObject(1)


def cls2_cat_binding() raises -> PythonObject:
    """lane/apple-fast-gap-cls2 (x_prep/cat_cls2.mojo): bit 1 PACK, bit 2
    PRESENT; registered only under CAT_CLS2_PACK."""
    var f = 1
    comptime if CAT_CLS2_PRESENT:
        f |= 2
    return PythonObject(f)


def target_scratch_binding() raises -> PythonObject:
    return PythonObject(1)


def label_present_binding() raises -> PythonObject:
    return PythonObject(1)


def idn_int_binding() raises -> PythonObject:
    """Lane idn-int-prep (IDENTICAL): the bits of the integer prep switches
    this binding was built with, read by python/mojolearn/_expansion_prep.py
    `_idn_int` (1 IDN_LABEL, 2 IDN_NB_ONEPASS, 4 IDN_NB_CSR, 8
    IDN_NB_CSR_DENSE: op 164 densifies a CSR input on the device); registered
    only when one is on."""
    return PythonObject(
        (1 if IDN_LABEL else 0) | (2 if IDN_NB_ONEPASS else 0) | (4 if IDN_NB_CSR else 0)
        | (8 if IDN_NB_CSR_DENSE else 0)
    )


def pool_arena_binding() raises -> PythonObject:
    """Present when X_PREP_POOL_ARENA is on: a FAST Apple build (absent under -D MOJOLEARN_X_PREP_POOL_ARENA_OFF) or, since lane fg-knn-nb G2, any non-FAST GPU build (absent under -D MOJOLEARN_XPREP_ARENA_POOL_OFF). A probe for checkers."""
    return PythonObject(1)


def ptimpute_flags_binding() raises -> PythonObject:
    """Lane af-ptimpute (FAST + Apple, each switch its own define, default off):
    the bits of x_prep/fastpt.mojo PTIMPUTE_FLAGS (1 PT_COLBATCH, 2 unused
    (PT_SPEC, deleted), 4 unused (PT_FUSED_TRANSFORM, deleted), 8 SI_ONEPASS, 16 unused (PT_FOLD_NOX, deleted), 32 PT_SCORE_STABLE); registered only
    when one is on, so the Python layer's probe is the switch."""
    return PythonObject(PTIMPUTE_FLAGS)


def proba64_binding() raises -> PythonObject:
    """Lane apple-fast-q-clf (x_prep/proba64.mojo): registered only under
    PROBA64 (FAST, not -D MOJOLEARN_PROBA64_QOLD); Python's probe for staging
    `q64_softmax` (float64 predict_proba)."""
    return PythonObject(1)


def c08_routes_binding() raises -> PythonObject:
    """C08 routes compiled in (lane classical-encoders): 1 TargetEncoder fit codes,
    2 retired (C08 OneHotEncoder arm, deleted 2026-11-15), 4 retired (C08 OrdinalEncoder arm, deleted 2026-11-15)."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ORDINAL_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 46115a2bb3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ORDINAL_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ONEHOT_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 59c24bdf40.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ONEHOT_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    return PythonObject(Int(C08_TARGET_CODES))


def classical_shared_binding() raises -> PythonObject:
    """Bits read by python/mojolearn/_expansion_prep.py `_classical_shared`:
    1 C08_DICTIONARY, 2 retired (C55, deleted 2026-10-07), 4 retired (C04 LDA, deleted 2026-11-15),
    8 retired (C56 LDA input, deleted 2026-11-15); 16-48 and 64 retired (C61 NB arms / DA, deleted 2026-10-08
    after grid ge123e6f9: slower on both vendors, quality same)."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C56_LDA_INPUT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 859362ebd3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C56_LDA_INPUT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 93b7a49f96.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    return PythonObject(
        Int(C08_DICTIONARY)
    )


def idn_fam_binding() raises -> PythonObject:
    """Lane fam-prep-metrics (IDENTICAL, device and host column alike): the
    bits of the family switches this binding was built with, read by
    python/mojolearn/_expansion_prep.py `_idn_fam` (1 IDN_STATS_BLOCKED, 2
    IDN_CLASS_ONEPASS: op 165, 4 IDN_SELECT_BLOCKED: ops 166-171, 8
    IDN_PT_BLOCKED: ops 172-176, 16 IDN_RR_EIGH: informational, the eigh
    stage's order is the binding's own); registered only when one is on."""
    return PythonObject(
        (1 if IDN_STATS_BLOCKED else 0) | (2 if IDN_CLASS_ONEPASS else 0) | (4 if IDN_SELECT_BLOCKED else 0)
        | (8 if IDN_PT_BLOCKED else 0) | (16 if IDN_RR_EIGH else 0)
    )


def idn_fam2_binding() raises -> PythonObject:
    """Lane fam2-prep-metrics (IDENTICAL, device and host column alike): the
    bits of the x_prep/fam2.mojo switches this binding was built with, read
    by python/mojolearn/_expansion_prep.py `_idn_fam2` (1 IDN_WDRAW: ops
    230-232, 2 IDN_PERM_DRAW: op 233, 4 IDN_WPICK: op 234, 8
    IDN_PARTIAL_CODES: op 235, 16 IDN_GRAM_BLOCKED: ops 236, 238-240, 32
    retired (IDN_GRAM_ROWTILE, deleted 2026-11-15), 64 IDN_LABEL_INV: op 241, bits 16 and up: the Gram's rows per
    block); registered only when one is on."""
    # TOMBSTONE: MOJOLEARN_IDN_GRAM_ROWTILE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at ba54f83c9b.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWTILE.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    return PythonObject(
        (1 if IDN_WDRAW else 0) | (2 if IDN_PERM_DRAW else 0) | (4 if IDN_WPICK else 0)
        | (8 if IDN_PARTIAL_CODES else 0) | (16 if IDN_GRAM_BLOCKED else 0)
        | (64 if IDN_LABEL_INV else 0) | (IDN_GRAM_ROWS << 16)
    )


# TOMBSTONE: MOJOLEARN_IDN_LAB_UNIQUE_HIST, MOJOLEARN_IDN_LAB_CODES_DIRECT, MOJOLEARN_IDN_LAB_ONE_ENTRY (losers: label-encoder 2.1-2.6x, label-binarizer istella 1.15-1.39x slower, NV + AMD) deleted 2026-10-11 by de9ce7b39; code recoverable at de9ce7b39^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAB_UNIQUE_HIST_CODES_DIRECT_ONE_ENTRY.patch
# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_prep.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
comptime PREPPROGRAM_DEVICE_NATIVE_API = SharedSlot[PrepProgramAPI[PrepProgramDeviceKernels], ("MojolearnPrepProgramDeviceNativeV1Identical" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPrepProgramDeviceNativeV1Fast")]


def x_prep_native_api_v1_binding() raises -> PythonObject:
    var api = PREPPROGRAM_DEVICE_NATIVE_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def build__mojolearn_x_prep() -> PythonObject:
    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_prep")
        m.def_function[x_prep_native_api_v1_binding]("x_prep_native_api_v1")
        m.def_function[run_binding]("x_prep_run")
        comptime if NB_TEXT_CSR:
            # lane apple-fast-nb: FAST + Apple default (M3 A/B 186.9 -> 35.4 ms), -D MOJOLEARN_NB_TEXT_CSR_OFF reverts (x_prep/fastnb_csr.mojo)
            m.def_function[nb_csr_fit_py]("x_prep_nb_csr_fit")
            m.def_function[nb_csr_jll_py]("x_prep_nb_csr_jll")
        comptime if IDN_NB_CSR:
            # lane idn-int-prep: IDENTICAL, every vendor, -D MOJOLEARN_IDN_NB_CSR_OFF reverts (x_prep/fastnb_csr.mojo)
            m.def_function[nb_csr_fit_int_py]("x_prep_nb_csr_fit")
            m.def_function[nb_csr_jll_chk_py]("x_prep_nb_csr_jll")
        comptime if IDN_LABEL or IDN_NB_ONEPASS or IDN_NB_CSR or IDN_NB_CSR_DENSE:
            m.def_function[idn_int_binding]("x_prep_idn_int")
        comptime if IDN_STATS_BLOCKED or IDN_CLASS_ONEPASS or IDN_SELECT_BLOCKED or IDN_PT_BLOCKED or IDN_RR_EIGH:
            # lane fam-prep-metrics
            m.def_function[idn_fam_binding]("x_prep_idn_fam")
            m.def_function[classical_shared_binding]("x_prep_classical_shared")
            m.def_function[c08_routes_binding]("x_prep_c08_routes")
        comptime if IDN_WDRAW or IDN_PERM_DRAW or IDN_WPICK or IDN_PARTIAL_CODES or IDN_GRAM_BLOCKED or IDN_LABEL_INV:
            # lane fam2-prep-metrics: the fam2 switches (x_prep/fam2.mojo)
            m.def_function[idn_fam2_binding]("x_prep_idn_fam2")
        m.def_function[run_scratch_binding]("x_prep_run_scratch")
        m.def_function[run_out_binding]("x_prep_run_out")
        m.def_function[run_ranges_binding]("x_prep_run_ranges")
        # TOMBSTONE: lane fg-knn-nb G3 `x_prep_run_ranges_host` (MOJOLEARN_XPREP_NO_SLOT_HOP) deleted 2026-10-09
        # (lane postmerge-act-2): slower on the average, gaussian-nb istella NV 1.25x / AMD 1.00x, taxi 1.02x / 1.03x
        # (nv n0630, amd a1090), accuracy SAME, same digests; code recoverable at main 5c137b55e.
        # TOMBSTONE: lane fg-knn-nb G5 `x_prep_device_codes` probe (MOJOLEARN_XPREP_DEVICE_CODES) deleted 2026-10-09
        # (lane postmerge-act-2): SLOWER, gaussian-nb istella NV 1.29x / AMD 1.12x, taxi 1.70x / 1.35x (nv n0631, amd a1091),
        # accuracy SAME, same digests; code recoverable at main 5c137b55e.
        m.def_function[dev_put_binding]("x_prep_dev_put")
        m.def_function[dev_free_binding]("x_prep_dev_free")
        m.def_function[dev_live_binding]("x_prep_dev_live")
        m.def_function[dev_take_rows_binding]("x_prep_dev_take_rows")
        comptime if PREP3_MAXABS:
            m.def_function[maxabs_fit_direct_binding]("x_prep_maxabs_fit_direct")
        # TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_prep.patch
        m.def_function[entry_numeric_mode]("x_prep_numeric_mode")
        m.def_function[entry_vendor]("x_prep_vendor")
        comptime if X_PREP_FAST_UNIQUE:
            m.def_function[fast_unique_binding]("x_prep_fast_unique")
        comptime if SPLINE_FAST_FUSED:
            m.def_function[spline_fused_binding]("x_prep_spline_fused")
        # FAST+Apple default promotion candidate, source 4d1ea20b2, M3 tags
        # gap26-target-current-{taxi,istella}: 270.948 -> 203.744 ms (-24.8%),
        # 250.424 -> 179.819 ms (-28.2%); both digests identical. Quality:
        # 108 exact fitted/output arrays plus independent smoothing oracle.
        # Recorded scan/cleanup/backup windows do not overlap these jobs.
        # Default/OFF builds are owed before main merge. _OFF restores counts/downloads; old opt-in is
        # harmless. See docs/apple-fast/ab/target-scratch.md@d1c4050591.
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_TARGET_SCRATCH_OFF"]():
            m.def_function[target_scratch_binding]("x_prep_target_scratch")
        comptime if LABEL_PRESENT:
            m.def_function[label_present_binding]("x_prep_label_present")
        comptime if X_PREP_POOL_ARENA:
            m.def_function[pool_arena_binding]("x_prep_pool_arena")
        comptime if CAT_CLS2_PACK:
            m.def_function[cls2_cat_binding]("x_prep_cls2_cat")
        # TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_prep.patch
        comptime if PROBA64:
            m.def_function[proba64_binding]("x_prep_proba64")
        comptime if PTIMPUTE_FLAGS != 0:
            m.def_function[ptimpute_flags_binding]("x_prep_ptimpute_flags")
        var published_module = m.finalize()
        # The native program transport (core/prep_entry_table.mojo) for the
        # native owners (bindings/x_prep_native_owner.mojo xprep_run).
        publish_x_prep_transport_device()
        _publish_scrublet_ops(published_module)
        _publish_scorecard_ops(published_module)
        return image_identity_register(published_module, image_identity_gpu("x_prep"))
    except e:
        abort(String("failed to create _mojolearn_x_prep: ", e))


def _publish_scrublet_ops(module: PythonObject) raises:
    # The device column of the Scrublet operations table (x_prep/scrublet_table.mojo, lane sc-scrublet-1): the
    # doublet detector's door (bindings/prep_scrublet_run.mojo) calls this entry with plain values and reads the
    # key from the module attribute `x_prep_scrublet_native_key`. Once per import; no export and no per-call
    # work for any other x_prep caller. A build with no GPU vendor ("none") publishes nothing and records no key.
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    var api = SCRUBLET_OPS_DEVICE_API.get_or_create_ptr()
    db_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), word), Int(api[].entries.unsafe_ptr()),
                   scrublet_ops_device_v1)
    py_setattr(module, "x_prep_scrublet_native_key",
               Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))


def _publish_scorecard_ops(module: PythonObject) raises:
    # The device column of the scorecard operations table (x_prep/scorecard_table.mojo, lane scorecard-1): the
    # scorecard door (bindings/prep_scorecard_native_door.mojo) calls this entry with plain values and reads the key
    # from the module attribute `x_prep_scorecard_native_key`. Once per import; no export and no per-call work for
    # any other x_prep caller. A build with no GPU vendor ("none") publishes nothing and records no key.
    var word = neighbors_vendor_word(COMPILED_VENDOR)
    if word < 0:
        return
    var api = SCORECARD_OPS_DEVICE_API.get_or_create_ptr()
    sc_ops_publish(NeighborsEntryKey(Int(GLOBAL_NUMERIC_MODE), word), Int(api[].entries.unsafe_ptr()),
                   scorecard_ops_device_v1)
    py_setattr(module, "x_prep_scorecard_native_key",
               Python.tuple(PythonObject(Int(GLOBAL_NUMERIC_MODE)), PythonObject(word)))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spectral estimators' function entry on a GPU column (lane new-signal, 2026-12-06): the request of
signal/spectral_entry.mojo, decoded there, run by the device runners (dpss_run_device, mt_run_device,
ls_run_device) on the signal family's process context (core/session_queue.mojo SIGNAL_CTX_SLOT, the session's queue), under
the call's device-work lock (taken once per call by core/function_call.mojo, never per launch). A call given an array on
the device (lane w910) decodes the same request, answers its outputs in the RESULT it mints (signal/estimate_lent.mojo) and
runs the same runner. No state of its own."""
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64
from core.lent_operand import LENT_RECAST, words_up
from core.member_dtypes import MEMBER_F32
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.session_queue import SIGNAL_CTX_SLOT
from max.gpu.host import DeviceBuffer, DeviceContext
from signal.device.dpss_device import dpss_run_device
from signal.device.mt_device import mt_run_device
from signal.device.ls_device import ls_run_device
from signal.estimate_lent import EstimateLent
from signal.host.ls_host import LS_OP_FAP, LS_OP_MODEL
from signal.host.mt_host import MT_OUTPUT_FTEST
from signal.lombscargle import LS_NORM_AMPLITUDE
from signal.multitaper import MT_OUTPUT_COMPLEX
from signal.spectral_entry import (
    SpectralWords, spectral_layout_check, spectral_dpss_decode, spectral_dpss_fields, spectral_mt_decode, spectral_mt_finish,
    SPECTRAL_DPSS_STAYS, spectral_ls_decode, spectral_there, SPECTRAL_OP_DPSS, SPECTRAL_OP_MULTITAPER, SPECTRAL_OP_FTEST, spectral_size,
    SPECTRAL_SIZE_OP, SIGNAL_SPECTRAL_ADDRESSES, SPECTRAL_DTYPE0,
)


def _mt_lent(ctx: DeviceContext, operation: Int, w: SpectralWords, result: Int) raises -> Int:
    """The multitaper estimate, or the F-test, of signals on the device: the RESULT's handle."""
    var freqs = List[Float64]()
    var r = spectral_mt_decode(operation, w, freqs)
    var answers = EstimateLent()
    r.there = 1
    var each: List[Int] = [r.signals, r.nf]
    if r.output == MT_OUTPUT_FTEST:
        r.y = answers.stay(r.y, "f_statistic", FN_F32, each, 2, r.there)
        r.amp = answers.stay(r.amp, "amplitude", FN_C64, each, 4, r.there)
    elif r.output == MT_OUTPUT_COMPLEX:
        var kept = w.q[unsafe_offset=11]  # the tapers low_bias keeps: the size call's k, as the weights' capacity
        r.y = answers.stay(r.y, "spectra", FN_C64, [r.signals, kept, r.nf], 2, r.there)
        r.weights = answers.numbers(r.weights, "weights", kept)
        r.weights_capacity = kept
    else:
        r.y = answers.stay(r.y, "psd", FN_F32, each, 2, r.there)
    if w.a[unsafe_offset=2] == 0:
        answers.values(0, "freqs", freqs)
    mt_run_device(ctx, r)
    spectral_mt_finish(r, w, result)
    return answers.mint()


def _ls_lent(ctx: DeviceContext, operation: Int, given: SpectralWords) raises -> Int:
    """A Lomb-Scargle function given an array on the device: the RESULT's handle. A session's float32 array is widened there
    first, exactly, by one launch (lane w1281), under this call's own copy of the address words."""
    var own = List[Int](capacity=SIGNAL_SPECTRAL_ADDRESSES)
    for k in range(SIGNAL_SPECTRAL_ADDRESSES):  # small-loop(the request's address words)
        own.append(given.a[unsafe_offset=k])
    var wide = List[DeviceBuffer[DType.uint64]](capacity=4)
    for k in range(4):  # small-loop(the request's four arrays)
        if own[k] != 0 and given.q[unsafe_offset=SPECTRAL_DTYPE0 + k] == MEMBER_F32 | DEVICE_ARRAY_BIT:
            var count = given.q[unsafe_offset=1 if k == 2 else 0]  # (array 2 is counted by i1, the samples by i0)
            wide.append(words_up[DType.uint64](ctx, own[k], count, 1 | (1 << LENT_RECAST), 0))
            own[k] = Int(wide[len(wide) - 1].unsafe_ptr())
    var w = SpectralWords(Int(own.unsafe_ptr()), Int(given.q), Int(given.f))
    var r = spectral_ls_decode(operation, w)
    var answers = EstimateLent()
    if r.op == LS_OP_MODEL:
        r.dst = answers.stay(r.dst, "y_fit", FN_F64, [r.n_fit], 16, r.there)
    elif r.op == LS_OP_FAP:
        r.dst = answers.stay(r.dst, "false_alarm_probability", FN_F64, [r.n_power], 16, r.there)
    elif r.norm == LS_NORM_AMPLITUDE:
        r.dst = answers.stay(r.dst, "amplitude", FN_C128, [r.nfreq], 16, r.there)
    else:
        r.dst = answers.stay(r.dst, "pgram", FN_F64, [r.nfreq], 16, r.there)
    ls_run_device(ctx, r)
    _ = len(own)  # read through `w` above
    _ = wide^  # read by the run above, which has waited
    return answers.mint()


def signal_spectral_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation >= SPECTRAL_SIZE_OP:
            # the size call reads words only: no context, no device work
            spectral_size(operation - SPECTRAL_SIZE_OP, aa, na, pp, np, ff, nf)
            return 0
        spectral_layout_check(operation, aa, na, pp, np, ff, nf, result)
        var w = SpectralWords(aa, pp, ff)
        var word = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        word[] = 0
        var ctx = process_ctx[SIGNAL_CTX_SLOT]()
        if operation == SPECTRAL_OP_DPSS:
            var c = spectral_dpss_decode(w)
            # (an M of 0 has no word to keep: its field is a host one)
            var stay = LentAnswers(w.q[unsafe_offset=SPECTRAL_DPSS_STAYS] != 0 and c.m > 0)
            var fields = spectral_dpss_fields(w, c, stay)
            dpss_run_device(ctx, c.m, c.nw, c.kmax, c.norm, c.sym, c.ratios, c.dst, c.rdst, stay.there)
            stay.give(fields)
            word[] = fields.mint()
        elif spectral_there(w) != 0:
            if operation == SPECTRAL_OP_MULTITAPER or operation == SPECTRAL_OP_FTEST:
                word[] = _mt_lent(ctx, operation, w, result)
            else:
                word[] = _ls_lent(ctx, operation, w)
        elif operation == SPECTRAL_OP_MULTITAPER or operation == SPECTRAL_OP_FTEST:
            var r = spectral_mt_decode(operation, w)
            mt_run_device(ctx, r)
            spectral_mt_finish(r, w, result)
        else:
            ls_run_device(ctx, spectral_ls_decode(operation, w))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

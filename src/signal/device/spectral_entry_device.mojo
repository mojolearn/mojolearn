# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spectral estimators' function entry on a GPU column (lane new-signal, 2026-12-06): the request of
signal/spectral_entry.mojo, decoded there, run by the device runners (dpss_run_device, mt_run_device,
ls_run_device) on the signal family's process context (the same slot as signal/device/sig_device.mojo), under the
call's device-work lock (taken once per call by core/function_call.mojo, never per launch). No state of its own."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from signal.device.dpss_device import dpss_run_device
from signal.device.mt_device import mt_run_device
from signal.device.ls_device import ls_run_device
from signal.spectral_entry import (
    SpectralWords, spectral_layout_check, spectral_dpss_decode, spectral_mt_decode, spectral_mt_finish,
    spectral_ls_decode, SPECTRAL_OP_DPSS, SPECTRAL_OP_MULTITAPER, SPECTRAL_OP_FTEST, spectral_size, SPECTRAL_SIZE_OP,
)

#: the signal binding's context slot (signal/device/sig_device.mojo `_SIG_DEVCTX_SLOT`, the same name)
comptime _SPECTRAL_DEVCTX_SLOT = (
    "MojolearnXSignalContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXSignalContextFastV1"
)


def signal_spectral_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation >= SPECTRAL_SIZE_OP:
            # the size call reads words only: no context, no device work
            spectral_size(operation - SPECTRAL_SIZE_OP, aa, na, pp, np, ff, nf)
            return 0
        spectral_layout_check(operation, aa, na, pp, np, ff, nf, result)
        var w = SpectralWords(aa, pp, ff)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        var ctx = process_ctx[_SPECTRAL_DEVCTX_SLOT]()
        if operation == SPECTRAL_OP_DPSS:
            var c = spectral_dpss_decode(w)
            dpss_run_device(ctx, c.m, c.nw, c.kmax, c.norm, c.sym, c.ratios, c.dst, c.rdst)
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

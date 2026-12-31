# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spectral estimators' function entry on the host column (lane new-signal, 2026-12-06): the request of
signal/spectral_entry.mojo, decoded there, run by the host runners (dpss_host, mt_run_host, ls_run_host). No
accelerator import; no state (the C library's CPU column compiles it: core/function_rows_new_signal.mojo)."""
from core.device_lent import LentAnswers
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from signal.design_words import DW
from signal.host.dpss_host import dpss_host
from signal.host.mt_host import mt_run_host
from signal.host.ls_host import ls_run_host
from signal.spectral_entry import (
    SpectralWords, spectral_layout_check, spectral_dpss_decode, spectral_dpss_fields, spectral_mt_decode, spectral_mt_finish,
    spectral_ls_decode, SPECTRAL_OP_DPSS, SPECTRAL_OP_MULTITAPER, SPECTRAL_OP_FTEST, spectral_size, SPECTRAL_SIZE_OP,
)


def signal_spectral_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation >= SPECTRAL_SIZE_OP:
            spectral_size(operation - SPECTRAL_SIZE_OP, aa, na, pp, np, ff, nf)
            return 0
        spectral_layout_check(operation, aa, na, pp, np, ff, nf, result)
        var w = SpectralWords(aa, pp, ff)
        var word = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        word[] = 0
        if operation == SPECTRAL_OP_DPSS:
            var c = spectral_dpss_decode(w)
            var stay = LentAnswers(False)
            var fields = spectral_dpss_fields(w, c, stay)
            dpss_host(c.m, c.nw, c.kmax, c.norm, c.sym, c.ratios, DW(unsafe_from_address=c.dst),
                      DW(unsafe_from_address=c.rdst if c.ratios else c.dst))
            word[] = fields.mint()
        elif operation == SPECTRAL_OP_MULTITAPER or operation == SPECTRAL_OP_FTEST:
            var r = spectral_mt_decode(operation, w)
            mt_run_host(r)
            spectral_mt_finish(r, w, result)
        else:
            ls_run_host(spectral_ls_decode(operation, w))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1

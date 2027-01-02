# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FFT tables both the fft family's host column and the neural tape make (lane audit-build, 2026-11-29): the host
Stockham stages, Bluestein's filter spectrum and the tape's table maker, moved unchanged out of
`x_fft/host/fft_host.mojo`. They touch no store. The tape's spectral operations (autograd/spectral_api.mojo) import
them from here, so the neural family compiles these bodies, the plan and the element bodies, and not the fft host
column's runner or its process table store: an edit to `x_fft/host/fft_host.mojo` rebuilds the fft family alone
(AGENTS.md part 4, 'A release rebuilds and re-records only the families that changed').
"""
from core.host_parallel import host_parallelize
from x_fft.fft_body import FftPtr, FftWords, fft_stage_point, fft_chirp_line_point
from x_fft.fft_plan import (
    FFT_HOST_CHUNK, fft_chunks, fft_radices, FFT_TABLE_TWIDDLE, FFT_TABLE_CHIRP, FFT_TABLE_FILTER, fft_table_make,
    fft_bluestein_length,
)


def _host_stages[W: DType, //](a: FftWords[W], b: FftWords[W], tw: FftWords[W], batch: Int, n: Int, radices: List[Int], inverse: Bool) -> Bool:
    """The Stockham stages of `batch` lines of length n, starting in `a`; True when the result ends in `b`."""
    var ns = 1
    var in_a = True
    for s in range(len(radices)):  # driver-loop: over the plan's radix stages
        var r = radices[s]
        var src = a if in_a else b
        var dst = b if in_a else a
        var per_line = n // r
        var total = batch * per_line

        def task(c: Int) {imm src, imm dst, imm tw, imm per_line, imm n, imm r, imm ns, imm inverse, imm total}:
            var hi = min(total, (c + 1) * FFT_HOST_CHUNK)
            for g in range(c * FFT_HOST_CHUNK, hi):  # the task's butterflies
                var line = g // per_line
                fft_stage_point(src, dst, tw, line, g - line * per_line, n, r, ns, inverse)

        host_parallelize(task, fft_chunks(total), 16 * total)
        ns *= r
        in_a = not in_a
    return not in_a


def _filter_make[W: DType, //](chirp: FftWords[W], tw: FftWords[W], n: Int, inverse: Bool, line_len: Int, radices: List[Int]) raises -> List[Scalar[W]]:
    """Bluestein's filter spectrum DFT_m(b) of length n (b from the chirp, `fft_chirp_line_point`), the same stages
    on one line. Touches no store (lane fft-3: the tape's maker `fft_tape_table` and `_host_filter` share it)."""
    var spectrum = List[Scalar[W]](unsafe_uninit_length=2 * line_len)
    var scratch = List[Scalar[W]](unsafe_uninit_length=2 * line_len)
    var spp = spectrum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scp = scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def filt(c: Int) {imm chirp, imm spp, imm n, imm line_len}:
        var hi = min(line_len, (c + 1) * FFT_HOST_CHUNK)
        for i in range(c * FFT_HOST_CHUNK, hi):  # the task's filter elements
            fft_chirp_line_point(chirp, spp, i, n, line_len)

    host_parallelize(filt, fft_chunks(line_len), 64 * line_len)
    var in_scratch = _host_stages(spp, scp, tw, 1, line_len, radices, False)
    if in_scratch:
        _ = len(spectrum)  # read by the stages above
        return scratch^
    _ = len(scratch)
    return spectrum^


def fft_tape_table(kind: Int, n: Int, inverse: Bool) raises -> List[Float32]:
    """The host words of table `kind` of length n, the filter spectrum included (made by the host stages, the words
    every column's stages make), for the tape's spectral operations (autograd/spectral_api.mojo), which keep each
    table in their executor for its life (lane fft-3). It reads and writes NO store: the host column's process store
    (`_HOST_TABLES`, x_fft/host/fft_host.mojo) is held and freed by the x_fft host binary alone, so no table one
    binary allocated is ever freed by another (the fft-2 doubt, settled by having one owner). Called once per table
    per executor."""
    if kind != FFT_TABLE_FILTER:
        return fft_table_make(kind, n, inverse)
    var m = fft_bluestein_length(n)
    var rest = 1
    var radices = fft_radices(m, rest)
    var chirp = fft_table_make(FFT_TABLE_CHIRP, n, inverse)
    var tw = fft_table_make(FFT_TABLE_TWIDDLE, m, False)
    var cp: FftPtr = chirp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tp: FftPtr = tw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var table = _filter_make(cp, tp, n, inverse, m, radices)
    _ = len(chirp)  # read by the filter's stages above
    _ = len(tw)
    return table^

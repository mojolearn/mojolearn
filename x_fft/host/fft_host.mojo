# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FFT family's host column (lane fft-1, 2026-11-29): the device sequence of `x_fft/device/fft_device.mojo`
restated on the host, every value made by the same body of `x_fft/fft_body.mojo`, every split of independent units
(lines x elements, lines x butterflies) across the host's cores in fixed chunks (`fft_chunks`). The order in which
tasks run never changes a word, so this column returns the device's words.

Per pass: gather (crop or zero-pad, Hermitian extension, conjugation, Bluestein's chirp), the radix stages
ping-ponging between two work buffers, (Bluestein: the filter's spectrum once, the pointwise product, the inverse
stages), scatter (keep, scale, conjugation, real part). One pass per transformed axis; the last pass writes the
caller's output words.
"""
from std.memory import unsafe_memcpy
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from x_fft.fft_body import (
    FftPtr, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_chirp_line_point,
    fft_shift_source, fft_freq_point,
)
from x_fft.fft_plan import (
    FftProgram, FftPass, FftGeometry, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_HOST_CHUNK, fft_chunks, fft_geometry, fft_radices,
    fft_twiddle_table, fft_chirp_table,
)

#: The host binding's negative control (-D MOJOLEARN_HOST_SABOTAGE=1): the first output word of every transform
#: is negated. Wrong on purpose; the identity lanes must read it as moved.
comptime X_FFT_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def _host_stages(a: FftPtr, b: FftPtr, tw: FftPtr, batch: Int, n: Int, radices: List[Int], inverse: Bool) -> Bool:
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

        host_parallelize(task, fft_chunks(total))
        ns *= r
        in_a = not in_a
    return not in_a


def _host_shift(p: FftProgram) raises:
    var rank = len(p.dims)
    var dims = List[Int32](length=max(rank, 1), fill=Int32(1))
    var shifts = List[Int32](length=max(rank, 1), fill=Int32(0))
    for i in range(rank):  # driver-loop: over the array's axes
        dims[i] = Int32(p.dims[i])
        shifts[i] = Int32(p.shifts[i])
    var dp = dims.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sp = shifts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var total = p.count()

    def task(c: Int) {imm src, imm dst, imm dp, imm sp, imm rank, imm total}:
        var hi = min(total, (c + 1) * FFT_HOST_CHUNK)
        for at in range(c * FFT_HOST_CHUNK, hi):  # the task's output words
            dst.unsafe_store(at, src.unsafe_load(fft_shift_source(dp, sp, rank, at)))

    host_parallelize(task, fft_chunks(total))
    _ = len(dims)  # read by every task above
    _ = len(shifts)


def _host_freq(p: FftProgram) raises:
    var dst: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var n = p.freq_n
    var count = p.freq_count
    var positive = p.freq_positive
    var val = p.freq_val

    def task(c: Int) {imm dst, imm n, imm count, imm positive, imm val}:
        var hi = min(count, (c + 1) * FFT_HOST_CHUNK)
        for i in range(c * FFT_HOST_CHUNK, hi):  # the task's frequencies
            fft_freq_point(dst, i, n, positive, val)

    host_parallelize(task, fft_chunks(count))


def fft_run_host(p: FftProgram) raises:
    """RUN on the host column: the program's passes in order, the last one into the caller's output words."""
    if p.op == FFT_OP_SHIFT:
        _host_shift(p)
        return
    if p.op == FFT_OP_FREQ:
        _host_freq(p)
        return
    var dims = p.dims.copy()
    var npass = len(p.passes)
    var out_ptr: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    if npass == 0:
        # fftn over no axes: the complex input as it is (numpy returns it unchanged).
        unsafe_memcpy(dest=out_ptr, src=f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin](), count=2 * p.count())
        return
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var src_real = p.in_real
    var held = List[Float32]()  # the previous pass's output, which this pass gathers from
    for pi in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var ps = p.passes[pi].copy()
        var g = fft_geometry(dims, ps)
        var last = pi == npass - 1
        var conj_pre = p.pre_conj and pi == 0
        var conj_post = p.post_conj and last
        var dst_real = p.out_real and last
        var rest = 1
        var radices = fft_radices(g.line_len, rest)
        var tw = fft_twiddle_table(g.line_len)
        var chirp = fft_chirp_table(ps.n, ps.inverse) if g.bluestein else List[Float32](length=2, fill=Float32(0))
        var twp = tw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var chp = chirp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var words = 2 * g.batch * g.line_len
        var la = List[Float32](unsafe_uninit_length=words)
        var lb = List[Float32](unsafe_uninit_length=words)
        var lap = la.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var lbp = lb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var n = ps.n
        var line_len = g.line_len
        var src_len = g.src_len
        var inner = g.inner
        var herm = ps.herm
        var blue = g.bluestein
        var gather_total = g.batch * line_len

        def gather(c: Int) {imm src, imm src_real, imm src_len, imm inner, imm lap, imm chp, imm n, imm line_len,
                            imm herm, imm conj_pre, imm blue, imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_gather_point(src, src_real, src_len, inner, lap, chp, line, e - line * line_len, n, line_len,
                                 herm, conj_pre, blue)

        host_parallelize(gather, fft_chunks(gather_total))
        _ = len(held)  # the previous pass's output, read by the gather above
        var result = lap
        var spare = lbp
        var spectrum = List[Float32]()
        var scratch = List[Float32]()
        if blue:
            # Bluestein's filter spectrum DFT_m(b), once per pass, the same stages on one line.
            spectrum = List[Float32](unsafe_uninit_length=2 * line_len)
            scratch = List[Float32](unsafe_uninit_length=2 * line_len)
            var spp = spectrum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var scp = scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def filt(c: Int) {imm chp, imm spp, imm n, imm line_len}:
                var hi = min(line_len, (c + 1) * FFT_HOST_CHUNK)
                for i in range(c * FFT_HOST_CHUNK, hi):  # the task's filter elements
                    fft_chirp_line_point(chp, spp, i, n, line_len)

            host_parallelize(filt, fft_chunks(line_len))
            var spec_ptr = scp if _host_stages(spp, scp, twp, 1, line_len, radices, False) else spp
            if _host_stages(lap, lbp, twp, g.batch, line_len, radices, False):
                result = lbp
                spare = lap

            def point(c: Int) {imm result, imm spec_ptr, imm line_len, imm gather_total}:
                var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
                for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                    var line = e // line_len
                    fft_pointwise_point(result, spec_ptr, line, e - line * line_len, line_len)

            host_parallelize(point, fft_chunks(gather_total))
            if _host_stages(result, spare, twp, g.batch, line_len, radices, True):
                result = spare
        else:
            if _host_stages(lap, lbp, twp, g.batch, line_len, radices, ps.inverse):
                result = lbp
        dims[ps.axis] = ps.keep
        var staged = List[Float32]()
        var dst = out_ptr
        if not last:
            var count = 1
            for i in range(len(dims)):  # driver-loop: over the array's axes
                count *= dims[i]
            staged = List[Float32](unsafe_uninit_length=2 * count)
            dst = staged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var keep = ps.keep
        var inv_m = Float32(1.0) / Float32(line_len) if blue else Float32(1)
        var scale = ps.scale
        var scaled = ps.scaled
        var scatter_total = g.batch * keep

        def scatter(c: Int) {imm result, imm dst, imm chp, imm line_len, imm keep, imm inner, imm blue, imm inv_m,
                             imm scale, imm scaled, imm conj_post, imm dst_real, imm scatter_total}:
            var hi = min(scatter_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's output elements
                var line = e // keep
                fft_scatter_point(result, dst, chp, line, e - line * keep, line_len, keep, inner, blue, inv_m,
                                  scale, scaled, conj_post, dst_real)

        host_parallelize(scatter, fft_chunks(scatter_total))
        # every work buffer and table of this pass was read by the tasks above
        _ = len(la)
        _ = len(lb)
        _ = len(tw)
        _ = len(chirp)
        _ = len(spectrum)
        _ = len(scratch)
        held = staged^
        src = held.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        src_real = False
    comptime if X_FFT_HOST_SABOTAGE:
        out_ptr.unsafe_store(0, -out_ptr.unsafe_load(0))

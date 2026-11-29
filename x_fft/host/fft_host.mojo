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
from std.atomic import Atomic, Ordering
from std.memory import ArcPointer, bitcast, unsafe_memcpy
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.shared_slot import SharedSlot
from x_fft.fft_body import (
    FftPtr, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_chirp_line_point,
    fft_shift_source, fft_freq_point, sht_forward_point, sht_inverse_point, vsht_forward_point, vsht_inverse_point,
    fft_real_gather_point, fft_real_scatter_point, fft_herm_gather_point, fft_herm_scatter_point,
)
from x_fft.fft_plan import (
    FftProgram, FftPass, FftGeometry, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_SCALE_ONE,
    FFT_HOST_CHUNK, fft_chunks, fft_geometry, fft_radices, fft_pass_packed,
    FFT_TABLE_TWIDDLE, FFT_TABLE_CHIRP, FFT_TABLE_REAL_TWIDDLE, FFT_TABLE_FILTER, FFT_TABLE_CAP_BYTES,
    fft_table_key, fft_table_make, fft_complex_copy, fft_bluestein_length,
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


def fft_pass_count(dims: List[Int], p: FftPass) -> Int:
    """The element count of a pass's output (the array with its axis `p.axis` of length `p.keep`)."""
    var count = 1
    for i in range(len(dims)):  # driver-loop: over the array's axes
        count *= p.keep if i == p.axis else dims[i]
    return count


# ---------------------------------------------------------------- the host column's table store (lane fft-2)
# The twiddles, chirps, real twiddles and Bluestein filter spectra this column made, kept for the process (one
# store per numeric tier: the filter spectrum is made by this tier's stages) and handed to each pass as a reference-
# counted handle, so a later call of the same length reads them instead of making them again. Least recently used
# first out past FFT_TABLE_CAP_BYTES; a table larger than the cap is made for its pass and not kept. The lock word
# is held for one dictionary step only (core/fitted_resident_store.mojo's pattern); the tables are made outside it.

comptime FftTable = ArcPointer[List[Float32]]


struct FftHostTables(Defaultable, Movable):
    var tables: Dict[Int, FftTable]
    var used: Dict[Int, Int]
    var tick: Int
    var bytes: Int
    var lock: List[Int64]

    def __init__(out self):
        self.tables = Dict[Int, FftTable]()
        self.used = Dict[Int, Int]()
        self.tick = 0
        self.bytes = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _HOST_TABLES = SharedSlot[
    FftHostTables, ("MojolearnXFftHostTablesIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                    else "MojolearnXFftHostTablesFastV1"), 1]


def _tables_lock(store: UnsafePointer[FftHostTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    while True:  # driver-loop: spin on the store's lock word (held for one dictionary step only)
        var expected = Int64(0)
        if Atomic.compare_exchange[
            success_ordering=Ordering.SEQUENTIAL,
            failure_ordering=Ordering.RELAXED,
        ](word, expected, Int64(1)):
            return


def _tables_unlock(store: UnsafePointer[FftHostTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    Atomic.store[ordering=Ordering.RELEASE](word, Int64(0))


def _host_table_find(key: Int) raises -> Optional[FftTable]:
    var store = _HOST_TABLES.get_or_create_ptr()
    _tables_lock(store)
    store[].tick += 1
    var hit = store[].tables.get(key)
    if hit:
        store[].used[key] = store[].tick
    _tables_unlock(store)
    return hit^


def _host_table_keep(key: Int, table: FftTable) raises:
    var bytes = 4 * len(table[])
    if bytes > FFT_TABLE_CAP_BYTES:
        return
    var store = _HOST_TABLES.get_or_create_ptr()
    var dropped = List[FftTable]()
    _tables_lock(store)
    try:
        if key not in store[].tables:
            store[].tick += 1
            store[].tables[key] = table.copy()
            store[].used[key] = store[].tick
            store[].bytes += bytes
            while store[].bytes > FFT_TABLE_CAP_BYTES:  # driver-loop: over the store's evictions (a few tables)
                var oldest = -1
                var age = Int.MAX
                for entry in store[].used.items():  # driver-loop: over the store's tables (a few dozen at most)
                    if entry.key != key and entry.value < age:
                        age = entry.value
                        oldest = entry.key
                if oldest < 0:
                    break
                var gone = store[].tables.pop(oldest)
                _ = store[].used.pop(oldest)
                store[].bytes -= 4 * len(gone[])
                dropped.append(gone^)
    except:
        pass
    _tables_unlock(store)
    _ = dropped^  # freed outside the lock


def _host_table(kind: Int, n: Int, inverse: Bool) raises -> FftTable:
    """Table `kind` of length n (x_fft/fft_plan.mojo `fft_table_make`): the kept one, else made and kept."""
    var key = fft_table_key(kind, n, inverse)
    var hit = _host_table_find(key)
    if hit:
        return hit.value().copy()
    var table = FftTable(fft_table_make(kind, n, inverse))
    _host_table_keep(key, table)
    return table^


def _filter_make(chirp: FftPtr, tw: FftPtr, n: Int, inverse: Bool, line_len: Int, radices: List[Int]) raises -> List[Float32]:
    """Bluestein's filter spectrum DFT_m(b) of length n (b from the chirp, `fft_chirp_line_point`), the same stages
    on one line. Touches no store (lane fft-3: the tape's maker `fft_tape_table` and `_host_filter` share it)."""
    var spectrum = List[Float32](unsafe_uninit_length=2 * line_len)
    var scratch = List[Float32](unsafe_uninit_length=2 * line_len)
    var spp = spectrum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scp = scratch.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def filt(c: Int) {imm chirp, imm spp, imm n, imm line_len}:
        var hi = min(line_len, (c + 1) * FFT_HOST_CHUNK)
        for i in range(c * FFT_HOST_CHUNK, hi):  # the task's filter elements
            fft_chirp_line_point(chirp, spp, i, n, line_len)

    host_parallelize(filt, fft_chunks(line_len))
    var in_scratch = _host_stages(spp, scp, tw, 1, line_len, radices, False)
    if in_scratch:
        _ = len(spectrum)  # read by the stages above
        return scratch^
    _ = len(scratch)
    return spectrum^


def _host_filter(chirp: FftPtr, tw: FftPtr, n: Int, inverse: Bool, line_len: Int, radices: List[Int]) raises -> FftTable:
    """Bluestein's filter spectrum of length n (`_filter_make`), kept like the other tables."""
    var key = fft_table_key(FFT_TABLE_FILTER, n, inverse)
    var hit = _host_table_find(key)
    if hit:
        return hit.value().copy()
    var table = FftTable(_filter_make(chirp, tw, n, inverse, line_len, radices))
    _host_table_keep(key, table)
    return table^


def fft_tape_table(kind: Int, n: Int, inverse: Bool) raises -> List[Float32]:
    """The host words of table `kind` of length n, the filter spectrum included (made by the host stages, the words
    every column's stages make), for the tape's spectral operations (autograd/spectral_api.mojo), which keep each
    table in their executor for its life (lane fft-3). It reads and writes NO store: this column's process store
    (`_HOST_TABLES`) is held and freed by the x_fft host binary alone, so no table one binary allocated is ever
    freed by another (the fft-2 doubt, settled by having one owner). Called once per table per executor."""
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


@always_inline
def _table_ptr(table: FftTable) raises -> FftPtr:
    return f32_ptr(Int(table[].unsafe_ptr())).unsafe_origin_cast[MutAnyOrigin]()


def fft_host_pass(src: FftPtr, src_real: Bool, dims: List[Int], ps: FftPass, conj_pre: Bool, conj_post: Bool,
                  dst_real: Bool, dst: FftPtr) raises:
    """One pass on the host column: `src` (an array of `dims`, real words or complex pairs) into `dst` (the same
    array with axis `ps.axis` of `ps.keep` elements; real words when `dst_real`). An even real pass runs at half
    size (x_fft/fft_body.mojo "the real transforms at half size"), decided once here."""
    var packed = fft_pass_packed(ps, src_real, dst_real)
    var g = fft_geometry(dims, ps, packed)
    var rest = 1
    var radices = fft_radices(g.line_len, rest)
    # the direction of the stages: a packed forward pass is a forward transform whatever its direction (the
    # inverse of a real input is the conjugate, applied at the scatter)
    var inverse = False if (packed and not ps.herm) else ps.inverse
    var tw = _host_table(FFT_TABLE_TWIDDLE, g.line_len, False)
    var chirp = _host_table(FFT_TABLE_CHIRP, g.size, inverse) if g.bluestein else FftTable(
        List[Float32](length=2, fill=Float32(0)))
    var rtw = _host_table(FFT_TABLE_REAL_TWIDDLE, ps.n, False) if packed else FftTable(
        List[Float32](length=2, fill=Float32(0)))
    var twp = _table_ptr(tw)
    var chp = _table_ptr(chirp)
    var rtp = _table_ptr(rtw)
    var words = 2 * g.batch * g.line_len
    var la = List[Float32](unsafe_uninit_length=words)
    var lb = List[Float32](unsafe_uninit_length=words)
    var lap = la.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lbp = lb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var n = ps.n
    var size = g.size
    var line_len = g.line_len
    var src_len = g.src_len
    var inner = g.inner
    var herm = ps.herm
    var blue = g.bluestein
    var gather_total = g.batch * line_len

    if packed and not herm:
        def rgather(c: Int) {imm src, imm src_len, imm inner, imm lap, imm chp, imm size, imm line_len, imm blue,
                             imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_real_gather_point(src, src_len, inner, lap, chp, line, e - line * line_len, size, line_len, blue)

        host_parallelize(rgather, fft_chunks(gather_total))
    elif packed:
        def hgather(c: Int) {imm src, imm src_real, imm src_len, imm inner, imm lap, imm chp, imm rtp, imm size,
                             imm line_len, imm conj_pre, imm blue, imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_herm_gather_point(src, src_real, src_len, inner, lap, chp, rtp, line, e - line * line_len, size,
                                      line_len, conj_pre, blue)

        host_parallelize(hgather, fft_chunks(gather_total))
    else:
        def gather(c: Int) {imm src, imm src_real, imm src_len, imm inner, imm lap, imm chp, imm n, imm line_len,
                            imm herm, imm conj_pre, imm blue, imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_gather_point(src, src_real, src_len, inner, lap, chp, line, e - line * line_len, n, line_len,
                                 herm, conj_pre, blue)

        host_parallelize(gather, fft_chunks(gather_total))
    var result = lap
    var spare = lbp
    var spectrum_table = FftTable(List[Float32](length=2, fill=Float32(0)))
    if blue:
        # Bluestein's filter spectrum DFT_m(b): the kept one of this length and direction, else made once here.
        spectrum_table = _host_filter(chp, twp, size, inverse, line_len, radices)
        var spec_ptr = _table_ptr(spectrum_table)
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
        if _host_stages(lap, lbp, twp, g.batch, line_len, radices, inverse):
            result = lbp
    var keep = ps.keep
    var inv_m = Float32(1.0) / Float32(line_len) if blue else Float32(1)
    var scale = ps.scale
    var scaled = ps.scaled
    var scatter_total = g.batch * keep

    if packed and not herm:
        var conj_out = ps.inverse != conj_post

        def rscatter(c: Int) {imm result, imm dst, imm chp, imm rtp, imm size, imm line_len, imm keep, imm inner,
                              imm blue, imm inv_m, imm scale, imm scaled, imm conj_out, imm scatter_total}:
            var hi = min(scatter_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's output elements
                var line = e // keep
                fft_real_scatter_point(result, dst, chp, rtp, line, e - line * keep, size, line_len, keep, inner,
                                       blue, inv_m, scale, scaled, conj_out)

        host_parallelize(rscatter, fft_chunks(scatter_total))
    elif packed:
        def hscatter(c: Int) {imm result, imm dst, imm chp, imm line_len, imm keep, imm inner, imm blue, imm inv_m,
                              imm scale, imm scaled, imm scatter_total}:
            var hi = min(scatter_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's output elements
                var line = e // keep
                fft_herm_scatter_point(result, dst, chp, line, e - line * keep, line_len, keep, inner, blue, inv_m,
                                       scale, scaled)

        host_parallelize(hscatter, fft_chunks(scatter_total))
    else:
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
    _ = tw^
    _ = chirp^
    _ = rtw^
    _ = spectrum_table^


def fft_run_host(p: FftProgram) raises:
    """RUN on the host column: the program's operation, into the caller's output words."""
    _run_host(p)
    comptime if X_FFT_HOST_SABOTAGE:
        var out: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
        out.unsafe_store(0, -out.unsafe_load(0))


def _run_host(p: FftProgram) raises:
    if p.op == FFT_OP_SHIFT:
        _host_shift(p)
        return
    if p.op == FFT_OP_FREQ:
        _host_freq(p)
        return
    if p.op == FFT_OP_SHT_FORWARD or p.op == FFT_OP_SHT_INVERSE:
        sht_run_host(p)
        return
    var dims = p.dims.copy()
    var npass = len(p.passes)
    var out_ptr: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    if npass == 0:
        # fftn over no axes: the complex input as it is (numpy returns it unchanged); a real input as (x, 0)
        # pairs (numpy's complex cast; lane fft-2)
        if p.in_real:
            fft_complex_copy(p.in_addr, p.out_addr, p.count())
        else:
            unsafe_memcpy(dest=out_ptr, src=f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin](), count=2 * p.count())
        return
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var src_real = p.in_real
    var held = List[Float32]()  # the previous pass's output, which this pass gathers from
    for pi in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var ps = p.passes[pi].copy()
        var last = pi == npass - 1
        var staged = List[Float32]()
        var dst = out_ptr
        if not last:
            staged = List[Float32](unsafe_uninit_length=2 * fft_pass_count(dims, ps))
            dst = staged.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        fft_host_pass(src, src_real, dims, ps, p.pre_conj and pi == 0, p.post_conj and last, p.out_real and last,
                      dst)
        _ = len(held)  # the previous pass's output, read by the pass above
        dims[ps.axis] = ps.keep
        held = staged^
        src = held.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        src_real = False


def sht_run_host(p: FftProgram) raises:
    """The spherical harmonic transforms on the host column (x_fft/sht_plan.mojo; the device sequence of
    x_fft/device/fft_device.mojo `sht_run_device`). Forward: the real fields' longitude rfft (scaled by 2 pi / nlon,
    torch-harmonics' `2 pi rfft(norm="forward")`), then each coefficient's fold over the latitudes. Inverse: each
    value's fold over the degrees, then the longitude irfft (no scaling) to the real fields."""
    var batch = p.sht_batch
    var nlat = p.sht_nlat
    var nlon = p.sht_nlon
    var lmax = p.sht_lmax
    var mmax = p.sht_mmax
    var fm = nlon // 2 + 1
    var scaled = Int(bitcast[DType.uint32](p.sht_scale)) != FFT_SCALE_ONE
    var table: FftPtr = f32_ptr(p.sht_table).unsafe_origin_cast[MutAnyOrigin]()
    var src: FftPtr = f32_ptr(p.in_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst: FftPtr = f32_ptr(p.out_addr).unsafe_origin_cast[MutAnyOrigin]()
    # the vector transforms (lane ref-gaps-2) carry two component fields per batch entry: the longitude passes run
    # over all of them; the contraction is its own task body, chosen here once per call
    var fields = 2 * batch if p.sht_vector else batch
    if p.op == FFT_OP_SHT_FORWARD:
        var dims: List[Int] = [fields * nlat, nlon]
        var f = List[Float32](unsafe_uninit_length=2 * fields * nlat * fm)
        var fp = f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        fft_host_pass(src, True, dims, FftPass(1, nlon, fm, False, False, p.sht_scale, scaled), False, False, False,
                      fp)
        if p.sht_vector:
            var vtotal = fields * lmax * mmax

            def vforward(c: Int) {imm fp, imm table, imm dst, imm nlat, imm fm, imm lmax, imm mmax, imm vtotal}:
                var hi = min(vtotal, (c + 1) * FFT_HOST_CHUNK)
                for e in range(c * FFT_HOST_CHUNK, hi):  # the task's coefficients
                    var bw = e // (lmax * mmax)
                    var r = e - bw * lmax * mmax
                    var l = r // mmax
                    vsht_forward_point(fp, table, dst, bw // 2, bw % 2, l, r - l * mmax, nlat, fm, lmax, mmax)

            host_parallelize(vforward, fft_chunks(vtotal))
            _ = len(f)  # read by every task above
            return
        var total = batch * lmax * mmax

        def forward(c: Int) {imm fp, imm table, imm dst, imm nlat, imm fm, imm lmax, imm mmax, imm total}:
            var hi = min(total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's coefficients
                var b = e // (lmax * mmax)
                var r = e - b * lmax * mmax
                var l = r // mmax
                sht_forward_point(fp, table, dst, b, l, r - l * mmax, nlat, fm, lmax, mmax)

        host_parallelize(forward, fft_chunks(total))
        _ = len(f)  # read by every task above
        return
    var g = List[Float32](unsafe_uninit_length=2 * fields * nlat * mmax)
    var gp = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if p.sht_vector:
        var vtotal = fields * nlat * mmax

        def vinverse(c: Int) {imm src, imm table, imm gp, imm nlat, imm lmax, imm mmax, imm vtotal}:
            var hi = min(vtotal, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's values
                var bw = e // (nlat * mmax)
                var r = e - bw * nlat * mmax
                var k = r // mmax
                vsht_inverse_point(src, table, gp, bw // 2, bw % 2, k, r - k * mmax, nlat, lmax, mmax)

        host_parallelize(vinverse, fft_chunks(vtotal))
    else:
        var total = batch * nlat * mmax

        def inverse(c: Int) {imm src, imm table, imm gp, imm nlat, imm lmax, imm mmax, imm total}:
            var hi = min(total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's values
                var b = e // (nlat * mmax)
                var r = e - b * nlat * mmax
                var k = r // mmax
                sht_inverse_point(src, table, gp, b, k, r - k * mmax, nlat, lmax, mmax)

        host_parallelize(inverse, fft_chunks(total))
    var dims: List[Int] = [fields * nlat, mmax]
    fft_host_pass(gp, False, dims, FftPass(1, nlon, nlon, True, True, p.sht_scale, scaled), False, False, True, dst)
    _ = len(g)  # read by the pass above


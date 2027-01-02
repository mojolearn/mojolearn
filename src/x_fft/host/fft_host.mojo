# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
from std.memory import ArcPointer, bitcast, unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from x_fft.fft_body import (
    FftPtr, FftWords, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_chirp_line_point,
    fft_shift_source, fft_freq_point, sht_forward_point, sht_inverse_point, vsht_forward_point, vsht_inverse_point,
    fft_real_gather_point, fft_real_scatter_point, fft_herm_gather_point, fft_herm_scatter_point,
)
from x_fft.fft_plan import (
    FftProgram, FftPass, FftPassOf, FftGeometry, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_SCALE_ONE,
    FFT_HOST_CHUNK, fft_chunks, fft_geometry, fft_radices, fft_pass_packed,
    FFT_TABLE_TWIDDLE, FFT_TABLE_CHIRP, FFT_TABLE_REAL_TWIDDLE, FFT_TABLE_FILTER, FFT_TABLE_CAP_BYTES,
    fft_table_key, fft_table_make, fft_complex_copy, fft_bluestein_length, fft_one_over,
)
# the store-free stages and filter maker, shared with the neural tape (moved there unchanged by lane audit-build)
from x_fft.fft_tables import _host_stages, _filter_make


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

    host_parallelize(task, fft_chunks(total), 32 * total)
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

    host_parallelize(task, fft_chunks(count), 8 * count)


def fft_pass_count[W: DType, //](dims: List[Int], p: FftPassOf[W]) -> Int:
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

comptime FftTableOf[W: DType] = ArcPointer[List[Scalar[W]]]
comptime FftTable = FftTableOf[DType.float32]
comptime FftWideTable = FftTableOf[DType.uint64]  # of a float64 transform (lane S10c)


struct FftHostTables(Defaultable, Movable):
    var tables: Dict[Int, FftTable]
    var wides: Dict[Int, FftWideTable]  # (a key says which of the two: `fft_table_key`)
    var used: Dict[Int, Int]
    var tick: Int
    var bytes: Int
    var lock: List[Int64]

    def __init__(out self):
        self.tables = Dict[Int, FftTable]()
        self.wides = Dict[Int, FftWideTable]()
        self.used = Dict[Int, Int]()
        self.tick = 0
        self.bytes = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _HOST_TABLES = SharedSlot[
    FftHostTables, ("MojolearnXFftHostTablesIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                    else "MojolearnXFftHostTablesFastV2"), 2]  # V2: the float64 tables beside the float32 ones


def _tables_lock(store: Pointer[FftHostTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one dictionary step only)


def _tables_unlock(store: Pointer[FftHostTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_unlock(word)


def _host_table_find[W: DType](key: Int) raises -> Optional[FftTableOf[W]]:
    var store = _HOST_TABLES.get_or_create_ptr()
    var found = Optional[FftTableOf[W]]()
    _tables_lock(store)
    store[].tick += 1
    comptime if W == DType.uint64:
        var hit = store[].wides.get(key)
        if hit:
            found = Optional[FftTableOf[W]](rebind[FftTableOf[W]](hit.value()).copy())
    else:
        var hit = store[].tables.get(key)
        if hit:
            found = Optional[FftTableOf[W]](rebind[FftTableOf[W]](hit.value()).copy())
    if found:
        store[].used[key] = store[].tick
    _tables_unlock(store)
    return found^


def _host_table_keep[W: DType, //](key: Int, table: FftTableOf[W]) raises:
    var bytes = (8 if W == DType.uint64 else 4) * len(table[])
    if bytes > FFT_TABLE_CAP_BYTES:
        return
    var store = _HOST_TABLES.get_or_create_ptr()
    var dropped = List[FftTable]()
    var dropped_wide = List[FftWideTable]()
    _tables_lock(store)
    try:
        if key not in store[].used:
            store[].tick += 1
            comptime if W == DType.uint64:
                store[].wides[key] = rebind[FftWideTable](table).copy()
            else:
                store[].tables[key] = rebind[FftTable](table).copy()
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
                _ = store[].used.pop(oldest)
                if oldest in store[].wides:
                    var gone = store[].wides.pop(oldest)
                    store[].bytes -= 8 * len(gone[])
                    dropped_wide.append(gone^)
                else:
                    var gone = store[].tables.pop(oldest)
                    store[].bytes -= 4 * len(gone[])
                    dropped.append(gone^)
    except:
        pass
    _tables_unlock(store)
    _ = dropped^  # freed outside the lock
    _ = dropped_wide^


def _host_table[W: DType](kind: Int, n: Int, inverse: Bool) raises -> FftTableOf[W]:
    """Table `kind` of length n (x_fft/fft_plan.mojo `fft_table_make`): the kept one, else made and kept."""
    var key = fft_table_key[W](kind, n, inverse)
    var hit = _host_table_find[W](key)
    if hit:
        return hit.value().copy()
    var table = FftTableOf[W](fft_table_make[W](kind, n, inverse))
    _host_table_keep(key, table)
    return table^


def _host_filter[W: DType, //](chirp: FftWords[W], tw: FftWords[W], n: Int, inverse: Bool, line_len: Int, radices: List[Int]) raises -> FftTableOf[W]:
    """Bluestein's filter spectrum of length n (`_filter_make`), kept like the other tables."""
    var key = fft_table_key[W](FFT_TABLE_FILTER, n, inverse)
    var hit = _host_table_find[W](key)
    if hit:
        return hit.value().copy()
    var table = FftTableOf[W](_filter_make(chirp, tw, n, inverse, line_len, radices))
    _host_table_keep(key, table)
    return table^


@always_inline
def _table_ptr[W: DType, //](table: FftTableOf[W]) raises -> FftWords[W]:
    return FftWords[W](unsafe_from_address=Int(table[].unsafe_ptr()))


def _no_table[W: DType]() -> FftTableOf[W]:
    """What a pass hands where its steps read no such table."""
    return FftTableOf[W](List[Scalar[W]](length=2, fill=Scalar[W](0)))


def fft_host_pass[W: DType, //](src: FftWords[W], src_real: Bool, dims: List[Int], ps: FftPassOf[W], conj_pre: Bool, conj_post: Bool,
                  dst_real: Bool, dst: FftWords[W]) raises:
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
    var tw = _host_table[W](FFT_TABLE_TWIDDLE, g.line_len, False)
    var chirp = _host_table[W](FFT_TABLE_CHIRP, g.size, inverse) if g.bluestein else _no_table[W]()
    var rtw = _host_table[W](FFT_TABLE_REAL_TWIDDLE, ps.n, False) if packed else _no_table[W]()
    var twp = _table_ptr(tw)
    var chp = _table_ptr(chirp)
    var rtp = _table_ptr(rtw)
    var words = 2 * g.batch * g.line_len
    var la = List[Scalar[W]](unsafe_uninit_length=words)
    var lb = List[Scalar[W]](unsafe_uninit_length=words)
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

        host_parallelize(rgather, fft_chunks(gather_total), 32 * gather_total)
    elif packed:
        def hgather(c: Int) {imm src, imm src_real, imm src_len, imm inner, imm lap, imm chp, imm rtp, imm size,
                             imm line_len, imm conj_pre, imm blue, imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_herm_gather_point(src, src_real, src_len, inner, lap, chp, rtp, line, e - line * line_len, size,
                                      line_len, conj_pre, blue)

        host_parallelize(hgather, fft_chunks(gather_total), 32 * gather_total)
    else:
        def gather(c: Int) {imm src, imm src_real, imm src_len, imm inner, imm lap, imm chp, imm n, imm line_len,
                            imm herm, imm conj_pre, imm blue, imm gather_total}:
            var hi = min(gather_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's line elements
                var line = e // line_len
                fft_gather_point(src, src_real, src_len, inner, lap, chp, line, e - line * line_len, n, line_len,
                                 herm, conj_pre, blue)

        host_parallelize(gather, fft_chunks(gather_total), 32 * gather_total)
    var result = lap
    var spare = lbp
    var spectrum_table = _no_table[W]()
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

        host_parallelize(point, fft_chunks(gather_total), 32 * gather_total)
        if _host_stages(result, spare, twp, g.batch, line_len, radices, True):
            result = spare
    else:
        if _host_stages(lap, lbp, twp, g.batch, line_len, radices, inverse):
            result = lbp
    var keep = ps.keep
    var inv_m = fft_one_over[W](line_len if blue else 1)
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

        host_parallelize(rscatter, fft_chunks(scatter_total), 32 * scatter_total)
    elif packed:
        def hscatter(c: Int) {imm result, imm dst, imm chp, imm line_len, imm keep, imm inner, imm blue, imm inv_m,
                              imm scale, imm scaled, imm scatter_total}:
            var hi = min(scatter_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's output elements
                var line = e // keep
                fft_herm_scatter_point(result, dst, chp, line, e - line * keep, line_len, keep, inner, blue, inv_m,
                                       scale, scaled)

        host_parallelize(hscatter, fft_chunks(scatter_total), 32 * scatter_total)
    else:
        def scatter(c: Int) {imm result, imm dst, imm chp, imm line_len, imm keep, imm inner, imm blue, imm inv_m,
                             imm scale, imm scaled, imm conj_post, imm dst_real, imm scatter_total}:
            var hi = min(scatter_total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's output elements
                var line = e // keep
                fft_scatter_point(result, dst, chp, line, e - line * keep, line_len, keep, inner, blue, inv_m,
                                  scale, scaled, conj_post, dst_real)

        host_parallelize(scatter, fft_chunks(scatter_total), 32 * scatter_total)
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
    if p.float_bits == 64:  # lane w1471: a float64 transform, the same passes over the word
        _host_passes(p, p.wide_passes)
    else:
        _host_passes(p, p.passes)


def _host_passes[W: DType, //](p: FftProgram, passes: List[FftPassOf[W]]) raises:
    """The passes of a transform program, in order; W, the transform's word, is read from them."""
    var dims = p.dims.copy()
    var npass = len(passes)
    if p.in_addr == 0 or p.out_addr == 0:
        raise Error("mojolearn: null buffer address of a transform")
    var out_ptr = FftWords[W](unsafe_from_address=p.out_addr)
    if npass == 0:
        # fftn over no axes: the complex input as it is (numpy returns it unchanged); a real input as (x, 0)
        # pairs (numpy's complex cast; lane fft-2)
        if p.in_real:
            fft_complex_copy[W](p.in_addr, p.out_addr, p.count())
        else:
            unsafe_memcpy(dest=out_ptr, src=FftWords[W](unsafe_from_address=p.in_addr), count=2 * p.count())
        return
    var src = FftWords[W](unsafe_from_address=p.in_addr)
    var src_real = p.in_real
    var held = List[Scalar[W]]()  # the previous pass's output, which this pass gathers from
    for pi in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var ps = passes[pi].copy()
        var last = pi == npass - 1
        var staged = List[Scalar[W]]()
        var dst = out_ptr
        if not last:
            staged = List[Scalar[W]](unsafe_uninit_length=2 * fft_pass_count(dims, ps))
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

            host_parallelize(vforward, fft_chunks(vtotal), 8 * vtotal * nlat)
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

        host_parallelize(forward, fft_chunks(total), 4 * total * nlat)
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

        host_parallelize(vinverse, fft_chunks(vtotal), 8 * vtotal * lmax)
    else:
        var total = batch * nlat * mmax

        def inverse(c: Int) {imm src, imm table, imm gp, imm nlat, imm lmax, imm mmax, imm total}:
            var hi = min(total, (c + 1) * FFT_HOST_CHUNK)
            for e in range(c * FFT_HOST_CHUNK, hi):  # the task's values
                var b = e // (nlat * mmax)
                var r = e - b * nlat * mmax
                var k = r // mmax
                sht_inverse_point(src, table, gp, b, k, r - k * mmax, nlat, lmax, mmax)

        host_parallelize(inverse, fft_chunks(total), 4 * total * lmax)
    var dims: List[Int] = [fields * nlat, mmax]
    fft_host_pass(gp, False, dims, FftPass(1, nlon, nlon, True, True, p.sht_scale, scaled), False, False, True, dst)
    _ = len(g)  # read by the pass above


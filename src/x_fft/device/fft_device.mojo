# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The FFT family on the device (lane fft-1, 2026-11-29); the arithmetic is `x_fft/fft_body.mojo`'s, the host
column is `x_fft/host/fft_host.mojo` (the same sequence, the same words).

ONE UPLOAD, ONE DOWNLOAD. The input words go up once; every pass of the program (one per transformed axis) runs on
the device; the output words come down once into the caller's array. Per pass, every launch covers ALL lines of the
pass at once (one thread per line element or per butterfly of every line):
  fft_gather_kernel     one thread per work element: crop / pad / Hermitian extension / conjugation / chirp
  fft_stage_kernel      one launch per radix stage, one thread per butterfly of every line (Stockham ping-pong)
  (Bluestein only)      fft_filter_kernel (the filter b, one line), its stages, fft_pointwise_kernel, the inverse
                        stages
  fft_scatter_kernel    one thread per output element: keep / 1/m and chirp / scale / conjugation / real part
The host does no arithmetic on values between the upload and the download: the twiddle and chirp tables are made
on the host before the upload (the one rule, `x_fft/fft_plan.mojo`) and uploaded with it. The loop over stages is
the driver loop over the plan's structure; the loop over passes is over the transformed axes.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast, unsafe_memcpy
from core.ctx_key import ctx_cache_key
from core.d64_words import D64_NAN, D64_ONE, D64_ZERO, dabs, ddiv, dfrom_f32, dfrom_int, dmul, dto_f32
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.fitted_resident_store import FittedResidentStore, fitted_lease_open, fitted_lease_close, fitted_resident_view
from core.hostptr import f32_ptr
from core.fold_x_device import fold_x_view  # a hand-off slot's words, where they lie
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from core.device_lent import device_view, publish_words  # (the one view and the one publishing pass of lent words)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.session_queue import FFT_CTX_SLOT  # (lane w898: this binding's context is the session's)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_fft.fft_body import (
    FftWords, fft_stage_point, fft_gather_point, fft_scatter_point, fft_pointwise_point, fft_chirp_line_point,
    fft_shift_source, fft_freq_point, sht_forward_point, sht_inverse_point, vsht_forward_point, vsht_inverse_point,
    fft_real_gather_point, fft_real_scatter_point, fft_herm_gather_point, fft_herm_scatter_point,
)
from x_fft.fft_plan import (
    FftProgram, FftPass, FftPassOf, FftGeometry, FFT_OP_SHIFT, FFT_OP_FREQ, FFT_OP_SHT_FORWARD, FFT_OP_SHT_INVERSE, FFT_SCALE_ONE,
    fft_geometry, fft_radices, fft_pass_packed,
    FFT_TABLE_TWIDDLE, FFT_TABLE_CHIRP, FFT_TABLE_REAL_TWIDDLE, FFT_TABLE_FILTER, FFT_TABLE_CAP_BYTES,
    fft_table_key, fft_table_make, fft_complex_copy, fft_one_over,
)

#: Threads per block of every launch.
comptime FFT_TPB = 256

#: This binding's process DeviceContext slot (one per tier, as every binding names its own). The session's queue
#: (core/session_queue.mojo FFT_CTX_SLOT, the same two names as before): a lent input is read where it lies with no
#: choice of a context at any run.
comptime _FFT_DEVCTX_SLOT = FFT_CTX_SLOT

#: The staging pool of the one download.
comptime _FFT_POOL = "MojolearnXFftDownloadV1"

# ---------------------------------------------------------------- the spherical tables on the device (lane fft-2)
# A RealSHT / InverseRealSHT object made for the GPU column takes a lease of this store at construction
# (bindings/_mojolearn_x_fft.mojo `x_fft_sht_lease`): its Legendre table is uploaded at the object's first call and
# kept on the device for the object's life (core/fitted_resident_store.mojo: re-uploaded only when the table's
# address or size changed, evicted past the store's byte cap like any fitted array); the owner object's death
# frees it. A call without a lease (0) uploads the table into a buffer that dies with the call.
comptime _SHT_STORE = SharedSlot[FittedResidentStore, (
    "MojolearnXFftShtResidentIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnXFftShtResidentFastV1")]


def x_fft_sht_store() raises -> Pointer[FittedResidentStore, MutAnyOrigin]:
    return _SHT_STORE.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


# THE TIER IS PART OF THE TYPE (decomposition/tsvd_resident_state.mojo TsvdResidentLease has the note): the
# identical and fast builds of `_mojolearn_x_fft` both register this owner in one process. MODE only names the type.
comptime XFftShtLease = XFftShtLeaseTier[GLOBAL_NUMERIC_MODE]


struct XFftShtLeaseTier[MODE: Int](Movable, Writable):
    """The native owner of one spherical transform object's lease: dropping it frees the device copy."""

    var lease: Int

    def __init__(out self, lease: Int):
        self.lease = lease

    def write_to(self, mut writer: Some[Writer]):
        writer.write("XFftShtLease(open=", self.lease != 0, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def __deinit__(deinit self):
        if self.lease != 0:
            try:
                fitted_lease_close(x_fft_sht_store(), self.lease)
            except:
                pass


def x_fft_sht_lease_open() raises -> Int:
    return fitted_lease_open(x_fft_sht_store())



def fft_gather_kernel[W: DType](
    src: FftWords[W],
    line_ptr: FftWords[W],
    chirp: FftWords[W],
    total: Int32,
    src_real: Int32,
    src_len: Int32,
    inner: Int32,
    n: Int32,
    line_len: Int32,
    herm: Int32,
    conj_pre: Int32,
    blue: Int32,
):
    """Work element e = line x line_len + i of every line (`fft_gather_point`). Writes only its own word pair."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_gather_point(src, src_real != 0, Int(src_len), Int(inner), line_ptr, chirp, line, e - line * ll, Int(n),
                     ll, herm != 0, conj_pre != 0, blue != 0)


def fft_stage_kernel[W: DType](
    src: FftWords[W],
    dst: FftWords[W],
    tw: FftWords[W],
    total: Int32,
    per_line: Int32,
    n: Int32,
    radix: Int32,
    ns: Int32,
    inverse: Int32,
):
    """Butterfly g = line x (n / radix) + j of every line (`fft_stage_point`)."""
    var g = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if g >= Int(total):
        return
    var pl = Int(per_line)
    var line = g // pl
    fft_stage_point(src, dst, tw, line, g - line * pl, Int(n), Int(radix), Int(ns), inverse != 0)


def fft_filter_kernel[W: DType](
    chirp: FftWords[W],
    dst: FftWords[W],
    n: Int32,
    m: Int32,
):
    """Element i of Bluestein's filter b (`fft_chirp_line_point`), one line of m."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(m):
        return
    fft_chirp_line_point(chirp, dst, i, Int(n), Int(m))


def fft_pointwise_kernel[W: DType](
    line_ptr: FftWords[W],
    spectrum: FftWords[W],
    total: Int32,
    line_len: Int32,
):
    """Work element e of every line times the filter's spectrum (`fft_pointwise_point`), in place."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_pointwise_point(line_ptr, spectrum, line, e - line * ll, ll)


def fft_scatter_kernel[W: DType](
    line_ptr: FftWords[W],
    dst: FftWords[W],
    chirp: FftWords[W],
    total: Int32,
    line_len: Int32,
    keep: Int32,
    inner: Int32,
    blue: Int32,
    inv_m: Scalar[W],
    scale: Scalar[W],
    scaled: Int32,
    conj_post: Int32,
    dst_real: Int32,
):
    """Output element e = line x keep + i of every line (`fft_scatter_point`). Writes only its own word(s)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    fft_scatter_point(line_ptr, dst, chirp, line, e - line * kp, Int(line_len), kp, Int(inner), blue != 0, inv_m,
                      scale, scaled != 0, conj_post != 0, dst_real != 0)


def fft_shift_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    dims: MutPointer[Int32, MutAnyOrigin],
    shifts: MutPointer[Int32, MutAnyOrigin],
    rank: Int32,
    total: Int32,
):
    """Output word `at` of fftshift / ifftshift (`fft_shift_source`)."""
    var at = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if at >= Int(total):
        return
    dst.unsafe_store(at, src.unsafe_load(fft_shift_source(dims, shifts, Int(rank), at)))


def fft_freq_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    count: Int32,
    positive: Int32,
    val: Float32,
):
    """Frequency i of fftfreq / rfftfreq (`fft_freq_point`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    fft_freq_point(dst, i, Int(n), Int(positive), val)


@always_inline
def _freq_step(d: Float32, n: Int) -> Float32:
    """float32(1 / (n d)) of a d that lies on the device: the operations of x_fft/fft_door_plan.mojo `fft_freq_words` in
    float64, rounded once; NaN for a d of 0, which that function refuses."""
    var wide = dfrom_f32(d)
    if dabs(wide) == D64_ZERO:
        return dto_f32(D64_NAN)
    return dto_f32(ddiv(D64_ONE, dmul(dfrom_int(n), wide)))


def fft_freq_step_kernel(d: MutPointer[Float32, MutAnyOrigin], step: MutPointer[Float32, MutAnyOrigin], n: Int64):
    """The one word every frequency is a multiple of (`_freq_step`)."""
    if Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x) == 0:
        step.unsafe_store(0, _freq_step(d.unsafe_load(0), Int(n)))


def fft_freq_there_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    step: MutPointer[Float32, MutAnyOrigin],
    n: Int32,
    count: Int32,
    positive: Int32,
):
    """`fft_freq_kernel` with its word read on the device."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    fft_freq_point(dst, i, Int(n), Int(positive), step.unsafe_load(0))


def fft_real_gather_kernel[W: DType](
    src: FftWords[W],
    line_ptr: FftWords[W],
    chirp: FftWords[W],
    total: Int32,
    src_len: Int32,
    inner: Int32,
    h: Int32,
    line_len: Int32,
    blue: Int32,
):
    """Packed work element e = line x line_len + j of a forward real pass (`fft_real_gather_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_real_gather_point(src, Int(src_len), Int(inner), line_ptr, chirp, line, e - line * ll, Int(h), ll, blue != 0)


def fft_real_scatter_kernel[W: DType](
    line_ptr: FftWords[W],
    dst: FftWords[W],
    chirp: FftWords[W],
    rtw: FftWords[W],
    total: Int32,
    h: Int32,
    line_len: Int32,
    keep: Int32,
    inner: Int32,
    blue: Int32,
    inv_m: Scalar[W],
    scale: Scalar[W],
    scaled: Int32,
    conj_out: Int32,
):
    """Output element e = line x keep + k of a forward real pass (`fft_real_scatter_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    fft_real_scatter_point(line_ptr, dst, chirp, rtw, line, e - line * kp, Int(h), Int(line_len), kp, Int(inner),
                           blue != 0, inv_m, scale, scaled != 0, conj_out != 0)


def fft_herm_gather_kernel[W: DType](
    src: FftWords[W],
    line_ptr: FftWords[W],
    chirp: FftWords[W],
    rtw: FftWords[W],
    total: Int32,
    src_real: Int32,
    src_len: Int32,
    inner: Int32,
    h: Int32,
    line_len: Int32,
    conj_pre: Int32,
    blue: Int32,
):
    """Packed work element e = line x line_len + k of an inverse real-output pass (`fft_herm_gather_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ll = Int(line_len)
    var line = e // ll
    fft_herm_gather_point(src, src_real != 0, Int(src_len), Int(inner), line_ptr, chirp, rtw, line, e - line * ll,
                          Int(h), ll, conj_pre != 0, blue != 0)


def fft_herm_scatter_kernel[W: DType](
    line_ptr: FftWords[W],
    dst: FftWords[W],
    chirp: FftWords[W],
    total: Int32,
    line_len: Int32,
    keep: Int32,
    inner: Int32,
    blue: Int32,
    inv_m: Scalar[W],
    scale: Scalar[W],
    scaled: Int32,
):
    """Real output element e = line x keep + i of an inverse real-output pass (`fft_herm_scatter_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    fft_herm_scatter_point(line_ptr, dst, chirp, line, e - line * kp, Int(line_len), kp, Int(inner), blue != 0, inv_m,
                           scale, scaled != 0)


def sht_forward_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    fm: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Coefficient e = (b lmax + l) mmax + m of every field (`sht_forward_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var lm = Int(lmax) * Int(mmax)
    var b = e // lm
    var r = e - b * lm
    var l = r // Int(mmax)
    sht_forward_point(f, table, dst, b, l, r - l * Int(mmax), Int(nlat), Int(fm), Int(lmax), Int(mmax))


def sht_inverse_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Value e = (b nlat + k) mmax + m of every field (`sht_inverse_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var km = Int(nlat) * Int(mmax)
    var b = e // km
    var r = e - b * km
    var k = r // Int(mmax)
    sht_inverse_point(a, table, dst, b, k, r - k * Int(mmax), Int(nlat), Int(lmax), Int(mmax))


def vsht_forward_kernel(
    f: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    fm: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Coefficient e = ((b 2 + which) lmax + l) mmax + m of every vector field (`vsht_forward_point`; lane
    ref-gaps-2)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var lm = Int(lmax) * Int(mmax)
    var bw = e // lm
    var r = e - bw * lm
    var l = r // Int(mmax)
    vsht_forward_point(f, table, dst, bw // 2, bw % 2, l, r - l * Int(mmax), Int(nlat), Int(fm), Int(lmax), Int(mmax))


def vsht_inverse_kernel(
    a: MutPointer[Float32, MutAnyOrigin],
    table: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nlat: Int32,
    lmax: Int32,
    mmax: Int32,
):
    """Value e = ((b 2 + which) nlat + k) mmax + m of every vector field (`vsht_inverse_point`; lane ref-gaps-2)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var km = Int(nlat) * Int(mmax)
    var bw = e // km
    var r = e - bw * km
    var k = r // Int(mmax)
    vsht_inverse_point(a, table, dst, bw // 2, bw % 2, k, r - k * Int(mmax), Int(nlat), Int(lmax), Int(mmax))


@always_inline
def _grid(total: Int) -> Int:
    return (total + FFT_TPB - 1) // FFT_TPB


@always_inline
def _at[W: DType](buf: DeviceBuffer[DType.float32]) -> FftWords[W]:
    """The kernel pointer of a buffer's words as the transform's own. Every buffer of a pass and of the table store is counted in 32-bit
    words, two for a float64. (Cast to mutable from a borrow the way ensemble/ada_rounds.mojo `_ada_f32` does: AGENTS.md part 6)"""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Scalar[W]]()


@always_inline
def _each[W: DType]() -> Int:
    """The 32-bit words of one of W."""
    return 2 if W == DType.uint64 else 1


def _device_stages[W: DType, //](ctx: DeviceContext, a: FftWords[W], b: FftWords[W], tw: FftWords[W], batch: Int, n: Int, radices: List[Int],
                   inverse: Bool) raises -> Bool:
    """The Stockham stages of `batch` lines of length n, starting in `a`, one launch per stage; True when the
    result ends in `b`."""
    var ns = 1
    var in_a = True
    for s in range(len(radices)):  # driver-loop: over the plan's radix stages
        var r = radices[s]
        var src = a if in_a else b
        var dst = b if in_a else a
        var per_line = n // r
        var total = batch * per_line
        ctx.enqueue_function[fft_stage_kernel[W]](
            src, dst, tw, Int32(total), Int32(per_line), Int32(n), Int32(r), Int32(ns), Int32(1 if inverse else 0),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        ns *= r
        in_a = not in_a
    return not in_a


def _upload_list[W: DType, //](ctx: DeviceContext, values: List[Scalar[W]]) raises -> DeviceBuffer[DType.float32]:
    var n = _each[W]() * len(values)
    var buf = transfer_upload_ptr[DType.float32](ctx, f32_ptr(Int(values.unsafe_ptr())), n, n)
    _ = len(values)  # read in place by the upload above (it waits inside)
    return buf^


# ---------------------------------------------------------------- the device column's table store (lane fft-2)
# The twiddles, chirps, real twiddles and Bluestein filter spectra this column uploaded or made, kept on the device
# for the process (one store per numeric tier, as the device context) and handed to each pass as buffer HANDLES
# (reference counted, the memory shared), so a later call of the same length uploads nothing and runs no filter
# stages. Least recently used first out past FFT_TABLE_CAP_BYTES; a table larger than the cap is made for its pass
# and dies with it. The lock word is held for one dictionary step only (core/fitted_resident_store.mojo's
# pattern); uploads, launches and frees run outside it. An entry made on another context is a miss and is replaced.


struct FftDeviceTable(Copyable, Movable):
    # Copyable because the stdlib Dict iterates (`items()`) only Copyable values (the eviction walk); a copy holds
    # new HANDLES to the same context and buffer.
    var ctx: DeviceContext
    var buf: DeviceBuffer[DType.float32]
    var device: Int
    var bytes: Int
    var used: Int

    def __init__(out self, var ctx: DeviceContext, var buf: DeviceBuffer[DType.float32], device: Int, bytes: Int,
                 used: Int):
        self.ctx = ctx^
        self.buf = buf^
        self.device = device
        self.bytes = bytes
        self.used = used

    def __init__(out self, *, copy: Self):
        self.ctx = copy.ctx.copy()
        self.buf = copy.buf.copy()
        self.device = copy.device
        self.bytes = copy.bytes
        self.used = copy.used

    def __deinit__(deinit self):
        # The buffer before the context it was created on (DEVIATION 1946).
        _ = self.buf^
        _ = self.ctx^


struct FftDeviceTables(Defaultable, Movable):
    var entries: Dict[Int, FftDeviceTable]
    var tick: Int
    var bytes: Int
    var lock: List[Int64]

    def __init__(out self):
        self.entries = Dict[Int, FftDeviceTable]()
        self.tick = 0
        self.bytes = 0
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _DEVICE_TABLES = SharedSlot[
    FftDeviceTables, ("MojolearnXFftDeviceTablesIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                      else "MojolearnXFftDeviceTablesFastV1"), 1]


def _dev_lock(store: Pointer[FftDeviceTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one dictionary step only)


def _dev_unlock(store: Pointer[FftDeviceTables, MutUntrackedOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())
    shared_slot_unlock(word)


def _dev_find(key: Int, device: Int) raises -> Optional[DeviceBuffer[DType.float32]]:
    var store = _DEVICE_TABLES.get_or_create_ptr()
    var found = Optional[DeviceBuffer[DType.float32]]()
    _dev_lock(store)
    try:
        store[].tick += 1
        if key in store[].entries:
            ref entry = store[].entries[key]
            if entry.device == device:
                entry.used = store[].tick
                found = Optional[DeviceBuffer[DType.float32]](entry.buf.copy())
    except:
        pass
    _dev_unlock(store)
    return found^


def _dev_keep(ctx: DeviceContext, key: Int, device: Int, buf: DeviceBuffer[DType.float32], words: Int) raises:
    var bytes = 4 * words
    if bytes > FFT_TABLE_CAP_BYTES:
        return
    var store = _DEVICE_TABLES.get_or_create_ptr()
    var dropped = List[FftDeviceTable]()
    _dev_lock(store)
    try:
        if key in store[].entries:
            # an entry of another context: the new one replaces it
            var old = store[].entries.pop(key)
            store[].bytes -= old.bytes
            dropped.append(old^)
        while len(store[].entries) > 0 and store[].bytes + bytes > FFT_TABLE_CAP_BYTES:  # driver-loop: LRU evictions
            var oldest = -1
            var age = Int.MAX
            for item in store[].entries.items():  # driver-loop: over the kept tables (bounded by the byte cap)
                if item.value.used < age:
                    age = item.value.used
                    oldest = item.key
            var gone = store[].entries.pop(oldest)
            store[].bytes -= gone.bytes
            dropped.append(gone^)
        store[].tick += 1
        store[].entries[key] = FftDeviceTable(ctx.copy(), buf.copy(), device, bytes, store[].tick)
        store[].bytes += bytes
    except:
        pass
    _dev_unlock(store)
    _ = dropped^  # freed outside the lock


def _device_table[W: DType](ctx: DeviceContext, kind: Int, n: Int, inverse: Bool) raises -> DeviceBuffer[DType.float32]:
    """Table `kind` of length n on the device (x_fft/fft_plan.mojo `fft_table_make`): the kept one, else made on
    the host by the one rule, uploaded once and kept."""
    var key = fft_table_key[W](kind, n, inverse)
    var device = ctx_cache_key(ctx)
    var hit = _dev_find(key, device)
    if hit:
        return hit.value().copy()
    var host = fft_table_make[W](kind, n, inverse)
    var words = _each[W]() * len(host)
    var buf = _upload_list(ctx, host)
    _dev_keep(ctx, key, device, buf, words)
    return buf^


def _device_filter[W: DType](ctx: DeviceContext, chirp: DeviceBuffer[DType.float32], tw: DeviceBuffer[DType.float32], n: Int,
                   inverse: Bool, line_len: Int, radices: List[Int],
                   mut hold: List[DeviceBuffer[DType.float32]]) raises -> DeviceBuffer[DType.float32]:
    """Bluestein's filter spectrum DFT_m(b) of length n on the device (fft_filter_kernel, then the stages on one
    line): the kept one of this length and direction, else made here and kept. The launches are queued on `ctx`
    before any later launch that reads the spectrum, on the same queue."""
    var key = fft_table_key[W](FFT_TABLE_FILTER, n, inverse)
    var device = ctx_cache_key(ctx)
    var hit = _dev_find(key, device)
    if hit:
        return hit.value().copy()
    var words = 2 * _each[W]() * line_len
    var spectrum = ctx.enqueue_create_buffer[DType.float32](words)
    var scratch = ctx.enqueue_create_buffer[DType.float32](words)
    ctx.enqueue_function[fft_filter_kernel[W]](
        _at[W](chirp), _at[W](spectrum), Int32(n), Int32(line_len),
        grid_dim=(_grid(line_len), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    var in_scratch = _device_stages(ctx, _at[W](spectrum), _at[W](scratch), _at[W](tw), 1, line_len, radices, False)
    # the buffer that does not hold the spectrum goes to `hold`: the caller frees it after its synchronize
    if in_scratch:
        _dev_keep(ctx, key, device, scratch, words)
        hold.append(spectrum^)
        return scratch^
    _dev_keep(ctx, key, device, spectrum, words)
    hold.append(scratch^)
    return spectrum^


# ---------------------------------------------------------------- where a program's words are (lane w880)
# A program's input is in host memory (uploaded once) or lent where it lies on the device; its answer goes to the host
# (one download) or into device memory (a caller's `out`, or a RESULT's device field: x_fft/fn_entry.mojo). Every
# program runs on this binding's context, which IS the shared session context (core/session_queue.mojo): a lent input's
# words were written on that queue, or are a finished caller's tensor, and a Metal kernel reads only a buffer of its own
# context (autograd/function_lend.mojo ONE QUEUE). Lane w898: the branch that chose a context at each run is gone.


def fft_program_ctx() raises -> DeviceContext:
    """The context a program runs on (the note above)."""
    return process_ctx[_FFT_DEVCTX_SLOT]()


def fft_input_words(ctx: DeviceContext, address: Int, resident: Bool, words: Int) raises -> DeviceBuffer[DType.float32]:
    """The program's input on the device: the lent words where they lie, those of a hand-off slot (`address` below 0: its
    word, core/fold_x_word.mojo; the slots live on this context, the session's), else the one upload."""
    if resident:
        return device_view[DType.float32](ctx, address, words)
    if address < 0:
        return fold_x_view(address, words)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(address), words, words)


def fft_answer_words(ctx: DeviceContext, address: Int, resident: Bool, words: Int) raises -> DeviceBuffer[DType.float32]:
    """What the program's last launch writes: the answer's own device memory, the caller's hand-off slot (`address` below
    0), else a buffer to download."""
    if resident:
        return device_view[DType.float32](ctx, address, words)
    if address < 0:
        return fold_x_view(address, words)
    return ctx.enqueue_create_buffer[DType.float32](words)


def fft_answer_done(ctx: DeviceContext, answer: DeviceBuffer[DType.float32], address: Int, resident: Bool, words: Int,
                    float_bits: Int = 32) raises:
    """The program's end, its one wait: an answer in device memory gets the publishing pass there (core/nan_canon.mojo's
    one NaN word, where the host's runs after the download), one in a hand-off slot is its owner's to publish, any other is
    downloaded."""
    if address < 0:
        ctx.synchronize()
        return
    if not resident:
        transfer_download_f32_into[_FFT_POOL](ctx, answer, words, f32_ptr(address))  # waits inside
        return
    if float_bits == 32:
        publish_words(ctx, address, words, MEMBER_F32)
    elif float_bits == 64:
        publish_words(ctx, address, words // 2, MEMBER_F64)
    ctx.synchronize()


def _device_shift(ctx: DeviceContext, p: FftProgram) raises:
    var rank = len(p.dims)
    var total = p.count()
    var dims = List[Int32](length=max(rank, 1), fill=Int32(1))
    var shifts = List[Int32](length=max(rank, 1), fill=Int32(0))
    for i in range(rank):  # driver-loop: over the array's axes
        dims[i] = Int32(p.dims[i])
        shifts[i] = Int32(p.shifts[i])
    var src = fft_input_words(ctx, p.in_addr, p.in_device, total)
    var nd = len(dims)
    var dd = transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(dims.unsafe_ptr())), nd, nd)
    var sd = transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(shifts.unsafe_ptr())), nd, nd)
    var dst = fft_answer_words(ctx, p.out_addr, p.out_device, total)
    ctx.enqueue_function[fft_shift_kernel](
        src.unsafe_ptr(), dst.unsafe_ptr(), dd.unsafe_ptr(), sd.unsafe_ptr(), Int32(rank), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
    )
    fft_answer_done(ctx, dst, p.out_addr, p.out_device, total, p.float_bits)
    _ = len(dims)  # copied by the uploads above, which waited
    _ = len(shifts)
    _ = src^  # read by the launch above, drained by the wait
    _ = dd^
    _ = sd^
    _ = dst^


def fft_device_pass[W: DType, //](ctx: DeviceContext, src: FftWords[W], src_real: Bool, dims: List[Int], ps: FftPassOf[W], conj_pre: Bool,
                    conj_post: Bool, dst_real: Bool, dst: FftWords[W],
                    mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """One pass on the device: `src` (a device array of `dims`, real words or complex pairs) into `dst` (the same
    array with axis `ps.axis` of `ps.keep` elements; real words when `dst_real`), every line in one launch per step.
    An even real pass runs at half size (x_fft/fft_body.mojo "the real transforms at half size"), decided once
    here. The tables are the column's kept ones (`_device_table`). Does not drain the queue: its work buffers are
    moved into `hold`, which the caller keeps until its one synchronize (perf-audit-12: a drain per pass, npass per
    call, made the passes wait on the host; the in-order queue already orders a pass after the one before). W, the transform's word, is
    read from `src`."""
    var packed = fft_pass_packed(ps, src_real, dst_real)
    var g = fft_geometry(dims, ps, packed)
    var rest = 1
    var radices = fft_radices(g.line_len, rest)
    # a packed forward pass is a forward transform whatever its direction (x_fft/host/fft_host.mojo, the same rule)
    var inverse = False if (packed and not ps.herm) else ps.inverse
    var tw = _device_table[W](ctx, FFT_TABLE_TWIDDLE, g.line_len, False)
    # an operand the pass's kernels do not read (no chirp without Bluestein, no real twiddles unless packed) is the
    # kept twiddle table, not a new placeholder buffer per pass
    var chirp = _device_table[W](ctx, FFT_TABLE_CHIRP, g.size, inverse) if g.bluestein else tw.copy()
    var rtw = _device_table[W](ctx, FFT_TABLE_REAL_TWIDDLE, ps.n, False) if packed else tw.copy()
    var words = 2 * _each[W]() * g.batch * g.line_len
    var la = ctx.enqueue_create_buffer[DType.float32](words)
    var lb = ctx.enqueue_create_buffer[DType.float32](words)
    var gather_total = g.batch * g.line_len
    var blue = Int32(1 if g.bluestein else 0)
    # one pointer type for both work buffers, so `result` and `spare` can take either one below
    var lap = _at[W](la)
    var lbp = _at[W](lb)
    var twp = _at[W](tw)
    var chp = _at[W](chirp)
    var rtp = _at[W](rtw)
    if packed and not ps.herm:
        ctx.enqueue_function[fft_real_gather_kernel[W]](
            src, lap, chp, Int32(gather_total), Int32(g.src_len), Int32(g.inner),
            Int32(g.size), Int32(g.line_len), blue,
            grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    elif packed:
        ctx.enqueue_function[fft_herm_gather_kernel[W]](
            src, lap, chp, rtp, Int32(gather_total),
            Int32(1 if src_real else 0), Int32(g.src_len), Int32(g.inner), Int32(g.size), Int32(g.line_len),
            Int32(1 if conj_pre else 0), blue,
            grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[fft_gather_kernel[W]](
            src, lap, chp, Int32(gather_total), Int32(1 if src_real else 0),
            Int32(g.src_len), Int32(g.inner), Int32(ps.n), Int32(g.line_len), Int32(1 if ps.herm else 0),
            Int32(1 if conj_pre else 0), blue,
            grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    var result = lap
    var spare = lbp
    if g.bluestein:
        # Bluestein's filter spectrum: the kept one of this length and direction, else made once (queued first)
        var spectrum = _device_filter[W](ctx, chirp, tw, g.size, inverse, g.line_len, radices, hold)
        if _device_stages(ctx, lap, lbp, twp, g.batch, g.line_len, radices, False):
            result = lbp
            spare = lap
        ctx.enqueue_function[fft_pointwise_kernel[W]](
            result, _at[W](spectrum), Int32(gather_total), Int32(g.line_len),
            grid_dim=(_grid(gather_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        if _device_stages(ctx, result, spare, twp, g.batch, g.line_len, radices, True):
            result = spare
        hold.append(spectrum^)  # read by the pointwise launch above; freed after the caller's synchronize
    else:
        if _device_stages(ctx, lap, lbp, twp, g.batch, g.line_len, radices, inverse):
            result = lbp
    var scatter_total = g.batch * ps.keep
    var inv_m = fft_one_over[W](g.line_len if g.bluestein else 1)
    if packed and not ps.herm:
        ctx.enqueue_function[fft_real_scatter_kernel[W]](
            result, dst, chp, rtp, Int32(scatter_total), Int32(g.size),
            Int32(g.line_len), Int32(ps.keep), Int32(g.inner), blue, inv_m, ps.scale, Int32(1 if ps.scaled else 0),
            Int32(1 if ps.inverse != conj_post else 0),
            grid_dim=(_grid(scatter_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    elif packed:
        ctx.enqueue_function[fft_herm_scatter_kernel[W]](
            result, dst, chp, Int32(scatter_total), Int32(g.line_len), Int32(ps.keep), Int32(g.inner),
            blue, inv_m, ps.scale, Int32(1 if ps.scaled else 0),
            grid_dim=(_grid(scatter_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[fft_scatter_kernel[W]](
            result, dst, chp, Int32(scatter_total), Int32(g.line_len), Int32(ps.keep),
            Int32(g.inner), blue, inv_m, ps.scale, Int32(1 if ps.scaled else 0),
            Int32(1 if conj_post else 0), Int32(1 if dst_real else 0),
            grid_dim=(_grid(scatter_total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    # every buffer of this pass is read by the launches above: kept by the caller until its synchronize
    hold.append(tw^)
    hold.append(chirp^)
    hold.append(rtw^)
    hold.append(la^)
    hold.append(lb^)


def _count_after[W: DType, //](dims: List[Int], ps: FftPassOf[W]) -> Int:
    var count = 1
    for i in range(len(dims)):  # driver-loop: over the array's axes
        count *= ps.keep if i == ps.axis else dims[i]
    return count


def fft_pairs_kernel[W: DType](src: FftWords[W], dst: FftWords[W], count: Int64):
    """Real word i as the pair (x, +0) (x_fft/fft_plan.mojo `fft_complex_copy`'s copy, no arithmetic on the value)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    dst.unsafe_store(2 * i, src.unsafe_load(i))
    dst.unsafe_store(2 * i + 1, Scalar[W](0))


def _device_unchanged[W: DType](ctx: DeviceContext, p: FftProgram) raises:
    """fftn over no axes when its input or its answer is in device memory (lanes w701b, w880): the input's pairs as they
    are (one device copy), a real input as (x, 0) pairs (one launch), into the answer's words."""
    var count = p.count()
    var words = 2 * _each[W]() * count
    var src = fft_input_words(ctx, p.in_addr, p.in_device, words // 2 if p.in_real else words)
    var pairs = fft_answer_words(ctx, p.out_addr, p.out_device, words)
    if p.in_real:
        ctx.enqueue_function[fft_pairs_kernel[W]](
            _at[W](src), _at[W](pairs), Int64(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    else:
        ctx.enqueue_copy(dst_buf=pairs, src_buf=src)
    fft_answer_done(ctx, pairs, p.out_addr, p.out_device, words, p.float_bits)
    _ = src^  # read by the launch or the copy above, drained by the wait
    _ = pairs^


def _device_freq(ctx: DeviceContext, p: FftProgram) raises:
    """The frequencies, one launch; a d that lies on the device makes their one word in a launch before it, on one queue
    (lane w1327). One wait, `fft_answer_done`'s (a second wait before the download is gone)."""
    var freq = fft_answer_words(ctx, p.out_addr, p.out_device, p.freq_count)
    if p.in_device:
        var d = fft_input_words(ctx, p.in_addr, True, 1)
        var step = ctx.enqueue_create_buffer[DType.float32](1)
        ctx.enqueue_function[fft_freq_step_kernel](
            d.unsafe_ptr(), step.unsafe_ptr(), Int64(p.freq_n), grid_dim=(1, 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        ctx.enqueue_function[fft_freq_there_kernel](
            freq.unsafe_ptr(), step.unsafe_ptr(), Int32(p.freq_n), Int32(p.freq_count), Int32(p.freq_positive),
            grid_dim=(_grid(p.freq_count), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        fft_answer_done(ctx, freq, p.out_addr, p.out_device, p.freq_count)
        _ = d^  # a view: the session owns the word
        _ = step^
    else:
        ctx.enqueue_function[fft_freq_kernel](
            freq.unsafe_ptr(), Int32(p.freq_n), Int32(p.freq_count), Int32(p.freq_positive), p.freq_val,
            grid_dim=(_grid(p.freq_count), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
        fft_answer_done(ctx, freq, p.out_addr, p.out_device, p.freq_count)
    _ = freq^  # written by the launch, drained by the wait


def fft_run_device(p: FftProgram) raises:
    """RUN on the device: the program's passes in order, one upload and one download (neither for an array lent where it
    lies and answered there: lane w880)."""
    var ctx = fft_program_ctx()
    if p.op == FFT_OP_SHIFT:
        _device_shift(ctx, p)
        return
    if p.op == FFT_OP_FREQ:
        _device_freq(ctx, p)
        return
    if p.op == FFT_OP_SHT_FORWARD or p.op == FFT_OP_SHT_INVERSE:
        sht_run_device(ctx, p)
        return
    if p.float_bits == 64:  # lane w1471: a float64 transform, the same passes over the word
        _device_passes(ctx, p, p.wide_passes)
    else:
        _device_passes(ctx, p, p.passes)


def _device_passes[W: DType, //](ctx: DeviceContext, p: FftProgram, passes: List[FftPassOf[W]]) raises:
    """The passes of a transform program, in order; W, the transform's word, is read from them. Every buffer is counted in
    32-bit words, `each` of them a number."""
    comptime each = 2 if W == DType.uint64 else 1
    var npass = len(passes)
    if npass == 0:
        # fftn over no axes: the complex input as it is (numpy returns it unchanged); a real input as (x, 0)
        # pairs (lane fft-2); no device work.
        if p.out_device or p.in_device:
            _device_unchanged[W](ctx, p)
        elif p.in_real:
            fft_complex_copy[W](p.in_addr, p.out_addr, p.count())
        else:
            unsafe_memcpy(dest=f32_ptr(p.out_addr), src=f32_ptr(p.in_addr), count=2 * each * p.count())
        return
    var dims = p.dims.copy()
    var in_words = p.count() * (each if p.in_real else 2 * each)
    var cur = fft_input_words(ctx, p.in_addr, p.in_device, in_words)
    var src_real = p.in_real
    var out_words = 0
    # every pass's work buffers and inputs, kept until the download's one wait (no drain per pass)
    var hold = List[DeviceBuffer[DType.float32]]()
    for pi in range(npass):  # driver-loop: over the program's passes (one per transformed axis)
        var ps = passes[pi].copy()
        var last = pi == npass - 1
        var dst_real = p.out_real and last
        out_words = _count_after(dims, ps) * (each if dst_real else 2 * each)
        # (the last pass writes an answer in device memory where it lies; it reads its input whole, into its work buffer,
        # before it writes one word of the answer, so a caller's `out` may be the array it transforms)
        var dst = fft_answer_words(ctx, p.out_addr, p.out_device and last, out_words)
        fft_device_pass(ctx, _at[W](cur), src_real, dims, ps, p.pre_conj and pi == 0, p.post_conj and last, dst_real,
                        _at[W](dst), hold)
        dims[ps.axis] = ps.keep
        hold.append(cur^)  # this pass's input, read by its queued launches
        cur = dst^
        src_real = False
    fft_answer_done(ctx, cur, p.out_addr, p.out_device, out_words, p.float_bits)  # waits inside
    _ = hold^
    _ = cur^


def sht_run_device(ctx: DeviceContext, p: FftProgram) raises:
    """The spherical harmonic transforms on the device (the host column is x_fft/host/fft_host.mojo
    `sht_run_host`): one upload of the fields (or coefficients) and of the transform object's table, the longitude
    pass and the contraction (one thread per coefficient, or per latitude and order), one download; fields and an answer in
    hand-off slots are read and written where they lie. With a lease (lane fft-2) the table is the object's kept device
    copy and is not uploaded again."""
    var batch = p.sht_batch
    var nlat = p.sht_nlat
    var nlon = p.sht_nlon
    var lmax = p.sht_lmax
    var mmax = p.sht_mmax
    var fm = nlon // 2 + 1
    var scaled = Int(bitcast[DType.uint32](p.sht_scale)) != FFT_SCALE_ONE
    # the vector transforms (lane ref-gaps-2): two component fields per batch entry and a table of two planes;
    # the contraction is its own kernel, chosen here once per call
    var fields = 2 * batch if p.sht_vector else batch
    var table_words = (2 if p.sht_vector else 1) * mmax * lmax * nlat
    var table: DeviceBuffer[DType.float32]
    if p.sht_lease > 0:
        # the object's kept device copy (uploaded at its first call; lane fft-2)
        var view = fitted_resident_view(x_fft_sht_store(), ctx, p.sht_lease, 0, [p.sht_table], [table_words])
        table = view.bufs[0].copy()
        _ = view^
    else:
        table = transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.sht_table), table_words, table_words)
    if p.op == FFT_OP_SHT_FORWARD:
        var in_words = fields * nlat * nlon
        var x = fft_input_words(ctx, p.in_addr, False, in_words)
        var f = ctx.enqueue_create_buffer[DType.float32](2 * fields * nlat * fm)
        var dims: List[Int] = [fields * nlat, nlon]
        var hold = List[DeviceBuffer[DType.float32]]()
        fft_device_pass(ctx, x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True, dims,
                        FftPass(1, nlon, fm, False, False, p.sht_scale, scaled),
                        False, False, False, f.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
        var out_words = 2 * fields * lmax * mmax
        var coeffs = fft_answer_words(ctx, p.out_addr, False, out_words)
        var total = fields * lmax * mmax
        if p.sht_vector:
            ctx.enqueue_function[vsht_forward_kernel](
                f.unsafe_ptr(), table.unsafe_ptr(), coeffs.unsafe_ptr(), Int32(total), Int32(nlat), Int32(fm),
                Int32(lmax), Int32(mmax),
                grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[sht_forward_kernel](
                f.unsafe_ptr(), table.unsafe_ptr(), coeffs.unsafe_ptr(), Int32(total), Int32(nlat), Int32(fm),
                Int32(lmax), Int32(mmax),
                grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
            )
        ctx.synchronize()
        _ = hold^  # the pass's work buffers, drained by the synchronize
        _ = x^  # read by the pass above
        _ = f^
        _ = table^
        if p.out_addr > 0:  # (a slot's words stand already: the wait above)
            transfer_download_f32_into[_FFT_POOL](ctx, coeffs, out_words, f32_ptr(p.out_addr))
        _ = coeffs^
        return
    var in_words = 2 * fields * lmax * mmax
    var a = fft_input_words(ctx, p.in_addr, False, in_words)
    var g = ctx.enqueue_create_buffer[DType.float32](2 * fields * nlat * mmax)
    var total = fields * nlat * mmax
    if p.sht_vector:
        ctx.enqueue_function[vsht_inverse_kernel](
            a.unsafe_ptr(), table.unsafe_ptr(), g.unsafe_ptr(), Int32(total), Int32(nlat), Int32(lmax), Int32(mmax),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sht_inverse_kernel](
            a.unsafe_ptr(), table.unsafe_ptr(), g.unsafe_ptr(), Int32(total), Int32(nlat), Int32(lmax), Int32(mmax),
            grid_dim=(_grid(total), 1, 1), block_dim=(FFT_TPB, 1, 1),
        )
    var out_words = fields * nlat * nlon
    var y = fft_answer_words(ctx, p.out_addr, False, out_words)
    var dims: List[Int] = [fields * nlat, mmax]
    var hold = List[DeviceBuffer[DType.float32]]()
    fft_device_pass(ctx, g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                    FftPass(1, nlon, nlon, True, True, p.sht_scale, scaled),
                    False, False, True, y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    fft_answer_done(ctx, y, p.out_addr, False, out_words)  # waits inside
    _ = hold^  # the pass's work buffers, drained by the download's wait
    _ = a^  # read by the contraction above
    _ = g^
    _ = table^
    _ = y^

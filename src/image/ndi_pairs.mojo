# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMPLEX ARRAYS IN ndimage (lane w797, 2026-12-23): the window filters, shift and rotate are linear, so scipy 1.18.1 runs
the real function on the real and on the imaginary part (ndimage/_filters.py `_complex_via_real_components`,
_interpolation.py). image/ndi_entry.mojo and ndi_move_entry.mojo do the same with the real passes of their column, and this
file holds what is around them: the parts taken apart, the request of a part, the sums, and the answer's pairs.

Each of those is one pass, a unit an element (`np_unit`), run by the host's tasks or by one thread a unit on the GPU (lane
w801): no host step over the elements lies between a filter's launches. The arithmetic is float32, flushed, one operation an
element in one order, so the bits are the same on each column. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from core.d64_words import dfrom_f32
from core.device_lent import lent_words
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FnArray, FnF32, fn_as_f32
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list, transfer_upload_ptr
from image.ndi_admit import NDI_Q_ARRAY, NdiRequest
from image.ndi_body import NDI_LINE_EVEN, NDI_LINE_ODD, NDI_LINE_TAPS
from image.ndi_device import _gid, _grid
from image.resample_body import ImgF32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB

comptime NpWords = MutPointer[UInt64, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]

#: elements of one task of the host's column
comptime NDI_PART_CHUNK = 65536

comptime NP_APART = 0  # a + i b = the pairs of z
comptime NP_ADD = 1  # a += x
comptime NP_LESS = 2  # a -= x
comptime NP_SQUARES = 3  # a + i b += (x + i y)^2
comptime NP_ROOT = 4  # a + i b becomes its principal square root
comptime NP_WEAVE = 5  # the pairs of z = a + i b
comptime NP_WEAVE_WIDE = 6  # the same as float64 pairs, w: the float32 words widened


def ndi_is_complex(x: FnArray) -> Bool:
    return x.dtype == FN_C64 or x.dtype == FN_C128


@always_inline
def ndi_root_of(x: Float32, y: Float32) -> SIMD[DType.float32, 2]:
    """The principal square root of x + i y (real part not negative), its length found without an overflow. The rule of the
    matrix functions' own root (decomposition/tri_wave_cells.mojo `tw_csqrt`), written here because this family compiles
    without that one."""
    var w = max(abs(x), abs(y))
    if w == Float32(0):
        return SIMD[DType.float32, 2](Float32(0), Float32(0))
    var q = ftz(identical_div(min(abs(x), abs(y)), w))
    var r = ftz(identical_mul(w, ftz(identical_sqrt(ftz(identical_mul_add(q, q, Float32(1)))))))
    var half = Float32(0.5)
    var a = ftz(identical_sqrt(ftz(ftz(identical_mul(half, r)) + ftz(identical_mul(half, abs(x))))))
    var b = ftz(identical_div(ftz(identical_mul(half, abs(y))), a))
    if x < Float32(0):
        return SIMD[DType.float32, 2](b, -a if y < Float32(0) else a)
    return SIMD[DType.float32, 2](a, -b if y < Float32(0) else b)


@always_inline
def np_unit[OP: Int](i: Int, a: ImgF32Ptr, b: ImgF32Ptr, x: ImgF32Ptr, y: ImgF32Ptr, z: ImgF32Ptr, w: NpWords):
    """Element i of a pass (the table above)."""
    comptime if OP == NP_APART:
        a.unsafe_store(i, z.unsafe_load(2 * i))
        b.unsafe_store(i, z.unsafe_load(2 * i + 1))
    elif OP == NP_ADD:
        a.unsafe_store(i, ftz(a.unsafe_load(i) + x.unsafe_load(i)))
    elif OP == NP_LESS:
        a.unsafe_store(i, ftz(a.unsafe_load(i) - x.unsafe_load(i)))
    elif OP == NP_SQUARES:
        var p = x.unsafe_load(i)
        var q = y.unsafe_load(i)
        a.unsafe_store(i, ftz(identical_mul_add(-q, q, ftz(identical_mul_add(p, p, a.unsafe_load(i))))))
        b.unsafe_store(i, ftz(identical_mul_add(ftz(identical_mul(Float32(2), p)), q, b.unsafe_load(i))))
    elif OP == NP_ROOT:
        var root = ndi_root_of(a.unsafe_load(i), b.unsafe_load(i))
        a.unsafe_store(i, root[0])
        b.unsafe_store(i, root[1])
    elif OP == NP_WEAVE:
        z.unsafe_store(2 * i, a.unsafe_load(i))
        z.unsafe_store(2 * i + 1, b.unsafe_load(i))
    else:
        w.unsafe_store(2 * i, dfrom_f32(a.unsafe_load(i)))
        w.unsafe_store(2 * i + 1, dfrom_f32(b.unsafe_load(i)))


def npk_kernel[OP: Int](a: ImgF32Ptr, b: ImgF32Ptr, x: ImgF32Ptr, y: ImgF32Ptr, z: ImgF32Ptr, w: NpWords, n: Int64):
    var i = _gid()
    if i < Int(n):
        np_unit[OP](i, a, b, x, y, z, w)


@always_inline
def _at(words: List[Float32]) -> ImgF32Ptr:
    """The words of a list the caller names again after the pass."""
    return words.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def np_run[OP: Int, DEVICE: Bool](n: Int, a: List[Float32], b: List[Float32], x: List[Float32], y: List[Float32],
                                  outside: Int = 0) raises:
    """One pass over n >= 1 elements, in place on the lists (one the pass does not name may be empty); outside: z's or w's
    address."""
    comptime writes_both = OP == NP_APART or OP == NP_SQUARES or OP == NP_ROOT
    comptime wide = OP == NP_WEAVE_WIDE
    comptime weaves = OP == NP_WEAVE or wide
    comptime if DEVICE:
        comptime reads_both = OP == NP_SQUARES or OP == NP_ROOT or weaves
        var ctx = process_ctx[IMG_CTX_SLOT]()
        var ab: DeviceBuffer[DType.float32]
        comptime if OP == NP_APART:
            ab = ctx.enqueue_create_buffer[DType.float32](n)
        else:
            ab = transfer_upload_list[DType.float32](ctx, a, n, n)
        var bb: DeviceBuffer[DType.float32]
        comptime if reads_both:
            bb = transfer_upload_list[DType.float32](ctx, b, n, n)
        else:
            bb = ctx.enqueue_create_buffer[DType.float32](n)
        var xb = transfer_upload_list[DType.float32](ctx, x, n if len(x) > 0 else 0, n if len(x) > 0 else 1)
        var yb = transfer_upload_list[DType.float32](ctx, y, n if len(y) > 0 else 0, n if len(y) > 0 else 1)
        var zb: DeviceBuffer[DType.float32]
        comptime if OP == NP_APART:
            zb = transfer_upload_ptr[DType.float32](ctx, _F32P(unsafe_from_address=outside), 2 * n, 2 * n)
        else:
            zb = ctx.enqueue_create_buffer[DType.float32](2 * n if OP == NP_WEAVE else 1)
        var wb = ctx.enqueue_create_buffer[DType.uint64](2 * n if wide else 1)
        ctx.enqueue_function[npk_kernel[OP]](
            ab.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), bb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            xb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), yb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            zb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), wb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            Int64(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        comptime if wide:
            ctx.enqueue_copy(dst_ptr=_U64P(unsafe_from_address=outside), src_buf=wb)
        elif OP == NP_WEAVE:
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=outside), src_buf=zb)
        else:
            ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=Int(a.unsafe_ptr())), src_buf=ab)
            comptime if writes_both:
                ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=Int(b.unsafe_ptr())), src_buf=bb)
        ctx.synchronize()
        _ = ab^  # read by the launch and the copies above
        _ = bb^
        _ = xb^
        _ = yb^
        _ = zb^
        _ = wb^
    else:
        var ap = _at(a)
        var bp = _at(b)
        var xp = _at(x)
        var yp = _at(y)
        var zp = ImgF32Ptr(unsafe_from_address=outside)
        var wp = NpWords(unsafe_from_address=outside)

        def part(t: Int) {imm ap, imm bp, imm xp, imm yp, imm zp, imm wp, imm n}:
            for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
                np_unit[OP](i, ap, bp, xp, yp, zp, wp)

        host_parallelize(part, (n + NDI_PART_CHUNK - 1) // NDI_PART_CHUNK, 4 * n)
    _ = len(a)  # read through their addresses above
    _ = len(b)
    _ = len(x)
    _ = len(y)


struct NdiParts(Movable):
    """An array as float32 words: a real one's (converted once, as the real filters convert it), or a complex one's real and
    imaginary parts."""
    var held: FnF32
    var re: List[Float32]
    var im: List[Float32]

    def __init__(out self, var held: FnF32):
        self.held = held^
        self.re = List[Float32]()
        self.im = List[Float32]()

    def is_complex(self) -> Bool:
        return len(self.im) > 0

    def address(self, part: Int) -> Int:
        """The words of the real part (0) or the imaginary one (1), which the caller holds."""
        if part == 1:
            return Int(self.im.unsafe_ptr())
        return Int(self.re.unsafe_ptr()) if self.is_complex() else self.held.address


def _pair_words(x: FnArray) raises -> FnF32:
    """A complex array's pairs as float32 words."""
    var twice: List[Int] = [x.count(), 2]
    return fn_as_f32(FnArray(x.address, FN_F32 if x.dtype == FN_C64 else FN_F64, twice^))


def ndi_parts[DEVICE: Bool](x: FnArray) raises -> NdiParts:
    if not ndi_is_complex(x):
        return NdiParts(fn_as_f32(x))
    var n = x.count()
    var parts = NdiParts(_pair_words(x))
    parts.re = List[Float32](length=max(n, 1), fill=Float32(0))
    parts.im = List[Float32](length=max(n, 1), fill=Float32(0))
    if n > 0:
        np_run[NP_APART, DEVICE](n, parts.re, parts.im, List[Float32](), List[Float32](), parts.held.address)
    return parts^


def ndi_weights(x: FnArray, conjugate: Bool) raises -> NdiParts:
    """A filter's weights, a complex one's parts (or its conjugate's) taken apart where the program is made: a parameter of
    the call, not its data."""
    if not ndi_is_complex(x):
        return NdiParts(fn_as_f32(x))
    var n = x.count()
    var parts = NdiParts(_pair_words(x))
    parts.re = List[Float32](length=max(n, 1), fill=Float32(0))
    parts.im = List[Float32](length=max(n, 1), fill=Float32(0))
    var src = ImgF32Ptr(unsafe_from_address=parts.held.address)
    for k in range(n):  # small-loop(the filter's weights)
        parts.re[k] = src.unsafe_load(2 * k)
        parts.im[k] = -src.unsafe_load(2 * k + 1) if conjugate else src.unsafe_load(2 * k + 1)
    _ = len(parts.held.held)  # read through its address above
    return parts^


# ---------------------------------------------------------------- the same of arrays lent on the device: nothing comes home


def np_there[OP: Int](ctx: DeviceContext, n: Int, a: Int, b: Int, x: Int, y: Int, z: Int) raises:
    """One pass over n >= 1 elements where they lie, enqueued: `np_run`'s kernel on device addresses. A pass is given `a` for
    a word it does not name; z holds the pairs (NP_WEAVE_WIDE: as float64 words)."""
    ctx.enqueue_function[npk_kernel[OP]](
        ImgF32Ptr(unsafe_from_address=a), ImgF32Ptr(unsafe_from_address=b), ImgF32Ptr(unsafe_from_address=x),
        ImgF32Ptr(unsafe_from_address=y), ImgF32Ptr(unsafe_from_address=z), NpWords(unsafe_from_address=z), Int64(n),
        grid_dim=_grid(n), block_dim=IMG_TPB)


def ndi_words_there(ctx: DeviceContext, x: FnArray, lent: Bool) raises -> DeviceBuffer[DType.float32]:
    """An array's float32 words on `ctx`'s device, two a number for a complex one: the lent words themselves, or the one
    upload of the caller's (cast as the real filters cast them). Waits for an upload."""
    var n = x.count() * (2 if ndi_is_complex(x) else 1)
    if lent:
        return lent_words[DType.float32](ctx, x.address, n, True)
    var held = _pair_words(x) if ndi_is_complex(x) else fn_as_f32(x)
    var made = transfer_upload_ptr[DType.float32](ctx, _F32P(unsafe_from_address=held.address), n, max(n, 1))
    _ = len(held.held)  # read through its address above
    return made^


def ndi_taps_kernel(w: ImgF32Ptr, dst: ImgF32Ptr, flags: MutPointer[Int32, MutAnyOrigin], m: Int64, step: Int32, at: Int32,
                    backwards: Int32, negated: Int32):
    """One weight a thread, in the order a pass reads them (`backwards`: a convolution's), part `at` of `step`; then at dst[m]
    the place of the first given. A flag is set where the weights are not their own mirror image (0), nor its negative (1)."""
    var u = _gid()
    var count = Int(m)
    if u > count:
        return
    if u == count:
        dst.unsafe_store(u, Float32(count - 1) if backwards != 0 else Float32(0))
        return
    var s = count - 1 - u if backwards != 0 else u
    var v = w.unsafe_load(Int(step) * s + Int(at))
    var other = w.unsafe_load(Int(step) * (count - 1 - s) + Int(at))
    if negated != 0:
        v = -v
        other = -other
    dst.unsafe_store(u, v)
    if s != count - 1 - s and v != other:
        flags.unsafe_store(0, Int32(1))
    if v != -other:
        flags.unsafe_store(1, Int32(1))


struct NdiTaps(Movable):
    """A filter's weights on the device, in the order its pass reads them (`ndi_taps_kernel`): one part, or a complex one's
    two. `kinds`: for a filter along one axis, the pass each part takes (image/ndi_program.mojo `weighted_line`'s rule), which
    is all that comes home of them: two flags."""
    var parts: List[DeviceBuffer[DType.float32]]
    var kinds: List[Int]

    def __init__(out self, ctx: DeviceContext, given: FnArray, lent: Bool, line: Bool, backwards: Bool, conjugate: Bool) raises:
        """`given`: at least one weight."""
        self.parts = List[DeviceBuffer[DType.float32]]()
        self.kinds = List[Int]()
        var m = given.count()
        var step = 2 if ndi_is_complex(given) else 1
        var words = ndi_words_there(ctx, given, lent)
        for part in range(step):  # small-loop(the weights' one or two parts)
            var made = ctx.enqueue_create_buffer[DType.float32](m + 1)
            var flags = ctx.enqueue_create_buffer[DType.int32](2)
            ctx.enqueue_memset(flags, Int32(0))
            ctx.enqueue_function[ndi_taps_kernel](
                words.unsafe_ptr(), made.unsafe_ptr(), flags.unsafe_ptr(), Int64(m), Int32(step), Int32(part),
                Int32(1) if backwards else Int32(0), Int32(1) if conjugate and part == 1 else Int32(0), grid_dim=_grid(m + 1),
                block_dim=IMG_TPB)
            var kind = NDI_LINE_TAPS
            if line:
                var found = transfer_download_list[DType.int32](ctx, flags, 2)
                if m % 2 == 1:
                    kind = NDI_LINE_EVEN if found[0] == 0 else (NDI_LINE_ODD if found[1] == 0 else NDI_LINE_TAPS)
            else:
                ctx.synchronize()
            self.kinds.append(kind)
            self.parts.append(made^)
            _ = flags^  # written by the launch above
        _ = words^

    def address(self, part: Int) -> Int:
        return Int(self.parts[part].unsafe_ptr())


def ndi_weave[DEVICE: Bool](re: List[Float32], im: List[Float32], n: Int, wide: Bool, dst: Int) raises:
    """The n numbers re + i im at dst as complex64, or (wide) complex128."""
    if n == 0:
        return
    if wide:
        np_run[NP_WEAVE_WIDE, DEVICE](n, re, im, List[Float32](), List[Float32](), dst)
    else:
        np_run[NP_WEAVE, DEVICE](n, re, im, List[Float32](), List[Float32](), dst)


struct NdiOwnRequest(Movable):
    """A copy of a request's words, for a call on one part."""
    var addresses: List[Int]
    var ints: List[Int]
    var floats: List[Float64]

    def __init__(out self, r: NdiRequest):
        self.addresses = List[Int]()
        self.ints = List[Int]()
        self.floats = List[Float64]()
        for k in range(10):  # small-loop(the request's address words)
            self.addresses.append(r.a[unsafe_offset=k])
        for k in range(64):  # small-loop(the request's int words)
            self.ints.append(r.q[unsafe_offset=k])
        for k in range(4):  # small-loop(the request's float words)
            self.floats.append(r.f[unsafe_offset=k])

    def array(mut self, slot: Int, address: Int, dtype: Int):
        """Array `slot` read from `address` as `dtype`, its shape as given."""
        self.addresses[slot] = address
        self.ints[NDI_Q_ARRAY * slot + 9] = dtype

    def request(self) -> NdiRequest:
        return NdiRequest(Int(self.addresses.unsafe_ptr()), Int(self.ints.unsafe_ptr()), Int(self.floats.unsafe_ptr()))

    def keep(self):
        """Named after the last use of `request`."""
        pass

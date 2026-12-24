# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMPLEX ARRAYS IN ndimage (lane w797, 2026-12-23): the window filters, shift and rotate are linear, so scipy 1.18.1 runs
the real function on the real and on the imaginary part (ndimage/_filters.py `_complex_via_real_components`,
_interpolation.py). image/ndi_entry.mojo and ndi_move_entry.mojo do the same with the real passes of their column, and this
file holds what is around them: the parts taken apart, the request of a part, the sums, and the answer's pairs.

Those are loops over the elements on the host's cores, on every column; a GPU library reports them (`ndi_parts_notice`).
The arithmetic is float32, flushed, one operation an element in one order, so the bits are the same on each. No state."""
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FnArray, FnResult, fn_as_f32
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from image.ndi_admit import NDI_Q_ARRAY, NdiRequest

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]

#: elements of one task of the loops below
comptime NDI_PART_CHUNK = 65536


def ndi_is_complex(x: FnArray) -> Bool:
    return x.dtype == FN_C64 or x.dtype == FN_C128


@always_inline
def _at(words: List[Float32]) -> _F32P:
    return _F32P(unsafe_from_address=Int(words.unsafe_ptr()))


@always_inline
def _tasks(n: Int) -> Int:
    return (n + NDI_PART_CHUNK - 1) // NDI_PART_CHUNK


struct NdiParts(Movable):
    """An array's float32 real parts and imaginary parts (`im` empty for a real one)."""
    var re: List[Float32]
    var im: List[Float32]

    def __init__(out self, x: FnArray) raises:
        var n = x.count()
        var complex = ndi_is_complex(x)
        self.re = List[Float32](length=max(n, 1), fill=Float32(0))
        self.im = List[Float32](length=max(n, 1) if complex else 0, fill=Float32(0))
        if n == 0:
            return
        var re = _at(self.re)
        if not complex:
            var held = fn_as_f32(x)
            var src = _F32P(unsafe_from_address=held.address)

            def copy(t: Int) {imm re, imm src, imm n}:
                for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
                    re.unsafe_store(i, src.unsafe_load(i))

            host_parallelize(copy, _tasks(n), n)
            _ = len(held.held)
            return
        var im = _at(self.im)
        var address = x.address
        if x.dtype == FN_C64:

            def apart(t: Int) {imm re, imm im, imm address, imm n}:
                var src = _F32P(unsafe_from_address=address)
                for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
                    re.unsafe_store(i, src.unsafe_load(2 * i))
                    im.unsafe_store(i, src.unsafe_load(2 * i + 1))

            host_parallelize(apart, _tasks(n), 2 * n)
            return

        def narrowed(t: Int) {imm re, imm im, imm address, imm n}:
            var src = _F64P(unsafe_from_address=address)
            for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
                re.unsafe_store(i, Float32(src.unsafe_load(2 * i)))
                im.unsafe_store(i, Float32(src.unsafe_load(2 * i + 1)))

        host_parallelize(narrowed, _tasks(n), 2 * n)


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
            self.addresses.append(r.a[k])
        for k in range(64):  # small-loop(the request's int words)
            self.ints.append(r.q[k])
        for k in range(4):  # small-loop(the request's float words)
            self.floats.append(r.f[k])

    def array(mut self, slot: Int, address: Int, dtype: Int):
        """Array `slot` read from `address` as `dtype`, its shape as given."""
        self.addresses[slot] = address
        self.ints[NDI_Q_ARRAY * slot + 9] = dtype

    def request(self) -> NdiRequest:
        return NdiRequest(Int(self.addresses.unsafe_ptr()), Int(self.ints.unsafe_ptr()), Int(self.floats.unsafe_ptr()))

    def keep(self):
        """Named after the last use of `request`."""
        pass


def ndi_add(sum: List[Float32], more: List[Float32], n: Int, less: Bool):
    """sum += more, or (less) sum -= more."""
    var to = _at(sum)
    var src = _at(more)

    def part(t: Int) {imm to, imm src, imm n, imm less}:
        for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
            var v = src.unsafe_load(i)
            to.unsafe_store(i, ftz(to.unsafe_load(i) - v) if less else ftz(to.unsafe_load(i) + v))

    host_parallelize(part, _tasks(n), n)
    _ = len(sum)  # read through their pointers by the tasks above
    _ = len(more)


def ndi_add_square(re: List[Float32], im: List[Float32], x: List[Float32], y: List[Float32], n: Int):
    """re + i im += (x + i y)^2."""
    var rp = _at(re)
    var ip = _at(im)
    var xp = _at(x)
    var yp = _at(y)

    def part(t: Int) {imm rp, imm ip, imm xp, imm yp, imm n}:
        for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
            var a = xp.unsafe_load(i)
            var b = yp.unsafe_load(i)
            rp.unsafe_store(i, ftz(identical_mul_add(-b, b, ftz(identical_mul_add(a, a, rp.unsafe_load(i))))))
            ip.unsafe_store(i, ftz(identical_mul_add(ftz(identical_mul(Float32(2), a)), b, ip.unsafe_load(i))))

    host_parallelize(part, _tasks(n), 4 * n)
    _ = len(re)  # read through their pointers by the tasks above
    _ = len(im)
    _ = len(x)
    _ = len(y)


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


def ndi_complex_root(re: List[Float32], im: List[Float32], n: Int):
    """re + i im becomes its principal square root."""
    var rp = _at(re)
    var ip = _at(im)

    def part(t: Int) {imm rp, imm ip, imm n}:
        for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
            var z = ndi_root_of(rp.unsafe_load(i), ip.unsafe_load(i))
            rp.unsafe_store(i, z[0])
            ip.unsafe_store(i, z[1])

    host_parallelize(part, _tasks(n), 16 * n)
    _ = len(re)  # read through their pointers by the tasks above
    _ = len(im)


def ndi_weave(re: List[Float32], im: List[Float32], n: Int, wide: Bool, dst: Int):
    """The n numbers re + i im at dst as complex64, or (wide) complex128: the float32 words widened."""
    var rp = _at(re)
    var ip = _at(im)

    def part(t: Int) {imm rp, imm ip, imm n, imm wide, imm dst}:
        var narrow = _F32P(unsafe_from_address=dst)
        var broad = _F64P(unsafe_from_address=dst)
        for i in range(t * NDI_PART_CHUNK, min((t + 1) * NDI_PART_CHUNK, n)):  # parallel: this task's elements
            if wide:
                broad.unsafe_store(2 * i, Float64(rp.unsafe_load(i)))
                broad.unsafe_store(2 * i + 1, Float64(ip.unsafe_load(i)))
            else:
                narrow.unsafe_store(2 * i, rp.unsafe_load(i))
                narrow.unsafe_store(2 * i + 1, ip.unsafe_load(i))

    host_parallelize(part, _tasks(n), 2 * n)
    _ = len(re)  # read through their pointers by the tasks above
    _ = len(im)


def ndi_parts_notice(mut result: FnResult):
    """core/host_ran.mojo's notice that a complex call's parts are taken apart and joined on the CPU."""
    comptime if HOST_RAN_REPORTS:
        result.notice(MEMBER_NOTICE_CATEGORY_USER,
                      host_ran_text(String("ndimage"), String("the real and imaginary parts of a complex array"),
                                    String("the filters' kernels take real arrays")))

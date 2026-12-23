# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMPLEX MATRICES ON THE KIT (lane w746, 2026-12-23): what the matrix functions (decomposition/matfun_run.mojo) and the
matrix equations (decomposition/mateq_run.mojo) share around their triangular recurrences: the complex Schur form of one
real matrix as real and imaginary parts, a complex product as the kit's real products (x_decomp/linalg_ops_kit_run.mojo:
the same words on every column), and the fields of the answers.

CARE: once per matrix or per product; a complex matrix's parts and pairs are laid out on the call's column (lane w778), and
the host's loops over elements are the CPU library's. An imaginary part that is absent (`im` below 0, or no words) costs no product. No state."""
from std.memory import unsafe_memcpy
from core.fn_entry_kit import FnResult, FN_C64, FN_F32
from core.host_parallel import host_parallelize
from core.result_array import result_shaped
from core.result_store import ResultArray
from decomposition.eig_general_run import GeRun, ge_run_device, ge_run_host
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import LINALG_FN_RESULTS, _kit
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_SCALE, OP_SUB

comptime MxIntPtr = MutPointer[Int, MutUntrackedOrigin]
comptime MxF32Ptr = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def mx_at(words: List[Float32]) -> MxF32Ptr:
    """The words of a list the caller names again after the last use of the pointer."""
    return MxF32Ptr(unsafe_from_address=Int(words.unsafe_ptr()))


@fieldwise_init
struct KitPair(Copyable, Movable):
    """A complex matrix as two kit matrices; `im` -1: real."""
    var re: Int
    var im: Int


def mx_parts(a: MxIntPtr, address: Int, rows: Int, cols: Int) raises -> Planar:
    """The rows x cols complex64 matrix at `address`, its parts apart: on a GPU library the pairs' cells x 2 matrix turned
    by the kit, its two rows then copied out."""
    var p = Planar(rows, cols, True)
    var cells = rows * cols
    var kit = _kit(a)
    if kit.resident and cells > 0:
        try:
            var turned = kit.transpose(kit.borrow(address, cells, 2))
            var words = kit.ptr(turned)
            unsafe_memcpy(dest=mx_at(p.re), src=words, count=cells)
            unsafe_memcpy(dest=mx_at(p.im), src=words + cells, count=cells)
        finally:
            kit.close()
        return p^
    var src = MxF32Ptr(unsafe_from_address=address)
    var re = mx_at(p.re)
    var im = mx_at(p.im)

    def row(r: Int) {imm src, imm re, imm im, imm cols}:
        for t in range(r * cols, (r + 1) * cols):  # parallel: this task's row
            re.unsafe_store(t, src.unsafe_load(2 * t))
            im.unsafe_store(t, src.unsafe_load(2 * t + 1))

    host_parallelize(row, rows, 2 * rows * cols)
    return p^


def mx_pairs(a: MxIntPtr, p: Planar, dst: MxF32Ptr) raises:
    """p as complex64 words at dst (an absent imaginary part: zeros): on a GPU library its two parts set side by side as
    columns by the kit."""
    var cells = p.rows * p.cols
    var kit = _kit(a)
    if kit.resident and cells > 0:
        try:
            var first = kit.borrow(Int(p.re.unsafe_ptr()), cells, 1)
            var second = kit.borrow(Int(p.im.unsafe_ptr()), cells, 1) if p.is_complex() else kit.zeros(cells, 1)
            var both = kit.hstack2(first, second)
            unsafe_memcpy(dest=dst, src=kit.ptr(both), count=2 * cells)
            _ = len(p.re)  # lent to the kit above
        finally:
            kit.close()
        return
    var re = mx_at(p.re)
    var im = mx_at(p.im)
    var has = p.is_complex()
    var cols = p.cols

    def row(r: Int) {imm dst, imm re, imm im, imm has, imm cols}:
        for t in range(r * cols, (r + 1) * cols):  # parallel: this task's row
            dst.unsafe_store(2 * t, re.unsafe_load(t))
            dst.unsafe_store(2 * t + 1, im.unsafe_load(t) if has else Float32(0.0))

    host_parallelize(row, p.rows, 2 * p.rows * cols)


def mx_schur[DEVICE: Bool](src: Int, n: Int, mut t: Planar, mut z: Planar) raises:
    """A = Z T Z^H, T upper triangular, of the finite real n x n matrix at `src` (linalg.schur's own run,
    decomposition/eig_general_run.mojo, with output='complex')."""
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = src
    run.schur = True
    run.wantt = True
    run.wantz = True
    run.complex = True
    t = Planar(n, n, True)
    z = Planar(n, n, True)
    run.parts.append(t.re.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    run.parts.append(t.im.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    run.parts.append(z.re.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    run.parts.append(z.im.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var fields = FnResult(List[String](), List[Int]())  # the parts are written where they belong
    comptime if DEVICE:
        ge_run_device(run, fields)
    else:
        ge_run_host(run, fields)
    _ = len(t.re)  # written through their addresses above
    _ = len(z.re)


#: The words a scan for a nonzero one reads on the host first: a part that is not zero shows one within a few words
comptime MX_LOOK = 256


def mx_any(mut kit: LinKit, im: Int, words: List[Float32]) raises -> Bool:
    """Whether a word of the kit matrix `im`, lent from `words`, is not zero (finite words): the first one ends the scan;
    past MX_LOOK zeros a GPU library asks the kit for the largest magnitude."""
    var look = min(len(words), MX_LOOK) if kit.resident else len(words)
    for i in range(look):  # small-loop(ends at the first word that is not zero)
        if words[i] != Float32(0.0):
            return True
    if look == len(words):
        return False
    return kit.max_word(kit.ew(OP_ABS, im)) != Float32(0.0)


def mx_lend(mut kit: LinKit, p: Planar, keep_im: Bool = True) raises -> KitPair:
    """p on the kit, read in place (the caller names p after the kit's last read); an imaginary part of zeros is left out."""
    var im = -1
    if keep_im and p.is_complex():
        im = kit.borrow(Int(p.im.unsafe_ptr()), p.rows, p.cols)
        if not mx_any(kit, im, p.im):
            im = -1
    return KitPair(kit.borrow(Int(p.re.unsafe_ptr()), p.rows, p.cols), im)


def mx_mul(mut kit: LinKit, x: KitPair, y: KitPair, hx: Bool = False, hy: Bool = False,
           want_im: Bool = True) raises -> KitPair:
    """x @ y, each conjugate-transposed first when its flag says so; want_im False: only the real part is made."""
    var re = kit.mm(x.re, y.re, ta=hx, tb=hy)
    if x.im >= 0 and y.im >= 0:
        # (a + i s b)(c + i u d) = a c - s u b d + i (u a d + s b c), s = -1 (u = -1) for a conjugate
        var cross = kit.mm(x.im, y.im, ta=hx, tb=hy)
        re = kit.ew(OP_SUB if hx == hy else OP_ADD, re, cross)
    if not want_im or (x.im < 0 and y.im < 0):
        return KitPair(re, -1)
    var im = -1
    if y.im >= 0:
        im = kit.mm(x.re, y.im, ta=hx, tb=hy)
        if hy:
            im = kit.ew(OP_SCALE, im, scalar=-1.0)
    if x.im >= 0:
        var other = kit.mm(x.im, y.re, ta=hx, tb=hy)
        if im < 0:
            im = kit.ew(OP_SCALE, other, scalar=-1.0) if hx else other
        else:
            im = kit.ew(OP_SUB if hx else OP_ADD, im, other)
    return KitPair(re, im)


def mx_take(mut kit: LinKit, x: KitPair) raises -> Planar:
    """x's words on the host (one copy of each part)."""
    var rows = kit.r(x.re)
    var cols = kit.c(x.re)
    var p = Planar(rows, cols, x.im >= 0)
    if rows * cols > 0:
        unsafe_memcpy(dest=mx_at(p.re), src=kit.ptr(x.re), count=rows * cols)
        if x.im >= 0:
            unsafe_memcpy(dest=mx_at(p.im), src=kit.ptr(x.im), count=rows * cols)
    return p^


def mx_back(mut kit: LinKit, z: Planar, u: Planar, want_im: Bool) raises -> Planar:
    """Z U Z^H; want_im False: its real part alone."""
    var zk = mx_lend(kit, z)
    var uk = mx_lend(kit, u)
    var half = mx_mul(kit, zk, uk)
    var whole = mx_mul(kit, half, zk, hy=True, want_im=want_im)
    return mx_take(kit, whole)


def mx_field(a: MxIntPtr, var name: String, batch: List[Int], rows: Int, cols: Int, parts: List[Planar]) raises:
    """The RESULT field `name`, (batch ..., rows, cols), of the stack's answers: complex64 when one of them is complex,
    else float32. One copy of each word, a matrix's rows over the host's cores."""
    var complex = False
    for k in range(len(parts)):  # small-loop(the stack's answers: one flag each)
        if parts[k].is_complex():
            complex = True
    var cells = rows * cols
    var width = 2 if complex else 1
    var data = List[UInt8](unsafe_uninit_length=max(len(parts) * cells * width * 4, 8))
    var dst = MxF32Ptr(unsafe_from_address=Int(data.unsafe_ptr()))
    if cells > 0:
        for k in range(len(parts)):  # driver-loop: over the stack's answers
            var at = dst + k * cells * width
            if complex:
                mx_pairs(a, parts[k], at)
            else:
                unsafe_memcpy(dest=at, src=mx_at(parts[k].re), count=cells)
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_RESULTS])[].append(
        result_shaped(name^, FN_C64 if complex else FN_F32, shape, data^))

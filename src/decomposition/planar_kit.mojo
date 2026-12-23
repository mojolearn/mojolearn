# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""COMPLEX MATRICES ON THE KIT (lane w746, 2026-12-23): what the matrix functions (decomposition/matfun_run.mojo) and the
matrix equations (decomposition/mateq_run.mojo) share around their triangular recurrences: the complex Schur form of one
real matrix as real and imaginary parts, a complex product as the kit's real products (x_decomp/linalg_ops_kit_run.mojo:
the same words on every column), and the fields of the answers.

CARE: once per matrix or per product; every loop over elements is a data move over the host's cores. An imaginary part
that is absent (`im` below 0, or no words) costs no product. No state."""
from std.memory import unsafe_memcpy
from core.fn_entry_kit import FnResult, FN_C64, FN_F32
from core.host_parallel import host_parallelize
from core.result_array import result_shaped
from core.result_store import ResultArray
from decomposition.eig_general_run import GeRun, ge_run_device, ge_run_host
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import LINALG_FN_RESULTS
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_SCALE, OP_SUB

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


def mx_parts(address: Int, rows: Int, cols: Int) -> Planar:
    """The rows x cols complex64 matrix at `address`, its parts apart."""
    var p = Planar(rows, cols, True)
    var src = MxF32Ptr(unsafe_from_address=address)
    var re = mx_at(p.re)
    var im = mx_at(p.im)

    def row(r: Int) {imm src, imm re, imm im, imm cols}:
        for t in range(r * cols, (r + 1) * cols):  # parallel: this task's row
            re.unsafe_store(t, src.unsafe_load(2 * t))
            im.unsafe_store(t, src.unsafe_load(2 * t + 1))

    host_parallelize(row, rows, 2 * rows * cols)
    return p^


def mx_pairs(p: Planar, dst: MxF32Ptr):
    """p as complex64 words at dst (an absent imaginary part: zeros)."""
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
    var names: List[String] = [String("T"), String("Z")]
    var dtypes: List[Int] = [FN_C64, FN_C64]
    var fields = FnResult(names^, dtypes^)
    comptime if DEVICE:
        ge_run_device(run, fields)
    else:
        ge_run_host(run, fields)
    t = mx_parts(Int(fields.fields[0].data.unsafe_ptr()), n, n)
    z = mx_parts(Int(fields.fields[1].data.unsafe_ptr()), n, n)
    _ = len(fields.fields)  # read through the addresses above


def mx_any(words: List[Float32]) -> Bool:
    """Whether a word is not zero; the first one ends the scan."""
    for i in range(len(words)):  # small-loop(ends at the first word that is not zero)
        if words[i] != Float32(0.0):
            return True
    return False


def mx_lend(mut kit: LinKit, p: Planar, keep_im: Bool = True) -> KitPair:
    """p on the kit, read in place (the caller names p after the kit's last read); an imaginary part of zeros is left out."""
    var im = -1
    if keep_im and p.is_complex() and mx_any(p.im):
        im = kit.borrow(Int(p.im.unsafe_ptr()), p.rows, p.cols)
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
                mx_pairs(parts[k], at)
            else:
                unsafe_memcpy(dest=at, src=mx_at(parts[k].re), count=cells)
    var shape = batch.copy()
    shape.append(rows)
    shape.append(cols)
    MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_RESULTS])[].append(
        result_shaped(name^, FN_C64 if complex else FN_F32, shape, data^))

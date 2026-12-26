# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN pieces of the native dense linear algebra functions (randomized_svd,
solve, lstsq, lu_factor, lu_solve; bindings/linalg_decomp_native.mojo is
UNPACK and PACK) over the typed kit (bindings/decomp_kit_run.mojo). Same
x_decomp operations, same words, same order: the bits do not move. Buffers
the door owns (admitted inputs, the public output Arrays the device factor
writes) arrive as addresses the door keeps alive. No Python (lane
entangled-decompkit, 2026-11-12).

solve and lu_solve keep a Python decision between two RUN pieces where the
public behaviour needs one (the singular-matrix warning before the solve,
and the right-hand side's admission, which depends on the factor's route)."""
from std.memory import unsafe_memcpy
from x_decomp.decomp_kit_run import (
    DKit, DK_ADD, DK_SUB, DK_SQ, DK_SELECT, DK_RECIP, DK_MUL, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS, DK_HAS_IDN_FLAGS,
)
from x_decomp.decomp_native_impl import decomp_piv_valid
from x_decomp.descriptor_schema import (
    XD_RANDOMIZED_SVD, XD_DEV_LU_SOLVE, XD_LU_GESV, XD_DEV_LU_FACTOR, XD_TSQR_R, XD_DEV_TSQR_R, XD_DEV_LU_GESV,
    XD_DEV_LU_FACTOR_IN, XD_DEV_LU_SOLVE_IN, XD_DEV_FROM_TRAIN, XD_DEV_TO_TRAIN, XD_DEV_FINITE, XD_DEV_LU_ANSWERS,
)


def ld_rsvd_run(kit: DKit, addresses: List[Int], params: List[Int]) raises:
    # The one compiled randomized_svd driver (x_decomp/randomized_svd_owner.mojo).
    _ = kit.xd(XD_RANDOMIZED_SVD, addresses, params, List[Float64]())


def ld_gesv_run(mut kit: DKit, a: Int, bm: Int) raises -> Tuple[Int, Int]:
    # gesv: one entry, the factor and pivots resident: (x, the singular diagonal number).
    var x = kit.copy_host(bm)
    var info = kit.zeros(1, 1)
    var addresses: List[Int] = [kit.at(a), kit.at(x), kit.at(info)]
    _ = kit.xd(XD_LU_GESV, addresses, [kit.nrows(a), kit.ncols(bm)], List[Float64]())
    kit.wrote_host(x)
    return (x, Int(kit.word(info)))


def ld_dev_gesv_run(mut kit: DKit, a: Int, bm: Int) raises -> Tuple[Int, Int]:
    """`ld_gesv_run` of device operands (lane vdf-linalg7): XD_DEV_LU_GESV reads A and B from their pool ids and
    writes X into a new one (`DevExec.lu_gesv`'s launches on device copies of the same words); only info (one word)
    comes to the host. (x, the singular diagonal number)."""
    var n = kit.nrows(a)
    var nrhs = kit.ncols(bm)
    var x = kit.device_output(n, nrhs)
    var info = kit.zeros(1, 1)
    var addresses: List[Int] = [kit.at(info)]
    _ = kit.xd(XD_DEV_LU_GESV, addresses, [kit.device(a), kit.device(bm), kit.matrices[x].device, n, nrhs],
               List[Float64]())
    return (x, Int(kit.word(info)))


def ld_dev_lu_pair_run(mut kit: DKit, a: Int, bm: Int, refine: Bool) raises -> Tuple[Int, Int, Int, Int]:
    """solve's resident LU pair route (`_lu_factor_resident`, then `_lu_solve_resident`) of device operands (lane
    vdf-linalg7): the factor reads A where the door adopted it (XD_DEV_LU_FACTOR_IN: nothing goes up, only info
    comes down) and the solve reads B and writes X on pool ids (XD_DEV_LU_SOLVE_IN). The same launches on the same
    words as the host operand's XD_DEV_LU_FACTOR / XD_DEV_LU_SOLVE. Returns (x, singular, the LU id, the pivots id):
    x is -1 when the factor is singular (the door then warns and solves on the factor as the host route does)."""
    var n = kit.nrows(a)
    var nrhs = kit.ncols(bm)
    var buffers = ld_device_buffers(kit, n)
    var info = kit.zeros(1, 1)
    var da = kit.device(a)
    var addresses: List[Int] = [kit.at(info)]
    _ = kit.xd(XD_DEV_LU_FACTOR_IN, addresses, [da, buffers[1], buffers[2], n], List[Float64]())
    var singular = Int(kit.word(info))
    if singular != 0:
        return (-1, singular, buffers[1], buffers[2])
    var x = kit.device_output(n, nrhs)
    _ = kit.xd(XD_DEV_LU_SOLVE_IN, List[Int](), [buffers[1], buffers[2], da, kit.device(bm), kit.matrices[x].device,
               n, nrhs, 1 if refine else 0], List[Float64]())
    return (x, 0, buffers[1], buffers[2])


def ld_dev_lu_factor_train_run(mut kit: DKit, a_handle: Int, da: Int, dlu: Int, dp: Int, n: Int) raises -> Int:
    """`lu_factor` of a device operand on the resident pair route (lane vdf-tail-b): training handle `a_handle`'s
    n x n words copied device to device into the pair's own pool id `da` (XD_DEV_FROM_TRAIN), tested finite there
    (XD_DEV_FINITE, refused in the host admission's words), then XD_DEV_LU_FACTOR_IN into `dlu` / `dp`: the host
    operand's XD_DEV_LU_FACTOR on the same words, with nothing going up and only info (one word) coming down.
    Returns the singular diagonal number (0: regular)."""
    var cells = n * n
    _ = kit.xd(XD_DEV_FROM_TRAIN, List[Int](), [a_handle, da, cells], List[Float64]())
    if kit.xd(XD_DEV_FINITE, List[Int](), [da, cells], List[Float64]()) != 0:
        raise Error("a: input must be finite; NaN/inf are unsupported")
    var info = kit.zeros(1, 1)
    var addresses: List[Int] = [kit.at(info)]
    _ = kit.xd(XD_DEV_LU_FACTOR_IN, addresses, [da, dlu, dp, n], List[Float64]())
    return Int(kit.word(info))


def ld_dev_lu_solve_pair_run(mut kit: DKit, da: Int, dlu: Int, dp: Int, bm: Int, refine: Bool,
                             transposed: Bool = False) raises -> Int:
    """`lu_solve` of a device right-hand side on a resident pair (lane vdf-tail-b): XD_DEV_LU_SOLVE_IN reads the
    pair's LU, pivots and A (pool ids) and B (kit matrix bm, adopted) in place and writes X into a new pool matrix:
    the host operand's XD_DEV_LU_SOLVE on the same words. `transposed` (lane w910): A^T x = b, never refined. Returns x."""
    var n = kit.nrows(bm)
    var nrhs = kit.ncols(bm)
    var x = kit.device_output(n, nrhs)
    _ = kit.xd(XD_DEV_LU_SOLVE_IN, List[Int](), [dlu, dp, da, kit.device(bm), kit.matrices[x].device, n, nrhs,
               2 if transposed else (1 if refine else 0)], List[Float64]())
    return x


def ld_pool_to_train(kit: DKit, id: Int, handle: Int, words: Int) raises:
    """PACK pool id `id`'s first `words` 4-byte words into training handle `handle` (one device copy; an int32 array
    is the same words)."""
    _ = kit.xd(XD_DEV_TO_TRAIN, List[Int](), [id, handle, words], List[Float64]())


def ld_train_pivots_down(mut kit: DKit, handle: Int, n: Int) raises -> Int:
    """The n int32 pivots of training handle `handle` in a kit int store (its index): one device copy into a pool id
    this kit owns, then n words down. The kit's own solve (`ld_lu_solve_run`) reads its pivots on the host, as for a
    host pair."""
    var id = kit.dev_alloc(n)
    kit.allocations.append(id)
    _ = kit.xd(XD_DEV_FROM_TRAIN, List[Int](), [handle, id, n], List[Float64]())
    var store = kit.istore(n)
    kit.dev_download(id, kit.iaddr(store), n)
    return store


def ld_pivots_to_train(mut kit: DKit, store: Int, handle: Int, n: Int) raises:
    """PACK the n int32 pivots of kit int store `store` (the kit's own host factor) into training handle `handle`: the
    words go into a kit matrix of n words and up once (`to_train`), bit for bit."""
    var m = kit.zeros(n, 1)
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.at(m)),
                  src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(store)), count=n)
    kit.to_train(m, handle)


def ld_dev_lu_factor_run(kit: DKit, a_address: Int, lu_address: Int, piv_address: Int, info_address: Int,
                         da: Int, dlu: Int, dp: Int, n: Int) raises -> Int:
    # `_lu_factor_resident`: A up once, the factor on the device, LU and piv
    # down into the door's Arrays; < 0 when A is not finite.
    var addresses: List[Int] = [a_address, lu_address, piv_address, info_address]
    return kit.xd(XD_DEV_LU_FACTOR, addresses, [da, dlu, dp, n], List[Float64]())


def ld_dev_lu_answers_run(kit: DKit, addresses: List[Int], dlu: Int, dp: Int, n: Int, permute: Bool, want: Int,
                          there: Bool = False) raises -> Int:
    # linalg.lu of one square matrix on the device (lane w778): addresses a, l, u, p (device memory with `there`: lane
    # w910); < 0 when a is not finite.
    return kit.xd(XD_DEV_LU_ANSWERS, addresses, [dlu, dp, n, (1 if permute else 0) | (2 if there else 0), want],
                  List[Float64]())


def ld_device_buffers(mut kit: DKit, n: Int) raises -> Tuple[Int, Int, Int]:
    # The device A, LU and piv of solve's resident factor (the kit's own
    # buffers, returned to the pool when the kit closes).
    var da = kit.device_output(n, n)
    var dlu = kit.device_output(n, n)
    var dp = kit.device_output(n, 1)
    return (kit.matrices[da].device, kit.matrices[dlu].device, kit.matrices[dp].device)


def ld_resident_solve_run(kit: DKit, b_address: Int, out_address: Int, da: Int, dlu: Int, dp: Int, n: Int,
                          nrhs: Int, refine: Bool) raises:
    # `_lu_solve_resident`: B up, the solve on the device factor, X down.
    var addresses: List[Int] = [b_address, out_address]
    _ = kit.xd(XD_DEV_LU_SOLVE, addresses, [dlu, dp, da, n, nrhs, 1 if refine else 0], List[Float64]())


def ld_lu_solve_run(mut kit: DKit, l: Int, piv_address: Int, bm: Int, trans: Int, qfix_a: Int) raises -> Int:
    # `_Kit.lu_solve(lu, piv, B, trans)`, then LU_QFIX's one refinement step
    # x += LU^-1 (B - A x) when `qfix_a` (the float32 A) is given.
    var x = kit.lu_solve_addr(l, piv_address, bm, trans)
    if qfix_a >= 0:
        var residual = kit.lu_resid(qfix_a, x, bm)
        var step = kit.lu_solve_addr(l, piv_address, residual, 0)
        x = kit.ew(DK_ADD, x, step)
    return x


def ld_cut(mut kit: DKit, s: Int, rcond: Float64) raises -> Float64:
    # `_f32(k.word(S, 0) * rcond)`
    return Float64(Float32(kit.word(s, 0) * rcond))


def ld_pseudo_solve(mut kit: DKit, u: Int, s: Int, vt: Int, rhs: Int, cut: Float64) raises -> Int:
    # Vt^T ((U^T B) * (1 / S kept)^T): the values at or below cut dropped.
    var zero = kit.zeros(1, 1)
    var kept = kit.ew(DK_SELECT, s, s, zero, cut)
    var inverse = kit.ew(DK_RECIP, kept)
    var utb = kit.mm(u, rhs, ta=True)
    var inverse_t = kit.transpose(inverse)
    var scaled = kit.ew(DK_MUL, utb, inverse_t)
    return kit.mm(vt, scaled, ta=True)


struct LstsqOut(Copyable, Movable):
    """lstsq's (solution, residues (-1: empty), rank, singular values)."""
    var x: Int
    var resid: Int
    var rank: Int
    var s: Int

    def __init__(out self, x: Int, resid: Int, rank: Int, s: Int):
        self.x = x
        self.resid = resid
        self.rank = rank
        self.s = s


comptime LINALG_TS_MAX_N = 512


def ld_lstsq_run(mut kit: DKit, a: Int, bm: Int, rcond: Float64) raises -> LstsqOut:
    """lstsq after admission: `_tsqr_lstsq_core` (the blocked TSQR of [a | b],
    the SVD of its small R) when the shape allows it, else the QR +
    one-sided Jacobi SVD of a."""
    var m = kit.nrows(a)
    var nn = kit.ncols(a)
    var nrhs = kit.ncols(bm)
    if nn >= 1 and nrhs >= 1 and nn + nrhs <= LINALG_TS_MAX_N and m >= nn + nrhs:
        var n = nn + nrhs
        var ra: Int
        if not kit._has_host(a) and not kit._has_host(bm) and kit.matrices[a].device >= 0 and kit.matrices[bm].device >= 0:
            # lane vdf-linalg7: device operands (adopted training arrays): the same TSQR of [a | b] on their pool ids
            # (XD_DEV_TSQR_R packs them on the device where the host route uploads them), R written into a pool id
            # (the NaN refusal is a device scan) and kept there as a device matrix: the slices below are device
            # moves (copies: the same words) and the small SVD reads R in place, so R never crosses the host.
            ra = kit.device_output(n, n)
            _ = kit.xd(XD_DEV_TSQR_R, [0], [kit.matrices[a].device, m, nn, 0, kit.matrices[ra].device,
                       kit.matrices[bm].device, nrhs], List[Float64]())
        else:
            ra = kit.zeros(n, n)
            var addresses: List[Int] = [kit.at(a), kit.at(bm), kit.at(ra)]
            _ = kit.xd(XD_TSQR_R, addresses, [m, nn, nrhs, 0], List[Float64]())
            kit.wrote_host(ra)
        var top = kit.rows_of(ra, 0, nn)
        var r = kit.cols_of(top, 0, nn)
        var c = kit.cols_of(top, nn, n)
        # (lane w695) the SVD's own rank tolerance no higher than this solve's cut (`svd_tall`'s note): every singular
        # value the solve keeps has its U column from the factorization, not the completion
        var usv = kit.svd_tall(r, min(Float64(0.00000095367431640625), rcond))
        var cut = ld_cut(kit, usv[1], rcond)
        var rank = kit.count_gt(usv[1], cut)
        var x = ld_pseudo_solve(kit, usv[0], usv[1], usv[2], c, cut)
        var resid = -1
        if rank == nn and m > nn:
            var tail = kit.rows_of(ra, nn, n)
            var last = kit.cols_of(tail, nn, n)
            var squares = kit.ew(DK_SQ, last)
            resid = kit.colsum(squares)
        return LstsqOut(x, resid, rank, usv[1])
    var r = min(m, nn)
    var usv = kit.thin_svd(a, r, True)
    var cut = ld_cut(kit, usv[1], rcond) if r > 0 else Float64(0.0)
    var rank = kit.count_gt(usv[1], cut)
    var x = ld_pseudo_solve(kit, usv[0], usv[1], usv[2], bm, cut)
    var resid = -1
    if rank == nn and m > nn:
        var fitted = kit.mm(a, x)
        var diff = kit.ew(DK_SUB, bm, fitted)
        var squares = kit.ew(DK_SQ, diff)
        resid = kit.colsum(squares)
    return LstsqOut(x, resid, rank, usv[1])


# ---------------------------------------------------------------- TrainDeviceArray operands (lane vdf-linalg7 / vdf-tail-b)
# The RUN sequences of bindings/linalg_decomp_dev_door.mojo, moved here unchanged by lane typed-core-L1 (wave 6
# FW-MISC): the door is UNPACK (admit the device arrays, read the options), one of these calls with the GIL released,
# then PACK (the warning, new TrainDeviceArrays through `DKit.to_train`). Same operations, same order, same words.


def ld_dev_pair_route(mut kit: DKit) raises -> Bool:
    """The resident LU pair route (`_lu_factor_resident` + `_lu_solve_resident`): LU_FAST_RESIDENT (S_FLAGS bit 4 with
    QFIX_FLAGS bit 4) or IDN_LU_RESIDENT_PAIR (S_FLAGS bit 8). Route words read once per kit."""
    var sf = kit.flags(DK_HAS_S_FLAGS)
    var qf = kit.flags(DK_HAS_QFIX_FLAGS)
    return ((sf & 4) != 0 and (qf & 4) != 0) or (sf & 8) != 0


def ld_dev_qfix_route(mut kit: DKit) raises -> Bool:
    """LU_QFIX: the kit's own solve refines once on the float32 A (QFIX_FLAGS bit 4)."""
    return (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0


def ld_dev_pair_solve_route(mut kit: DKit) raises -> Bool:
    """lu_solve on lu_factor's resident pair: the image has a resident pair route (S_FLAGS bit 4 or 8)."""
    return (kit.flags(DK_HAS_S_FLAGS) & 12) != 0


def ld_dev_solve_run(mut kit: DKit, a_handle: Int, b_handle: Int, n: Int, nrhs: Int) raises -> Tuple[Int, Int, Int]:
    """`solve(a, b)` of device arrays after admission: (x, the singular diagonal number, the warning's stacklevel).
    A and B are adopted from their training handles (tested finite on the device), then gesv (IDN_FLAGS bit 2, the host
    route's first branch), else the resident LU pair (a singular factor: solved on the downloaded factor, no
    refinement, as the host route does after its warning), else the kit's factor and solve (LU_QFIX's refinement on
    the kit's A when the factor is regular)."""
    var am = kit.adopt(a_handle, n, n, "a")
    var bm = kit.adopt(b_handle, n, nrhs, "b")
    return ld_dev_solve_on(kit, am, bm)


def ld_dev_solve_on(mut kit: DKit, am: Int, bm: Int) raises -> Tuple[Int, Int, Int]:
    """`ld_dev_solve_run` of the kit's own device matrices A (n x n) and B (n x nrhs)."""
    var n = kit.nrows(am)
    var x = -1
    var singular = 0
    var idn = kit.flags(DK_HAS_IDN_FLAGS)
    var sf = kit.flags(DK_HAS_S_FLAGS)
    var qf = kit.flags(DK_HAS_QFIX_FLAGS)
    var stacklevel = 2
    if (idn & 2) != 0:
        # gesv (the host route's first branch): one operation, the factor and pivots resident
        var solved = ld_dev_gesv_run(kit, am, bm)
        x = solved[0]
        singular = solved[1]
    elif ((sf & 4) != 0 and (qf & 4) != 0) or (sf & 8) != 0:
        # `_lu_factor_resident` + `_lu_solve_resident` (LU_FAST_RESIDENT refines, IDN_LU_RESIDENT_PAIR not)
        var pair = ld_dev_lu_pair_run(kit, am, bm, (sf & 4) != 0)
        x = pair[0]
        singular = pair[1]
        stacklevel = 3
        if x < 0:
            # a singular factor: the host route warns, then solves on the downloaded factor (no refinement)
            var lu = kit.add(-1, n, n, pair[2])
            kit.matrices[lu].on_device = False
            var piv = kit.istore(n)
            kit.dev_download(pair[3], kit.iaddr(piv), n)
            x = ld_lu_solve_run(kit, lu, kit.iaddr(piv), bm, 0, -1)
    else:
        # the kit's factor and solve, LU_QFIX's refinement on the kit's A when the factor is regular
        var factor = kit.lu(am)
        singular = factor[2]
        var refine = singular == 0 and (qf & 4) != 0
        x = ld_lu_solve_run(kit, factor[0], kit.iaddr(factor[1]), bm, 0, am if refine else -1)
    return (x, singular, stacklevel)


def ld_dev_lstsq_run(mut kit: DKit, a_handle: Int, b_handle: Int, m: Int, nn: Int, nrhs: Int,
                     rcond: Float64) raises -> LstsqOut:
    """`lstsq(a, b, rcond)` of device arrays after admission: A and B adopted, then `ld_lstsq_run` (its TSQR on the
    pool ids)."""
    var am = kit.adopt(a_handle, m, nn, "a")
    var bm = kit.adopt(b_handle, m, nrhs, "b")
    return ld_lstsq_run(kit, am, bm, rcond)


def ld_dev_rsvd_run(mut kit: DKit, m_handle: Int, rows: Int, cols: Int, mut params: List[Int]) raises -> Tuple[Int, Int, Int]:
    """`randomized_svd(M, ...)` of a device array after admission: M adopted, U / S / Vt device outputs, their pool ids
    (and M's) in params[10..13] in place of the four addresses (unread), then the one driver. Returns (u, s, vt)."""
    var x = kit.adopt(m_handle, rows, cols, "M")
    return ld_dev_rsvd_on(kit, x, params)


def ld_dev_rsvd_on(mut kit: DKit, x: Int, mut params: List[Int]) raises -> Tuple[Int, Int, Int]:
    """`ld_dev_rsvd_run` of the kit's own device matrix M (lane w910)."""
    var rows = kit.nrows(x)
    var cols = kit.ncols(x)
    var kc = params[2]
    var u = kit.device_output(rows, kc)
    var s = kit.device_output(1, kc)
    var vt = kit.device_output(kc, cols)
    # the pool ids of M, U, S and Vt replace the four addresses (unread)
    params[10] = kit.device(x)
    params[11] = kit.matrices[u].device
    params[12] = kit.matrices[s].device
    params[13] = kit.matrices[vt].device
    ld_rsvd_run(kit, [0, 0, 0, 0], params)
    return (u, s, vt)


def ld_dev_lu_factor_pair_run(mut kit: DKit, a_handle: Int, da: Int, dlu: Int, dp: Int, n: Int, lu_handle: Int,
                              piv_handle: Int) raises -> Int:
    """`lu_factor(a)` of a device array on the resident pair route: the factor from the training handle into the
    pair's pool ids (`ld_dev_lu_factor_train_run`), then LU and the pivots into their new training handles (one device
    copy each). Returns the singular diagonal number (0: regular)."""
    var singular = ld_dev_lu_factor_train_run(kit, a_handle, da, dlu, dp, n)
    ld_pool_to_train(kit, dlu, lu_handle, n * n)
    ld_pool_to_train(kit, dp, piv_handle, n)
    return singular


def ld_dev_lu_factor_kit_run(mut kit: DKit, a_handle: Int, n: Int, lu_handle: Int,
                             piv_handle: Int) raises -> Tuple[Int, Int]:
    """`lu_factor(a)` of a device array on an image without the resident pair: the kit's own factor (its host step) on
    the adopted A, LU and the pivots into their training handles. Returns (info, the kit matrix of A the pair carries
    for LU_QFIX's refinement, -1 when the factor is singular or the image has no LU_QFIX)."""
    var qf = kit.flags(DK_HAS_QFIX_FLAGS)
    var am = kit.adopt(a_handle, n, n, "a")
    var factor = kit.lu(am)
    var info = factor[2]
    kit.to_train(factor[0], lu_handle)
    ld_pivots_to_train(kit, factor[1], piv_handle, n)
    var qfix = -1
    if info == 0 and (qf & 4) != 0:
        qfix = am
    return (info, qfix)


def ld_dev_lu_solve_on_pair_run(mut kit: DKit, b_handle: Int, n: Int, nrhs: Int, da: Int, dlu: Int,
                                dp: Int) raises -> Int:
    """`lu_solve` on lu_factor's resident pair: B adopted, then XD_DEV_LU_SOLVE_IN on the pair's LU, pivots and A
    (`ld_dev_lu_solve_pair_run`; LU_FAST_RESIDENT refines). Returns x."""
    var sf = kit.flags(DK_HAS_S_FLAGS)
    var bm = kit.adopt(b_handle, n, nrhs, "b")
    return ld_dev_lu_solve_pair_run(kit, da, dlu, dp, bm, (sf & 4) != 0)


def ld_dev_lu_solve_kit_run(mut kit: DKit, l_handle: Int, l_cols: Int, piv_handle: Int, b_handle: Int, n: Int,
                            nrhs: Int, trans: Int, qfix_handle: Int) raises -> Int:
    """`lu_solve` of device arrays on any other pair: the kit's own solve (the host operand's route). LU adopted, the
    pivots down (n words) and checked, then B adopted (and the pair's float32 A for LU_QFIX's refinement when
    `qfix_handle` >= 0) and `ld_lu_solve_run`. Returns x, or -1 when a pivot is outside [0, n) (the door refuses)."""
    var lm = kit.adopt(l_handle, n, l_cols, "lu")
    var store = ld_train_pivots_down(kit, piv_handle, n)
    if not decomp_piv_valid(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=kit.iaddr(store)), n):
        return -1
    var bm = kit.adopt(b_handle, n, nrhs, "b")
    var am = -1
    if qfix_handle >= 0:
        am = kit.adopt(qfix_handle, n, n, "a")
    return ld_lu_solve_run(kit, lm, kit.iaddr(store), bm, trans, am)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The solver and owner operations of the x_decomp kernel-call table
# (x_decomp/descriptor_schema.mojo XD_ALS_FIT .. XD_RANDOMIZED_SVD; lane
# pyout-decomp-linalg, 2026-11-11). Before, the native decomposition owners
# (bindings/{als,dict_learning,mcd,pls,linalg_decomp}_native.mojo) called
# these as Python entries of the binding module (`kit.entries[...]`): a boxed
# argument list per call, unpacked by the `*_py` doors of
# providers/python/x_decomp_{als,chi2,dictl,pls,rsvd_owner,s_linalg_fast,
# kit_device}_pyapi.mojo and x_decomp_api_pyapi.mojo. Each branch here is the
# body of that door on typed words: the same dimension checks (`_n` ->
# `xd_dim`), the same argument structs, the same typed entry. The second
# result of a door that returned a tuple goes to an int64 "out" word the
# caller owns; a float result to a float64 word. The caller releases the GIL
# around the call, as the doors did. No numeric change.
#
# This file holds the argument unpackers and the operations both images
# serve with the same body (generic over the image's executor);
# x_decomp/descriptor_owner_device.mojo and descriptor_owner_host.mojo hold
# the ones whose device and host bodies differ.
from x_decomp.cells import F32Ptr
from x_decomp.exec_trait import Exec
from x_decomp.pca_randomized import RDev
from x_decomp.api import topn_desc_run, gather_run, lu_gesv_run
from x_decomp.randomized_svd_owner import randomized_range_finder_run, randomized_svd_run
from x_decomp.als import AlsArgs
from x_decomp.als_cells import ALS_RAISED, ALS_RATED, ALS_WEIGHED
from x_decomp.dictl import DlArgs
from x_decomp.pls import PlsArgs
from x_decomp.descriptor_ops import xd_f32, xd_i32, xd_float
from x_decomp.descriptor_schema import (
    XD_ALS_FIT, XD_ALS_ROWS, XD_RANDOMIZED_SVD, XD_TOPN_DESC, XD_GATHER, XD_LU_GESV, XD_DICT_MB_PARTIAL, xd_dim,
    RSVD_RANGE,
)

comptime F64Out = MutPointer[Float64, MutUntrackedOrigin]
comptime IntOut = MutPointer[Int, MutUntrackedOrigin]
comptime I32Out = MutPointer[Int32, MutUntrackedOrigin]


def xd_is_owner_op(op: Int) -> Bool:
    # lane w520-s3: XD_DICT_MB_PARTIAL (94) sits above the range, past the device-resident operations
    return (op >= XD_ALS_FIT and op <= XD_RANDOMIZED_SVD) or op == XD_DICT_MB_PARTIAL or op == XD_ALS_ROWS


def xd_f64(address: Int) raises -> F64Out:
    """A host float64 word or buffer the caller owns, never null."""
    if address == 0:
        raise Error("x_decomp: null float64 buffer address")
    return F64Out(unsafe_from_address=address)


def xd_word_out(address: Int, value: Int) raises:
    """Write `value` to the caller's int64 out word."""
    if address == 0:
        raise Error("x_decomp: null result word address")
    IntOut(unsafe_from_address=address)[unsafe_offset=0] = value


def xd_als_args(p: List[Int], floats: Int) raises -> AlsArgs:
    """`_als_args`: p = [n, m, f, iterations, use_cg, cg_steps, calc_loss, C's pool id (the caller's to read)]; f = [reg]."""
    return AlsArgs(p[3], p[4] != 0, p[5], p[6] != 0, xd_float(floats, 0))


def xd_als_listed(p: List[Int]) raises -> Int:
    """XD_ALS_ROWS' request looked at once: no operand null, the sizes in range. Its weights: ALS_RAISED, ALS_RATED
    or ALS_WEIGHED."""
    for k in range(7):  # small-loop(the seven operand words)
        if p[k] == 0:
            raise Error("x_decomp: null operand of the least squares of listed rows")
    if xd_dim(p[8]) > 0 and p[7] < 1:
        raise Error("x_decomp: the least squares of listed rows need scratch for a row")
    if p[10] != ALS_RAISED and p[10] != ALS_RATED and p[10] != ALS_WEIGHED:
        raise Error("x_decomp: the least squares of listed rows have no weights " + String(p[10]))
    return p[10]


def xd_dl_args(p: List[Int], floats: Int) raises -> DlArgs:
    """`_dl_args`: p = [n, m, nc, algo, max_iter, enc_iter, pos_dict,
    pos_code, seed, nnz (-1: None), max_no_improvement (-1: None), ...];
    f = [alpha, tol]."""
    return DlArgs(p[3], xd_float(floats, 0), p[4], xd_float(floats, 1), p[5], p[6] != 0, p[7] != 0, p[8], p[9],
                  p[10])


def xd_pls_args(p: List[Int], floats: Int) raises -> PlsArgs:
    """`_pls_args`: p = [n, px, q, nc, max_iter, mode_b, norm_y, canonical, svd_algo]; f = [tol]."""
    return PlsArgs(xd_dim(p[3]), p[4], xd_float(floats, 0), p[5] != 0, p[6] != 0, p[7] != 0, p[8] != 0)


def xd_pls_dst(a: List[Int]) -> List[Int]:
    """`_pls_dst`: the six output block addresses (a[2] .. a[7])."""
    var dst = List[Int]()
    for k in range(2, 8):  # small-loop(the six PLS output block addresses)
        dst.append(a[k])
    return dst^


def xd_mcd_plan(p: List[Int]) -> List[Int]:
    """The eleven plan words of `mcd_py` / `mcd_dev_py`, as given."""
    var q = List[Int]()
    for i in range(11):  # small-loop(the 11 plan words)
        q.append(p[i])
    return q^


def xd_owner_common_op[E: Exec, D: RDev, RES: Bool](op: Int, a: List[Int], p: List[Int], floats: Int) raises -> Int:
    """The owner operations whose body is the same in both images, on the
    image's executor E (and randomized_svd's sketch device D / resident
    flag RES, as the image registered `randomized_svd_py[E, D, RES]`)."""
    if op == XD_TOPN_DESC:
        # topn_desc_py: p = [m, n]
        return topn_desc_run(a[0], xd_dim(p[0]), a[1], xd_dim(p[1]), a[2])
    if op == XD_GATHER:
        # gather_py: the count unchecked, as the door passed it (gather_run refuses a negative one)
        gather_run(xd_f32(a[0]), xd_i32(a[1]), p[0], xd_f32(a[2]))
        return p[0]
    if op == XD_LU_GESV:
        var n = xd_dim(p[0])
        lu_gesv_run[E](xd_f32(a[0]), xd_f32(a[1]), xd_f32(a[2]), n, xd_dim(p[1]))
        return n
    if op == XD_RANDOMIZED_SVD:
        # randomized_svd_py: p = [rows, cols, nc, oversamples, iterations,
        # auto, transpose, flip_sign, seed, deferred]
        var rows = xd_dim(p[0])
        var cols = xd_dim(p[1])
        var nc = xd_dim(p[2])
        if p[7] == RSVD_RANGE:
            # lane w818: the range finder alone (utils.extmath.randomized_range_finder): a[1] its basis, nc its size
            # (lane w910: p[10] and p[11] the pool ids of A and the basis on the device, their addresses then unread)
            if p[10] >= 0 or p[11] >= 0:
                comptime if not RES:
                    raise Error("x_decomp_randomized_range_finder: device operands need a resident binding")
                var none = F32Ptr(unsafe_from_address=Int(0))
                randomized_range_finder_run[E, D, RES](none, none, rows, cols, nc, p[4], p[14], p[8], p[10], p[11])
                return rows
            randomized_range_finder_run[E, D, RES](xd_f32(a[0]), xd_f32(a[1]), rows, cols, nc, p[4], p[14], p[8])
            return rows
        var deferred = p[9] != 0
        var status = List[Int32](length=1, fill=Int32(0))
        var finite_word = 0
        comptime if RES:
            if deferred:
                finite_word = Int(status.unsafe_ptr())
        else:
            if deferred:
                raise Error("x_decomp_randomized_svd: a deferred finite test needs a resident binding")
        # lane vdf-linalg7: p[10..13] are the pool ids of X, U, S and Vt (a device operand read in place, the
        # factors left on the device); an id >= 0 replaces its address, which is then unread. GPU images only.
        var ids: List[Int] = [p[10], p[11], p[12], p[13]]
        var ptrs = List[F32Ptr]()
        for k in range(4):  # small-loop(operands): the four operand words of the one call
            comptime if not RES:
                if ids[k] >= 0:
                    raise Error("x_decomp_randomized_svd: device operands need a resident binding")
            ptrs.append(F32Ptr(unsafe_from_address=Int(0)) if ids[k] >= 0 else xd_f32(a[k]))
        randomized_svd_run[E, D, RES](ptrs[0], ptrs[1], ptrs[2], ptrs[3], rows, cols, nc,
                                      p[3], p[4], p[5] != 0, p[6] != 0, p[7] != 0, p[8], finite_word,
                                      ids[0], ids[1], ids[2], ids[3], p[14])
        if status[0] != 0:
            raise Error("M: input must be finite; NaN/inf are unsupported")
        _ = status^
        return nc
    raise Error("x_decomp native ABI: not a shared owner operation " + String(op))

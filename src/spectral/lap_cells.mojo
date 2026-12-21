# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPH LAPLACIAN'S ONE BODY (lane w530-t7, 2026-12-20; AGENTS.md "One body per operation", "What we compute and
is useful, we expose"): the per-element math of every Laplacian this library forms, as `@always_inline` cells with
no launch, allocation or Python in them, so they inline into every caller on every column:

  spectral/impl/sparse/linalg/detail/laplacian.mojo   the spectral family's device kernels (`d_minus_a_kernel`,
                                                      `sqrt_then_zero_to_one_kernel`) and
  spectral/impl/sparse/matrix/detail/diagonal.mojo    `coo_scale_by_diagonal_symmetric_kernel` (RAFT's form)
  spectral/host/spectral_oracle.mojo                  `host_laplacian`, the spectral family's CPU column
  x_neighbors/items.mojo                              LabelSpreading's `col_degree_item` / `ls_laplacian_deg_item`
                                                      (SciPy's normalized form, both columns)
  x_neighbors/csgraph_run.mojo                        the public `sparse.csgraph.laplacian` (both columns)

THE DEGREE (`lap_degree`): the flushed sum from +0.0 of a node's stored weights. Under IDN_LAP_DEGREE_LANES (every
identical build) it is the lane order of spectral/spmv_order.mojo: SPMV_LANES strided chains, lane l summing
elements l, l + SPMV_LANES, ..., each through `degree_strided_sum`'s flushed add, then the fixed pairwise tree
(`degree_lanes_kernel`'s fold, one thread here: the same adds in the same order); otherwise the ascending chain. A
pure function of the segment's bits, the same on every column. The diagonal is in the sum; `lap_diag_value` takes it
back out with one flushed subtraction (RAFT's COO arm `degrees[row] - value`, and SciPy's sparse arm
`m.sum(axis) - m.diagonal()`).

THE NORMALIZATION: `lap_sqrt_one` is sqrt (correctly rounded: `identical_sqrt`) with a zero sent to one (RAFT's
`zero_to_one_functor`, SciPy's `np.where(isolated, 1, sqrt(w))`). Two references, two scalings, kept apart on purpose
(AGENTS.md "No duplicates": a different operation by its reference's definition, written down here):
  * `lap_scale_recip`: RAFT's `scale_by_diagonal_symmetric` (`diagonal.cuh:209-216`), `(1/d_row * v) * 1/d_col`, the
    spectral family's form (its reference is RAFT);
  * `lap_scale_div`: SciPy's `_laplacian_dense` `m /= w; m /= w[:, np.newaxis]` (divide by the column's scale, then by
    the row's), the form of `scipy.sparse.csgraph.laplacian(normed=True)`, which LabelSpreading's graph is (scikit-
    learn `LabelSpreading._build_graph`) and the public function returns.
`lap_normed_diag`: SciPy's normalized diagonal `1 - isolated` (0 for a node of degree 0, else 1).

Float32 flushes every operation (`ftz`); Float64 (the spectral host oracle's reference arm only) does not.
State: none.
"""
from std.math import sqrt
from checks.numerics import ftz, identical_sqrt, identical_div
from spectral.spmv_order import IDN_LAP_DEGREE_LANES, SPMV_LANES


@always_inline
def _flush[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    comptime if dt == DType.float32:
        return rebind[Scalar[dt]](ftz(rebind[Float32](x)))
    else:
        return x


@always_inline
def lap_degree[dt: DType](vals: MutPointer[Scalar[dt], MutAnyOrigin], off: Int, count: Int, stride: Int) -> Scalar[dt]:
    """The degree of one node: its `count` weights vals[off], vals[off + stride], ... (a CSR row's segment: stride
    1; a dense matrix's column t: off t, stride n), summed in THE degree order (module note)."""
    comptime if IDN_LAP_DEGREE_LANES:
        var part = SIMD[dt, SPMV_LANES](0)  # one word per lane (a register vector: no allocation on any column)
        for l in range(SPMV_LANES):  # the lanes (fixed count), each one strided chain
            var acc = Scalar[dt](0)
            var j = l
            while j < count:  # one lane's elements
                acc = _flush[dt](acc + vals.unsafe_load(off + j * stride))
                j += SPMV_LANES
            part[l] = acc
        var w = SPMV_LANES // 2
        while w >= 1:  # the fixed pairwise tree of degree_lanes_kernel
            for l in range(w):
                part[l] = _flush[dt](part[l] + part[l + w])
            w = w // 2
        return part[0]
    else:
        var acc = Scalar[dt](0)
        for j in range(count):  # the ascending chain
            acc = _flush[dt](acc + vals.unsafe_load(off + j * stride))
        return acc


@always_inline
def lap_diag_value[dt: DType](degree: Scalar[dt], diagonal: Scalar[dt]) -> Scalar[dt]:
    """The Laplacian's diagonal `degree - a_ii`: one flushed subtraction (the degree holds a_ii)."""
    return _flush[dt](degree - diagonal)


@always_inline
def lap_sqrt_one[dt: DType](x: Scalar[dt]) -> Scalar[dt]:
    """sqrt(x), with a zero (either sign) sent to one."""
    var s: Scalar[dt]
    comptime if dt == DType.float32:
        s = rebind[Scalar[dt]](ftz(identical_sqrt(rebind[Float32](x))))
    else:
        s = sqrt(x)
    if s == Scalar[dt](0):
        s = Scalar[dt](1)
    return s


@always_inline
def lap_inv[dt: DType](d: Scalar[dt]) -> Scalar[dt]:
    """RAFT's `d == 0 ? 0 : 1 / d`, one correctly rounded division, flushed."""
    if d == Scalar[dt](0):
        return Scalar[dt](0)
    return _flush[dt](Scalar[dt](1) / d)


@always_inline
def lap_scale_recip[dt: DType](v: Scalar[dt], d_row: Scalar[dt], d_col: Scalar[dt]) -> Scalar[dt]:
    """RAFT's symmetric scale `(1/d_row * v) * 1/d_col`: two multiplies, left to right, each flushed."""
    var t = _flush[dt](lap_inv[dt](d_row) * v)
    return _flush[dt](t * lap_inv[dt](d_col))


@always_inline
def lap_scale_div(v: Float32, w_row: Float32, w_col: Float32) -> Float32:
    """SciPy's normalized entry `v / w_col / w_row` (`m /= w; m /= w[:, np.newaxis]`): two correctly rounded
    divisions (`identical_div`), the column's first, each flushed. The scales come from `lap_sqrt_one`, never 0."""
    var t = ftz(identical_div(ftz(v), w_col))
    return ftz(identical_div(t, w_row))


@always_inline
def lap_normed_diag(w: Float32) -> Float32:
    """SciPy's normalized diagonal `1 - isolated`: 0 for a node whose degree `w` is 0, else 1."""
    return Float32(0) if w == Float32(0) else Float32(1)

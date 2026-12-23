# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The row sums the cross-validated and information-criterion linear forms read, ONE body per sum for the host column
and every device (lane w550-a3a, 2026-12-20; AGENTS.md "The GPU path", "One body per operation").

Before, LarsCV / LassoLarsCV / LassoLarsIC downloaded each path's n x steps predictions and summed the residues on the
host, RidgeClassifierCV and the classifiers' score counted the correct codes on the host, and l1_min_c ran a LARS fit
(a d x d Gram) per class to read X'y: host loops over rows inside a GPU fit, and a Gram nobody read. Each is now an
x_linear operation (x_linear/linear_entry_table_ext.mojo XL_OP_RESIDUE, XL_OP_HITS, XL_OP_CODED_XTY): the device
column runs these bodies as kernels (x_linear/device.mojo), the host column loops the same bodies over its cores
(x_linear/x_linear_host_impl.mojo), and every floating sum has one fixed order on every column: FOLD_BLOCK rows a
partial, rows ascending from zero, then the partials ascending (`fold_parts`, x_linear/tops.mojo: the family's blocked
order). Counts are integers, so no order moves them.

  residue table  r[i k + t] = x_i . w_t + b_t - y_i (`decision_one`, then the target subtracted)
  residue sums   cell t < k: sum_i r_it^2; cell k + t (t + 1 < k): sum_i r_it r_i(t+1); cell 2k - 1: 0
  hits           the rows whose class code (`decision_code_row` of the decision block) equals the given code; with row
                 weights (lane w708b) their weight and the total weight, accuracy_score's soft binary64 sums in its
                 fixed order (x_metrics/wsum.mojo: one body, the same bits)
  coded X'y      cell c d + j: sum_i x_ij s_ic with s_ic = +1 when code_i == c + shift, else -1 (scikit-learn's
                 LabelBinarizer(neg_label=-1) columns: shift 1 and one column for two classes, shift 0 and one
                 column per class otherwise, a shift past every code for one class); a sign flip is exact, so the
                 chain is `fa` / `fs` of the X words
No launch, allocation or Python here: each body inlines into its kernel and its host loop.
"""
from x_decomp.ops import FP, IP, ld, fa, fs, fmad
from x_linear.dispatch import decision_one, decision_code_row, LINK_IDENTITY
from x_linear.tops import FOLD_BLOCK
from x_metrics.common import ldi

#: decision rows one hits partial counts (the residue and coded sums use FOLD_BLOCK, the family's float order)
comptime HITS_BLOCK = 4096


@always_inline
def path_sum_blocks(n: Int) -> Int:
    """The FOLD_BLOCK row blocks of n rows (at least one, so an empty sum folds one zero partial)."""
    return max((n + FOLD_BLOCK - 1) // FOLD_BLOCK, 1)


@always_inline
def residue_cell(x: FP, wb: FP, y: FP, i: Int, d: Int, t: Int) -> Float32:
    """Row i's residue at path step t: the decision x_i . w_t + b_t (`decision_one`, the fold first, the intercept
    last), then y_i subtracted."""
    return fs(decision_one(x, i, d, wb, t, LINK_IDENTITY), ld(y, i))


@always_inline
def residue_sum_part(r: FP, n: Int, k: Int, b: Int, cell: Int) -> Float32:
    """Block b of residue sum `cell` (see the banner) over the residue table r (n x k): FOLD_BLOCK rows ascending from
    zero, one `fmad` a row (the leave-one-out error's step, x_linear/ridge.mojo `ridge_err_part`)."""
    var acc = Float32(0)
    var t = cell if cell < k else cell - k
    var nxt = t if cell < k else t + 1
    if nxt >= k:
        return acc
    var lo = b * FOLD_BLOCK
    var hi = min(n, lo + FOLD_BLOCK)
    for i in range(lo, hi):
        acc = fmad(ld(r, i * k + t), ld(r, i * k + nxt), acc)
    return acc


@always_inline
def hits_part(s: FP, truth: IP, n: Int, k: Int, strict: Int, below: Int, above: Int, b: Int) -> Int:
    """The rows of block b (HITS_BLOCK rows) whose class code of the decision block s (n x k, `decision_code_row`)
    equals truth[i]. An integer count."""
    var count = 0
    var lo = b * HITS_BLOCK
    var hi = min(n, lo + HITS_BLOCK)
    for i in range(lo, hi):
        if decision_code_row(s, i, k, strict, below, above) == truth.unsafe_load(i):
            count += 1
    return count


@always_inline
def hits_blocks(n: Int) -> Int:
    return max((n + HITS_BLOCK - 1) // HITS_BLOCK, 1)


@always_inline
def hits_match(s: FP, truth: FP, i: Int, k: Int, strict: Int, below: Int, above: Int) -> Int:
    """Row i's class code of the decision block when it equals the int32 word truth[i], else -1: the match word
    accuracy_score's program sums the weights by (x_metrics/wsum.mojo `wsum_leaf_at`)."""
    var code = Int(decision_code_row(s, i, k, strict, below, above))
    return code if code == ldi(truth, i) else -1


@always_inline
def coded_xty_part(x: FP, codes: IP, n: Int, d: Int, shift: Int, cell: Int, b: Int) -> Float32:
    """Block b of coded X'y cell `cell` = c d + j (see the banner): FOLD_BLOCK rows ascending from zero, x_ij added
    where row i's code is c + shift, subtracted elsewhere."""
    var j = cell % d
    var c = cell // d
    var acc = Float32(0)
    var lo = b * FOLD_BLOCK
    var hi = min(n, lo + FOLD_BLOCK)
    for i in range(lo, hi):
        var v = ld(x, i * d + j)
        if Int(codes.unsafe_load(i)) == c + shift:
            acc = fa(acc, v)
        else:
            acc = fs(acc, v)
    return acc

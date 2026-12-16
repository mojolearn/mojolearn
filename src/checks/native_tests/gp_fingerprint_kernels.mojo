# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Gaussian-process fingerprint kernels (lane chem-graph-4, 2026-11-29),
TanimotoKernel and MinMaxKernel, through the cell every column runs
(gaussian_process/gp_fp_items.mojo `gp_fp_value`) and the host column's
kernel walk (gaussian_process/host/gpr_oracle.mojo, gpr_grad_oracle.mojo,
gp_host_entries.mojo):

    hand-checked cells: Tanimoto [1, 1, 0, 0] vs [1, 0, 1, 0] = 1/3, counts
    [1, 2, 0] vs [2, 1, 1] = 4/7, MinMax of the same = 2/5, two zero rows 1,
    a zero row against a set row 0, the variance a multiply
    the dense Tanimoto on 0/1 rows equals the bit Tanimoto of packed bytes
    (x_neighbors/fp_items.mojo fp_tanimoto_cell) bit for bit
    the kernel matrix of TanimotoKernel(2) + WhiteKernel(0.5): its diagonal
    is 2.5 exactly, it is symmetric, each cell is the cell above; the diagonal
    scalar `gpr_host_kernel_diag` agrees
    the gradient of a free variance is the leaf itself; theta counts one entry
    per free fingerprint leaf and maps it to the node
    the spec rebuild accepts kinds 6 and 7; NaN and negative variances are
    refused by name

Nothing is read from a fixture pack: the rows come from a fixed recurrence.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from checks.numerics import ftz, identical_div, identical_mul
from gaussian_process.gp_fp_items import gp_fp_value
from gaussian_process.gp_grad_items import gp_free_count
from gaussian_process.gp_optim_items import gp_opt_theta_map
from gaussian_process.host.gpr_oracle import (
    GPR_K_MINMAX,
    GPR_K_TANIMOTO,
    gpr_host_kernel_diag,
    gpr_host_kernel_matrix,
    gpr_host_kernel_minmax,
    gpr_host_kernel_prod,
    gpr_host_kernel_sum,
    gpr_host_kernel_tanimoto,
    gpr_host_kernel_white,
    gpr_host_kernel_const,
)
from gaussian_process.host.gpr_grad_oracle import gpr_host_kernel_matrix_grad
from gaussian_process.host.gp_host_entries import _rebuild_kernel_spec
from x_neighbors.fp_items import fp_bit_counts, fp_tanimoto_cell


comptime _FP = MutPointer[Float32, MutAnyOrigin]


def _ptr(v: List[Float32]) -> _FP:
    return _FP(unsafe_from_address=Int(v.unsafe_ptr()))


def _bits32(v: Float32) -> UInt32:
    return bitcast[DType.uint32](v)


def _rows(n: Int, d: Int, seed: UInt64, counts: Bool) -> List[Float32]:
    """n x d rows from a fixed LCG: 0/1 bits (about one in four set) or small counts."""
    var out = List[Float32](length=n * d, fill=Float32(0))
    var s = seed
    for e in range(n * d):  # small-loop: the fixture's cells
        s = s * 6364136223846793005 + 1442695040888963407
        var r = Int((s >> 33) & 0xFF)
        if counts:
            out[e] = Float32(r % 4) if r % 3 == 0 else Float32(0)
        else:
            out[e] = Float32(1) if r < 64 else Float32(0)
    return out^


def test_cells() raises:
    var a: List[Float32] = [1.0, 1.0, 0.0, 0.0]
    var b: List[Float32] = [1.0, 0.0, 1.0, 0.0]
    var z: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var third = ftz(identical_div(Float32(1), Float32(3)))
    require(_bits32(gp_fp_value(_ptr(a), 0, _ptr(b), 0, 4, False, Float32(1))) == _bits32(third),
            "Tanimoto([1,1,0,0], [1,0,1,0]) is not 1/3")
    require(gp_fp_value(_ptr(z), 0, _ptr(z), 0, 4, False, Float32(1)) == Float32(1), "two zero rows are not 1")
    require(gp_fp_value(_ptr(z), 0, _ptr(a), 0, 4, False, Float32(1)) == Float32(0), "a zero row against a set row is not 0")
    require(gp_fp_value(_ptr(z), 0, _ptr(z), 0, 4, True, Float32(3)) == Float32(3), "two zero rows (MinMax) are not the variance")
    var c: List[Float32] = [1.0, 2.0, 0.0]
    var e: List[Float32] = [2.0, 1.0, 1.0]
    var four_sevenths = ftz(identical_div(Float32(4), Float32(7)))
    require(_bits32(gp_fp_value(_ptr(c), 0, _ptr(e), 0, 3, False, Float32(1))) == _bits32(four_sevenths),
            "Tanimoto of the counts [1,2,0], [2,1,1] is not 4/7")
    var two_fifths = ftz(identical_div(Float32(2), Float32(5)))
    require(_bits32(gp_fp_value(_ptr(c), 0, _ptr(e), 0, 3, True, Float32(1))) == _bits32(two_fifths),
            "MinMax of [1,2,0], [2,1,1] is not 2/5")
    var scaled = gp_fp_value(_ptr(a), 0, _ptr(b), 0, 4, False, Float32(2.5))
    require(_bits32(scaled) == _bits32(ftz(identical_mul(Float32(2.5), third))), "the variance is not one multiply")
    # _ptr carries an address: the rows stay alive past the calls that read them
    _ = a^
    _ = b^
    _ = z^
    _ = c^
    _ = e^


def test_dense_equals_bits() raises:
    # 24 rows of 64 bits: the dense 0/1 Tanimoto against the packed popcount Tanimoto, every pair
    var n = 24
    var d = 64
    var dense = _rows(n, d, 11, False)
    for f in range(d):  # small-loop: plant an all-zero row
        dense[3 * d + f] = Float32(0)
    var packed = List[UInt8](length=n * 8, fill=UInt8(0))
    for r in range(n):  # small-loop: pack the fixture's rows
        for f in range(d):  # small-loop: one row's bits
            if dense[r * d + f] != Float32(0):
                packed[r * 8 + f // 8] = packed[r * 8 + f // 8] | UInt8(1 << (7 - f % 8))
    var bp = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(packed.unsafe_ptr()))
    for i in range(n):  # small-loop: every pair
        for j in range(n):  # small-loop: every pair
            var cnt = fp_bit_counts(bp, i, bp, j, 8, 1)
            var want = fp_tanimoto_cell(cnt[0], cnt[1], 0)
            var got = gp_fp_value(_ptr(dense), i, _ptr(dense), j, d, False, Float32(1))
            require(_bits32(got) == _bits32(want), "dense 0/1 Tanimoto differs from the bit Tanimoto at " + String(i) + ", " + String(j))
    _ = packed
    _ = dense^  # (lane cxc-checks, 2026-12-11) the last gp_fp_value reads it through _ptr's address


def test_matrix_diag_gradient() raises:
    var n = 9
    var d = 12
    var x = _rows(n, d, 5, True)
    for f in range(d):  # small-loop: plant an all-zero row
        x[4 * d + f] = Float32(0)
    var spec = gpr_host_kernel_sum(gpr_host_kernel_tanimoto(Float32(2)), gpr_host_kernel_white(Float32(0.5)))
    var k = gpr_host_kernel_matrix(x, n, x, n, d, spec, True)
    for i in range(n):  # small-loop: every cell
        require(k[i * n + i] == Float32(2.5), "the Tanimoto + White diagonal is not 2.5 at row " + String(i))
        for j in range(n):  # small-loop: every cell
            require(_bits32(k[i * n + j]) == _bits32(k[j * n + i]), "the Tanimoto matrix is not symmetric")
            if i != j:
                var want = gp_fp_value(_ptr(x), i, _ptr(x), j, d, False, Float32(2))
                require(_bits32(k[i * n + j]) == _bits32(want), "a Tanimoto matrix cell is not the cell function's")
    require(gpr_host_kernel_diag(spec) == Float32(2.5), "gpr_host_kernel_diag of Tanimoto(2) + White(0.5) is not 2.5")
    var mm = gpr_host_kernel_prod(gpr_host_kernel_const(Float32(1.5)), gpr_host_kernel_minmax(Float32(2)))
    require(gpr_host_kernel_diag(mm) == Float32(3), "gpr_host_kernel_diag of 1.5 * MinMax(2) is not 3")
    var free: List[Int32] = [1, 0, 0]
    require(gp_free_count(spec.kinds, spec.ls_len, free) == 1, "a free Tanimoto leaf is not one theta entry")
    var tmap = gp_opt_theta_map(spec.kinds, spec.ls_off, spec.ls_len, free)
    require(len(tmap) == 1 and Int(tmap[0]) == 0, "the theta map does not send the Tanimoto variance to its node")
    var grad = List[Float32]()
    var leaf = gpr_host_kernel_minmax(Float32(2))
    var free1: List[Int32] = [1]
    var km = gpr_host_kernel_matrix_grad(x, n, d, leaf, free1, grad)
    for c in range(n * n):  # small-loop: every cell
        require(_bits32(grad[c]) == _bits32(km[c]), "d K / d log(variance) of MinMax is not K")


def test_rebuild_and_refusals() raises:
    var kinds: List[Int32] = [Int32(GPR_K_TANIMOTO), Int32(GPR_K_MINMAX), Int32(4)]
    var params: List[Float32] = [1.25, 0.5, 0.0]
    var lens: List[Int32] = [0, 0, 0]
    var table: List[Float32] = [1.0]
    var spec = _rebuild_kernel_spec(Int(kinds.unsafe_ptr()), Int(params.unsafe_ptr()), Int(lens.unsafe_ptr()),
                                    Int(table.unsafe_ptr()), 3, 0, String("check"))
    require(len(spec.kinds) == 3 and Int(spec.kinds[0]) == GPR_K_TANIMOTO and Int(spec.kinds[1]) == GPR_K_MINMAX,
            "the rebuild lost a fingerprint leaf")
    require(gpr_host_kernel_diag(spec) == Float32(1.75), "the rebuilt Tanimoto + MinMax diagonal is not 1.75")
    var refused = False
    try:
        _ = gpr_host_kernel_tanimoto(Float32(-1))
    except error:
        refused = String(error).find("variance must be non-negative") >= 0
    require(refused, "a negative Tanimoto variance was not refused")
    var nan_refused = False
    try:
        _ = gpr_host_kernel_minmax(bitcast[DType.float32](UInt32(0x7FC00000)))
    except error:
        nan_refused = String(error).find("variance is NaN") >= 0
    require(nan_refused, "a NaN MinMax variance was not refused")
    _ = kinds
    _ = params
    _ = lens
    _ = table


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

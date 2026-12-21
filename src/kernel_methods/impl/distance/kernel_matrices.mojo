# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The POLYNOMIAL and TANH epilogues: `polynomial_kernel_nopad`,
`tanh_kernel_nopad`, `PolynomialKernel::evaluate`, `TanhKernel::evaluate`.

Reference: `cuvs/cpp/src/distance/detail/kernels/kernel_matrices.cu`, lines
18-92 and 136-190 (cuVS `6ba2ce2`, `upstream/cuvs-v26.08.00`). Dense,
row-major, FP32.

**THIS FILE COMPLETES AN IMPLEMENTATION THAT ALREADY EXISTS AND IS PARTIAL.**
`svm/impl/distance/kernel_matrices.mojo` cites the SAME reference file and
implements only its LINEAR and RBF halves; its header says so in one line
("POLYNOMIAL and TANH are NOT implemented (refused by name in
`svm_parameter.mojo`; `svm/NOT_IMPLEMENTED.tsv`)"). That refusal is the SVM lane's
and it is correct for the SVM lane, whose solver never reaches those kernels.
Kernel ridge and Nystroem do. **`svm/` is NOT edited by this lane** -- the two
epilogues are implemented HERE, beside the callers that need them, and

DEVIATION 1664.

The linear dot product these two epilogues sit on top of is NOT re-spelled
here. `svm/impl/distance/kernel_matrices.mojo::kernel_op` already issues it
through `identical_gemm_into` at `OP_NT`, and `kernel_methods/checks/
kernel_matrix.mojo` calls that and then launches one of these. One matrix
product in this repository, under one profile.

THE ROUNDING SEQUENCE. The reference, for `math_t = float`:

    poly: out = pow(gain * out + offset, exponent)      exponent is `exp_t`,
                                                        an INT at every cuVS
                                                        call site
    tanh: out = tanh(gain * out + offset)

Here, both modes the same association, the pins under IDENTICAL:

    t    = ftz( identical_mul_add(gain, dot, offset) )
    poly = the ascending repeated product of `degree` copies of `t`
           (DEVIATION 1663; NOT identical_pow, and the reason is arithmetic)
    tanh = ftz( identical_tanh(t) )

# =========================================================================
# DEVIATION 1663: THE POLYNOMIAL POWER IS REPEATED MULTIPLICATION AT AN
# INTEGER DEGREE, AND A NON-INTEGER DEGREE RAISES BY NAME.
#
# THE REFERENCE is `pow(base, exponent)` with `exponent` an `int`
# (`cuvs::distance::kernels::PolynomialKernel<math_t, exp_t>` is instantiated
# with `exp_t = int` from `KernelParams::degree`, and C's `pow` is exact about
# the sign of a negative base raised to an integral power).
#
# THIS IMPLEMENTATION CANNOT SAY THAT. `checks/numerics.mojo::identical_pow` is
# `portable_powf`, which is `exp(p * log(x))`, and its own docstring records
# that it "returns NaN" for `x < 0` because its consumer's base is a positive
# `-log(u + 1e-20)`. **A polynomial kernel's base is routinely negative**:
# `gain * <x_i, x_j> + coef0` is negative wherever two rows point away from
# each other by more than `coef0 / gain`, which on centered data is about half
# the matrix. Routing the polynomial kernel through `identical_pow` would fill
# half of every Gram matrix with NaN.
#
# So the power is the ascending repeated product, which is exact for a base
# that is exactly representable and its own pinned rounding sequence
# otherwise, and `km_validate_kernel_params` REFUSES a `degree` that is not a
# non-negative integer under BOTH modes rather than silently taking its floor.
# scikit-learn's `degree` is a float and its default is `3`; cuML's is a
# float and its default is `3`; cuVS's is an `int`. The integers are the
# intersection and they are what this lane accepts.
#
# The order is ASCENDING and SERIAL: `acc = 1; acc = acc * t` `degree` times.
# A repeated-squaring ladder is the same value only when the products are
# exact, so it is a SECOND summation order and it is not used.
# =========================================================================
"""

from max.gpu import block_dim, block_idx, thread_idx
from kernel_methods.kernel_cells import poly_epilogue_cell, tanh_epilogue_cell, PK_MAX_INT_DEGREE  # the one pairwise kernel body (lane w530-t4)

from checks.numerics import (
    ftz,
    identical_mul,
    identical_mul_add,
    identical_tanh,
)

#: SCHEDULING. Theirs is `128` (`kernel_matrices.cu:144`, `raft::ceildiv<
#: size_t>((size_t)rows * cols, 128)`); one thread owns one cell here as it
#: does there, so the width moves no bit and the checks vary it.
comptime KM_EPILOGUE_TPB = 256

#: The largest `degree` this lane will unroll into repeated products. Above
#: it the answer would still be defined and the cost would stop being
#: reasonable, and -- much worse -- `gain * dot + coef0` raised to a large
#: power overflows float32 long before the arithmetic gets interesting.
#: cuVS's own tests use 2 and 3; scikit-learn's default is 3. The value is the body's (kernel_methods/kernel_cells.mojo
#: PK_MAX_INT_DEGREE, lane w530-t4: one number for the estimators and the public polynomial_kernel).
comptime KM_MAX_DEGREE = PK_MAX_INT_DEGREE


def polynomial_epilogue_kernel(
    inout_k: MutPointer[Float32, MutAnyOrigin],
    len_in: Int32,
    degree_in: Int32,
    gain: Float32,
    offset: Float32,
):
    """Reference: `polynomial_kernel_nopad` (`kernel_matrices.cu:27-34`).

    `inout[tid] = pow(gain * inout[tid] + offset, exponent)`, one thread per
    cell. The reference strides a grid-stride loop over `len`; this kernel is one thread per
    cell with a bounds test, which is the shape every other elementwise kernel
    in this tree has and which reads no launch geometry into a value.

    The power is DEVIATION 1663's ascending repeated product. `degree == 0`
    returns exactly `1.0`, which is what `pow(x, 0)` returns for every finite
    `x` including a negative one.
    """
    var n = Int(len_in)
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid >= n:
        return
    inout_k.unsafe_store(tid, poly_epilogue_cell(inout_k.unsafe_load(tid), gain, offset, Int(degree_in)))


def tanh_epilogue_kernel(
    inout_k: MutPointer[Float32, MutAnyOrigin],
    len_in: Int32,
    gain: Float32,
    offset: Float32,
):
    """Reference: `tanh_kernel_nopad` (`kernel_matrices.cu:66-72`).

    `inout[tid] = tanh(gain * inout[tid] + offset)`, one thread per cell.

    `identical_tanh` is `checks/numerics.mojo::portable_tanhf` under
    IDENTICAL and the stdlib's device `tanh` under FAST (IDENTITY_PATHS row
    12). A device `tanh` is a vendor choice in its last bit, and this kernel
    calls it once per cell of an `n x n` matrix, so it is the single largest
    transcendental surface in the lane.
    """
    var n = Int(len_in)
    var tid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if tid >= n:
        return
    inout_k.unsafe_store(tid, tanh_epilogue_cell(inout_k.unsafe_load(tid), gain, offset))

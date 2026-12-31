# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LinAlgWarning OF AN ILL-CONDITIONED SYSTEM (linalg.solve, linalg.inv): said of a matrix whose reciprocal condition number in
the 1-norm, 1 / (|A| |A^-1|), is under float32's epsilon, what the solve computes in.

linalg.solve estimates |A^-1| with the factor it has (x_decomp/lu_told.mojo; chol_told.mojo for assume_a='pos'), as SciPy does by
LAPACK's gecon and pocon; linalg.inv answers A^-1 itself, whose norm it reads. A is what assume_a reads of the array.

CARE: once per call and after its systems are solved. No state."""
from core.entry_table import EntryRef
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_LINALG
from core.result_array import ResultArray, result_notices_append
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.lu_told import reciprocal_condition
from x_decomp.matrix_norm_run import NORM_ORD_NUMBER, matrix_norms, matrix_norms_there

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: 2^-23
comptime _EPSILON = Float64(1.1920928955078125e-07)


def stack_norms(xd: EntryRef, lin: EntryRef, at: Int, stack: Int, n: Int) raises -> List[Float32]:
    """The 1-norms of `stack` n x n matrices in host memory."""
    var found = List[Float32](length=max(stack, 1), fill=Float32(0.0))
    matrix_norms(xd, lin, at, stack, n, n, NORM_ORD_NUMBER, 1.0, _F32P(unsafe_from_address=Int(found.unsafe_ptr())))
    return found^


def stack_norms_there(mut kit: LinKit, at: Int, stack: Int, n: Int) raises -> List[Float32]:
    """`stack_norms` of matrices that lie on the device."""
    var words = kit.lend(at, stack * n, n)
    var norms = matrix_norms_there(kit, words, stack, n, n, NORM_ORD_NUMBER, 1.0)
    var home = kit.ptr(norms)
    var found = List[Float32](capacity=stack)
    for k in range(stack):  # small-loop(one number a matrix, once per call)
        found.append(home[unsafe_offset=k])
    return found^


def ill_conditioned_told(mut told: List[String], item: Int, rcond: Float64):
    """What is said of matrix `item` of the stack, added to `told`; nothing of a sound one."""
    if rcond < _EPSILON:
        told.append("slice " + String(item) + " has rcond = " + String(rcond))


def ill_conditioned_inverses(a: List[Float32], inverse: List[Float32]) -> List[String]:
    """What is said of the matrices whose norms, and whose inverses', these are."""
    var told = List[String]()
    for k in range(len(a)):  # small-loop(the stack's matrices: one quotient each)
        ill_conditioned_told(told, k, reciprocal_condition(Float64(a[k]), Float64(inverse[k])))
    return told^


def ill_conditioned_notice(mut fields: List[ResultArray], found: List[String]):
    """One warning a call, naming each ill-conditioned matrix of the stack."""
    if len(found) == 0:
        return
    var text = String("An ill-conditioned matrix detected: ")
    for k in range(len(found)):  # small-loop(the matrices warned of)
        if k > 0:
            text += ","
        text += found[k]
    text += "."
    var texts: List[String] = [text^]
    var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_LINALG]
    result_notices_append(fields, texts, categories)

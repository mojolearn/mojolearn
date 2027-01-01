# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LinAlgWarning OF AN ILL-CONDITIONED SYSTEM (linalg.solve, linalg.inv): said of a matrix whose reciprocal condition number in
the 1-norm, 1 / (|A| |A^-1|), is under float32's epsilon, what the solve computes in.

Both estimate |A^-1| with the factor they have, whatever assume_a is: the LU (x_decomp/lu_told.mojo), or the Cholesky factor for 'pos'
(x_decomp/chol_told.mojo), as SciPy does by LAPACK's gecon and pocon. A is what assume_a reads of the array.

CARE: once per call and after its systems are solved. No state."""
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_LINALG
from core.result_array import ResultArray, result_notices_append

#: 2^-23
comptime _EPSILON = Float64(1.1920928955078125e-07)


def ill_conditioned_told(mut told: List[String], item: Int, rcond: Float64):
    """What is said of matrix `item` of the stack, added to `told`; nothing of a sound one."""
    if rcond < _EPSILON:
        told.append("slice " + String(item) + " has rcond = " + String(rcond))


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

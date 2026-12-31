# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LinAlgWarning OF AN ILL-CONDITIONED SYSTEM (linalg.solve, linalg.inv), read off the answer the call already has.

THE RECIPROCAL CONDITION NUMBER of A in the 1-norm is 1 / (|A| |A^-1|). For the x of A x = b, |x| <= |A^-1| |b|, so
  |b| / (|A| |x|)
is never below it, and a system whose quotient is under float32's epsilon (what the solve computes in) is ill-conditioned for
certain. For linalg.inv b is the identity, whose columns are of size 1, and the quotient IS the reciprocal condition number.
SciPy estimates |A^-1| by solving several more systems with the factor; here none is solved, so a solve whose b does not
excite A's small direction is not warned of.

CARE: once per call and after its systems are solved: three norms, each over the whole stack at once, by the reductions
linalg.norm runs on this column. Then one quotient a system, in float64, on the host. No state."""
from core.entry_table import EntryRef
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_LINALG
from core.result_array import ResultArray, result_notices_append
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.matrix_norm_run import NORM_ORD_NUMBER, matrix_norms, matrix_norms_there

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: 2^-23
comptime _EPSILON = Float64(1.1920928955078125e-07)


def stack_norms(xd: EntryRef, lin: EntryRef, at: Int, stack: Int, rows: Int, cols: Int, order: Float64) raises -> List[Float32]:
    """The norms of `stack` rows x cols matrices in host memory: `order` 1 the greatest column sum, inf the greatest row sum."""
    var found = List[Float32](length=max(stack, 1), fill=Float32(0.0))
    matrix_norms(xd, lin, at, stack, rows, cols, NORM_ORD_NUMBER, order, _F32P(unsafe_from_address=Int(found.unsafe_ptr())))
    return found^


def stack_norms_there(mut kit: LinKit, at: Int, lies: Bool, stack: Int, rows: Int, cols: Int,
                      order: Float64) raises -> List[Float32]:
    """`stack_norms` on the device: the words where they lie, or (`lies` False) a host array's sent up."""
    var words = kit.lend(at, stack * rows, cols) if lies else kit.borrow(at, stack * rows, cols)
    var norms = matrix_norms_there(kit, words, stack, rows, cols, NORM_ORD_NUMBER, order)
    var home = kit.ptr(norms)
    var found = List[Float32](capacity=stack)
    for k in range(stack):  # small-loop(one number a matrix, once per call)
        found.append(home[unsafe_offset=k])
    return found^


def ill_conditioned_words(item: Int, a: Float32, b: Float32, x: Float32) -> String:
    """What is said of the system whose matrix, right-hand side and answer have these norms; nothing of a sound one."""
    var size = Float64(a) * Float64(x)  # (of two float32: no overflow)
    if not (Float64(b) < _EPSILON * size):  # (a NaN, an answer that overflowed to one, says nothing)
        return String("")
    return "slice " + String(item) + " has rcond = " + String(Float64(b) / size)


def ill_conditioned_notice(mut fields: List[ResultArray], found: List[String]):
    """One warning a call, naming each ill-conditioned matrix of the stack."""
    if len(found) == 0:
        return
    var text = String("An ill-conditioned matrix detected: ")
    for k in range(len(found)):  # small-loop(the matrices warned of)
        if k > 0:
            text += ", "
        text += found[k]
    text += "."
    var texts: List[String] = [text^]
    var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_LINALG]
    result_notices_append(fields, texts, categories)

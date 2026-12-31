# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH OPERAND FORMATS solver='lbfgs' TAKES (lane w987a): decided from the rounding of a format's operands, by one
rule, for every row of core/operand_formats.mojo's table; the member (training/mlp_member.mojo) asks once a fit.

THE RULE. L-BFGS learns the curvature from the pair s = the step taken, y = the difference of the two gradients. A
reduced format's gradient g is A^T . G with both operands rounded: relative to the tensors' largest elements it is wrong
by at most
    theta = u(forward kind) + u(gradient kind),      u = 2^-(significant bits), half a unit in the last place.
E4M3 has four bits but not the mantissa 1.875, which is its NaN: a tensor's largest number just under 2 (times its power of two) is
held to 1.75, wrong by 1/8 of itself, so it counts for three. Every other kind's largest element is within half a unit (E5M2: 2
to 1.75; E2M1: 2 to 1.5; int4: 8 to 7).
The line search's curvature test leaves |g(new) . s| <= 0.9 |g . s|, so the true s . y of a step along the gradient is at
least (1 - 0.9) |g| |s|, while the two rounding errors change it by up to 2 theta |g| |s|. The sign and the size of the
curvature are therefore the function's, and not the rounding's, only when 2 theta < 1 - 0.9:
    theta < 1 / 20.
  format      significant bits (forward, gradient)     theta
  float64     53, 53                                   2.2e-16   taken
  float32     24, 24                                   1.2e-7    taken
  int15       14, 14                                   1.2e-4    taken
  float16     11, 11                                   9.8e-4    taken
  bfloat16     8,  8                                   0.0078    taken
  int8         7,  7                                   0.0156    taken
  fp8          3,  3 (E4M3, above)                     0.25      refused
  int4         3,  3                                   0.25      refused
  fp4          2,  2                                   0.5       refused
  mxfp8        3,  3 (E4M3, above)                     0.25      refused
  mxfp4        2,  2                                   0.5       refused
The block-scaled formats round against the largest of 32 elements, where the others round against the tensor's: their small
elements are wrong by less, but the largest element of every block, which carries the sum, keeps no more bits. So theta is the
elements' own, the same as 'fp8''s and 'fp4''s.
A stochastic step needs none of this: 'adam' and 'sgd' only move against the gradient, so they take every format.

WHAT A FORMAT THAT IS TAKEN GIVES. The iterate, the direction and the pairs are float32 (float64's: binary64); the loss is
the rounded network's, a step function of each weight. A fit ends where no step along the direction lowers it, so its
outputs are the minimum's to within a unit in the last place of a rounded weight, which is 2^-6 (int8) to 2^-13 (int15)
of the largest weight.

A leaf over the formats' table, compiled by the member's unit alone. State: none. CARE: one compare of the solver's word a
fit; the arithmetic runs for solver='lbfgs' only, once a fit."""
from core.operand_formats import (
    OPERAND_FORMAT_LAST, operand_format_forward, operand_format_gradient, operand_format_name,
)
from core.operand_kinds import (
    OPERAND_KIND_BF16, OPERAND_KIND_E2M1, OPERAND_KIND_E4M3, OPERAND_KIND_E5M2, OPERAND_KIND_F16, OPERAND_KIND_F32,
    OPERAND_KIND_F64, OPERAND_KIND_I15, OPERAND_KIND_I4, OPERAND_KIND_I8,
)

#: x_linear/lbfgs.mojo `lb_accept`'s curvature constant
comptime _CURVATURE = Float64(0.9)


def _significant_bits(kind: Int) -> Int:
    """The significant bits a kind keeps of a tensor's largest element (an integer kind's largest code lies in the top
    binade of its range: gemm/operand_cells.mojo). 0: a kind this table does not know, which is refused."""
    if kind == OPERAND_KIND_E4M3:
        return 3  # (four, but for the largest numbers: module note)
    if kind == OPERAND_KIND_E5M2:
        return 3
    if kind == OPERAND_KIND_E2M1:
        return 2
    if kind == OPERAND_KIND_F32:
        return 24
    if kind == OPERAND_KIND_F16:
        return 11
    if kind == OPERAND_KIND_BF16:
        return 8
    if kind == OPERAND_KIND_I8:
        return 7
    if kind == OPERAND_KIND_I15:
        return 14
    if kind == OPERAND_KIND_I4:
        return 3
    if kind == OPERAND_KIND_F64:
        return 53
    return 0


def _roundoff(kind: Int) -> Float64:
    """2^-(significant bits), exactly."""
    var u = Float64(1.0)
    for _ in range(_significant_bits(kind)):  # small-loop(the bits of one element, once per 'lbfgs' fit)
        u *= 0.5
    return u


def _gradient_error(word: Int) -> Float64:
    """theta of the format whose word is `word` (module note)."""
    return _roundoff(operand_format_forward(word)) + _roundoff(operand_format_gradient(word))


def lbfgs_takes_format(word: Int) -> Bool:
    """Whether solver='lbfgs' takes the format whose word is `word` (THE RULE)."""
    return 2.0 * _gradient_error(word) < 1.0 - _CURVATURE


def lbfgs_format_refusal(estimator: String, word: Int) -> String:
    """The refusal of a format whose gradient cannot carry L-BFGS, with the formats that can, in the table's order."""
    var text = ("ValueError: mojolearn " + estimator + ": solver='lbfgs' does not take operand_format='"
        + operand_format_name(word) + "': it learns the curvature from the difference of two gradients, and the rounding of "
        + "these operands can change a gradient by " + String(_gradient_error(word)) + " of its size, where the "
        + "difference is meaningful below 0.05 only. Use solver='adam' or 'sgd', or an operand_format of [")
    var first = True
    for other in range(OPERAND_FORMAT_LAST + 1):  # small-loop(the formats, on a refusal)
        if lbfgs_takes_format(other):
            if not first:
                text += ", "
            text += "'" + operand_format_name(other) + "'"
            first = False
    return text + "]"

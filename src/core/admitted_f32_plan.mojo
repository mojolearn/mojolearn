# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The shared float32 admission's refusals and the sample-weight check.

Every refusal text begins with its exception class (lane gaps-core, 2026-12-09: the deleted doors raised these as
ValueError, the fallthrough class of `native_error_raise`; without the word every adapter raised its generic error).
"""
# TOMBSTONE-NOTE (lane gaps-core, 2026-12-09): AdmittedInputShape, AdmittedF32Plan, admitted_numeric_kind,
# admitted_f32_column, admitted_f32_shape_check, admitted_f32_byte_order, admitted_f32_order, admitted_f32_plan,
# admitted_f32_run, admitted_x_shape_error, admitted_x_shape_refuse, admitted_target_present, admitted_target_plan
# and admitted_target_shape had no caller anywhere in the repository (their Python door callers were deleted with
# bindings/); removed. Code recoverable at bdcbf79818 (src/core/admitted_f32_plan.mojo:11-178).
from core.admitted_input import admitted_check_weights_f32


def admitted_empty_refuse(name: String, shape: String, features: Bool) raises:
    """The product's one empty-input refusal (the wording of the deleted
    `_buffer._as_typed`, kept by `admit_family_refuse_empty` and
    `admitted_typed_c`): smoke 2026-11-15 found e04d904c22's bare
    "X is empty" on the shared float32 admission."""
    var what = String("feature(s)") if features else String("sample(s)")
    raise Error("ValueError: mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what
                + " (shape=" + shape + ") while a minimum of 1 is required.")


def admitted_weight_shape(rank: Int, length: Int, rows: Int) raises -> Bool:
    if rank > 1:
        raise Error("ValueError: Sample weights must be 1D array or scalar")
    var scalar = rank == 0
    if not scalar and length != rows:
        raise Error("ValueError: sample_weight.shape == (" + String(length) + ",), expected (" + String(rows) + ",)!")
    return scalar


def admitted_weights_run(input: Int, destination: Int, rows: Int, scalar: Bool) raises:
    if not admitted_check_weights_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=input),
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=destination), rows, scalar):
        raise Error("ValueError: Sample weights must contain at least one non-zero number.")

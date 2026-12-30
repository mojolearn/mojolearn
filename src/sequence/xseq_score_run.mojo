# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The refusals of the neural regressors' `score` (sequence/sequence_member.mojo, training/mlp_member.mojo):
the finite targets and the sample weights, one min/max scan for both weight refusals."""
from sequence.xseq_marshal import xseq_min_max_f32
from core.host_finite_scan import host_all_finite_f32
from sequence.xseq_steps import XseqRunF32P, xseq_run_shape_text  # lane split-build round 2: moved there unchanged


def xseq_run_vector_finite(address: Int, n: Int, name: String) raises:
    """The finiteness refusal of a metrics vector."""
    if not host_all_finite_f32(XseqRunF32P(unsafe_from_address=address), n):
        raise Error("ValueError: mojolearn metrics: " + name + " contains NaN or infinity; remove or "
                    + "replace the non-finite values first")


def xseq_run_weights_check(shape: List[Int], n: Int, address: Int) raises:
    """`_sample_weight_f32(sample_weight, n, "r2_score")`'s refusals on the
    admitted float32 weights."""
    if len(shape) != 1:
        raise Error("ValueError: mojolearn r2_score: sample_weight must be 1-D, got shape " + xseq_run_shape_text(shape))
    if shape[0] != n:
        raise Error("ValueError: mojolearn r2_score: sample_weight has " + String(shape[0])
                    + " entries for " + String(n) + " samples")
    var p = XseqRunF32P(unsafe_from_address=address)
    if not host_all_finite_f32(p, n):
        raise Error("ValueError: mojolearn r2_score: sample_weight must have finite nonnegative entries")
    # one min/max scan serves both refusals (it was run twice)
    var bounds = xseq_min_max_f32(p, n)
    if bounds[0] < Float32(0.0):
        raise Error("ValueError: mojolearn r2_score: sample_weight must have finite nonnegative entries")
    if not bounds[1] > Float32(0.0):
        raise Error("ValueError: mojolearn r2_score: sample_weight must have positive total weight")

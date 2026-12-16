# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARED LABEL AND SCORE PATHS' CALLS INTO THE SEQUENCE FAMILY'S STEP PASSES (lane split-seams-b, 2026-12-08):
core/member_sequence_steps.mojo's two functions that run sequence/xseq_steps.mojo's parallel passes
(core/sequence_steps_run.mojo, moved unchanged). In the single library the direct calls below; a split build stages
capi/split/front/core/seam_seq_steps.mojo over this file (the same names through the unit holding SEQUENCE). Once per
fit / score of a SEQUENCE classifier given lengths."""
from core.member_labels_types import MemberLabels
from sequence.sequence_steps_run import sequence_valid_step_classes, sequence_step_weights


@always_inline
def seam_sequence_valid_step_classes(mut labels: MemberLabels, mut codes: List[Int32], n: Int, steps: Int,
                                     lengths: Int) raises:
    """core/sequence_steps_run.mojo `sequence_valid_step_classes`."""
    sequence_valid_step_classes(labels, codes, n, steps, lengths)


@always_inline
def seam_sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int,
                               sw_steps: Bool) raises -> List[Float32]:
    """core/sequence_steps_run.mojo `sequence_step_weights`."""
    return sequence_step_weights(n, steps, lengths, sw, sw_steps)

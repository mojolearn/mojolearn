# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHARED SCORE PATH'S CALL INTO THE SEQUENCE FAMILY'S STEP WEIGHTS (lane split-seams-b, 2026-12-08):
core/member_sequence_steps.mojo's function that runs sequence/xseq_steps.mojo's parallel pass
(sequence/sequence_steps_run.mojo). In the single library the direct call below; a split build stages
capi/split/front/core/seam_seq_steps.mojo over this file (the same name through the unit holding SEQUENCE). Once per
score of a SEQUENCE classifier given lengths. (The valid-step classes it also carried are the core's own now:
core/member_sequence_steps.mojo `sequence_step_labels` / `sequence_step_codes`.)"""
from sequence.sequence_steps_run import sequence_step_weights


@always_inline
def seam_sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int,
                               sw_steps: Bool) raises -> List[Float32]:
    """core/sequence_steps_run.mojo `sequence_step_weights`."""
    return sequence_step_weights(n, steps, lengths, sw, sw_steps)

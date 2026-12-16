# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECURRENT CLASSIFIER'S STEP WEIGHTS IN THE CORE'S SCORE PATH (lane split-seams-b, 2026-12-08): the function of
core/member_sequence_steps.mojo that runs the sequence family's parallel step pass (sequence/xseq_steps.mojo
`xseq_run_step_weights`). core/member_sequence_steps.mojo asks it through core/seam_seq_steps.mojo (the direct call in
the single library, the nnmodels unit in a split build: `sequence_steps_run_answer`). Family code (SEQUENCE's). Once
per score of a SEQUENCE classifier given lengths. (The valid-step classes this file also ran are the core's own now:
core/member_sequence_steps.mojo `sequence_step_labels` reads the valid steps' labels only, so a padded step's label is
never encoded.)"""
from sequence.xseq_steps import xseq_run_step_weights
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_SEQ_STEP_WEIGHTS


def sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int, sw_steps: Bool) raises -> List[Float32]:
    """The score's n T step weights (`xseq_run_step_weights`): each step's validity (s < lengths[i]) times the sample
    weight (`sw`: n float32 words, or n T with `sw_steps`; 0 none). Once per score given lengths."""
    var out = List[Float32](unsafe_uninit_length=n * steps)
    xseq_run_step_weights(n, steps, Int(lengths.unsafe_ptr()), sw, sw_steps, Int(out.unsafe_ptr()))
    _ = len(lengths)
    return out^


def sequence_steps_run_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnmodels unit's answer to SEAM_SEQ_STEP_WEIGHTS (core/seam_ids_b.mojo's layout): True when `seam` is it."""
    if seam == SEAM_SEQ_STEP_WEIGHTS:
        var lengths = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))[] = (
            sequence_step_weights(seam_word(pp, np, 1), seam_word(pp, np, 2), lengths[], seam_word(pp, np, 3),
                seam_word(pp, np, 4) != 0))
        return True
    return False

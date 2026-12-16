# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECURRENT CLASSIFIER'S STEP KERNELS IN THE CORE'S LABEL AND SCORE PATHS (lane split-seams-b, 2026-12-08): the
two functions of core/member_sequence_steps.mojo that run the sequence family's parallel step passes
(sequence/xseq_steps.mojo `xseq_run_class_counts`, `xseq_run_remap_codes`, `xseq_run_step_weights`), moved here
unchanged. core/member_sequence_steps.mojo asks them through core/seam_seq_steps.mojo (the direct calls in the single
library, the nnmodels unit in a split build: `sequence_steps_run_answer`). Family code (SEQUENCE's). Once per fit /
score of a SEQUENCE classifier given lengths."""
from core.member_labels_types import MemberLabels, MEMBER_LABELS_TEXT
from sequence.xseq_steps import xseq_run_class_counts, xseq_run_remap_codes, xseq_run_step_weights
from core.seam_words import seam_word
from core.seam_ids_b import SEAM_SEQ_VALID_CLASSES, SEAM_SEQ_STEP_WEIGHTS


def sequence_valid_step_classes(mut labels: MemberLabels, mut codes: List[Int32], n: Int, steps: Int,
                                lengths: Int) raises:
    """W-SEQ-LABELS: `labels` / `codes` (the encoder's, over all n `steps` labels) cut to the classes seen at VALID
    steps (`lengths`: n float32 words), in the encoder's order, and the codes remapped to them (0 at a padded step), as
    the door's `_rnn_target(..., lengths)`. Once per such fit."""
    var k = labels.count()
    var seen = xseq_run_class_counts[DType.int32](Int(codes.unsafe_ptr()), n, steps, lengths, k)
    var mapping = List[Int](capacity=k)
    var kept = 0
    for j in range(k):  # small-loop(the encoder's classes)
        if seen[j] == 0:
            mapping.append(-1)  # on padded steps only: never read (the remap writes 0 there)
        else:
            mapping.append(kept)
            kept += 1
    if kept == k:
        # every class is seen at a valid step: only the padded steps' codes change (0)
        var same = List[Int32](unsafe_uninit_length=len(codes))
        xseq_run_remap_codes[DType.int32](Int(codes.unsafe_ptr()), n, steps, lengths, mapping, Int(same.unsafe_ptr()))
        swap(codes, same)
        return
    var out = List[Int32](unsafe_uninit_length=len(codes))
    xseq_run_remap_codes[DType.int32](Int(codes.unsafe_ptr()), n, steps, lengths, mapping, Int(out.unsafe_ptr()))
    swap(codes, out)
    if labels.dtype == MEMBER_LABELS_TEXT:
        var offsets = List[UInt64](capacity=kept)
        var text = List[UInt8]()
        for j in range(k):  # small-loop(the encoder's classes)
            if mapping[j] < 0:
                continue
            offsets.append(UInt64(len(text)))
            var one = labels.text_item(j)
            for b in range(len(one)):  # small-loop(the bytes of one class and its NUL)
                text.append(one[b])
        labels = MemberLabels(offsets^, text^)
        return
    var words = List[UInt64](capacity=kept)
    for j in range(k):  # small-loop(the encoder's classes)
        if mapping[j] >= 0:
            words.append(labels.words[j])
    labels = MemberLabels(labels.dtype, words^)


def sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int, sw_steps: Bool) raises -> List[Float32]:
    """The score's n T step weights (`xseq_run_step_weights`): each step's validity (s < lengths[i]) times the sample
    weight (`sw`: n float32 words, or n T with `sw_steps`; 0 none). Once per score given lengths."""
    var out = List[Float32](unsafe_uninit_length=n * steps)
    xseq_run_step_weights(n, steps, Int(lengths.unsafe_ptr()), sw, sw_steps, Int(out.unsafe_ptr()))
    _ = len(lengths)
    return out^


def sequence_steps_run_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """The nnmodels unit's answer to SEAM_SEQ_VALID_CLASSES / SEAM_SEQ_STEP_WEIGHTS (core/seam_ids_b.mojo's
    layouts): True when `seam` is one of them."""
    if seam == SEAM_SEQ_VALID_CLASSES:
        var labels = MutPointer[MemberLabels, MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        var codes = MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))
        sequence_valid_step_classes(labels[], codes[], seam_word(pp, np, 1), seam_word(pp, np, 2), seam_word(pp, np, 3))
        return True
    if seam == SEAM_SEQ_STEP_WEIGHTS:
        var lengths = MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 0))
        MutPointer[List[Float32], MutUntrackedOrigin](unsafe_from_address=seam_word(aa, na, 1))[] = (
            sequence_step_weights(seam_word(pp, np, 1), seam_word(pp, np, 2), lengths[], seam_word(pp, np, 3),
                seam_word(pp, np, 4) != 0))
        return True
    return False

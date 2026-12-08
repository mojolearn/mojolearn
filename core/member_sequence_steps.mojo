# SPDX-License-Identifier: Apache-2.0
"""A RECURRENT CLASSIFIER'S STEPS IN THE CORE'S LABEL AND SCORE PATHS (lane wire-core3, 2026-12-07: lane lack-b3's
WIRING W-SEQ-YVAL, W-SEQ-LABELS, W-SEQ-SCORE; mlpseq's wiring 2). Python-free.

The recurrent estimators (LSTM / GRU / RNN, family SEQUENCE) fit with `output='sequence'` read one label per STEP: y is
n x T labels (handed to the core as one vector of n T labels, sequence-major). The Python door
(bindings/xseq_neural_native_door.mojo `_rnn_target`, `_codes_against`, `xseq_rnn_sequence_score`) reads the labels of
VALID steps only when `lengths` is given: classes_ are the valid steps' labels, a padded step gets code 0 (the loss
weighs it 0), so a label used only as padding is neither a class nor refused; a validation target is coded against the
fitted classes (a label at a valid step that is not one is refused); and score weighs each step by its validity times
the sample weight. The core does the same here, on the core's own encoding (core/member_labels.mojo):

  sequence_valid_step_classes   the fit's classes cut to the valid steps' and its codes remapped (padded steps 0),
                                over the door's own parallel kernels (sequence/xseq_neural_run.mojo
                                `xseq_run_class_counts`, `xseq_run_remap_codes`);
  sequence_codes_valid          a validation target's codes (against the fitted classes): a label the fit did not see
                                at a valid step refused, padded steps 0;
  sequence_score_lengths /
  sequence_score_predict_words  the score's `lengths` keyword (packed at word 11, its float32 words from word 14:
                                core/schema/sequence.json score) re-laid as the PREDICT words (lengths, h_0, c_0
                                headers at 11 / 14 / 17, data from 20: sequence/sequence_member.mojo `_c_arrays`);
  sequence_step_weights         the score's step weights (`xseq_run_step_weights`: validity times the sample weight).

Cost: each runs once per fit / score of a SEQUENCE classifier that gives lengths (or a validation target), over the
n T labels split across the host's cores (the door's passes); nothing for any other family or call.
"""
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# lane split-build round 2: the model-free helpers' own module (moved unchanged), so this file compiles no model glue
from sequence.xseq_steps import xseq_run_class_counts, xseq_run_remap_codes, xseq_run_step_weights

#: the score's `lengths` header word (core/schema/sequence.json score: pack matrix_words 11) and the PREDICT words'
#: count before the array headers (sequence/sequence_member.mojo _PREDICT_WORDS)
comptime SEQUENCE_SCORE_LENGTHS_WORD = 11
comptime _PREDICT_WORDS = 11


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


def sequence_codes_valid(mut codes: List[Int32], n: Int, steps: Int, lengths: Int, what: String) raises:
    """W-SEQ-YVAL: a validation target's codes against the fitted classes (core/member_labels.mojo
    `member_labels_codes`: -1 a label the fit did not see): such a label at a VALID step refused (the door's
    `_codes_against` refusal), every padded step's code 0 (`lengths`: n float32 words; 0 every step valid). Row tasks
    across the host's cores; once per fit given a validation target."""
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(codes.unsafe_ptr()))
    var lp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=lengths if lengths != 0 else Int(
        codes.unsafe_ptr()))
    var has_lens = lengths != 0
    var tasks = host_predict_task_count_work(max(1, n), max(1, n * steps))
    var chunk = host_predict_chunk(max(1, n), tasks)
    var bad = List[Int](length=max(tasks, 1), fill=0)
    var bp = bad.unsafe_ptr()

    def task(worker: Int) {imm p, imm lp, imm bp, imm has_lens, imm n, imm steps, imm chunk}:
        for i in range(worker * chunk, min((worker + 1) * chunk, n)):
            var valid = steps
            if has_lens:
                valid = min(max(Int(lp[i]), 0), steps)
            for s in range(steps):
                if s >= valid:
                    p[i * steps + s] = 0
                elif p[i * steps + s] < 0:
                    bp[worker] = 1

    host_parallelize(task, tasks)
    for worker in range(len(bad)):  # driver-loop: over the host tasks' answers
        if bad[worker] != 0:
            raise Error("ValueError: " + what + " holds a label which is not one of the fitted classes")
    _ = len(codes)


def sequence_score_lengths(options: List[Float64]) -> List[Float32]:
    """W-SEQ-SCORE: the score's `lengths` keyword (its matrix_words header at word 11: given, rows, cols; its float32
    words packed two per word from word 14), one copy; empty when not given. Once per score."""
    var at = SEQUENCE_SCORE_LENGTHS_WORD
    if len(options) < at + 3 or options[at] != 1.0:
        return List[Float32]()
    var count = Int(options[at + 1]) * max(Int(options[at + 2]), 1)
    if len(options) < at + 3 + member_words_f32_slots(count):
        return List[Float32]()
    return member_words_take_f32(Int(options.unsafe_ptr()), at + 3, count)


def sequence_score_predict_words(options: List[Float64]) -> List[Float64]:
    """The PREDICT words a SEQUENCE classifier's composed score hands its predict when `lengths` is given: the score's
    first eleven words (its call words), the lengths header at 11 and its packed data from word 20, h_0 / c_0 absent
    (headers 14 / 17 zero), as the member's `_c_arrays` reads a predict (three heads). One copy of n / 2 words, once
    per such score."""
    var at = SEQUENCE_SCORE_LENGTHS_WORD
    var count = Int(options[at + 1]) * max(Int(options[at + 2]), 1)
    var slots = member_words_f32_slots(count)
    var words = List[Float64](length=_PREDICT_WORDS + 9 + slots, fill=0.0)
    for k in range(min(_PREDICT_WORDS, len(options))):  # small-loop(the predict's eleven call words)
        words[k] = options[k]
    words[at] = options[at]
    words[at + 1] = options[at + 1]
    words[at + 2] = options[at + 2]
    for k in range(slots):  # small-loop(the lengths' packed words: n / 2), once per score
        words[_PREDICT_WORDS + 9 + k] = options[at + 3 + k]
    return words^


def sequence_step_weights(n: Int, steps: Int, lengths: List[Float32], sw: Int, sw_steps: Bool) raises -> List[Float32]:
    """The score's n T step weights (`xseq_run_step_weights`): each step's validity (s < lengths[i]) times the sample
    weight (`sw`: n float32 words, or n T with `sw_steps`; 0 none). Once per score given lengths."""
    var out = List[Float32](unsafe_uninit_length=n * steps)
    xseq_run_step_weights(n, steps, Int(lengths.unsafe_ptr()), sw, sw_steps, Int(out.unsafe_ptr()))
    _ = len(lengths)
    return out^

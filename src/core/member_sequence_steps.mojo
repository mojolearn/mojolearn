# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RECURRENT CLASSIFIER'S STEPS IN THE CORE'S LABEL AND SCORE PATHS (lane wire-core3, 2026-12-07: lane lack-b3's
WIRING W-SEQ-YVAL, W-SEQ-LABELS, W-SEQ-SCORE; mlpseq's wiring 2). Python-free.

The recurrent estimators (LSTM / GRU / RNN, family SEQUENCE) fit with `output='sequence'` read one label per STEP: y is
(n, T) labels (integers, floats, bools or TEXT; row-major, column-major as R, Julia and MATLAB hold it, or one vector
of n T labels in sequence order). Only the labels of VALID steps are read when `lengths` is given: classes_ are the
valid steps' labels, a padded step gets code 0 (the loss weighs it 0), so a label at a padded step is neither a class
nor checked (it need not be a valid label at all); a validation target is coded against the fitted classes (a label at
a valid step that is not one is refused); and score weighs each step by its validity times the sample weight. The core
does it here, on the core's own encoding (core/member_labels.mojo):

  sequence_step_labels          the labels of the valid steps as one contiguous vector in sequence order (a view of
                                the caller's words when every step is valid and y is row-major, else one gather),
                                each length checked before it bounds a read; the fit's encode, partial_fit's coding,
                                the validation target's and the score's coding read it;
  sequence_step_codes           those labels' codes laid out as n x T (0 at a padded step), a label the fit did not
                                see refused where the caller names the target (validation_data's y_val);
  sequence_score_lengths /
  sequence_score_predict_words  the score's `lengths` keyword (packed at word 11, its float32 words from word 14:
                                core/schema/sequence.json score) re-laid as the PREDICT words (lengths, h_0, c_0
                                headers at 11 / 14 / 17, data from 20: sequence/sequence_member.mojo `_c_arrays`);
  sequence_step_weights         the score's step weights (`xseq_run_step_weights`: validity times the sample weight);
  handed_*                      the same of labels and weights in slots of the hand-off store, made there.

Cost: each runs once per fit / partial_fit step / score of a SEQUENCE classifier fitted with output='sequence' (or
given a validation target), over the n T labels split across the host's cores; nothing for any other family or call.
A row-major y with every step valid is read in place (no copy: the fit's cost before this module was the same view).
"""
from std.memory import unsafe_memcpy
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberMatrix, MEMBER_HOME_HANDOFF
from core.member_dtypes import MEMBER_I32
from core.io.io_words import member_handoff_steps_filled  # lane w1150: `handed_step_labels`
# audit w1152a: `handed_score_weights`
from core.fold_x_word import fold_x_slot
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_words import member_handoff_class_weight_rows
from core.io.io_core import member_handoff_home, member_handoff_new, member_word_view, member_x_word
from core.io.io_answer import member_handoff_largest
from core.member_lengths_there import member_lengths_check, member_lengths_marks  # lane w1183
from core.member_predict_dst import member_handoff_placed, member_left_keep
from core.member_dtypes import member_dtype_bytes
from core.member_handed_y import handed_labels
from core.member_partial_there import handed_partial_labels  # lane w1152: `handed_partial_step_labels`
from core.member_schema_types import SchemaValue
from core.member_predict_dst import MemberLeft
from core.member_labels_types import MemberLabels, MEMBER_LABELS_TEXT
from core.cluster_member_words import member_words_append_f32, member_words_take_f32, member_words_f32_slots
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# lane split-seams-b: the function that runs the sequence family's step weights (sequence/xseq_steps.mojo) is asked
# through core/seam_seq_steps.mojo (inlined direct calls in the single library; the unit holding SEQUENCE in a split
# build); this shared module imports no family code
from core.seam_seq_steps import seam_sequence_step_weights

#: the score's `lengths` header word (core/schema/sequence.json score: pack matrix_words 11) and the PREDICT words'
#: count before the array headers (sequence/sequence_member.mojo _PREDICT_WORDS)
comptime SEQUENCE_SCORE_LENGTHS_WORD = 11
comptime _PREDICT_WORDS = 11
#: the dtype word's column-major bit (capi MOJOLEARN_LAYOUT_COLUMN_MAJOR; core/member_host_door.mojo's
#: MEMBER_LAYOUT_COLUMN_MAJOR) and the dtype part of the word
comptime _COLUMN_MAJOR = 256
comptime _DTYPE_PART = 255
#: the recurrent member's own words for a per-step y of another shape (sequence/sequence_member.mojo `_fit_c_views`)
comptime SEQUENCE_STEP_SHAPE_WORDS = "ValueError: y must have shape (n_samples, n_timesteps): one label per step"
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _step_starts(lengths: Int, n: Int, steps: Int, operation: String, mut starts: List[Int]) raises:
    """Each sequence's first position among the valid steps (`starts`, n + 1 words: starts[n] is the valid step count)
    from `lengths` (n float32 words). Each length is checked before it bounds any read: a whole number from 1 to
    `steps`, refused in the recurrent fit's own words (sequence/lengths.mojo `recurrent_length_valid`, the same test:
    the shared core imports no family module). Serial by nature: each start is the one before plus a length (n adds,
    once per call)."""
    starts = List[Int](unsafe_uninit_length=n + 1)
    starts[0] = 0
    var lp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=lengths)
    for i in range(n):  # driver-loop: over the sequences (a running sum of their lengths)
        var v = lp[unsafe_offset=i]
        var whole = 0
        if v >= Float32(1) and v < Float32(Int.MAX):  # NaN fails here; the float32 bound is read as recurrent_length_valid
            whole = Int(v)
        if whole < 1 or whole > steps or Float32(whole) != v:
            raise Error("ValueError: " + operation + ": every length must be a whole number from 1 to the sequence "
                + "length " + String(steps))
        starts[i + 1] = starts[i] + whole


def _handed_steps(route: DeviceRoute, y: MemberMatrix, n: Int, steps: Int, lengths: Int, lengths_count: Int,
                  operation: String, mut held: List[MemberLeft]) raises -> MemberMatrix:
    """The labels a step of the hand-off view `y`, n x `steps` or one column of them, as one column a device coding reads
    (lane w1150): `sequence_step_labels` of a slot, with its refusals, a length's by the name `operation`. With `lengths` (n
    float32 words at a host address or in the slot a word below 0 names; 0: none) a padded step takes its sequence's first
    label, in a slot `held` owns, so that the valid steps' labels alone are read."""
    if steps < 1 or y.rows * y.cols != n * steps or (y.cols != 1 and (y.rows != n or y.cols != steps)):
        raise Error(SEQUENCE_STEP_SHAPE_WORDS)
    var line = MemberMatrix(y.data, n * steps, 1, y.dtype)
    line.home = MEMBER_HOME_HANDOFF
    if lengths != 0:
        if lengths_count != n:
            raise Error("ValueError: lengths must hold one length per sequence (" + String(n) + ")")
        # (each length checked before the device reads by it, there too: lane w1183. Host lengths were walked here)
        member_lengths_check(route, lengths, n, steps, operation)
        var filled = member_handoff_steps_filled(route, line, steps, lengths)
        line = filled.view()
        held.append(MemberLeft(filled^))
    return line


def _step_codes_view(line: MemberMatrix, n: Int, steps: Int) -> MemberMatrix:
    """The slot of the coded column `line` as the member reads it: n x `steps` int32 codes."""
    var codes = MemberMatrix(line.data, n, steps, MEMBER_I32)
    codes.home = MEMBER_HOME_HANDOFF
    return codes


def handed_step_labels(route: DeviceRoute, mut y: MemberMatrix, n: Int, steps: Int, lengths: Int, lengths_count: Int,
                       est: String, mut held: List[MemberLeft]) raises -> MemberLabels:
    """`sequence_step_labels`, the coding and `sequence_step_codes` of a fit's label a step in the hand-off view `y`, n x
    `steps` labels or one column of them (lane w1150; core/member_handed_y.mojo `handed_labels`): the refusals are theirs.
    With `lengths` (n float32 words; 0: none) the valid steps' labels alone are classes: a padded step takes its sequence's
    first label before the coding, and the loss weighs it 0. `y` becomes the view of the n x `steps` codes, in a slot `held`
    owns. Once per such fit."""
    var line = _handed_steps(route, y, n, steps, lengths, lengths_count, String("fit"), held)
    var labels = handed_labels(route, line, est, held)
    y = _step_codes_view(line, n, steps)
    return labels^


def handed_partial_step_labels(route: DeviceRoute, known: List[MemberLabels], given: List[SchemaValue], mut y: MemberMatrix,
                               n: Int, steps: Int, lengths: Int, lengths_count: Int, est: String,
                               mut held: List[MemberLeft], mut table: List[MemberLabels]) raises -> Int:
    """`handed_step_labels` of a partial_fit's batch (lane w1152): the first call's valid labels fix the classes, `table`; a
    later call's are coded against `known`, the record's, and one that is not among them is refused in the host's words
    (core/member_partial_there.mojo `handed_partial_labels`). Returns the class count. Once per such step."""
    var line = _handed_steps(route, y, n, steps, lengths, lengths_count, String("fit"), held)
    var count = handed_partial_labels(route, known, False, given, line, est, held, table)
    y = _step_codes_view(line, n, steps)
    return count


def handed_score_steps(route: DeviceRoute, y: MemberMatrix, n: Int, steps: Int, lengths: Int,
                       mut held: List[MemberLeft]) raises -> MemberMatrix:
    """The labels a step of a score's y in a slot (audit w1152a), as the one column the score's coding reads
    (core/member_score_there.mojo `score_codes_there`): `_handed_steps` of the n `lengths` (0: none). Once per such score."""
    return _handed_steps(route, y, n, steps, lengths, n, String("score"), held)


def handed_score_weights(route: DeviceRoute, n: Int, steps: Int, lengths: Int, weights: MemberMatrix,
                         mut held: List[MemberLeft]) raises -> Int:
    """`sequence_step_weights` where a score's weights lie (audit w1152a): the address word of the n x `steps` float32 step
    weights, in a slot `held` owns, each step's validity (`lengths`, checked, at a host address or in the slot a word below 0
    names; 0: every step) times its sequence's weight in the hand-off view `weights` (none: 1); the weights' own word where a
    row is one step, and 0 for no weight at all. The validity and the products are the device's (XP_DEV_STEPS_FILLED,
    XP_DEV_PLACED, XP_DEV_LABELS, XP_DEV_CLASS_WEIGHT_ROWS). Once per such score."""
    var given = weights.given()
    if steps < 2 or (not given and lengths == 0):
        return member_x_word(weights) if given else 0
    var spread = 0
    if given:
        # each sequence's weight at every one of its steps. (The slot is the caller's: `each` names it and frees nothing)
        var each = member_handoff_adopt(route, weights)
        spread = member_left_keep(held, member_handoff_new(route, n, steps))
        member_handoff_placed(route, each, spread, n, List[Int](length=steps, fill=0), List[Int](length=steps, fill=1))
        if lengths == 0:
            return spread
    # 1 at a valid step, 0 at a padded one, made there (lane w1183: they were made on the host and went up, a word a step)
    var valid = member_lengths_marks(route, lengths, n, steps)
    if not given:
        return member_left_keep(held, valid^)
    var marks = MemberLeft(valid^)
    var codes = MemberLeft(member_handoff_largest(marks.slot, 2))  # the same marks as int32 codes
    _ = marks.slot.given()  # read by the launch above
    var shares: List[Float32] = [0.0, 1.0]
    var word = member_left_keep(held, member_handoff_class_weight_rows(route, codes.slot.view(), shares, fold_x_slot(spread)))
    _ = codes.slot.given()  # read by the launch above
    return word


def sequence_step_labels(y: MemberMatrix, n: Int, steps: Int, lengths: Int, lengths_count: Int, operation: String,
                         mut starts: List[Int], mut held: List[UInt8]) raises -> MemberMatrix:
    """The labels of a per-step y at its VALID steps, as one contiguous vector of labels in sequence order (sequence 0's
    valid steps, then sequence 1's, ...), in y's own dtype (its column-major bit cleared). `y`: n x `steps` labels as
    (n, steps) rows (row-major with its stride, or column-major: dtype | 256) or one vector of n `steps` labels (a
    column or a row); any other shape is refused in the recurrent member's words. `lengths`: n float32 words (0: every
    step valid), `lengths_count` their count; with lengths, `starts` gets each sequence's first position among the valid
    steps (`_step_starts`; empty without lengths), which `sequence_step_codes` reads. A padded step's label is never
    read. Answers a view of the caller's words (no copy) when every step is valid and y is row-major and contiguous;
    otherwise the labels are gathered once into `held` (numbers: each sequence's words across the host's cores; TEXT:
    one walk of the packed values, serial by nature, as the text encoder that reads them is). Once per call."""
    var cols = max(y.cols, 1)  # (a vector may come as cols 0, a C caller's rank-1 form)
    var count = y.rows * cols
    var matrix = cols == steps and y.rows == n and cols > 1 and y.rows > 1
    var vector = cols == 1 or y.rows == 1
    if steps < 1 or count != n * steps or not (matrix or vector):
        raise Error(SEQUENCE_STEP_SHAPE_WORDS)
    if lengths != 0 and lengths_count != n:
        raise Error("ValueError: lengths must hold one length per sequence (" + String(n) + ")")
    starts = List[Int]()
    var total = count
    if lengths != 0:
        _step_starts(lengths, n, steps, operation, starts)
        total = starts[n]
    var column_major = matrix and (y.dtype & _COLUMN_MAJOR) != 0
    var keep = y.dtype & ~_COLUMN_MAJOR  # the dtype and its other marks (TEXT_OBJECTS), row-major now
    if (y.dtype & _DTYPE_PART) == MEMBER_LABELS_TEXT:
        if lengths == 0 and not column_major:
            return MemberMatrix(y.data, count, 1, keep)  # the packed values are already in sequence order
        _text_steps(y.data, n, steps, column_major, starts, total, held)
        return MemberMatrix(Int(held.unsafe_ptr()), total, 1, keep)
    var b = member_dtype_bytes(y.dtype)
    if b == 0:
        raise Error("TypeError: mojolearn core: class labels of dtype " + String(y.dtype & _DTYPE_PART) + " are not "
            + "labels the core encodes (numbers, bools or TEXT); hand the core class codes with their class count")
    var first = y.data + y.offset * y.stride * b
    # label (i, s) sits at first + i * row_jump + s * step_jump (bytes)
    var row_jump: Int
    var step_jump: Int
    if column_major:
        row_jump = b
        step_jump = n * b
    elif matrix:
        row_jump = y.stride * b
        step_jump = b
    elif y.cols == 1 and y.rows > 1:
        step_jump = max(y.stride, 1) * b
        row_jump = steps * step_jump
    else:
        step_jump = b
        row_jump = steps * b
    if lengths == 0 and step_jump == b and row_jump == steps * b:
        return MemberMatrix(first, count, 1, keep)
    held = List[UInt8](unsafe_uninit_length=max(total * b, 1))  # every word is written by the gather
    var dst = Int(held.unsafe_ptr())
    var at = Int(starts.unsafe_ptr())
    var has_lens = lengths != 0
    var tasks = host_predict_task_count_work(max(1, n), max(1, total))
    var chunk = host_predict_chunk(max(1, n), tasks)

    def _gather(t: Int) {imm first, imm row_jump, imm step_jump, imm b, imm dst, imm at, imm has_lens, imm n, imm steps,
                         imm chunk}:
        var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's sequences
            var lo = sp[unsafe_offset=i] if has_lens else i * steps
            var valid = (sp[unsafe_offset=i + 1] - lo) if has_lens else steps
            var src = first + i * row_jump
            if step_jump == b:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + lo * b), src=_U8P(unsafe_from_address=src),
                              count=valid * b)
            else:
                for s in range(valid):  # native input marshaling: one sequence's valid labels
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + (lo + s) * b),
                                  src=_U8P(unsafe_from_address=src + s * step_jump), count=b)

    host_parallelize(_gather, tasks)
    _ = len(starts)  # read by the tasks through `at`
    return MemberMatrix(dst, total, 1, keep)


def _text_steps(data: Int, n: Int, steps: Int, column_major: Bool, starts: List[Int], total: Int,
                mut held: List[UInt8]):
    """`sequence_step_labels` for TEXT labels: the n `steps` NUL-ended values packed at `data` (row-major, or column-
    major: value (i, s) is the (s n + i)-th) copied at the valid steps (`starts`; empty: every step) into `held`, in
    sequence order, each with its NUL. One walk finds every value's first byte (a value's start is the byte after the
    one before's NUL: serial by nature), one pass copies; once per call given TEXT labels that are padded or
    column-major."""
    var count = n * steps
    var src = _U8P(unsafe_from_address=data)
    var at = List[Int](unsafe_uninit_length=count + 1)
    var p = 0
    for k in range(count):  # native input marshaling: the packed values' NULs, one walk
        at[k] = p
        while src[unsafe_offset=p] != 0:  # native input marshaling: one value's bytes
            p += 1
        p += 1
    at[count] = p
    var has_lens = len(starts) > 0
    var bytes = 0
    for i in range(n):  # native input marshaling: the valid values' bytes, counted
        var valid = (starts[i + 1] - starts[i]) if has_lens else steps
        for s in range(valid):  # native input marshaling: one sequence's valid values
            var k = s * n + i if column_major else i * steps + s
            bytes += at[k + 1] - at[k]
    held = List[UInt8](unsafe_uninit_length=max(bytes, 1))
    var q = 0
    for i in range(n):  # native input marshaling: the valid values copied in sequence order
        var valid = (starts[i + 1] - starts[i]) if has_lens else steps
        for s in range(valid):  # native input marshaling: one sequence's valid values
            var k = s * n + i if column_major else i * steps + s
            var size = at[k + 1] - at[k]
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(held.unsafe_ptr()) + q),
                          src=_U8P(unsafe_from_address=data + at[k]), count=size)
            q += size
    _ = total


def sequence_step_codes(mut codes: List[Int32], n: Int, steps: Int, starts: List[Int], unknown: String) raises:
    """The codes of `sequence_step_labels`' labels (one per valid step, in sequence order) laid out as the member reads
    them: n x `steps` int32, row-major, code 0 at a padded step (`starts`, that call's; empty: every step valid and the
    codes are already n x `steps`, left in place). `unknown` non-empty: a code -1 (a label the fit did not see:
    core/member_labels.mojo `member_labels_codes`) is refused as "<unknown> holds a label which is not one of the
    fitted classes" (validation_data's y_val); empty: codes are taken as they are (a fit's own encode; a score, where
    such a label is a miss). Row tasks across the host's cores; once per call."""
    var has_lens = len(starts) > 0
    var check = unknown.byte_length() > 0
    if not has_lens and not check:
        return
    var tasks = host_predict_task_count_work(max(1, n), max(1, n * steps))
    var chunk = host_predict_chunk(max(1, n), tasks)
    var bad = List[Int](length=max(tasks, 1), fill=0)
    var bp = Int(bad.unsafe_ptr())
    var out = List[Int32]()
    if has_lens:
        out = List[Int32](unsafe_uninit_length=max(n * steps, 1))  # every word is written below
    var src = Int(codes.unsafe_ptr())
    var dst = Int(out.unsafe_ptr()) if has_lens else src
    var at = Int(starts.unsafe_ptr())

    def _lay(t: Int) {imm src, imm dst, imm at, imm bp, imm has_lens, imm check, imm n, imm steps, imm chunk}:
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=src)
        var op = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dst)
        var sp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native input marshaling: this task's sequences
            var lo = sp[unsafe_offset=i] if has_lens else i * steps
            var valid = (sp[unsafe_offset=i + 1] - lo) if has_lens else steps
            for s in range(valid):  # native input marshaling: one sequence's valid steps
                var c = cp[unsafe_offset=lo + s]
                if check and c < 0:
                    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bp)[unsafe_offset=t] = 1
                op[unsafe_offset=i * steps + s] = c
            for s in range(valid, steps):  # native input marshaling: one sequence's padded steps
                op[unsafe_offset=i * steps + s] = 0

    host_parallelize(_lay, tasks)
    _ = len(codes)  # read by the tasks through `src`
    _ = len(starts)
    for t in range(len(bad)):  # driver-loop: over the host tasks' answers
        if bad[t] != 0:
            raise Error("ValueError: " + unknown + " holds a label which is not one of the fitted classes")
    if has_lens:
        swap(codes, out)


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


def sequence_score_slot(options: List[Float64], mut count: Int) -> Int:
    """The address word of the slot a score's `lengths` lie in (lane w1183; core/member_lent.mojo THE SLOT FORM: the header's
    given word, below 0) and their `count`; 0 for lengths packed as numbers, or none. One compare."""
    var at = SEQUENCE_SCORE_LENGTHS_WORD
    if len(options) < at + 3 or options[at] >= 0.0:
        return 0
    count = Int(options[at + 1]) * max(Int(options[at + 2]), 1)
    return Int(options[at])


def sequence_score_words_home(route: DeviceRoute, options: List[Float64]) raises -> List[Float64]:
    """`options` with a score's `lengths` that lie in a slot packed as numbers: brought home, once and counted, for a score
    whose predictions or targets are on the host after all. Once per such score."""
    var at = SEQUENCE_SCORE_LENGTHS_WORD
    var words = options.copy()
    var count = 0
    var there = sequence_score_slot(options, count)
    if there == 0:
        return words^
    var home = member_handoff_home(route, member_word_view(there, count, 1))
    words[at] = 1.0
    member_words_append_f32(words, Int(home.unsafe_ptr()), count)
    _ = len(home)  # read through its address above
    return words^


def sequence_score_predict_words(options: List[Float64]) -> List[Float64]:
    """The PREDICT words a SEQUENCE classifier's composed score hands its predict when `lengths` is given: the score's
    first eleven words (its call words), the lengths header at 11 and its packed data from word 20, h_0 / c_0 absent
    (headers 14 / 17 zero), as the member's `_c_arrays` reads a predict (three heads). One copy of n / 2 words, once
    per such score; of lengths in a slot the header alone, which names it."""
    var at = SEQUENCE_SCORE_LENGTHS_WORD
    var count = Int(options[at + 1]) * max(Int(options[at + 2]), 1)
    var slots = member_words_f32_slots(count) if options[at] > 0.0 else 0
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
    weight (`sw`: n float32 words, or n T with `sw_steps`; 0 none). Once per score given lengths. (Lane split-seams-b:
    the body is core/sequence_steps_run.mojo's, through core/seam_seq_steps.mojo.)"""
    return seam_sequence_step_weights(n, steps, lengths, sw, sw_steps)

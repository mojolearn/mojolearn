# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXTS OF A FIT'S LABELS, SAID AS NUMBERS (core/label_values.mojo, the form of texts), for a member that is handed
class codes and measures the texts they stand for: UMAP(target_metric='string'), the edit distance of two labels.

  its own fit by the C door         lent in `MemberCall.labels_told` (core/member_host_door.mojo `_fit_steps`), host float32
                                    words read during the call only
  a fit a meta-estimator makes      among the option words of that fit, as the numbers of number labels are
                                    (core/meta_words.mojo META_VALUES_MARK)

A text is said once however many rows hold it. Characters are what Python's str counts. No other fit pays more than one
family compare (`member_label_texts_asked`). Metadata of one fit; no Python, no state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_families import MEMBER_FAMILY_MANIFOLD
from core.member_labels_types import MemberLabels
from core.nan_canon import nan_f32
from core.step_words import StepWords
from core.utf8_points import utf8_points_at

#: UMAP's NEW word of its target metric and its codes of the two that read y as labels, 'categorical' and 'string'
#: (umap/manifold_member.mojo MF_TARGET_WORD, MF_TARGET_STRING; core imports no family)
comptime _UMAP_TARGET_WORD = 16
comptime _UMAP_TARGET_CATEGORICAL = 0.0
comptime _UMAP_TARGET_STRING = 16.0

#: `member_label_reads`: y is not labels to it; it reads which of them is the number -1; it reads their texts
comptime LABEL_READS_NONE = 0
comptime LABEL_READS_NUMBERS = 1
comptime LABEL_READS_TEXTS = 2

#: float32 holds every whole number up to here
comptime _MOST = 16777216
comptime MEMBER_LABEL_TEXTS_REFUSED = "ValueError: UMAP target_metric='string' reads one text per row of y: at most 16777215 different texts, each of at most 16777215 characters"


@always_inline
def member_label_reads(family: Int, settings: List[Float64]) -> Int:
    """What a fit of this state reads of the labels its class codes stand for (LABEL_READS_*). One family compare for every
    other family."""
    if family != MEMBER_FAMILY_MANIFOLD or len(settings) <= _UMAP_TARGET_WORD:
        return LABEL_READS_NONE
    if settings[_UMAP_TARGET_WORD] == _UMAP_TARGET_STRING:
        return LABEL_READS_TEXTS
    return LABEL_READS_NUMBERS if settings[_UMAP_TARGET_WORD] == _UMAP_TARGET_CATEGORICAL else LABEL_READS_NONE


@always_inline
def member_label_texts_asked(family: Int, settings: List[Float64]) -> Bool:
    """Whether a FIT of this state reads the texts of its labels. One family compare for every other family."""
    return member_label_reads(family, settings) == LABEL_READS_TEXTS


def member_label_texts(labels: MemberLabels) raises -> List[Float32]:
    """TEXT classes in the form above, decoded across the host's cores; empty for labels that are numbers. More texts, or
    more characters in one, than float32 counts exactly are refused in words. Once per fit that reads them."""
    var told = List[Float32]()
    if not labels.is_text():
        return told^
    var k = labels.count()
    var bytes = Int(labels.text.unsafe_ptr())
    var tasks = host_predict_task_count_work(k, 8 * len(labels.text))
    var chunk = host_predict_chunk(k, tasks)
    told.resize(2 + k, Float32(k))
    told[0] = nan_f32()
    var counts = StepWords(told.unsafe_ptr())

    def count(t: Int) {imm}:
        for c in range(t * chunk, min((t + 1) * chunk, k)):  # this task's texts
            var start = Int(labels.words[c])
            var stop = Int(labels.words[c + 1]) if c + 1 < k else len(labels.text)
            counts.store(2 + c, Float32(len(utf8_points_at(bytes + start, stop - start - 1))))  # less its NUL

    host_parallelize(count, tasks)
    var starts = List[Int](capacity=k + 1)
    starts.append(2 + k)
    for c in range(k):  # a chain: a text starts where the one before it ends
        if k >= _MOST or told[2 + c] >= Float32(_MOST):
            raise Error(MEMBER_LABEL_TEXTS_REFUSED)
        starts.append(starts[c] + Int(told[2 + c]))
    told.resize(starts[k], Float32(0.0))
    var held = StepWords(told.unsafe_ptr())

    def spell(t: Int) {imm}:
        for c in range(t * chunk, min((t + 1) * chunk, k)):  # this task's texts
            var start = Int(labels.words[c])
            var stop = Int(labels.words[c + 1]) if c + 1 < k else len(labels.text)
            var points = utf8_points_at(bytes + start, stop - start - 1)
            for i in range(len(points)):  # small-loop(the characters of one text)
                held.store(starts[c] + i, Float32(points[i]))

    host_parallelize(spell, tasks)
    _ = len(labels.text)  # read through its address above
    _ = len(told)  # written through its address above
    return told^

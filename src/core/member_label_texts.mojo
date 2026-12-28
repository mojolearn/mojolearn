# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TEXTS OF A FIT'S LABELS, SAID AS NUMBERS, for a member that is handed class codes and measures the texts they
stand for: UMAP(target_metric='string'), the edit distance of two labels. The C door lends them to that member's FIT in
`MemberCall.labels_told` (core/member_abi.mojo: labels as numbers, host float64 words read during the call only):

  [0]           K, the classes
  [1 .. K]      the characters of each class's text, in class order
  [1 + K ..]    the texts' characters as Unicode code points, one text after another

A text is said once however many rows hold it. Characters are what Python's str counts. No other fit pays more than one
family compare (`member_label_texts_asked`). Metadata of one fit; no Python, no state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_families import MEMBER_FAMILY_MANIFOLD
from core.member_labels_types import MemberLabels
from core.utf8_points import utf8_points_at

#: UMAP's NEW word of its target metric and the code of 'string' (umap/manifold_member.mojo MF_TARGET_WORD,
#: MF_TARGET_STRING; core imports no family)
comptime _UMAP_TARGET_WORD = 16
comptime _UMAP_TARGET_STRING = 16.0


@always_inline
def member_label_texts_asked(family: Int, settings: List[Float64]) -> Bool:
    """Whether a FIT of this state reads the texts of its labels. One family compare for every other family."""
    return (family == MEMBER_FAMILY_MANIFOLD and len(settings) > _UMAP_TARGET_WORD
            and settings[_UMAP_TARGET_WORD] == _UMAP_TARGET_STRING)


def member_label_texts(labels: MemberLabels) -> List[Float64]:
    """The words above of TEXT classes, decoded across the host's cores; empty for labels that are numbers. Once per
    such fit."""
    var words = List[Float64]()
    if not labels.is_text():
        return words^
    var k = labels.count()
    var bytes = Int(labels.text.unsafe_ptr())
    var tasks = host_predict_task_count_work(k, 8 * len(labels.text))
    var chunk = host_predict_chunk(k, tasks)
    words.resize(1 + k, Float64(k))
    var counts = words.unsafe_ptr()

    def count(t: Int) {imm}:
        for c in range(t * chunk, min((t + 1) * chunk, k)):  # this task's texts
            var start = Int(labels.words[c])
            var stop = Int(labels.words[c + 1]) if c + 1 < k else len(labels.text)
            counts.unsafe_store(1 + c, Float64(len(utf8_points_at(bytes + start, stop - start - 1))))  # less its NUL

    host_parallelize(count, tasks)
    var starts = List[Int](capacity=k + 1)
    starts.append(1 + k)
    for c in range(k):  # a chain: a text starts where the one before it ends
        starts.append(starts[c] + Int(words[1 + c]))
    words.resize(starts[k], 0.0)
    var held = words.unsafe_ptr()

    def spell(t: Int) {imm}:
        for c in range(t * chunk, min((t + 1) * chunk, k)):  # this task's texts
            var start = Int(labels.words[c])
            var stop = Int(labels.words[c + 1]) if c + 1 < k else len(labels.text)
            var points = utf8_points_at(bytes + start, stop - start - 1)
            for i in range(len(points)):  # small-loop(the characters of one text)
                held.unsafe_store(starts[c] + i, Float64(points[i]))

    host_parallelize(spell, tasks)
    _ = len(labels.text)  # read through its address above
    return words^

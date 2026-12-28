# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's TARGET OF TEXTS (`target_metric='string'`): a y of one text a row. umap-learn 0.6.1 (umap_.py `fit`,
distances.py `get_discrete_params`, `levenshtein`; read for behaviour only) builds no neighbor graph over such a y, so
no tie of a neighbor search arises: it multiplies every edge i-j of the data's graph by exp(-scale d(y_i, y_j)), d the
edit distance over a third of the longest text (umap/text_cells.mojo), scale = 2.5 / (1 - target_weight), then resets
the local connectivity, as for 'categorical', 'ordinal' and 'count' (umap/target_places.mojo).

THE FORM. Texts are ragged and a target crosses the operations table, the state and the model file as rows x dims
float32 words, so the texts stand in that block, each of them once however many rows hold it:

  [n]    each row's text, numbered 0 .. K - 1
  [1]    K, the texts
  [K]    their characters' counts
  [..]   their characters as Unicode code points, one text after another, then zeros to a whole number of columns

Every word is a whole number below 2^24, which float32 holds exactly (a code point is below 2^21). The words after the
n are core/member_label_texts.mojo's, told with the fit;umap/manifold_member.mojo `_texts_joined` joins the two.

One host body for both columns: no device import."""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.label_values import LABEL_TEXTS_REFUSED as UMAP_TEXTS_REFUSED
from core.step_words import StepWords


struct UmapTexts(Copyable, Movable):
    """A target of texts, read back from its form: each row's text, where each text's characters start (one more word
    ends the last), the characters, and the length of the longest text that a row holds."""
    var codes: List[Int32]
    var starts: List[Int32]
    var points: List[Int32]
    var longest: Int

    def __init__(out self, var codes: List[Int32], var starts: List[Int32], var points: List[Int32], longest: Int):
        self.codes = codes^
        self.starts = starts^
        self.points = points^
        self.longest = longest

    def classes(self) -> Int:
        return len(self.starts) - 1


def umap_text_dims(rows: Int, words: Int) -> Int:
    """The columns of a form of `rows` rows whose words after each row's text number are `words`."""
    return (words + 2 * rows - 1) // rows


def umap_text_third(longest: Int) -> UInt64:
    """A third of the longest text's length as binary64, 1 when every text is empty: umap-learn's normalisation, by its
    own two divisions."""
    if longest == 0:
        return bitcast[DType.uint64](Float64(1.0))
    return bitcast[DType.uint64](Float64(longest) / 1.5 / 2.0)


def umap_text_by_pairs(classes: Int, edges: Int) -> Bool:
    """Whether the distances are counted once a pair of texts, in a table the edges read, or once an edge: the fewer."""
    return classes <= edges // classes


def _whole(v: Float32) -> Int:
    """A word of the form that counts something; -1 for one that does not."""
    if not (v >= Float32(0.0) and v < Float32(16777216.0)):
        return -1
    return Int(v)


def umap_texts(target: List[Float32], n: Int) raises -> UmapTexts:
    """The form of n rows read back, once per fit; words that are not of the form are refused before any is used as a
    place."""
    var k = _whole(target[n]) if len(target) > n else -1
    var room = len(target) - n - 1 - k
    if k < 1 or room < 0:
        raise Error(UMAP_TEXTS_REFUSED)
    var starts = List[Int32](length=k + 1, fill=Int32(0))
    var total = 0
    for c in range(k):  # a chain: a text starts where the one before it ends
        var length = _whole(target[n + 1 + c])
        total += length
        if length < 0 or total > room or total > 2147483647:
            raise Error(UMAP_TEXTS_REFUSED)
        starts[c + 1] = Int32(total)
    var tasks = host_predict_task_count_work(n, 8 * n)
    var chunk = host_predict_chunk(n, tasks)
    # each task's longest text, -1 for a task with a row that names no text (a fit inside a meta-estimator may be told a
    # text that none of its rows holds: umap-learn measures the texts of y)
    var most = List[Int32](length=max(tasks, 1), fill=Int32(0))
    var held = StepWords[DType.int32](most.unsafe_ptr())

    def named(t: Int) {imm}:
        var own = Int32(0)
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # this task's rows
            var c = _whole(target[i])
            if c < 0 or c >= k:
                own = Int32(-1)
                break
            own = max(own, starts[c + 1] - starts[c])
        held.store(t, own)

    host_parallelize(named, tasks)
    var longest = 0
    for t in range(tasks):  # small-loop(one word a task)
        if most[t] < Int32(0):
            raise Error(UMAP_TEXTS_REFUSED)
        longest = max(longest, Int(most[t]))
    var codes = List[Int32](length=n, fill=Int32(0))
    var points = List[Int32](length=max(total, 1), fill=Int32(0))
    var words = Int(target.unsafe_ptr())
    member_convert(words, MEMBER_F32, 1, Int(codes.unsafe_ptr()), MEMBER_I32, n, 1, False)
    if total > 0:
        member_convert(words + 4 * (n + 1 + k), MEMBER_F32, 1, Int(points.unsafe_ptr()), MEMBER_I32, total, 1, False)
    _ = len(target)  # read through its address above
    return UmapTexts(codes^, starts^, points^, longest)

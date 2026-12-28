# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A METRIC OF scikit-learn's `pairwise_distances` AS AN ESTIMATOR HOLDS IT (lane w1050): its name's code and the values
of `metric_params`. TSNE, trustworthiness, MDS, ClassicalMDS, Isomap and OPTICS each compute a handful of metrics by a
search or a kernel of their own; every other name is `pairwise_distances`' run (spatial/distance_fn_entry.mojo
`distance_rows`, the one body of the distances, neighbors/impl/distance/detail/distance_cells.mojo), asked through
spatial/seam_pairwise.mojo, and the estimator reads the distances as it reads a caller's 'precomputed' matrix.

THE CODES. An estimator's own metric word keeps its codes; a name served here is PAIRWISE_METRIC_BASE + its PD_* code.

THE NEW WORDS. The metric word, the power's word, and after the estimator's own words the tail of
neighbors/metric_space.mojo THE WORDS [the form, the size, the dict's p or 0, the values as given]: MSPACE_FORM_W a weight a
feature, MSPACE_FORM_V seuclidean's variances, MSPACE_FORM_VI mahalanobis' inverse covariance row by row, MSPACE_FORM_COV
its covariance (Isomap, whose fit hands `distance_rows` the inverse). No keyword: no
tail (seuclidean's variances and mahalanobis' matrix are then X's own, as scikit-learn takes them).

THE INTS. A request between units or to a kernel entry carries whole words only: `put_ints` / `pairwise_ask_of_ints` write
and read [the PD_* code, the bits of p, the form, the size, the missing word, the bits of each value]. No address is passed.

THE MISSING WORD. An estimator whose reference tests X as `pairwise_distances` does asks with 1: a NaN of X is a missing
value under 'nan_euclidean', and a pair without a distance (no feature present in both rows, a constant row's correlation)
is answered NaN, for the caller to place. 0: X is finite and a pair without a finite distance is refused.

A leaf of the floor: no import, no state. Once per construction and once per fit; the loops are over a metric's own
values."""
from std.memory import bitcast

#: neighbors/metric_space.mojo MSPACE_FORM_NONE, _COV and _VI, and distance_cells.mojo PD_PRECOMPUTED (restated: the floor
#: imports no family)
comptime _FORM_NONE = 0
comptime _FORM_COV = 3
comptime _FORM_VI = 4
comptime _PRECOMPUTED = -1

#: an estimator's metric word of a name served by `pairwise_distances`: this and the PD_* code
comptime PAIRWISE_METRIC_BASE = 16
#: the ints before a metric's own values
comptime PAIRWISE_ASK_HEAD = 5
#: the tail's words before the values: the form, the size, the dict's p
comptime PAIRWISE_TAIL_HEAD = 3


struct PairwiseAsk(Copyable, Movable, Defaultable):
    """One metric and its keywords (module note)."""
    var code: Int            # PD_*
    var p: Float64           # minkowski's; 0: not given
    var form: Int            # MSPACE_FORM_*
    var size: Int            # the features the values are for
    var missing: Int         # 1: THE MISSING WORD (module note)
    var values: List[Float64]

    def __init__(out self):
        self.code = _PRECOMPUTED
        self.p = 0.0
        self.form = _FORM_NONE
        self.size = 0
        self.missing = 0
        self.values = List[Float64]()

    def put_ints(self, mut ints: List[Int]):
        """Append the request's words (module note THE INTS)."""
        ints.append(self.code)
        ints.append(Int(bitcast[DType.int64](self.p)))
        ints.append(self.form)
        ints.append(self.size)
        ints.append(self.missing)
        for k in range(len(self.values)):  # small-loop(the metric's own values, once per request)
            ints.append(Int(bitcast[DType.int64](self.values[k])))


def pairwise_ask_of_ints(ints: List[Int], first: Int) raises -> PairwiseAsk:
    """The metric whose words start at `first` and end the list."""
    if first < 0 or len(ints) < first + PAIRWISE_ASK_HEAD:
        raise Error("RuntimeError: mojolearn core: a metric's request holds " + String(len(ints)) + " words")
    var ask = PairwiseAsk()
    ask.code = ints[first]
    ask.p = bitcast[DType.float64](Int64(ints[first + 1]))
    ask.form = ints[first + 2]
    ask.size = ints[first + 3]
    ask.missing = ints[first + 4]
    for k in range(first + PAIRWISE_ASK_HEAD, len(ints)):  # small-loop(the metric's own values, once per request)
        ask.values.append(bitcast[DType.float64](Int64(ints[k])))
    return ask^


def pairwise_ask_of_words(words: List[Float64], metric: Int, power: Float64, tail: Int) -> PairwiseAsk:
    """The metric of a member's NEW words: its metric word `metric` (PAIRWISE_METRIC_BASE and above), its power's word, and
    the tail from word `tail` (module note THE NEW WORDS). Once per fit."""
    var ask = PairwiseAsk()
    ask.code = metric - PAIRWISE_METRIC_BASE
    ask.p = power
    if len(words) >= tail + PAIRWISE_TAIL_HEAD:
        ask.form = Int(words[tail])
        ask.size = Int(words[tail + 1])
        for k in range(tail + PAIRWISE_TAIL_HEAD, len(words)):  # small-loop(the metric's own values, once per fit)
            ask.values.append(words[k])
    return ask^


def pairwise_tail_words(form: Float64, size: Float64) -> Int:
    """The words of a tail whose first two are `form` and `size`: its head and one value a feature, or a d x d matrix."""
    var d = max(Int(size), 0)
    return PAIRWISE_TAIL_HEAD + (d * d if Int(form) == _FORM_VI or Int(form) == _FORM_COV else d)

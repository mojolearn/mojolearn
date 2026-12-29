# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's PFound as the held-out metric of a ranking fit (lane w1068): what a fit given GradientBoosting's
`eval_metric` carries of it. The metric itself is one body for both columns, gbdt/targets/lightgbm_ranking.mojo
`pfound_query`: a query's documents best score first (equal scores: the lower relevance first, then the given order; the
sort's one two-part key, `RankStages.order_by[_, True]`), the sum of relevance times the probability that a reader who
stops at a relevant document, and leaves with probability 1 - decay after each, still looks. A document whose subgroup
stood earlier in its query's walk is passed over: it changes neither the sum nor the probability and it uses one of the
`top` positions. The metric of a held-out set is the mean over its queries (this library's queries have weight 1); the
curve, the overfitting detector and use_best_model read 1 - PFound, as they read 1 - NDCG.

The rule and the defaults (decay 0.85, top -1: every position) are CatBoost's (catboost.ai, "PFound"; the subgroup rule
from catboost/libs/metrics/pfound.h and the order of equal scores from doc_comparator.h beside it, read for behaviour;
gbdt/PROVENANCE.md).

A fit with the metric sends the ELEVENTH option string of its request (gbdt/fit_request.mojo `GbdtFitArgs.strs`; the ten
before it in full, the ninth and tenth empty when unset): [top, decay's float32 bits, the subgroup codes' address (0
none), their count]. The first two are the constructor's words (`pfound_words`, written by gbdt/gbdt_schema.mojo from
`eval_metric`'s text and kept in the member's config); the address is the caller's, alive through the synchronous fit.
GPU-free; no arithmetic on rows."""
from std.memory import bitcast
from core.hostptr import read_f32


struct PFoundMetric(Copyable, Movable):
    #: how many of a query's first positions are read, -1 for all of them
    var top: Int
    var decay: Float32
    #: each held-out row's subgroup, numbered from 0 within its query (whole numbers below 2^24, exact in float32: the
    #: workspace's one column a row is float32); empty: no subgroups were given
    var codes: List[Float32]

    def __init__(out self):
        self.top = -1
        self.decay = Float32(0.85)
        self.codes = List[Float32]()


def pfound_words(top: Int, decay: Float32) -> String:
    """The metric's two settings as words, one space between them."""
    return String(top) + " " + String(Int(bitcast[DType.uint32](decay)))


def pfound_request_text(settings: String, codes: Int, count: Int) -> String:
    """The request's eleventh option string: `settings` (`pfound_words`), then the address of `count` float32 subgroup
    codes (0 and 0: none)."""
    return settings + " " + String(codes) + " " + String(count)


def pfound_of_request(strs: List[String]) raises -> Optional[PFoundMetric]:
    """The metric of the request's eleventh option string, its codes copied once; None without one or for an empty one
    (a fit that sends a twelfth, gbdt/options/ctr_descriptions.mojo). Once per fit, by each image."""
    if len(strs) < 11 or strs[10] == "":
        return None
    var words = strs[10].split(" ")
    if len(words) != 4:
        raise Error("gbdt_fit: the held-out metric takes four words, got " + String(len(words)))
    var made = PFoundMetric()
    made.top = Int(String(words[0]))
    made.decay = bitcast[DType.float32](UInt32(Int(String(words[1]))))
    var count = Int(String(words[3]))
    if count > 0:
        made.codes = read_f32(Int(String(words[2])), count)
    return Optional(made^)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ROWS OF `pairwise_distances(X, metric, **metric_params)`, ASKED OF THE DISTANCE FUNCTIONS (lane w1050). The estimators that
take any metric of scikit-learn's `pairwise_distances` (TSNE, trustworthiness, MDS, ClassicalMDS, Isomap, OPTICS) get its
distances from that function's own run on the calling column (spatial/distance_fn_entry.mojo `distance_rows`), reached here,
so no other library compiles its kernels.

In the single library the function here is that call. A split build stages capi/split/front/spatial/seam_pairwise.mojo over
this file: the same name, one call of the stats unit (capi/split/unit_stats.mojo answers SEAM_PAIRWISE_ROWS).

THE ADDRESSES. `x` and `dst` are host addresses or, on a GPU library, THE FOLD X WORDS of slots (core/fold_x_word.mojo): the
rows are read and the distances left where they lie. COST (Care): once per fit, or once per block of rows of a fit that
does not hold all its distances. The caller names what owns both addresses again after the call, which has waited for its
run. Ids: core/seam_ids_u3.mojo."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.pairwise_ask import PairwiseAsk
from spatial.distance_fn_entry import distance_rows


def seam_pairwise_rows(x: Int, n: Int, d: Int, first: Int, rows: Int, ask: PairwiseAsk, dst: Int) raises:
    """The distances of rows first .. first + rows - 1 of the n x d float32 rows at `x` to every row, by the metric `ask`,
    as rows x n float32 words at `dst`; refused when one is not finite."""
    distance_rows[not MEMBER_ROUTE_COLUMN_HOST](x, n, d, first, rows, ask, dst)


def seam_pairwise_between(x: Int, n: Int, d: Int, others: Int, n_others: Int, ask: PairwiseAsk, dst: Int) raises:
    """The distances of the n x d rows at `x` to the n_others x d rows at `others` (address words both), by the metric
    `ask`, as n x n_others float32 words at `dst`; refused when one is not finite."""
    distance_rows[not MEMBER_ROUTE_COLUMN_HOST](x, n, d, 0, n, ask, dst, others, n_others)

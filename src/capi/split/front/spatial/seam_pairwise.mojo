# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""spatial/seam_pairwise.mojo IN A SPLIT BUILD (lane w1050; staged over it by tools/ops/capi_split.py, overlay
"spatial/seam_pairwise.mojo", for the front and every unit): the same name, one call of the stats unit
(capi/split/unit_stats.mojo answers SEAM_PAIRWISE_ROWS with the direct call). Once per fit or per block of a fit's rows (the
single form's note). The rows and the distances cross as two address words the caller holds past the call; the metric
crosses as whole words (core/pairwise_ask.mojo THE INTS). Imports the floor only."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_STATS
from core.seam_ids_u3 import SEAM_PAIRWISE_ROWS
from core.pairwise_ask import PairwiseAsk


def seam_pairwise_rows(x: Int, n: Int, d: Int, first: Int, rows: Int, ask: PairwiseAsk, dst: Int) raises:
    var addresses: List[Int] = [x, dst, 0]
    var ints: List[Int] = [n, d, first, rows, 0]
    ask.put_ints(ints)
    _ = split_unit_seam(SPLIT_UNIT_STATS, SEAM_PAIRWISE_ROWS, addresses, ints^)


def seam_pairwise_between(x: Int, n: Int, d: Int, others: Int, n_others: Int, ask: PairwiseAsk, dst: Int) raises:
    var addresses: List[Int] = [x, dst, others]
    var ints: List[Int] = [n, d, 0, n, n_others]
    ask.put_ints(ints)
    _ = split_unit_seam(SPLIT_UNIT_STATS, SEAM_PAIRWISE_ROWS, addresses, ints^)

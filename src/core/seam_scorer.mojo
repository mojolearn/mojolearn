# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE SEARCH SCORER'S VALUE, ASKED OF THE METRICS (lane seams, 2026-12-10; layer-ens-audit.md 'Owed': "a scorer seam
(the meta unit asks the metricsfn unit for one candidate's score by address and words ...; once per candidate x fold
score, never per row)"). The model-selection code (the search RUN, model_selection/msel_search_run.mojo; the scorer
function, model_selection/msel_scorer_call.mojo) scores one fold side through `seam_msel_scorer_value`; the value is
metrics/msel_scorer_other.mojo `msel_scorer_side_value` (what scikit-learn's scorer hands the metric of the estimator's answer,
then metrics/msel_scorer_run.mojo `msel_scorer_value`, the metric runs' builders), its table core/msel_scorer_words.mojo.

In the single library the function below is the direct call, inlined (@always_inline: the same call on the caller's
values, no copy, nothing added). A split build stages capi/split/front/core/seam_scorer.mojo over this file: the same
name, one call of the metricsfn unit (SEAM_MSEL_SCORER_VALUE, core/seam_ids_w3.mojo) with the caller's values by
address, so no image but the metricsfn unit compiles the scorer value and the metric runs it calls.

COST (Care): once per scored side (a candidate's fold, a scorer, its train or test side): the metric's program runs
inside the call as before; nothing per row or element is added. In a split build that is one unit call with two
small request lists per scored side.
"""
from core.entry_table import EntryRef
from core.metric_route import MetricRoute
from core.msel_scorer_words import MselScorer
from metrics.msel_scorer_other import msel_scorer_side_value


@always_inline
def seam_msel_scorer_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer,
                           truth: Int, response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                           mut notices: List[Float64]) raises -> Float64:
    """metrics/msel_scorer_other.mojo `msel_scorer_side_value` (one fold side's value, its notices appended)."""
    return msel_scorer_side_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive,
                                  notices)

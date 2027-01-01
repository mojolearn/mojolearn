# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORES A BOOSTING STARTS FROM (lane w1072): GradientBoostingClassifier / Regressor(init=<an estimator>), the
member's side of core/nested_start.mojo. The fitted copy of the estimator (a state of the state table, core/nested_block.mojo
`NestedHeld`) answers the rows of a fit, its held-out rows or a prediction; a classifier's probabilities pass the loss's link
(gbdt/start_link_body.mojo, XG_START_LINK); the result is one float32 score a row and output column, a plane of the rows
a column, which the boosting's cursor starts at (gbdt/methods/doc_parallel_boosting.mojo `seed_cursor`) in place of the
model's own starting point, which is then 0.

WHERE THE SCORES LIE: a hand-off slot (core/member_device_io.mojo) on an image whose predict reads one, so an estimator
that predicts on the device starts the boosting there and no score visits the host; host words elsewhere
(core/nested_block.mojo `NestedBlock`). Once per fit, held-out set and prediction call; nothing here for a boosting without
such an estimator but the member's one compare."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.abi.abi_core import MemberMatrix
from core.nested_block import NestedBlock as GbdtStartScores
from core.nested_start import nested_start_answer
from gbdt.fit_calls import xg_start_link
from gbdt.start_link_body import GB_START_HALF_LOGIT, GB_START_LOGIT, GB_START_MULTINOMIAL, gb_start_columns


def gbdt_start_link(loss: String) -> Int:
    """The link of a classifier's probabilities under the learner's `loss`; 0: a regressor's predictions are the scores."""
    if loss == "Logloss":
        return GB_START_LOGIT
    if loss == "Exponential":
        return GB_START_HALF_LOGIT
    return GB_START_MULTINOMIAL if loss == "MultiClass" else 0


def gbdt_start_scores(route: DeviceRoute, entry: EntryRef, fitted: Int, x: MemberMatrix, link: Int, classes: Int,
                      device: Bool, mut crossed: Int) raises -> GbdtStartScores:
    """The fitted estimator's starting scores of the dense rows `x` (host words or a slot's word): `x.rows` words a plane,
    one plane an output column. `crossed` grows by the steps that came to host memory."""
    var n = x.rows
    if fitted == 0 or n < 1:
        return GbdtStartScores()
    if link == 0:
        var scores = GbdtStartScores(route, n, 1, device)
        crossed += nested_start_answer(fitted, x.data, n, x.cols, 1, False, scores.word)
        return scores^
    var width = gb_start_columns(link, classes)
    var proba = GbdtStartScores(route, n, classes, device)
    crossed += nested_start_answer(fitted, x.data, n, x.cols, classes, True, proba.word)
    var scores = GbdtStartScores(route, n, width, device)
    var wrote = xg_start_link(entry, proba.word, scores.word, n, classes, link)
    _ = proba.word  # read through its address by the link above
    if wrote != width or width < 1:
        raise Error("RuntimeError: mojolearn: the init estimator's probabilities gave " + String(wrote)
                    + " score columns, expected " + String(width))
    return scores^

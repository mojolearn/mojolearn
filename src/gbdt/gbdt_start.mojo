# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORES A BOOSTING STARTS FROM (lane w1072): GradientBoostingClassifier / Regressor(init=<an estimator>), the
member's side of core/nested_start.mojo. The fitted copy of the estimator (a state of the state table, `held` below)
answers the rows of a fit, its held-out rows or a prediction; a classifier's probabilities pass the loss's link
(gbdt/start_link_body.mojo, XG_START_LINK); the result is one float32 score a row and output column, a plane of the rows
a column, which the boosting's cursor starts at (gbdt/methods/doc_parallel_boosting.mojo `seed_cursor`) in place of the
model's own starting point, which is then 0.

WHERE THE SCORES LIE: a hand-off slot (core/member_device_io.mojo) on an image whose predict reads one, so an estimator
that predicts on the device starts the boosting there and no score visits the host; host words elsewhere. Once per fit,
held-out set and prediction call; nothing here for a boosting without such an estimator but the member's one compare."""
from core.device_route import DeviceRoute
from core.entry_table import EntryRef
from core.fold_x_word import fold_x_word
from core.member_abi import MemberMatrix
from core.member_device_io import MemberHandoff, member_handoff_free, member_handoff_home, member_handoff_new
from core.nested_start import nested_start_answer, nested_start_drop
from gbdt.fit_calls import xg_start_link
from gbdt.start_link_body import GB_START_HALF_LOGIT, GB_START_LOGIT, GB_START_MULTINOMIAL, gb_start_columns


struct GbdtStartHeld(Movable):
    """The one hold a fit has on the estimator it fitted: let go with this value (a refused fit), unless `take` handed it
    to the state."""
    var fitted: Int

    def __init__(out self, fitted: Int):
        self.fitted = fitted

    def take(mut self) -> Int:
        var fitted = self.fitted
        self.fitted = 0
        return fitted

    def __deinit__(deinit self):
        nested_start_drop(self.fitted)


struct GbdtStartScores(Movable):
    """One block of float32 words of `rows` x `cols`: a hand-off slot or host words, freed with this value. `word` is what
    a gbdt entry or a member call takes for its address: 0 for no block. The holder names it again after the call that
    reads it (a value is freed at its last use)."""
    var word: Int
    var rows: Int
    var cols: Int
    var host: List[Float32]
    var slot: MemberHandoff

    def __init__(out self):
        self.word = 0
        self.rows = 0
        self.cols = 0
        self.host = List[Float32]()
        self.slot = MemberHandoff()

    def __init__(out self, route: DeviceRoute, rows: Int, cols: Int, device: Bool) raises:
        self.rows = rows
        self.cols = cols
        self.host = List[Float32]()
        self.slot = MemberHandoff()
        if device:
            self.slot = member_handoff_new(route, rows, cols)
            self.word = fold_x_word(self.slot.slot)
        else:
            self.host = List[Float32](length=rows * cols, fill=Float32(0.0))
            self.word = Int(self.host.unsafe_ptr())

    def home(self, route: DeviceRoute) raises -> List[Float32]:
        """The words on the host: a copy (one download of a slot, counted)."""
        return member_handoff_home(route, self.slot.view()) if self.slot.given() else self.host.copy()

    def __deinit__(deinit self):
        try:
            member_handoff_free(self.slot)
        except:
            pass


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

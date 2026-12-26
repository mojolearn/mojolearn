# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIDES A METRIC FUNCTION IS LENT ON THE DEVICE (lane w891, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): each is a slot of the resident store (core/device_lent.mojo `LentSlots`) named by its hand-off word, the form
metrics/metric_side_run.mojo gives a scored side a search left on the device (lane w708c), so the metric runs read it as
they read that one. The answer is one number, or a few: a host value.

CARE: a host side costs one bit test. No state."""
from core.arena_prog_run import MetricKeptInputs
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, LENT_POSITIVE, LentAnswers, LentSlots, lent_slot_marks, publish_words,
)
from core.device_write import on_device
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_dtypes import MEMBER_F64
from core.metrics_program_plan import MetricProgramPlan
from core.reg_check_weights import reg_check_weights
from core.session_context import sequence_ctx
from metrics.metrics_fn_out import FnOut


struct MetricLent(Movable):
    """The lent sides of one call: `kept` goes with the route (`MetricRoute.with_kept`) of every run that reads them."""
    var slots: LentSlots
    var kept: MetricKeptInputs

    def __init__(out self):
        self.slots = LentSlots()
        self.kept = MetricKeptInputs()

    def side(mut self, address: Int, dtype: Int, words: Int) raises -> Int:
        """The address of a side of `words` 4-byte words as a metric run takes it: the host address, or the hand-off word of
        a side whose dtype word says it is lent on the device."""
        if not on_device(dtype) or words < 1:
            return address
        var word = self.slots.word(address, words, True)
        self.kept.add(word, fold_x_slot(word), List[Int32]())
        return word

    def codes(mut self, n: Int) raises -> Int:
        """The hand-off word of a slot of `n` int32 words of the call's own (a lent label side's codes, written whole by the
        device encoder before any run reads them), freed with the lent sides' slots."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var id = FOLD_X_STORE.get_or_create_ptr()[].create(sequence_ctx(), n)
            self.slots.ids.append(id)  # (`lent_back` drops the slot's buffer: this one owns its words, which go with it)
            return fold_x_word(id)


struct CurveLent(Movable):
    """THE CURVES OF A CALL LENT AN ARRAY (lane w928): each row of a curve is an answer of its own at the curve's bound,
    which the run fills on the device; its length is known after the run (`land`), as `FnOut.cut` cuts a host row. `there`
    False (host arrays): `want` is the plan's own and nothing is held."""
    var answers: LentAnswers
    var slots: LentSlots
    #: by row, in the order of `want` / `place`: its place in `answers`, -1 for one that comes home
    var at: List[Int]

    def __init__(out self, there: Bool):
        self.answers = LentAnswers(there)
        self.slots = LentSlots()
        self.at = List[Int]()

    def there(self) -> Bool:
        return self.answers.there

    def place(mut self, words: Int) raises -> Int:
        """The next row, `words` >= 1 4-byte words, as the hand-off word a run writes it through."""
        self.at.append(len(self.answers.made))
        return self.slots.word(self.answers.alloc(4 * words), words, True)

    def want(mut self, mut plan: MetricProgramPlan, off: Int, words: Int, count: Int, home: Bool = False) raises:
        """The plan's output of `words` words at `off`, two for each of the arena word `count`'s rows: home, as `plan.want`
        brings it, or the next row there. `home`: the caller gave this row a host buffer."""
        if not self.answers.there or home:
            _ = plan.want(off, words, count, 2)
            if self.answers.there:
                self.at.append(-1)
            return
        plan.keep(off, words, fold_x_slot(self.place(words)))

    def land(mut self, names: List[String], rows: List[Int], mut res: FnOut, dtype: Int = MEMBER_F64) raises:
        """Row k's first `rows[k]` elements as the RESULT field `names[k]`, for every row that stayed. The run has waited;
        one wait for the publishing pass of them all."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            var ctx = sequence_ctx()
            for k in range(len(names)):  # small-loop(the call's curve rows: at most six)
                if self.at[k] >= 0 and rows[k] > 0:
                    publish_words(ctx, self.answers.made[self.at[k]].address, rows[k], dtype)
            ctx.synchronize()
            for k in range(len(names)):  # small-loop(the same)
                if self.at[k] < 0:
                    continue
                if rows[k] < 1:
                    _ = res.vector(names[k], dtype, 0)
                    continue
                var shape: List[Int] = [rows[k]]
                res.fields.append(self.answers.field(self.at[k], names[k].copy(), dtype, shape))


def metric_check_weights(address: Int, n: Int, caller: String) raises:
    """core/reg_check_weights.mojo's rule and words, of host weights or of the hand-off word of lent ones."""
    if address >= 0:
        reg_check_weights(address, n, caller)
        return
    var marks = lent_slot_marks(address, n)
    if (marks & (LENT_NAN | LENT_INFINITE | LENT_NEGATIVE)) != 0:
        raise Error("mojolearn " + caller + ": sample_weight must have finite nonnegative entries")
    if (marks & LENT_POSITIVE) == 0:
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")

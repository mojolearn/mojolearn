# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIDES A METRIC FUNCTION IS LENT ON THE DEVICE (lane w891, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): each is a slot of the resident store (core/device_lent.mojo `LentSlots`) named by its hand-off word, the form
metrics/metric_side_run.mojo gives a scored side a search left on the device (lane w708c), so the metric runs read it as
they read that one. The answer is one number, or a few: a host value.

CARE: a host side costs one bit test. No state."""
from core.arena_prog_run import MetricKeptInputs
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, LENT_POSITIVE, LentSlots, lent_slot_marks,
)
from core.device_write import on_device
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot, fold_x_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.reg_check_weights import reg_check_weights
from core.session_context import sequence_ctx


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

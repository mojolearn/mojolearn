# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LENT ARRAYS OF ONE FUNCTION'S x_prep PROGRAM (lane w891, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T2): an input a caller lent on the device is a slot of the resident store (core/device_lent.mojo `LentSlots`), which the
program's runner copies into its arena device to device; an answer of such a call is a slot too, over the field's own device
words, which the runner fills from the arena before it waits (x_prep/arena_io.mojo `copy_out_ranges_to_store`). The program,
its stages and its units are the ordinary call's.

An entry's order: `source` for each lent input, `answer` for each field, one `run`, then `land` for each field.

CARE: once per call. A call over host arrays: `answer` is `FnResult.alloc`, `run` is `fn_prog_run`, `land` is the one copy
it always was; one Bool test each, no list is filled. State: none."""
from std.memory import unsafe_memcpy
from core.device_lent import LentAnswers, LentSlots, publish_words
from core.device_route import DeviceRoute
from core.fn_entry_kit import FnResult, fn_item_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from x_prep.fn_prog_run import FnProgRun, fn_prog_run, fn_prog_run_kept
from x_prep.prep_encode_prog_run import EncProgram

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


struct FnProgLent(Movable):
    """The lent inputs and the kept answers of one call (module note)."""
    var slots: LentSlots
    var answers: LentAnswers
    #: per owner of the program its slot, -1 for host words; empty while no input is lent
    var sources: List[Int]
    #: per answer that stays: its arena offset, its 4-byte words, the slot over its device words
    var kept: List[Int]
    #: per answer that stays: its device address, its elements, its dtype
    var made: List[Int]
    #: whether an answer that is one number (rank 0) stays too (x_prep/stats_lent.mojo: a statistic is what the next operation reads)
    var numbers: Bool

    def __init__(out self):
        self.slots = LentSlots()
        self.answers = LentAnswers(False)
        self.sources = List[Int]()
        self.kept = List[Int]()
        self.made = List[Int]()
        self.numbers = False

    def source(mut self, owner: Int, address: Int, words: Int) raises:
        """Owner `owner` of the program is the `words` 4-byte words (1 or more) lent at device `address`. The call's
        answers stay on the device from here on."""
        while len(self.sources) <= owner:  # small-loop(the program's owners: a handful)
            self.sources.append(-1)
        self.sources[owner] = self.slots.slot(address, words)
        self.answers.there = True

    def answer(mut self, mut fields: FnResult, which: Int, shape: List[Int], offset: Int) raises -> Int:
        """Field `which`, the program's words at arena `offset`: its address, for `land`. One number (rank 0) is a host
        value in every call, unless the entry keeps them too (`numbers`)."""
        if not self.answers.there or (len(shape) == 0 and not self.numbers):
            return fields.alloc(which, shape)
        var before = len(self.answers.made)
        var to = self.answers.alloc(fields, which, shape)
        if len(self.answers.made) == before:
            return to  # (an answer of no element is a host field)
        var count = 1
        for k in range(len(shape)):  # small-loop(the axes)
            count *= shape[k]
        var words = count * fn_item_bytes(fields.dtypes[which]) // 4
        self.kept.append(offset)
        self.kept.append(words)
        self.kept.append(self.slots.slot(to, words))
        self.made.append(to)
        self.made.append(count)
        self.made.append(fields.dtypes[which])
        return to

    def run(mut self, route: DeviceRoute, mut prog: EncProgram, owners: List[Int], mut fields: FnResult) raises -> FnProgRun:
        """The one run; the answers that stay are published, waited for and handed to `fields`."""
        if not self.answers.there:
            return fn_prog_run(route, prog, owners)
        var ran = fn_prog_run_kept(route, prog, owners, self.sources, self.kept)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if len(self.made) > 0:
                var ctx = sequence_ctx()
                for k in range(len(self.made) // 3):  # small-loop(the call's answers: one to three)
                    publish_words(ctx, self.made[3 * k], self.made[3 * k + 1], self.made[3 * k + 2])
                ctx.synchronize()
        self.answers.give(fields)
        return ran^

    def land(self, ran: FnProgRun, offset: Int, to: Int, words: Int):
        """The `words` 4-byte words at arena `offset` in the host field at `to`; nothing where the answer stayed."""
        for k in range(len(self.made) // 3):  # small-loop(the answers that stay: none in an ordinary call)
            if self.made[3 * k] == to:
                return
        if words > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=to), src=_F32P(unsafe_from_address=ran.address() + 4 * offset),
                          count=words)

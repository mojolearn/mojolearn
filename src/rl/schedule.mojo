# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LEARNING RATE OR A CLIP RANGE THAT FOLLOWS A SCHEDULE: a schedule object of mojolearn.optim.lr_scheduler (StepLR, ExponentialLR, OneCycleLR,
ConstantWithWarmupLR, WarmupLinearLR, WarmupCosineLR), read once when an agent is made as the recurrent estimators read theirs
(sequence/sequence_schedule_schema.mojo), kept in the agent's record as RL_SCHEDULE numbers (the kind + 1, then the specification's seven), and evaluated
by the schedules' own table (sequence/lr_table.mojo), a block of updates at a time on the host. It steps once an update of the agent (of its critics,
where it has them; the actor and the entropy's price take the rate of the update they follow).

Host. State: none beyond a value's own block."""
from core.member_families import MEMBER_FAMILY_NN_SCHEDULE
from core.member_state_entry import member_state_find
from rl.words import RL_SCHEDULE
from sequence.lr_table import LR_BEYOND, LrSpec, lr_spec_fill
from sequence.sequence_schedule_schema import schedule_base_lr, sequence_schedule_refusal, sequence_schedule_words

#: the updates whose values are made together
comptime _BLOCK = 256


def rl_schedule_numbers(handle: Int, name: String, where: String) raises -> List[Float64]:
    """The RL_SCHEDULE numbers of the schedule object `handle`; zeros for none (0)."""
    var numbers = List[Float64](length=RL_SCHEDULE, fill=0.0)
    if handle == 0:
        return numbers^
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_SCHEDULE or len(entry[].record.words) < 1:
        raise Error("TypeError: " + where + ": " + name + " must be a number or a schedule of mojolearn.optim.lr_scheduler (ConstantWithWarmupLR, "
                    + "WarmupLinearLR, WarmupCosineLR, StepLR, ExponentialLR or OneCycleLR), got " + entry[].record.name)
    ref words = entry[].record.words
    var kind = Int(words[0])
    if kind < 0 or kind > 5:
        raise Error(sequence_schedule_refusal())
    var base = 0.0 if kind == 2 else schedule_base_lr(handle, where)
    var spec = sequence_schedule_words(MEMBER_FAMILY_NN_SCHEDULE, kind, words, base)
    numbers[0] = spec[1] + 1.0
    for k in range(RL_SCHEDULE - 1):  # small-loop(the specification's numbers)
        numbers[1 + k] = spec[2 + k]
    return numbers^


struct RlSchedule(Movable):
    """A number of an agent at each of its updates."""

    var on: Bool
    var plain: Float64
    var spec: LrSpec
    var first: Int            # the update the block begins at
    var made: Int
    var values: List[Float32]

    def __init__(out self, numbers: List[Float64], at: Int, plain: Float64):
        """Out of a record whose schedule stands at number `at`."""
        self.on = numbers[at] != 0.0
        self.plain = plain
        self.spec = LrSpec(Int(numbers[at]) - 1, Int(numbers[at + 1]), Int(numbers[at + 2]), Int(numbers[at + 3]), numbers[at + 4], numbers[at + 5],
                           numbers[at + 6], numbers[at + 7])
        self.first = 0
        self.made = 0
        self.values = List[Float32]()

    def at(mut self, update: Int, name: String) raises -> Float64:
        """Its value at update number `update`, from 1."""
        if not self.on:
            return self.plain
        if update < self.first or update >= self.first + self.made:
            self.values = List[Float32](length=_BLOCK, fill=Float32(0))
            var found = lr_spec_fill(self.spec, update, _BLOCK, self.values.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]())
            self.first = update
            self.made = found[1]
            if self.made < 1:
                var why = String("the schedule of ") + name + " has no value for update " + String(update)
                if found[0] == LR_BEYOND:
                    why += ": OneCycleLR ends with its total_steps, and the agent's updates are its steps"
                raise Error("ValueError: mojolearn.rl: " + why)
        return Float64(self.values[update - self.first])

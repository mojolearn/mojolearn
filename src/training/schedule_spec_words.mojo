# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTISTEPLR'S MILESTONES (lane w650, 2026-12-23; docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task S6): the one
schedule argument of Sequential.configure's schedules that no fixed pack holds, packed by this hook on MultiStepLR's
milestones as NEW words [1] the count, [2 .. 9] the first eight and, past them, [SCHED_W_MILESTONES_MORE ..] the rest
after the kind's fixed words (training/schedule_member.mojo, the kind's words; autograd/sequential_compile_admit.mojo
`_schedule_into` reads them). They are torch.optim.lr_scheduler.MultiStepLR's Counter keys (torch 2.11
lr_scheduler.py MultiStepLR): any count (none included), any order, a repeated one multiplying by gamma again, and a
number that no epoch equals (a fractional or negative one) never firing. SequentialLR's (lane w662) are the starts of
its schedules: 1 to 8 rising whole epochs. Once per construction. A leaf: the schema value types and the word writer
only.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_text_repr, schema_word_put

comptime _COUNT_WORD = 1
comptime _FIRST_WORD = 2
#: the milestones the fixed words hold, and the first NEW word of the others: the word after the kind's fixed ones
#: (core/schema/nn_schedule.json MultiStepLR "words": 45)
comptime SCHED_MILESTONES_FIXED = 8
comptime SCHED_W_MILESTONES_MORE = 45


@always_inline
def schedule_milestone_word(k: Int) -> Int:
    """The NEW word of milestone k (module note)."""
    return _FIRST_WORD + k if k < SCHED_MILESTONES_FIXED else SCHED_W_MILESTONES_MORE + k - SCHED_MILESTONES_FIXED


def schedule_milestones_words(v: SchemaValue, owner: String) raises -> List[Float64]:
    """The milestones of MultiStepLR (rising, a repeated one kept as often as given) or of SequentialLR, checked
    (module note); `owner` the class the refusals name."""
    var multi = owner == "MultiStepLR"
    var items = List[Float64]()
    if v.kind == SCHEMA_VALUE_INT:
        items.append(v.number)
    elif v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        for k in range(len(v.numbers)):  # small-loop(the milestones, once per construction)
            items.append(v.numbers[k])
    else:
        raise Error("TypeError: " + owner + ": milestones must be a list of epochs, got " + schema_text_repr(v))
    if multi:
        schedule_milestones_sort(items)
        return items^
    schedule_milestones_rising(items, owner)
    return items^


def schedule_milestones_sort(mut m: List[Float64]):
    """MultiStepLR's milestones in rising order, a repeated one kept as often as it is given: torch's
    `sorted(Counter(milestones).elements())` (torch 2.11 lr_scheduler.py MultiStepLR). Once per construction or load."""
    for i in range(1, len(m)):  # small-loop(the milestones)
        var x = m[i]
        var j = i
        while j > 0 and m[j - 1] > x:  # small-loop(the milestones)
            m[j] = m[j - 1]
            j -= 1
        m[j] = x


def schedule_milestones_rising(m: List[Float64], owner: String) raises:
    """SequentialLR's milestones: 1 to 8 rising whole epochs >= 0. Once per construction or load."""
    var ok = len(m) >= 1 and len(m) <= SCHED_MILESTONES_FIXED
    for k in range(len(m)):  # small-loop(1 .. 8 milestones)
        var x = m[k]
        if not (x >= 0.0 and x < 9.0e15) or Float64(Int(x)) != x or (k > 0 and x <= m[k - 1]):
            ok = False
    if not ok:
        raise Error("ValueError: " + owner + ": milestones must be 1 to 8 rising whole epochs >= 0")


def schedule_milestones_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                             validate: Bool) raises:
    """MultiStepLR's (and SequentialLR's: lane w662) milestones into their NEW words (module note). Once per
    construction."""
    try:
        var m = schedule_milestones_words(finals[at], e.name)
        schema_word_put(words, _COUNT_WORD, Float64(len(m)))
        for k in range(len(m)):  # small-loop(the milestones, once per construction)
            schema_word_put(words, schedule_milestone_word(k), m[k])
    except error:
        if validate:
            raise error^

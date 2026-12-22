# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTISTEPLR'S MILESTONES (lane w650, 2026-12-23; docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md task S6): the one
schedule argument of Sequential.configure's schedules that no fixed pack holds (1 to 8 epochs), packed by this hook on
MultiStepLR's first parameter as NEW words [1] the count, [2 .. 9] the milestones (training/schedule_member.mojo, the
kind's words; autograd/sequential_compile_admit.mojo `_schedule_into` reads them). Rising whole epochs >= 0, as
torch.optim.lr_scheduler.MultiStepLR takes them (its Counter of milestones); the fit's own admission checks them again
at configure (autograd/nn_optim.mojo). Once per construction. A leaf: the schema value types and the word writer only.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_text_repr, schema_word_put

comptime _MAX_MILESTONES = 8
comptime _COUNT_WORD = 1
comptime _FIRST_WORD = 2


def schedule_milestones_words(v: SchemaValue, owner: String) raises -> List[Float64]:
    """[count, the milestones, zeros to 8] of MultiStepLR's (or SequentialLR's: lane w662) `milestones` (module
    note); `owner` the class the refusals name."""
    var items = List[Float64]()
    if v.kind == SCHEMA_VALUE_INT:
        items.append(v.number)
    elif v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        for k in range(len(v.numbers)):  # small-loop(1 .. 8 milestones, once per construction)
            items.append(v.numbers[k])
    else:
        raise Error("TypeError: " + owner + ": milestones must be a list of epochs, got " + schema_text_repr(v))
    if len(items) < 1 or len(items) > _MAX_MILESTONES:
        raise Error("ValueError: " + owner + ": milestones must be 1 to 8 rising epochs")
    var w = List[Float64](length=1 + _MAX_MILESTONES, fill=0.0)
    w[0] = Float64(len(items))
    for k in range(len(items)):  # small-loop(1 .. 8 milestones, once per construction)
        var x = items[k]
        if not (x >= 0.0 and x < 9.0e15) or Float64(Int(x)) != x or (k > 0 and x <= items[k - 1]):
            raise Error("ValueError: " + owner + ": milestones must be 1 to 8 rising whole epochs >= 0")
        w[1 + k] = x
    return w^


def schedule_milestones_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                             validate: Bool) raises:
    """MultiStepLR's (and SequentialLR's: lane w662) milestones into its NEW words 1 .. 9 (module note). Once per
    construction."""
    try:
        var w = schedule_milestones_words(finals[at], e.name)
        for k in range(len(w)):  # small-loop(9 words)
            schema_word_put(words, _COUNT_WORD + k, w[k])
    except error:
        if validate:
            raise error^

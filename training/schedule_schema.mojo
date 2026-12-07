# SPDX-License-Identifier: Apache-2.0
"""THE SCHEDULES' `from_config` HOOK (lane nn2b2, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md C16, C56), a leaf of
the generated schema table (it imports the schema types and text helpers and the config-name plan only).

  schedule_from_config_hook  ConstantLR / WarmupLinearLR / WarmupCosineLR.from_config(cfg): the door's
                             OPTIMIZER_OPN_SCHEDULE_FROM_CONFIG (bindings/optimizer_schedule_native_door.mojo
                             :190-220): cfg['kind'] ('constant', 'linear', 'cosine': the class it makes, whichever
                             class's from_config is called, as Python's staticmethod), cfg['peak_lr'],
                             cfg['warmup_steps'], cfg['total_steps'], cfg['min_lr'] read in that order (KeyError
                             '<key>' for a missing one), cfg.get('device'). Through C cfg is a DICT with text keys
                             (its 'kind' and 'device' TEXT values: ABI 13 wave 2); a None value travels as the NONE
                             NaN (training/optim_schema.mojo SCHEMA_NONE_NAN_BITS).
                             NEW words (training/schedule_member.mojo, the warmup three): [0] the member kind
                             (3 ConstantLR, 4 WarmupLinearLR, 5 WarmupCosineLR), [1] peak_lr, [2] warmup_steps,
                             [3] total_steps, [4] 1 when total_steps is given, [5] min_lr. The ranges and the
                             integer checks are the constructor's (training/optimizer_schedule_plan.mojo
                             optimizer_warmup_schedule, at NEW: the same words).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)`. Once per
construction. Serial by nature.
"""
from std.memory import bitcast
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT
from training.optim_schema import SCHEMA_NONE_NAN_BITS
from core.member_schema_text import schema_word_put, schema_hook_refuse
from training.optimizer_schedule_plan import optimizer_schedule_config_kind

#: the schedule member's kinds of the three warmup schedules (training/schedule_member.mojo SCHED_KIND_*)
comptime _MEMBER_CONSTANT = 3


def _entry(v: SchemaValue, key: String) -> Int:
    for j in range(len(v.keys)):  # small-loop(the config's keys: six)
        if v.keys[j] == key:
            return j
    return -1


def schedule_from_config_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                              validate: Bool) raises:
    ref v = finals[at]
    if v.kind != SCHEMA_VALUE_DICT:
        _ = schema_hook_refuse(validate, "TypeError: schedule configuration requires a native dictionary")
        return
    var k = _entry(v, "kind")
    if k < 0:
        _ = schema_hook_refuse(validate, "KeyError: 'kind'")
        return
    var kind_text = v.texts[k].copy() if k < len(v.texts) else String("")
    var kind = 0
    try:
        kind = optimizer_schedule_config_kind(kind_text)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    var names: List[String] = ["peak_lr", "warmup_steps", "total_steps", "min_lr"]
    var found = List[Int]()
    for i in range(4):  # small-loop(the four settings, in the door's order)
        var j = _entry(v, names[i])
        if j < 0:
            _ = schema_hook_refuse(validate, "KeyError: '" + names[i] + "'")
            return
        found.append(j)
    schema_word_put(words, 0, Float64(_MEMBER_CONSTANT + kind))
    schema_word_put(words, 1, v.numbers[found[0]])
    schema_word_put(words, 2, v.numbers[found[1]])
    var total = v.numbers[found[2]]
    # leftovers3: None is the runtimes' NONE NaN only (training/optim_schema.mojo SCHEMA_NONE_NAN_BITS); a caller's
    # own NaN reaches the constructor's integer check and is refused there, as Python's int() refuses it
    var has_total = bitcast[DType.uint64](total) != SCHEMA_NONE_NAN_BITS
    schema_word_put(words, 3, total if has_total else 0.0)
    schema_word_put(words, 4, 1.0 if has_total else 0.0)
    schema_word_put(words, 5, v.numbers[found[3]])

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
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from training.optim_schema import SCHEMA_NONE_NAN_BITS
from core.member_schema_text import schema_word_put, schema_hook_refuse
from training.optimizer_schedule_plan import optimizer_schedule_config_kind

#: the schedule member's kinds of the three warmup schedules (training/schedule_member.mojo SCHED_KIND_*)
comptime _MEMBER_CONSTANT = 3


#: core/member_param_tree.mojo SCHEMA_VALUE_TREE / TREE_DICT (restated: that module imports the host door, which reaches
#: the schema table this hook is a leaf of)
comptime _VALUE_TREE = 16
comptime _TREE_DICT = 22


def _entry(keys: List[String], key: String) -> Int:
    for j in range(len(keys)):  # small-loop(the config's keys: six)
        if keys[j] == key:
            return j
    return -1


def _tree_config(v: SchemaValue, mut keys: List[String], mut numbers: List[Float64], mut texts: List[String]) -> Bool:
    """Lane wiring-rows (parity-main G08 W4: `from_config(s.config())`): the dict config() answers in Python (text and
    None values beside numbers) reaches the core as ONE TREE (Python's `_pack_dict`, every adapter's nested dict);
    its entries laid out as the DICT form this hook reads (keys, numbers with None the NONE NaN, texts). False for a
    TREE that is no flat dict of scalars (refused as before). Once per from_config, over its six entries."""
    var n_nodes = len(v.exact) // 2
    if n_nodes < 1 or (Int(v.exact[0]) & 255) != _TREE_DICT:
        return False
    var count = Int(v.exact[0]) >> 8
    if 1 + 2 * count > n_nodes or len(v.numbers) < n_nodes or len(v.texts) < n_nodes:
        return False
    var none_nan = bitcast[DType.float64](SCHEMA_NONE_NAN_BITS)
    for k in range(count):  # small-loop(the config's entries: six)
        var key_at = 1 + 2 * k
        var at = key_at + 1
        if (Int(v.exact[2 * key_at]) & 255) != SCHEMA_VALUE_TEXT:
            return False
        var kind = Int(v.exact[2 * at]) & 255
        keys.append(v.texts[key_at].copy())
        if kind == SCHEMA_VALUE_INT:
            numbers.append(Float64(v.exact[2 * at + 1]))
            texts.append(String(""))
        elif kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
            numbers.append(v.numbers[at])
            texts.append(String(""))
        elif kind == SCHEMA_VALUE_NONE:
            numbers.append(none_nan)
            texts.append(String(""))
        elif kind == SCHEMA_VALUE_TEXT:
            numbers.append(none_nan)
            texts.append(v.texts[at].copy())
        else:
            return False  # a nested value (one node per entry is the flat dict's layout)
    return True


def schedule_from_config_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                              validate: Bool) raises:
    ref v = finals[at]
    var keys = List[String]()
    var numbers = List[Float64]()
    var texts = List[String]()
    if v.kind == SCHEMA_VALUE_DICT:
        keys = v.keys.copy()
        numbers = v.numbers.copy()
        texts = v.texts.copy()
    elif v.kind != _VALUE_TREE or not _tree_config(v, keys, numbers, texts):
        _ = schema_hook_refuse(validate, "TypeError: schedule configuration requires a native dictionary")
        return
    var k = _entry(keys, "kind")
    if k < 0:
        _ = schema_hook_refuse(validate, "KeyError: 'kind'")
        return
    var kind_text = texts[k].copy() if k < len(texts) else String("")
    var kind = 0
    try:
        kind = optimizer_schedule_config_kind(kind_text)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    var names: List[String] = ["peak_lr", "warmup_steps", "total_steps", "min_lr"]
    var found = List[Int]()
    for i in range(4):  # small-loop(the four settings, in the door's order)
        var j = _entry(keys, names[i])
        if j < 0:
            _ = schema_hook_refuse(validate, "KeyError: '" + names[i] + "'")
            return
        found.append(j)
    schema_word_put(words, 0, Float64(_MEMBER_CONSTANT + kind))
    schema_word_put(words, 1, numbers[found[0]])
    schema_word_put(words, 2, numbers[found[1]])
    var total = numbers[found[2]]
    # leftovers3: None is the runtimes' NONE NaN only (training/optim_schema.mojo SCHEMA_NONE_NAN_BITS); a caller's
    # own NaN reaches the constructor's integer check and is refused there, as Python's int() refuses it
    var has_total = bitcast[DType.uint64](total) != SCHEMA_NONE_NAN_BITS
    schema_word_put(words, 3, total if has_total else 0.0)
    schema_word_put(words, 4, 1.0 if has_total else 0.0)
    schema_word_put(words, 5, numbers[found[3]])

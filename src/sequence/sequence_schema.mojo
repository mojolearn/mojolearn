# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECURRENT SCHEMA'S PARAMETER HOOK (lane P3 M-MLPSEQ, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 2.4 "optimizer_options
... a dict value (C5 DICT exists) read by the member"; docs/plans/SCHEMA_READER_SPEC.md C16): `optimizer_options` of
the six recurrent estimators (core/schema/sequence.json), PyTorch's optimizer arguments merged over the optimizer's
defaults and written into the member's NEW words 9 .. 16 (kind, flag word, the six float slots), as the Python door
merges them (bindings/xseq_neural_native_door.mojo:161 `_rnn_optimizer`, over bindings/mojolearn/_x_sequence_rnn.py:40
`_OPT_DEFAULTS`). The slot layout and the range refusals are the door's own RUN functions
(sequence/xseq_neural_run.mojo `xseq_run_opt_*`): ONE BODY, called here and by the door.

THE C FORM OF THE DICT (capi/mojolearn_core.h MOJOLEARN_VALUE_DICT: text keys and one float64 each): a tuple value
(`betas`, two floats) is given as its key twice, first beta1 then beta2 (a C DICT value is one number); a bool
(`nesterov`, `centered`, `decoupled_weight_decay`) as 0 / 1. The adapters flatten `{'betas': (0.9, 0.99)}` into
("betas", 0.9), ("betas", 0.99) (SHARED NEED of this lane's RESULT for the adapter templates).

THE ORDER AND WORDS (the door's): an unknown key first ("optimizer '<name>' takes no option(s) [<sorted unknown>]; it
takes [<sorted known>]"), then the optimizer's own range rule (sgd's nesterov, the betas of adam / adamw / adamax,
nadam's momentum_decay). An empty dict (falsy) and None read nothing: the optimizer's spelling words stand.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction (and per set_params). Serial by nature: a handful of
keys.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_DICT,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_float_repr, schema_repr_text,
)
from sequence.xseq_neural_run import (
    XseqOptimizer, xseq_run_opt_sgd, xseq_run_opt_adam, xseq_run_opt_nadam, xseq_run_opt_lion, xseq_run_opt_rmsprop,
    xseq_run_opt_adagrad,
)

#: the optimizer's NEW words (core/schema/sequence.json "optimizer"): its code, its flag word, its six float slots
comptime _KIND_WORD = 9
comptime _FLAGS_WORD = 10
comptime _FLOATS_WORD = 11


struct _Defaults(Movable):
    """One optimizer's keyword defaults (`_OPT_DEFAULTS[name]`), `betas` counted once in `names` with two values."""
    var names: List[String]
    var values: List[Float64]   # aligned with `names`; `betas` holds beta1 here and beta2 in `beta2`
    var beta2: Float64
    var kind: Int

    def __init__(out self, kind: Int):
        self.names = List[String]()
        self.values = List[Float64]()
        self.beta2 = 0.0
        self.kind = kind

    def add(mut self, var name: String, value: Float64):
        self.names.append(name^)
        self.values.append(value)

    def at(self, name: String) -> Int:
        for i in range(len(self.names)):  # small-loop(an optimizer's keywords)
            if self.names[i] == name:
                return i
        return -1

    def get(self, name: String) -> Float64:
        var i = self.at(name)
        return self.values[i] if i >= 0 else 0.0


def _defaults(name: String) -> _Defaults:
    """bindings/mojolearn/_x_sequence_rnn.py:39-50 `OPTIMIZERS`, `_OPT_DEFAULTS`; kind -1: not an optimizer name."""
    if name == "sgd":
        var d = _Defaults(0)
        d.add("momentum", 0.0)
        d.add("dampening", 0.0)
        d.add("nesterov", 0.0)
        d.add("weight_decay", 0.0)
        return d^
    if name == "adam" or name == "adamw" or name == "adamax":
        var d = _Defaults(1 if name == "adam" else (2 if name == "adamw" else 8))
        d.add("betas", 0.9)
        d.beta2 = 0.999
        d.add("eps", 1e-8)
        d.add("weight_decay", 1e-2 if name == "adamw" else 0.0)
        return d^
    if name == "rmsprop":
        var d = _Defaults(3)
        d.add("alpha", 0.99)
        d.add("eps", 1e-8)
        d.add("weight_decay", 0.0)
        d.add("momentum", 0.0)
        d.add("centered", 0.0)
        return d^
    if name == "adagrad":
        var d = _Defaults(4)
        d.add("lr_decay", 0.0)
        d.add("eps", 1e-10)
        d.add("weight_decay", 0.0)
        d.add("initial_accumulator_value", 0.0)
        return d^
    if name == "lion":
        var d = _Defaults(7)
        d.add("betas", 0.9)
        d.beta2 = 0.99
        d.add("weight_decay", 0.0)
        return d^
    if name == "nadam":
        var d = _Defaults(9)
        d.add("betas", 0.9)
        d.beta2 = 0.999
        d.add("eps", 1e-8)
        d.add("weight_decay", 0.0)
        d.add("momentum_decay", 4e-3)
        d.add("decoupled_weight_decay", 0.0)
        return d^
    return _Defaults(-1)


def _sorted_texts(var names: List[String]) -> String:
    """Python's str(sorted(names)) of str keys: "['a', 'b']" (insertion sort: a handful of keys)."""
    for i in range(1, len(names)):  # small-loop(a handful of keys)
        var j = i
        while j > 0 and names[j] < names[j - 1]:  # small-loop(one insertion)
            var held = names[j].copy()
            names[j] = names[j - 1].copy()
            names[j - 1] = held^
            j -= 1
    var shown = String("[")
    for i in range(len(names)):  # small-loop(a handful of keys)
        if i > 0:
            shown += ", "
        shown += schema_repr_text(names[i])  # Python's repr of each str key (a quote in a key: its other quotes)
    return shown + "]"


def _number_key(x: Float64) -> String:
    """A numeric dict key as Python prints it in a list: an int's digits when whole, else repr(float)."""
    if x == x and x == Float64(Int(x)) and x > -9.2e18 and x < 9.2e18:
        return String(Int(x))
    return schema_float_repr(x)


def sequence_optimizer_options_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                    validate: Bool) raises:
    """optimizer_options (module note): the merged optimizer words 9 .. 16, or nothing for None / an empty dict."""
    var value = finals[at].copy()
    if value.kind == SCHEMA_VALUE_NONE:
        return
    if value.kind != SCHEMA_VALUE_DICT:
        _ = schema_hook_refuse(validate, "TypeError: mojolearn core C API: " + e.name + ": optimizer_options takes a "
            + "dict of optimizer arguments or None")
        return
    var text_keys = len(value.keys) > 0
    var count = len(value.keys) if text_keys else len(value.numbers) // 2
    if count == 0:
        return  # an empty dict is falsy: the door reads no options
    var o = schema_param_index(e, "optimizer")
    if o < 0 or o >= len(finals) or finals[o].kind != SCHEMA_VALUE_TEXT:
        return  # the optimizer parameter refused its own value first (a pack pass never gets here with one)
    var name = finals[o].text.copy()
    var d = _defaults(name)
    if d.kind < 0:
        return  # an unknown optimizer: refused by its own parameter, read before this one
    var known = d.names.copy()
    # the unknown keys first (the door's set difference, printed sorted)
    var unknown = List[String]()
    for k in range(count):  # small-loop(the dict's keys)
        var key = value.keys[k].copy() if text_keys else _number_key(value.numbers[k])
        if not text_keys or d.at(key) < 0:
            var seen = False
            for u in range(len(unknown)):  # small-loop(the unknown keys so far)
                seen = seen or unknown[u] == key
            if not seen:
                unknown.append(key^)
    if len(unknown) > 0:
        var shown_unknown: String
        if text_keys:
            shown_unknown = _sorted_texts(unknown^)
        else:
            # numeric keys: Python's sorted list of numbers (sorted by value here)
            var nums = List[Float64]()
            for k in range(count):  # small-loop(the dict's keys)
                nums.append(value.numbers[k])
            for i in range(1, len(nums)):  # small-loop(a handful of keys)
                var j = i
                while j > 0 and nums[j] < nums[j - 1]:  # small-loop(one insertion)
                    var held = nums[j]
                    nums[j] = nums[j - 1]
                    nums[j - 1] = held
                    j -= 1
            shown_unknown = String("[")
            for i in range(len(nums)):  # small-loop(a handful of keys)
                if i > 0:
                    shown_unknown += ", "
                shown_unknown += _number_key(nums[i])
            shown_unknown += "]"
        _ = schema_hook_refuse(validate, "optimizer " + schema_repr_text(name) + " takes no option(s) " + shown_unknown
            + "; it takes "
            + _sorted_texts(known^))
        return
    # the merge: each key's value over the default; `betas` twice (beta1, then beta2)
    var betas_seen = 0
    for k in range(count):  # small-loop(the dict's keys)
        var x = value.numbers[k]
        if value.keys[k] == "betas":
            if betas_seen == 0:
                d.values[d.at("betas")] = x
            elif betas_seen == 1:
                d.beta2 = x
            betas_seen += 1
        else:
            d.values[d.at(value.keys[k])] = x
    if betas_seen != 0 and betas_seen != 2:
        _ = schema_hook_refuse(validate, "TypeError: mojolearn core C API: " + e.name + ": optimizer_options 'betas' "
            + "is two numbers: give the key twice, beta1 then beta2 (a C dict value is one number)")
        return
    try:
        var opt = _optimizer(name, d)
        schema_word_put(words, _KIND_WORD, Float64(opt.kind))
        schema_word_put(words, _FLAGS_WORD, Float64(opt.flags))
        for i in range(len(opt.floats)):  # small-loop(the six float slots)
            schema_word_put(words, _FLOATS_WORD + i, opt.floats[i])
    except error:
        _ = schema_hook_refuse(validate, String(error))


def _optimizer(name: String, d: _Defaults) raises -> XseqOptimizer:
    """The door's RUN of the merged options (bindings/xseq_neural_native_door.mojo:185-202, the same calls)."""
    if name == "sgd":
        return xseq_run_opt_sgd(d.kind, d.get("nesterov") != 0.0, d.get("momentum"), d.get("weight_decay"),
                                d.get("dampening"))
    if name == "adam" or name == "adamw" or name == "adamax":
        return xseq_run_opt_adam(name, d.kind, d.get("betas"), d.beta2, d.get("eps"), d.get("weight_decay"))
    if name == "nadam":
        return xseq_run_opt_nadam(d.kind, d.get("betas"), d.beta2, d.get("eps"), d.get("weight_decay"),
                                  d.get("momentum_decay"), d.get("decoupled_weight_decay") != 0.0)
    if name == "lion":
        return xseq_run_opt_lion(d.kind, d.get("betas"), d.beta2, d.get("weight_decay"))
    if name == "rmsprop":
        return xseq_run_opt_rmsprop(d.kind, d.get("centered") != 0.0, d.get("alpha"), d.get("eps"),
                                    d.get("weight_decay"), d.get("momentum"))
    return xseq_run_opt_adagrad(d.kind, d.get("lr_decay"), d.get("eps"), d.get("weight_decay"),
                                d.get("initial_accumulator_value"))

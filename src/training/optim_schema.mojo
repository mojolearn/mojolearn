# SPDX-License-Identifier: Apache-2.0
"""THE OPTIMIZER SCHEMA'S PARAMETER HOOK (lane nn2b2, 2026-12-07; docs/plans/SCHEMA_READER_SPEC.md C16), a leaf (the
generated schema table imports it; it imports the schema types and text helpers only, so no module cycle through the
member):

  optim_eps_pair_hook  Adafactor(eps=(None, 1e-3)): the door's `seq_pair` + `_seq_real` (bindings/
                       sequence_optimizer_native_door.mojo :534-535): a pair; eps0 None means the machine epsilon of
                       each parameter's dtype. Through C the pair is a NUMBERS value of two; a first item of
                       None is given as the NONE NaN (SCHEMA_NONE_NAN_BITS: a C double has no None; any other NaN is
                       the caller's NaN, which the member refuses in torch's words) or as a NUMBERS value of one item
                       (eps1 alone).
                       words [k] eps0, [k+1] 1 when eps0 was given, [k+2] eps1.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)`. Once per
construction. Serial by nature.
"""
from std.memory import bitcast
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_NONE
from core.member_schema_text import schema_word_put, schema_hook_refuse

comptime _PAIR_TEXT = "TypeError: Adafactor: eps must be a pair (eps0 or None, eps1)"
#: leftovers3: the bits of a None item of a number tuple as every runtime sends it (parity-WIRING W-LO9): a quiet NaN
#: whose low word spells "NONE": core/schedule_words.mojo (lane split-seams-b, moved unchanged), imported back
from core.schedule_words import SCHEMA_NONE_NAN_BITS


def optim_eps_pair_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    ref v = finals[at]
    var k = e.params[at].index
    if v.kind == SCHEMA_VALUE_NONE:
        # the default (None, 1e-3)
        schema_word_put(words, k, 0.0)
        schema_word_put(words, k + 1, 0.0)
        schema_word_put(words, k + 2, 1e-3)
        return
    if v.kind != SCHEMA_VALUE_NUMBERS or len(v.numbers) < 1 or len(v.numbers) > 2:
        _ = schema_hook_refuse(validate, _PAIR_TEXT)
        return
    if len(v.numbers) == 1:
        schema_word_put(words, k, 0.0)
        schema_word_put(words, k + 1, 0.0)
        schema_word_put(words, k + 2, v.numbers[0])
        return
    var first = v.numbers[0]
    # leftovers3 (nn2b2 doubt): None is the runtimes' NONE NaN (SCHEMA_NONE_NAN_BITS: a quiet NaN whose payload spells
    # "NONE"), never any NaN: a caller's own NaN eps0 is given on as one, for the member to refuse
    var given = bitcast[DType.uint64](first) != SCHEMA_NONE_NAN_BITS
    schema_word_put(words, k, first if given else 0.0)
    schema_word_put(words, k + 1, 1.0 if given else 0.0)
    schema_word_put(words, k + 2, v.numbers[1])

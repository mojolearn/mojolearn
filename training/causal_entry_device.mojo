# SPDX-License-Identifier: Apache-2.0
"""Publication of `_mojolearn_training`'s descriptor entry in the CausalLM entry table
(lane calltable-causal-lm, 2026-11-11), family `CAUSAL_TABLE_PRIMITIVES`.

The image's module init publishes the entry it already carries
(`training.native_primitive_dispatch.NATIVE_PRIMITIVE_API`) under the key (tier, COMPILED_VENDOR). A build with no GPU
vendor ("none") publishes nothing: its callers refuse with the table's
"provider is not published". A repeated init publishes the same pointer.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from transformer.causal_lm_entry_table import CausalEntryKey, causal_entry_vendor, causal_table_publish, CAUSAL_TABLE_PRIMITIVES
from training.native_primitive_dispatch import NATIVE_PRIMITIVE_API


def publish_causal_training_device() raises:
    var vendor = causal_entry_vendor(String(COMPILED_VENDOR))
    if vendor < 0:
        return
    var key = CausalEntryKey(Int(GLOBAL_NUMERIC_MODE), vendor)
    var api = NATIVE_PRIMITIVE_API.get_or_create_ptr()
    causal_table_publish[CAUSAL_TABLE_PRIMITIVES](key, Int(api), api[].entries[0])

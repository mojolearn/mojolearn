# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER DEVICE RULE of the old package for a META construction's nested estimator handles (lane final-core;
written by lane meta-cross in ensemble/meta_admit.mojo, moved here unchanged so the C root, a shared-floor module that
imports no family code (tools/ops/layering.json), can call it from its construction and set_params).

The rule's words are core/meta_device_rule.mojo's (`meta_member_device`, 216b2387dc
bindings/trees_meta_device_door.mojo `meta_members_device`). Pure core: the member state table, the device codes and
the rule; no family module.
"""
from core.device_route import DEVICE_INSTALL, device_code
from core.meta_device_rule import meta_member_device
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find


def meta_nested_device_check(outer: String, device: String, handle: Int) raises:
    """THE MEMBER DEVICE RULE of the old package for one nested estimator handle of a META construction that NAMES a
    device (`device`, its text; "" for None: nothing is read): a nested state constructed with another explicit device
    is refused before anything is made, in the shared words; one that names none, or the same, passes. The C root's
    construction (`_new_named`) and set_params call it for every nested handle when the META names a device, so a GPU
    Pipeline given device='gpu' and a nested estimator made with device='cpu' stays refused as the old package refused
    it. Once per nested handle of such a call; a handle that is no live state is left to the reader's own refusal. A
    state of the other library in this process (the CPU column's) is read through the one process-wide state table
    (its record's named values only, never its member state)."""
    if device.byte_length() == 0 or handle <= 0:
        return
    var own = DEVICE_INSTALL
    var child = String("")
    try:
        var entry = member_state_find(handle)
        child = entry[].record.name.copy()
        if child == "RandomStream":
            return  # (a stream given as a seed: it seeds an estimator on any device, core/seed_stream.mojo)
        for k in range(len(entry[].record.keys)):  # small-loop(the nested estimator's named values)
            if entry[].record.keys[k] == "device" and entry[].record.values[k].kind == SCHEMA_VALUE_TEXT:
                own = device_code(entry[].record.values[k].text)
    except:
        return  # no live state: the reader refuses it in its own words
    _ = meta_member_device(device_code(device), own, outer, String(""), child)


# TOMBSTONE: THE OPTIMIZER'S SCHEDULE DEVICE RULE (`optim_schedule_device_mismatch`, `optim_schedule_device_check`;
# lane w90-column-forward, 2026-12-14: an optimizer given an explicit device and an lr_schedule constructed with
# another explicit device was refused; not an experiment) deleted 2026-12-23 by lane w662 (task O) with the optimizers'
# lr_schedule (a schedule takes its optimizer and has no device); code recoverable at 39dcd3ae75 (docs/TOMBSTONES.md
# "The optimizers' lr_schedule option").

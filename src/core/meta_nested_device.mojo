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


# ---- THE OPTIMIZER'S SCHEDULE DEVICE RULE (lane w90-column-forward, 2026-12-14; the old door's
# `schedule_device_agrees`, bindings/schedule_device_unpack.mojo:68-87): an optimizer given an explicit device and an
# lr_schedule constructed with ANOTHER explicit device is refused in its words. Moved here from
# training/optim_member.mojo `_schedule_device_agrees` (which now calls `optim_schedule_device_mismatch`) so the C root
# applies it BEFORE a construction or set_params is forwarded to another library of the process: L40S run 4,
# parity_c_optim test_schedule_devices: SGD(device='gpu', lr_schedule=<a device='cpu' schedule>) on a GPU library was
# forwarded whole to the CPU column's library (its schedule is a CPU state), which answered "device='gpu' needs a GPU
# build of mojolearn, and this installation is CPU only" to a user of a GPU installation.


def optim_schedule_device_mismatch(owner: String, mine: String, schedule: String, theirs: String) raises:
    """The rule's words: optimizer `owner` given device `mine` ("" None) and its lr_schedule `schedule` constructed
    with device `theirs` ("" None or no word): refused when both are given and differ. Pure; once per check."""
    if mine.byte_length() == 0 or theirs.byte_length() == 0 or theirs == mine:
        return
    raise Error("ValueError: mojolearn." + owner + " was given device='" + mine + "' but its lr_schedule " + schedule
        + " was constructed with device='" + theirs + "'; give both the same device, or leave one of them None")


def optim_schedule_device_check(owner: String, device: String, handle: Int) raises:
    """The rule for an optimizer construction or set_params that names `device` ("" None: nothing is read) and is
    given lr_schedule state `handle`: its record's explicit device word read through the one process-wide state table
    (a state of either library of the process: its named values only, never its member state). A handle that is no
    live state is left to the reader's own refusal. Once per such call; a scan of the schedule's few named values."""
    if device.byte_length() == 0 or handle <= 0:
        return
    var theirs = String("")
    var schedule = String("")
    try:
        var entry = member_state_find(handle)
        schedule = entry[].record.name.copy()
        for k in range(len(entry[].record.keys)):  # small-loop(the schedule's named values)
            if entry[].record.keys[k] == "device" and entry[].record.values[k].kind == SCHEMA_VALUE_TEXT:
                theirs = entry[].record.values[k].text.copy()
                break
    except:
        return  # no live state: the reader refuses it in its own words
    optim_schedule_device_mismatch(owner, device, schedule, theirs)

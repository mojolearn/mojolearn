# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REMOVED PUBLIC NAMES, refused in words that name their new spelling (lane w685, 2026-12-23; AGENTS.md "No
duplicates": a removed or renamed name is removed outright, no alias). Each row has its docs/TOMBSTONES.md section.

A leaf of the C library's root (capi/mojolearn_core_capi.mojo imports it, and nothing else does; audit w685a moved it
here from core/member_schema_run.mojo, which every library unit imports, so a row added or removed here rebuilds the
root alone and moves no unit's build key). Read ONLY on the refusal path, after a lookup by name found nothing
(`schema_method_index`; the root's `_estimator_index`): a found method, a construction, a fit or a call pays nothing
for it (the success path is `schema_method_find`'s walk, as before the lane).
"""
from core.member_schema_types import SchemaEstimator
from core.member_schema_run import schema_method_find
from core.refused_methods import refused_method_error


def schema_removed_name(owner: String, name: String) -> String:
    """The spelling that replaced method `name` of estimator `owner`, or the constructor named `owner` when `name` is
    empty; "" when it is no removed name. A few string compares, on the refusal path only."""
    if name.byte_length() == 0:
        if owner == "Sequential.from_checkpoint":
            return "Sequential.load(path)"
        if owner == "LanguageModelTrainer.from_checkpoint":
            return "LanguageModelTrainer.load(path, ...)"
        return ""
    if owner == "Sequential":
        if name == "save_checkpoint":
            return "save(path)"
        if name == "export":
            return "save(path, optimizer=False)"
        if name == "upsample3d":
            return "upsample(size=(d, h, w)) or upsample(scale_factor=(s, s, s)), or mode='trilinear' or dims=3"
    elif owner == "LanguageModelTrainer":
        if name == "save_checkpoint" or name == "export_checkpoint":
            return "save(path)"
    return ""


def schema_method_index(e: SchemaEstimator, name: String) raises -> Int:
    """The index of method `name` of `e`, or THE core's one refusal of an unknown method in Python's words, naming the
    new spelling when `name` was removed (`schema_removed_name`). Once per lookup by name; the success path is
    `schema_method_find` alone."""
    var which = schema_method_find(e, name)
    if which < 0:
        var instead = schema_removed_name(e.name, name)
        if instead.byte_length() > 0:
            raise Error("AttributeError: '" + e.name + "' object has no attribute '" + name + "': it was removed; use "
                        + instead)
        raise Error(refused_method_error(e.name, name))  # lane w1107: a method of the reference says why it is not here
    return which

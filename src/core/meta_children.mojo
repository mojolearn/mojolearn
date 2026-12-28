# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NESTED STATES A LOAD KEPT FOR A STATE THAT IS NOT MINTED YET (2026-12-27; moved unchanged out of
core/member_meta_archive.mojo; AGENTS.md part 5 "Compilation and verification are untangled"): which states a made
state's values name (`_named_handles`), which of them no state holds yet (`meta_children_orphaned`), and what the
mint does with them: holds them (`meta_children_adopt`) or frees them with a state the table refused
(`meta_children_free`).

WHY its own module. The state table's mint (core/member_state_mint.mojo) reads these three and nothing else of the
model file's code; while they stood in core/member_meta_archive.mojo, every library that mints a state compiled the
whole reader and writer of the model file (3,762 lines, with the archive entry and the ONNX import behind it) for
them. This module imports the state table, the free of a made state, the seeds' marks and the reader of a record's
nested handles; core/member_meta_archive.mojo imports it and never the other way.

COST. The bodies are the ones that stood in core/member_meta_archive.mojo; each runs once per mint, load or refused
construction, as before. No state: a library that compiles this module holds its code only."""
from core.member_host_params import member_host_caller_handles
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_state_drop import member_state_free_made
from core.member_state_table import (
    member_state_find, member_state_keep, member_state_orphaned, member_state_shared_held, member_state_streams_seen,
)
from core.seed_stream import seed_marked


def _has_handle(handles: List[Int], handle: Int) -> Bool:
    for k in range(len(handles)):  # small-loop(a few handles)
        if handles[k] == handle:
            return True
    return False


def _free_handles(handles: List[Int]):
    """Free minted states (a refused load's, or the nested estimators' after their parent is made). Never raises."""
    for k in range(len(handles)):  # small-loop(the nested estimators of one value list)
        if not member_state_shared_held(handles[k]):  # (lane w776: one another state of the file holds goes with it)
            member_state_free_made(handles[k])  # (a FOREIGN node's state is freed by its own library)


def _named_handles(record: MemberSchemaRecord) -> List[Int]:
    """The nested states a made state's values name: its estimators (`member_host_caller_handles`), those among a search's
    candidates and, lane w776, the RandomStreams its seeds and its grid's hold. One kind compare per value more, once per
    load or mint."""
    var named = member_host_caller_handles(record)
    for k in range(len(record.grid_values)):  # small-loop(a search's candidate values)
        var kind = record.grid_values[k].kind
        if kind == SCHEMA_VALUE_ESTIMATOR or kind == SCHEMA_VALUE_ESTIMATOR_LIST:
            for h in range(len(record.grid_values[k].handles)):  # small-loop(one value's nested states)
                if record.grid_values[k].handles[h] > 0:
                    named.append(Int(record.grid_values[k].handles[h]))
    if member_state_streams_seen():
        for k in range(len(record.values)):  # small-loop(the state's named values)
            if seed_marked(record.values[k]):
                named.append(Int(record.values[k].handles[0]))
        for k in range(len(record.grid_values)):  # small-loop(a search's candidate values)
            if seed_marked(record.grid_values[k]):
                named.append(Int(record.grid_values[k].handles[0]))
    return named^


def meta_children_orphaned(record: MemberSchemaRecord) -> List[Int]:
    """The nested states `record`'s values name that a load kept for it and no state holds yet (`_construct`;
    core/member_state_table.mojo `member_state_orphaned`), in order (lane w60a-live-state). A state given no estimator
    pays one kind compare per named value; one that names some, one locked read per nested handle (lane w773: any class
    may be loaded with a specification, so the class is no longer asked, which was a schema read). Once per mint or
    refused construction. Never raises."""
    var out = List[Int]()
    var named = _named_handles(record)
    # audit w64a-setparams: and those a replacement WAITING on the state names (a state blob's tail sent through
    # set_params: `_saved_values_apply` keeps them owned for a holding family), each once; one compare when none waits
    if record.pending != 0:
        try:
            var waiting = member_state_find(record.pending)
            var more = _named_handles(waiting[].record)
            for k in range(len(more)):  # small-loop(the handles the waiting record names: one to three)
                if not _has_handle(named, more[k]):
                    named.append(more[k])
        except:
            pass
    for k in range(len(named)):  # small-loop(the handles the record names: one to three)
        if member_state_orphaned(named[k]):
            out.append(named[k])
    return out^


def meta_children_free(children: List[Int]):
    """The nested states a load kept (`meta_children_orphaned`) freed with a made state the table refused (lane
    w60a-live-state; core/member_state_ops.mojo `member_state_mint_made`). Never raises; nothing for an empty list."""
    _free_handles(children)


def meta_children_adopt(handle: Int, children: List[Int]):
    """The minted state `handle` HOLDS the nested states its load kept for it (`meta_children_orphaned`, read before
    the mint): each gains it as its holder (core/member_state_table.mojo `member_state_keep`), so the state's release
    frees it (it is marked owned: one owner). One that cannot be held (the state is gone) is freed now. Lane
    w60a-live-state; nothing for an empty list. Never raises."""
    for k in range(len(children)):  # small-loop(the nested states one load kept: one to three)
        try:
            member_state_keep(handle, children[k])
        except:
            var one: List[Int] = [children[k]]
            _free_handles(one)

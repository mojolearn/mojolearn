# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONSTRUCTION COPY OF ONE NESTED HANDLE, A LEAF (lane w60-live-state, 2026-12-13): `meta_kept_copy`, moved
unchanged out of core/member_meta_archive.mojo so core/member_host_params.mojo (which the archive imports: no cycle)
reads it too: set_params of a meta-estimator whose caller freed a nested estimator remakes it from this copy
(`_set_plain`). Its readers: the save (core/member_meta_archive.mojo), a META's own copies
(core/member_state_ops.mojo `_kept_base_copy`), a search candidate's nested key
(model_selection/meta_admit_search.mojo `_nested_set_kept`) and the set_params remake. Model-free: one scan of a
record's lists, no state table, no member call."""
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST


def meta_kept_copy(record: MemberSchemaRecord, values: List[SchemaValue], at: Int, j: Int) -> Int:
    """THE CONSTRUCTION COPY OF ONE NESTED HANDLE (lane w50-core, wave49-core-causes.md entry 6): the position in
    `record.nested_*` of the copy a META's construction kept for handle `j` of value `at` of `values` (the named values
    that construction was given, `record.values`): the copy of the handle's class (its resolved description,
    `values[at].nested[j].index`) whose ordinal among that class's copies is the handle's ordinal among the handles of
    that class in `values`, in order (the admission keeps its clones in the order it reads them); -1 when the value
    names no class or no such copy was kept. For a reader of a FREED nested handle (a META made by a load or a clone
    names the children its construction made and freed): a search's own copies (core/member_state_ops.mojo
    `_meta_nested_copies`), a candidate's nested key (model_selection/meta_admit_search.mojo `_nested_set`), the
    set_params remake (core/member_host_params.mojo `_freed_nested_made`). A scan of a handful of values, once per
    freed handle read."""
    if at < 0 or at >= len(values) or j < 0 or j >= len(values[at].nested):
        return -1
    var want = values[at].nested[j].index
    if want < 0:
        return -1
    var ordinal = 0
    for k in range(at + 1):  # small-loop(the named values up to the handle's)
        if values[k].kind != SCHEMA_VALUE_ESTIMATOR and values[k].kind != SCHEMA_VALUE_ESTIMATOR_LIST:
            continue
        var upto = j if k == at else len(values[k].nested)
        for i in range(upto):  # small-loop(one value's nested descriptions)
            if values[k].nested[i].index == want:
                ordinal += 1
    for u in range(len(record.nested_index)):  # small-loop(the nested estimators the construction kept)
        if record.nested_index[u] == want:
            if ordinal == 0:
                return u
            ordinal -= 1
    return -1

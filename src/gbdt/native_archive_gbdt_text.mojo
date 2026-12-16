# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT BOOSTING MODEL TEXT'S PART OF THE ARCHIVE READER (lane split-seams-b, 2026-12-08): the three functions
of core/native_archive_reader.mojo that parse a saved GBDT model text (`host_archive_gbdt_text`, which compiles the
gbdt model, CTR and oblivious-tree code), moved here unchanged so that the shared reader imports no gbdt module. Their
callers are the trees family's (core/host_forest_admit.mojo, core/archive_member_gbdt.mojo). Once per load; nothing
per call or per row."""
from core.native_archive_read import NativeArchiveDecoded
from gbdt.host_archive_gbdt import HostArchiveGBDT, host_archive_gbdt_text
from core.native_archive_reader import (
    NativeArchivePlan, archive_escaped, archive_utf8_text, archive_i64, archive_f64, archive_has, archive_text,
    archive_layout, archive_exact, _gbdt_optional_tail, ARCHIVE_GBDT_MODEL, ARCHIVE_GBDT_META, ARCHIVE_GBDT_BIAS,
    ARCHIVE_MODE_FAST, ARCHIVE_MODE_IDENTICAL,
)


def _archive_gbdt_parse(text: String) raises -> HostArchiveGBDT:
    """`host_archive_gbdt_text`, its refusals escaped (they may quote the
    saved model text)."""
    try:
        return host_archive_gbdt_text(text)
    except problem:
        raise Error(archive_escaped(String(problem)))


def native_archive_gbdt_text_plan(members: List[NativeArchiveDecoded], mut plan: NativeArchivePlan, numpy: Bool,
                                  print_mode: Int, binding_error: String, binding: Bool,
                                  layout: String) raises -> HostArchiveGBDT:
    """`HostGBDT.from_file` / `host_model`, second part (after CPython decoded
    the text): the parsed model text, its cross-checks against meta and bias,
    the binding the model predicts with (`binding`; else ImportError with
    `binding_error`), the optional saved numeric_mode, the loading class's
    layout refusal (`layout`, where the old loader allocated), the category
    map and the importances. Returns the parsed text (the adapter publishes
    it as `_arrays`, as `host_archive_gbdt_state` does)."""
    var parsed = _archive_gbdt_parse(archive_utf8_text(members[plan.blocks[ARCHIVE_GBDT_MODEL]]))
    ref meta = members[plan.blocks[ARCHIVE_GBDT_META]]
    if archive_i64(meta, 0) != parsed.metadata["n_input_features"] or archive_i64(meta, 1) != parsed.metadata["dim"]:
        raise Error("saved gradient boosting metadata disagrees with its model text")
    if archive_f64(members[plan.blocks[ARCHIVE_GBDT_BIAS]], 0) != parsed.bias:
        raise Error("saved gradient boosting bias disagrees with its model text")
    if not binding:
        raise Error("ImportError: " + archive_escaped(binding_error))
    if archive_has(members, "numeric_mode"):
        var mode = archive_text(members, "numeric_mode", numpy, print_mode)
        if mode != "fast" and mode != "identical":
            raise Error("invalid saved numeric_mode")
        plan.flags |= ARCHIVE_MODE_FAST if mode == "fast" else ARCHIVE_MODE_IDENTICAL
    archive_layout(layout)
    _gbdt_optional_tail(members, plan, parsed.metadata["n_input_features"])
    plan.ints = [archive_i64(meta, 2)]
    return parsed^


def native_archive_gbdt_dim(members: List[NativeArchiveDecoded]) raises -> Int:
    """The output dimension the native text reader parses (the CPU binding's
    route for a CTR text)."""
    var model = archive_exact(members, "model", "<u1")
    return host_archive_gbdt_text(archive_utf8_text(members[model])).metadata["dim"]

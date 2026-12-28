# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED COPY A MEMBER BODY CALLS (lane w755a, 2026-12-23; moved unchanged out of core/meta_fitted_copy.mojo, and
`_held_family` / `meta_holds_states` out of core/member_meta_archive.mojo): which families' states own other states,
the block-by-block copy of a state that owns none, and `meta_fitted_copy_late`, which reaches the walk of a state that
owns states by the late-bound slot only (why: core/meta_fitted_copy.mojo THE LATE-BOUND WALK).

Why its own module: ensemble/ensemble_member.mojo (the trees library) calls `meta_fitted_copy_late` and nothing else of
that file, whose direct walk imports core/member_meta_archive.mojo and through it the model file's whole reader and
writer (28 core files): every edit of those rebuilt the trees library for code it never calls. This module imports
neither (tools/tests/test_untangle_demo.py holds it to that).

SECOND BINARY: compiled into each unit that calls it; no state (two plans and two state handles in, member calls out)."""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES,
)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_EXPLAIN
# lane w49-compile-fix: the walk reached from a member body through the late-bound slot
from core.member_late_entry import member_late_entry
from core.entry_table import EntryRef, entry_ref_call


#: The late-bound slot's key of `meta_walk_copy_v1` (core/member_late_entry.mojo; the keys below zero are entries that
#: are no member family: -1001 core/function_rows_verify_commands.mojo VERIFY_COMMANDS_LATE_KEY, -1002
#: core/meta_iterimp_words.mojo II_RENEW_LATE_KEY).
comptime META_WALK_COPY_LATE_KEY = -1003
#: `meta_walk_copy_v1`'s one operation: addresses (src plan, dst plan), ints (src state, dst state).
comptime META_WALK_COPY_OP = 1


def _held_family(family: Int) -> Bool:
    """A family whose states hold other C states (leftovers2: the conformal classes' estimator copies, the explainers'
    model copy), saved as whole NAMED nodes (their settings, fit and labels): in an estimator value of the holder's
    settings (form: a fitted CHILD NAMED) and in its walk's MEMBER_BLOCK_HELD (block form 2). Two compares."""
    return family == MEMBER_FAMILY_CONFORMAL or family == MEMBER_FAMILY_EXPLAIN


def meta_holds_states(family: Int) -> Bool:
    """A member family whose fitted state OWNS other states (a META's META_BLOCK_NESTED, a held family's
    MEMBER_BLOCK_HELD): a block-by-block import of its walk would hand the SAME handles to a second state, so both
    would free them. Its fitted copy is `meta_walk_copy`. Three compares."""
    return family == MEMBER_FAMILY_ENSEMBLE or _held_family(family)


def meta_fitted_copy_late(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """`meta_fitted_copy` as a MEMBER BODY calls it (core/meta_fitted_copy.mojo module note; lane w49-compile-fix): a
    state that owns states through `meta_walk_copy_v1` from the late-bound slot (one lock and a scan of the few late
    entries, once per copy of such a state), every other state by `_blocks_copy` directly. The same copy, the same
    owners."""
    if meta_holds_states(src.family):
        var entry = EntryRef(member_late_entry(META_WALK_COPY_LATE_KEY,
            String("fitted copy of an estimator that holds estimators")), 0)
        var addresses: List[Int] = [Int(Pointer(to=src)), Int(Pointer(to=dst))]
        var ints: List[Int] = [src_state, dst_state]
        _ = entry_ref_call(entry, META_WALK_COPY_OP, addresses, ints, List[Float64]())
        _ = src  # read through its address above
        _ = dst
        return
    _blocks_copy(src, src_state, dst, dst_state)


def _derived(block: Int) -> Bool:
    """A shared PUBLICATION block name a member derives from what it imports (module note of
    ensemble/meta_admit_result.mojo)."""
    return block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT or block == MEMBER_BLOCK_FEATURE_IMPORTANCES


def _blocks_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """The block-by-block copy of a state that owns no states (`meta_fitted_copy`'s body before lane w49-compile-fix,
    unchanged): every block exported by index and imported by its name (COPIED in: flags 0, no MEMBER_REFS_LENT), the
    last with MEMBER_IMPORT_DONE and the fit's class count (`src.classes`, or each output's, `src.class_counts`); a
    derived publication block an IMPORT refuses is passed over (`_derived`)."""
    var probe = MemberCall(src.route, src_state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(src.member, MEMBER_OP_EXPORT, probe)
    var count = probe.out_cols
    if count < 1:
        raise Error("RuntimeError: mojolearn core C API: the fitted nested estimator exports no fitted block")
    for i in range(count):  # driver-loop: over the nested state's fitted blocks (once per clone)
        var out = MemberCall(src.route, src_state)
        out.block = i
        out.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(src.member, MEMBER_OP_EXPORT, out)
        var view = out.dst
        if view.rows > 1 and (view.stride != view.cols or view.offset != 0):
            raise Error("RuntimeError: mojolearn core C API: block " + String(i) + " of the fitted nested estimator is "
                + "not a dense row-major view (stride " + String(view.stride) + ")")
        var last = i == count - 1
        var into = MemberCall(dst.route, dst_state)
        into.block = out.block  # the block's name, as the walk answers it
        into.flags = MEMBER_IMPORT_DONE if last else 0
        into.classes = src.classes
        # each output's class count of a classifier fitted on several (`MemberPlan.class_counts`; 0: one output, or a
        # member whose blocks say them, a forest's FM_BLOCK_CLASSES_PER_OUTPUT)
        into.class_counts = Int(src.class_counts.unsafe_ptr()) if len(src.class_counts) > 0 else 0
        into.x = MemberMatrix(view.data, view.rows, view.cols, view.dtype)
        try:
            _ = member_call(dst.member, MEMBER_OP_IMPORT, into)
        except error:
            if last or not _derived(out.block):
                raise error^
            # a derived publication block this member's IMPORT does not take (`_derived`): passed over

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED STATE COPIED BETWEEN TWO MEMBER STATES (lane untangle2-meta, 2026-12-09: SPLIT out of
ensemble/meta_admit_result.mojo with its statements unchanged). Every block of one state exported by index through the
member ABI and imported by its name into another: model-free (it calls `member_call` on the two plans it is given and
reads nothing of any family), so the two families that copy a fitted state name it here: Ensemble's clones
(ensemble/meta_admit_result.mojo `meta_fitted_clone`, which imports it back) and Parallel's twin
(parallel/parallel_drive.mojo). Module note of the walk and its publication blocks: ensemble/meta_admit_result.mojo.

SECOND BINARY: compiled into each unit that calls it in a split build; no state (two plans and two state handles in,
member calls out), so two copies are the same function. Cost unchanged: once per clone / twin fill, one walk of the
nested state's blocks.

THE LATE-BOUND WALK (lane w49-compile-fix, 2026-12-12; job 0104: 13 in-place native checks refused "function
instantiation in parameter domain that recursively requires itself"). A META member's own body must not reach the
walk statically: the walk constructs nested states by name (core/member_meta_archive.mojo `_construct` ->
core/member_host_params.mojo `member_host_named_state` -> core/member_route_resolve.mojo -> ensemble/
member_route_rows_meta.mojo `meta_route`), and `meta_route` takes the address of `ensemble_member_v2`, so a call of
the walk inside `ensemble_member_v2` (Bagging's `estimators_` set, ensemble/ensemble_member.mojo `_set_bag_estimators`)
put that address inside its own instantiation. `meta_fitted_copy_late` is the copy a member body calls: a state that
owns states goes through `meta_walk_copy_v1` by the late-bound slot (core/member_late_entry.mojo,
META_WALK_COPY_LATE_KEY), whose address only the state table's mint takes (core/member_state_ops.mojo
`member_state_mint_made`, above every member: no member body, resolver or walk reaches it). Every state whose copy
reaches this branch is a minted C handle of a family that owns states, so its mint published the entry first.
`meta_fitted_copy` (the direct call) stays for the callers no member body reaches (`meta_fitted_clone` through the door,
Parallel's twin, whose member entry is itself late-bound).
"""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES,
)
# lane w39-owners (2026-12-12): a state that OWNS states (a META, a held family) is copied by the model file's walk
from core.member_meta_archive import meta_holds_states, meta_walk_copy
# lane w49-compile-fix: the walk reached from a member body through the late-bound slot (module note)
from core.member_late_entry import member_late_entry
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report


#: The late-bound slot's key of `meta_walk_copy_v1` (core/member_late_entry.mojo; the keys below zero are entries that
#: are no member family: -1001 core/function_rows_verify_commands.mojo VERIFY_COMMANDS_LATE_KEY, -1002
#: core/meta_iterimp_words.mojo II_RENEW_LATE_KEY).
comptime META_WALK_COPY_LATE_KEY = -1003
#: `meta_walk_copy_v1`'s one operation: addresses (src plan, dst plan), ints (src state, dst state).
comptime META_WALK_COPY_OP = 1


# ------------------------------------------------------------ the walk and the clone (ONE body: every handle attribute)


def _derived(block: Int) -> Bool:
    """A shared PUBLICATION block name a member derives from what it imports (module note)."""
    return block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT or block == MEMBER_BLOCK_FEATURE_IMPORTANCES


def meta_fitted_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """THE FITTED STATE COPIED (the save / restore walk of capi/mojolearn_core.h `mojolearn_member_export` /
    `_import`, in core; lane E1c's `_copy_fitted`, moved here as the one body): every block of `src_state` exported by
    index and imported by its name into `dst_state` (`_blocks_copy`). Once per clone; one copy of the fitted blocks.

    A state that OWNS states (core/member_meta_archive.mojo `meta_holds_states`: a META's META_BLOCK_NESTED, a held
    family's MEMBER_BLOCK_HELD) is copied by `meta_walk_copy` (lane w39-owners): its nested states are made again in
    `dst_state` from their own walks, so each has ONE owner. Was: this walk imported the source's nested handle words
    into `dst_state` as they were, so both states owned the same nested states (a Bagging's estimators_ set with a
    fitted Pipeline, then the caller's handle freed; a ParallelPredictor's twin of a conformal class freed after a
    call): a double free, or a read of freed words. One family compare per copy. NEVER called from a member body
    (module note: `meta_fitted_copy_late` is that copy)."""
    if meta_holds_states(src.family):
        meta_walk_copy(src, src_state, dst, dst_state)
        return
    _blocks_copy(src, src_state, dst, dst_state)


def meta_fitted_copy_late(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """`meta_fitted_copy` as a MEMBER BODY calls it (module note; lane w49-compile-fix): a state that owns states
    through `meta_walk_copy_v1` from the late-bound slot (one lock and a scan of the few late entries, once per copy
    of such a state), every other state by `_blocks_copy` directly. The same copy, the same owners."""
    if meta_holds_states(src.family):
        var entry = EntryRef(member_late_entry(META_WALK_COPY_LATE_KEY,
            String("fitted copy of an estimator that holds estimators")), 0)
        var addresses: List[Int] = [Int(UnsafePointer(to=src)), Int(UnsafePointer(to=dst))]
        var ints: List[Int] = [src_state, dst_state]
        _ = entry_ref_call(entry, META_WALK_COPY_OP, addresses, ints, List[Float64]())
        _ = src  # read through its address above
        _ = dst
        return
    _blocks_copy(src, src_state, dst, dst_state)


def meta_walk_copy_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE WALK'S LATE-BOUND ENTRY (lane w49-compile-fix; module note): `meta_walk_copy` of the plans at addresses 0
    (src) and 1 (dst) and the states at ints 0 (src) and 1 (dst). Its address is taken ONLY by the state table's mint
    (core/member_state_ops.mojo `member_state_mint_made`), never inside the walk's own call closure."""
    try:
        if operation != META_WALK_COPY_OP or na < 2 or np < 2:
            raise Error("member ABI: the fitted copy of a state that holds states takes two plans and two states")
        var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var ints = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var src = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[0])
        var dst = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[1])
        meta_walk_copy(src[], ints[0], dst[], ints[1])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def _blocks_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """The block-by-block copy of a state that owns no states (`meta_fitted_copy`'s body before lane w49-compile-fix,
    unchanged): every block exported by index and imported by its name (COPIED in: flags 0, no MEMBER_REFS_LENT), the
    last with MEMBER_IMPORT_DONE and the fit's class count (`src.classes`); a derived publication block an IMPORT
    refuses is passed over (module note)."""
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
        into.x = MemberMatrix(view.data, view.rows, view.cols, view.dtype)
        try:
            _ = member_call(dst.member, MEMBER_OP_IMPORT, into)
        except error:
            if last or not _derived(out.block):
                raise error^
            # a derived publication block this member's IMPORT does not take (module note): passed over

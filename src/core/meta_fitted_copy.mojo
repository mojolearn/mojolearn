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
put that address inside its own instantiation. `meta_fitted_copy_late` (core/meta_fitted_copy_late.mojo since lane
w755a, a module that imports no archive) is the copy a member body calls: a state that
owns states goes through `meta_walk_copy_v1` by the late-bound slot (core/member_late_entry.mojo,
META_WALK_COPY_LATE_KEY), whose address only the state table's mint takes (core/member_state_ops.mojo
`member_state_mint_made`, above every member: no member body, resolver or walk reaches it). Every state whose copy
reaches this branch is a minted C handle of a family that owns states, so its mint published the entry first.
`meta_fitted_copy` (the direct call) stays for the callers no member body reaches (`meta_fitted_clone` through the door,
Parallel's twin, whose member entry is itself late-bound).
"""
from core.abi.abi_core import MemberPlan
# lane w39-owners (2026-12-12): a state that OWNS states (a META, a held family) is copied by the model file's walk
from core.member_meta_archive import meta_walk_copy
# lane w755a: which states own states, the block-by-block copy and the late-bound entry's words (a leaf: no archive)
from core.meta_fitted_copy_late import meta_holds_states, _blocks_copy, META_WALK_COPY_OP
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report


# ------------------------------------------------------------ the walk and the clone (ONE body: every handle attribute)


def meta_fitted_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """THE FITTED STATE COPIED (the save / restore walk of capi/mojolearn_core.h `mojolearn_member_export` /
    `_import`, in core; lane E1c's `_copy_fitted`, moved here as the one body): every block of `src_state` exported by
    index and imported by its name into `dst_state` (`_blocks_copy`). Once per clone; one copy of the fitted blocks.

    A state that OWNS states (core/meta_fitted_copy_late.mojo `meta_holds_states`: a META's META_BLOCK_NESTED, a held
    family's MEMBER_BLOCK_HELD) is copied by `meta_walk_copy` (lane w39-owners): its nested states are made again in
    `dst_state` from their own walks, so each has ONE owner. Was: this walk imported the source's nested handle words
    into `dst_state` as they were, so both states owned the same nested states (a Bagging's estimators_ set with a
    fitted Pipeline, then the caller's handle freed; a ParallelPredictor's twin of a conformal class freed after a
    call): a double free, or a read of freed words. One family compare per copy. NEVER called from a member body
    (module note: `meta_fitted_copy_late` is that copy)."""
    if meta_holds_states(src.family):
        meta_walk_copy(src, src_state, dst, dst_state)
        return
    _ = _blocks_copy(src, src_state, dst, dst_state)  # (lane w1027: it answers its block count, read by a hand-over)


def meta_walk_copy_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE WALK'S LATE-BOUND ENTRY (lane w49-compile-fix; module note): `meta_walk_copy` of the plans at addresses 0
    (src) and 1 (dst) and the states at ints 0 (src) and 1 (dst). Its address is taken ONLY by the state table's mint
    (core/member_state_ops.mojo `member_state_mint_made`), never inside the walk's own call closure."""
    try:
        if operation != META_WALK_COPY_OP or na < 2 or np < 2:
            raise Error("mojolearn: internal error (please report it): the fitted copy of a state that holds states takes two plans and two states")
        var addresses = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var ints = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var src = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[unsafe_offset=0])
        var dst = MutPointer[MemberPlan, MutUntrackedOrigin](unsafe_from_address=addresses[unsafe_offset=1])
        meta_walk_copy(src[], ints[unsafe_offset=0], dst[], ints[unsafe_offset=1])
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

# SPDX-License-Identifier: Apache-2.0
"""THE FITTED STATE COPIED BETWEEN TWO MEMBER STATES (lane untangle2-meta, 2026-12-09: SPLIT out of
ensemble/meta_admit_result.mojo with its statements unchanged). Every block of one state exported by index through the
member ABI and imported by its name into another: model-free (it calls `member_call` on the two plans it is given and
reads nothing of any family), so the two families that copy a fitted state name it here: Ensemble's clones
(ensemble/meta_admit_result.mojo `meta_fitted_clone`, which imports it back) and Parallel's twin
(parallel/parallel_drive.mojo). Module note of the walk and its publication blocks: ensemble/meta_admit_result.mojo.

SECOND BINARY: compiled into each unit that calls it in a split build; no state (two plans and two state handles in,
member calls out), so two copies are the same function. Cost unchanged: once per clone / twin fill, one walk of the
nested state's blocks.
"""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES,
)


# ------------------------------------------------------------ the walk and the clone (ONE body: every handle attribute)


def _derived(block: Int) -> Bool:
    """A shared PUBLICATION block name a member derives from what it imports (module note)."""
    return block == MEMBER_BLOCK_COEF or block == MEMBER_BLOCK_INTERCEPT or block == MEMBER_BLOCK_FEATURE_IMPORTANCES


def meta_fitted_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """THE FITTED STATE COPIED (the save / restore walk of capi/mojolearn_core.h `mojolearn_member_export` /
    `_import`, in core; lane E1c's `_copy_fitted`, moved here as the one body): every block of `src_state` exported by
    index and imported by its name into `dst_state` (COPIED in: flags 0, no MEMBER_REFS_LENT), the last with
    MEMBER_IMPORT_DONE and the fit's class count (`src.classes`); a derived publication block an IMPORT refuses is
    passed over (module note). Once per clone; one copy of the fitted blocks."""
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

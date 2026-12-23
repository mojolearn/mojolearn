# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FREE OF A STATE WITH THE STATES IT OWNS, WHOLE (lane w773). The state table's own walk
(core/member_state_table.mojo `_let_go`) frees a held state whose last holder went by its member's FREE and its slot. A
nested meta-estimator also has a plan store entry, which only the META code releases, and a state of another library is
freed by that library; the table can import neither. Since a loaded estimator owns its nested estimators at every depth
(core/member_meta_archive.mojo `_construct`), the owners of a free call these instead of `member_state_release` and
`member_state_unhold`. Iterative (a work list): no recursion. No plain state pays more than one length test."""
from core.column_forward import column_forward_free, column_forward_owned
from core.member_abi import MemberCall, member_call, MEMBER_OP_FREE
from core.member_state_table import (
    member_state_find, member_state_find_held, member_state_hold_held, member_state_release, _unhold_step,
    MEMBER_STATE_LIBRARY,
)
from core.seam_meta import seam_meta_admit_release


def _held_with(handle: Int) -> List[Int]:
    """The states `handle` holds, each held once more by the caller, who lets them go after `handle`'s release
    (`member_state_let_go`): the release then frees none of them itself. Empty, with no allocation, for a state that
    holds none. Never raises."""
    var taken = List[Int]()
    try:
        var entry = member_state_find_held(handle)
        for k in range(len(entry[].held)):  # small-loop(the states one state holds: a few)
            if member_state_hold_held(entry[].held[k]):
                taken.append(entry[].held[k])
    except:
        pass
    return taken^


def member_state_let_go(var work: List[Int]):
    """One holder of each handle of `work` lets go; a state whose last holder went and whose free was asked is freed
    whole: in its library when that is another one this library forwards to, else its member's FREE, its plan store
    entry (a meta-estimator's; one compare for any other family) and its slot, and the states it held follow. Never
    raises."""
    while len(work) > 0:  # small-loop(the states let go, and those they held)
        var handle = work.pop()
        var step = _unhold_step(handle)
        if not step.free_now:
            continue
        try:
            var entry = member_state_find_held(handle)
            var library = entry[].library
            if entry[].live and column_forward_owned(library):
                column_forward_free(library, entry[].family, handle)
                continue
            var call = MemberCall(step.plan.route, step.state)
            try:
                _ = member_call(step.plan.member, MEMBER_OP_FREE, call)
            except:
                pass  # a held state's refusal has no caller to reach
            if library == MEMBER_STATE_LIBRARY:
                seam_meta_admit_release(step.plan)
        except:
            pass
        var held = _held_with(handle)
        member_state_release(handle)
        for k in range(len(held)):  # small-loop(the states one state held)
            work.append(held[k])


def member_state_drop(handle: Int):
    """`member_state_release` of a state whose member FREE ran, with the states it owns freed whole. Once per free.
    Never raises."""
    var held = _held_with(handle)
    member_state_release(handle)
    member_state_let_go(held^)


def member_state_free_made(handle: Int):
    """A minted state no other state holds (one a load or a remake made) freed: in its library when another one made it,
    else its member's FREE, its plan store entry, its slot and the states it owns. Never raises."""
    try:
        var entry = member_state_find(handle)
        if entry[].library != MEMBER_STATE_LIBRARY:
            column_forward_free(entry[].library, entry[].family, handle)
            return
        var plan = entry[].plan.copy()
        var call = MemberCall(plan.route, entry[].state)
        try:
            _ = member_call(plan.member, MEMBER_OP_FREE, call)
        except:
            pass
        seam_meta_admit_release(plan)
        member_state_drop(handle)
    except:
        pass

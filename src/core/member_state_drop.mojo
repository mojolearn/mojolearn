# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FREE OF A STATE WITH THE STATES IT OWNS, WHOLE (lane w773). The state table's own walk
(core/member_state_table.mojo `_let_go`) frees a held state whose last holder went by its member's FREE and its slot. A
nested meta-estimator also has a plan store entry, which only the META code releases, and a state of another library is
freed by that library; the table can import neither. Since a loaded estimator owns its nested estimators at every depth
(core/member_meta_archive.mojo `_construct`), the owners of a free call these instead of `member_state_release` and
`member_state_unhold`. Iterative (a work list): no recursion. No plain state pays more than one length test.

THE HAND-OFF OF A MADE STATE (lane w904; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): an estimator that makes another one
inside a call mints it, hands its handle on, and frees it when it was read. The files that do so wrote those steps for
themselves, and the copies differed in what a free left behind (a META's plan store entry, the states a state owns). ONE
BODY each:

  member_state_mint_or_free    a made state into the table: its handle; a refused mint (the table is full) frees it whole
  member_state_unmade          a made state that is not handed out (a refusal between its NEW and its mint)
  member_state_free_made       a minted state no other state holds

CARE: once per state made and once per state freed; a state that owns nothing pays the calls its copies made, one library
compare and one length test. State: none."""
from core.column_forward import column_forward_free, column_forward_owned
from core.abi.abi_core import MemberCall, MemberPlan, member_call, MEMBER_OP_FREE
from core.member_schema_state import MemberSchemaRecord
from core.member_state_entry import MemberStatePtr
from core.member_state_table import (
    member_state_find, member_state_find_held, member_state_hold_held, member_state_mint, member_state_release,
    _unhold_step, MEMBER_STATE_LIBRARY,
)
from core.seam_meta import seam_meta_admit_release


@always_inline
def _held_of(entry: MemberStatePtr) -> List[Int]:
    """The states the state at `entry` holds, each held once more by the caller, who lets them go after its release
    (`member_state_let_go`): the release then frees none of them itself. Empty, with no allocation, for a state that
    holds none. Never raises."""
    var taken = List[Int]()
    for k in range(len(entry[].held)):  # small-loop(the states one state holds: a few)
        if member_state_hold_held(entry[].held[k]):
            taken.append(entry[].held[k])
    return taken^


def _held_with(handle: Int) -> List[Int]:
    """`_held_of` the state `handle`, live or waiting for its last holder. Never raises."""
    try:
        return _held_of(member_state_find_held(handle))
    except:
        return List[Int]()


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


@always_inline
def member_state_unmade(plan: MemberPlan, state: Int):
    """The member state `state` on `plan`, made and not handed out: its member's FREE, then its plan store entry (a
    meta-estimator's; one compare for any other family). The caller raises its own refusal. Never raises."""
    var call = MemberCall(plan.route, state)
    try:
        _ = member_call(plan.member, MEMBER_OP_FREE, call)
    except:
        pass
    seam_meta_admit_release(plan)


@always_inline
def member_state_mint_or_free(plan: MemberPlan, state: Int, var record: MemberSchemaRecord) raises -> Int:
    """The made state `state` on `plan`, with its `record`, minted into the state table: its handle, which the caller
    owns (`member_state_free_made` frees it). The table's refusal frees the state whole and is raised. Once per state
    made. A state the C caller receives is minted by core/member_state_ops.mojo `member_state_mint_made`, which also
    holds what its named values name."""
    try:
        return member_state_mint(plan.copy(), state, record^)
    except error:
        member_state_unmade(plan, state)
        raise error^


@always_inline
def member_state_free_made(handle: Int):
    """A minted state no other state holds (one a load, a remake or another estimator's call made) freed: in its library
    when another one made it, else its member's FREE, its plan store entry, its slot and the states it owns. Nothing for
    0. Never raises. The entry is found once and read in place: a slot's words do not move, and it is released last."""
    if handle <= 0:
        return
    try:
        var entry = member_state_find(handle)
        if entry[].library != MEMBER_STATE_LIBRARY:
            column_forward_free(entry[].library, entry[].family, handle)
            return
        member_state_unmade(entry[].plan, entry[].state)
        var held = _held_of(entry)
        member_state_release(handle)
        if len(held) > 0:  # (a state that owns none: no call)
            member_state_let_go(held^)
    except:
        pass

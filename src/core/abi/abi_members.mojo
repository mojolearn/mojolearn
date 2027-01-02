# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEVERAL MEMBERS FITTED BY ONE OPERATION: the fits of independent members of one kind (the folds of an estimator, the
candidates of a grid, the members of an ensemble of clones) asked of their family together, so that on a GPU their
launches sit in one queue and what they share is made once.

INDEPENDENT: each member's answer is a function of its own call alone (its state and hyperparameters, its rows of X, y and
weights, its fit options and seed words). No member reads a word another writes.

THE RULE OF A BATCH: a member's bits are the bits of its lone MEMBER_OP_FIT, on every vendor. A family shares between
members only what is the same words for them (one fold's rows, sums, means and moments for that fold's candidates), never
reorders anything inside a member, and never derives one member's statistic from another's (a fold's Gram is not the
whole set's less a block: another summation order). Which members are asked together, and how many the device's room
lets into one queue, change no word.

THE OPERATION: MEMBER_OP_FIT with MEMBER_FIT_MEMBERS in `call.flags`, sent only to a kind whose capability answer says
MEMBER_READS_MEMBERS in `call.reads` (core/abi/abi_reads.mojo). The carrier call's `state` is the first member's, its `x.data` the
address of a `MemberFitMembers` and `x.rows` the member count; no other view of the carrier is read.

THE MEMBERS ARE WHOLE CALLS. `MemberFitMembers.calls` names one MemberCall a member, built exactly as for its lone fit:
the shared arrays are the words the calls' views share, the row subsets their row indexes (or blocks their caller
gathered), the hyperparameters their states. A family finds the members of one fold by comparing view words.

WHAT A FAMILY ANSWERS, per member, in `status`:
  MEMBERS_FITTED  the state is fitted as its lone fit leaves it (every word of it, its notices too);
  MEMBERS_ALONE   not answered: the caller fits this member by a lone MEMBER_OP_FIT, OF THIS SAME STATE, which is
                  unfitted: whatever the family began in it, a lone fit of it starts as from a new one (each word a fit
                  reads is set by that fit). A family says this of every member whose rows it was refused for want of room
                  (its lone fit has the device to itself), and of every member outside the forms it fits together (another solver, weights, a fit output, a factor it
                  does not trust), so a caller knows nothing of a family's limits;
  MEMBERS_FAILED  the member's own refusal, its words in `errors`, as its lone fit raises them.
A refusal of the whole operation (raised) leaves every state unfitted: the caller fits each alone.

THE FORMS (the strongest its mathematics allows): what members share made once; every member's launches enqueued side by
side with ONE wait for all their verdict words; an iterative fit's steps for every live member with one wait an
iteration, each member stopping on its own test. A family writes `waits`, the device waits of the whole batch (a
constant, not a multiple of the members), and `queued`, the most members whose launches sat in one queue
(core/device_room.mojo bounds it; the answers do not depend on it).

THE LIFETIME RULE holds member by member as for a lone fit. The caller keeps every call, and every buffer a call names,
until the operation returns.

WHO ASKS: core/member_set_run.mojo, for the worker members of a set of more than one on a GPU route. The host column fits
its members across the host's cores and is never asked.

THE SCORES (lane w1443): MEMBER_OP_SCORE with the same flag and the same request, sent only to a kind whose capability
answer says MEMBER_READS_SCORE_MEMBERS: the own scores of several fitted members, each `value` written into its member's
own call, its bits its lone MEMBER_OP_SCORE's. MEMBERS_FITTED says it is there; MEMBERS_ALONE and MEMBERS_FAILED as above
(no state is changed by a score). Members that read the same rows share them, and one wait. WHO ASKS:
model_selection/msel_search_run.mojo, for a wave's scores under scoring=None.

THE PREDICTIONS (lane w1448): MEMBER_OP_PREDICT with the same flag and the same request, sent only to a kind whose
capability answer says MEMBER_READS_PREDICT_MEMBERS: the predictions of several fitted members, each written into its
member's own call's `dst` (host words, or a hand-off slot where the kind leaves a prediction in one), its bits its lone
MEMBER_OP_PREDICT's. The statuses read as the scores'. WHO ASKS: model_selection/msel_search_run.mojo, for the predictions
a wave's scorers read of regressors.

A topic file: it imports the frozen file and no topic. State: none."""
from core.abi.abi_core import MEMBER_OP_FIT, MemberCall,MemberMatrix, MemberRef, member_call
from core.device_route import DeviceRoute
from core.member_dtypes import MEMBER_I64

#: `call.flags` of MEMBER_OP_FIT (the module note): the call is THE OPERATION of several members; `call.x.data` is the
#: address of the caller's `MemberFitMembers`, `call.x.rows` their count. Only a kind that says MEMBER_READS_MEMBERS is
#: sent it; 0 (the default, every other call): a lone fit. 2^60 (core/abi/abi_sparse.mojo THE FIT FLAG TABLE: the next
#: free after MEMBER_X_NONFINITE; the capability word's 2^60, MEMBER_FIT_WRITES_CSR, is another word)
comptime MEMBER_FIT_MEMBERS = 1152921504606846976
# (`call.reads`' word for it, MEMBER_READS_MEMBERS, is defined with the other rows of that word: core/abi/abi_reads.mojo,
# bit 19. Its users import it from there.)

#: `MemberFitMembers.status` words (the module note)
comptime MEMBERS_ALONE = Int32(0)
comptime MEMBERS_FITTED = Int32(1)
comptime MEMBERS_FAILED = Int32(2)

comptime _CallAt = MutPointer[MemberCall, MutUntrackedOrigin]


struct MemberFitMembers(Movable):
    """The request of THE OPERATION (the module note). Plain words; the caller owns every addressed buffer until the
    operation returns."""
    # the address of `count` Int words: each the address of one member's own MemberCall
    var calls: Int
    var count: Int
    # the address of `count` Int32 words (MEMBERS_*), MEMBERS_ALONE from the caller
    var status: Int
    # the address of `count` String, empty from the caller
    var errors: Int
    # written by the family: the device waits of the whole batch, and the most members in one queue
    var waits: Int
    var queued: Int

    def __init__(out self, calls: Int, count: Int, status: Int, errors: Int):
        self.calls = calls
        self.count = count
        self.status = status
        self.errors = errors
        self.waits = 0
        self.queued = 0


comptime MembersAt = MutPointer[MemberFitMembers, MutUntrackedOrigin]


def member_fit_members(member: MemberRef, route: DeviceRoute, first: Int, mut request: MemberFitMembers) raises:
    """THE OPERATION, asked of the family behind `member` on `route`: `first` the first member's state. One member call,
    whatever the count; the carrier lives on this frame. Raises the family's refusal of the whole operation."""
    var carrier = MemberCall(route, first)
    carrier.flags = MEMBER_FIT_MEMBERS
    carrier.x = MemberMatrix(Int(MutPointer(to=request)), request.count, 1, MEMBER_I64)
    _ = member_call(member, MEMBER_OP_FIT, carrier)


def member_ask_members(member: MemberRef, route: DeviceRoute, first: Int, operation: Int, mut request: MemberFitMembers) raises:
    """THE SCORES (`operation` MEMBER_OP_SCORE) or THE PREDICTIONS (MEMBER_OP_PREDICT), asked as `member_fit_members` asks the
    fits."""
    var carrier = MemberCall(route, first)
    carrier.flags = MEMBER_FIT_MEMBERS
    carrier.x = MemberMatrix(Int(MutPointer(to=request)), request.count, 1, MEMBER_I64)
    _ = member_call(member, operation, carrier)


@always_inline
def member_members_of(call: _CallAt) -> MembersAt:
    """PROVIDER side: the request a carrier call names (its flag tested by the caller of this)."""
    return MembersAt(unsafe_from_address=call[].x.data)


@always_inline
def member_members_call(request: MembersAt, i: Int) -> _CallAt:
    """PROVIDER side: member `i`'s own call."""
    return _CallAt(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=request[].calls)[unsafe_offset=i])


@always_inline
def member_members_answer(request: MembersAt, i: Int, status: Int32):
    """PROVIDER side: member `i`'s status word."""
    MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=request[].status)[unsafe_offset=i] = status


def member_members_refuse(request: MembersAt, i: Int, var words: String):
    """PROVIDER side: member `i` failed with `words`, its lone fit's refusal."""
    MutPointer[String, MutUntrackedOrigin](unsafe_from_address=request[].errors)[unsafe_offset=i] = words^
    member_members_answer(request, i, MEMBERS_FAILED)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MEMBER_FIT_MEMBERS OF THE QUASI-NEWTON ENTRY'S FAMILIES (core/abi/abi_members.mojo): LogisticRegression
(glm/logistic_member.mojo), LinearSVC and LinearSVR (glm/linear_svm_member.mojo), QNRegressor (glm/qn_regressor_member.mojo).
The fits of several members by ONE request of the entry (QN_NATIVE_FIT_MEMBERS, glm/impl/qn/qn_members.mojo: rounds of
every live member's launches, one wait a round, each member stopping on its own test), each member's words its lone fit's.
Lane w1431 wrote it for LogisticRegression; lane w1448 made it the families' one body. What a family says of its own
members is a `QnGathered`.

WHICH MEMBERS: the family's `shape`. Every other is left MEMBERS_ALONE, untouched, for its lone fit.
THE FOLD GROUPS: members whose calls name the same rows, targets and weights (the family's `alike`). A group's rows are made
ready ONCE on its first member's call, by the statements the entry runs for its form (a hand-off X entered,
core/io/io_enter.mojo; the row index's rows taken on the device and the targets and weights through the index on the host, a
family's `_fold_op`; host rows as they are), and every member of the group is then made ready by the family's `_fit` ITSELF
over those views (`make`: every statement of a lone fit up to its requests, which are kept and not run). So a member's
requests are the lone fit's own, word for word, and the entry reads the group's rows, targets and weights once, from its
first ready member's.
WHAT A MEMBER IS ANSWERED: FITTED, its state as its lone fit leaves it (`done`); ALONE, where making it or its group's rows
ready refused (its lone fit refuses in its own words, or fits with the device to itself), where the entry did not serve the
request or said so of one of the member's machines; FAILED where a fold's slot was not freed.
THE ROOM: the groups whose rows are taken on the device go in runs that the device holds (`_members_run`;
core/session_room.mojo), each run's slots freed before the next.

Cost: one request a run; per group one take or one entering; per member the lone fit's own preparation, a few store lookups
and the words of its state. State: none."""
from core.abi.abi_core import MemberCall, MemberMatrix
from core.abi.abi_members import (
    MEMBERS_FITTED, member_members_answer, member_members_call, member_members_of, member_members_refuse,
)
from core.device_route import DEVICE_GPU, DeviceRoute
from core.io.io_core import member_is_handoff
from core.io.io_enter import MemberHandoffSaved, member_handoff_enter
from core.member_fold_x import MemberFoldX, member_fold_take_view, member_fold_x_close, member_fold_x_open
from core.member_refusals import member_weight_rows
from core.session_room import session_room  # how many folds' rows one request holds on the device
from glm.logistic_native_api import QnNativeDriver
from glm.qn_members_types import QN_MEMBER_FITTED, QnMembers

comptime QnCallP = MutPointer[MemberCall, MutUntrackedOrigin]

#: How a member's call names its rows (`qn_rows_shape`), by the entry's three forms: X in a hand-off slot; the whole host X
#: and a row index; host rows as they are
comptime QN_HANDED = 0
comptime QN_INDEXED = 1
comptime QN_WHOLE = 2


trait QnGathered(Defaultable & Movable & Deinitable):
    """One member's fit made ready and not run: its requests and everything their addresses name, kept until the request of
    several members returned. What a family answers of its members beside it."""

    @staticmethod
    def name() -> String:
        """The estimator's name, in the refusals of the rows."""
        ...

    @staticmethod
    def entry_tests() -> Bool:
        """Whether the family's entries test a hand-off X themselves (core/io/io_enter.mojo `member_handoff_enter`)."""
        ...

    @staticmethod
    def shape(call: QnCallP) -> Int:
        """Whether the request fits this member, and by which form (QN_HANDED, ...): -1 leaves it to its lone fit."""
        ...

    @staticmethod
    def alike(a: QnCallP, b: QnCallP) raises -> Bool:
        """Two members' fits read the same rows, targets and sample weights. Both have a `shape`: it raises for no such."""
        ...

    @staticmethod
    def make(call: QnCallP, kept: Int) raises:
        """The family's `_fit` up to its requests, left in the `QnGathered` at the address `kept`."""
        ...

    def made(self) -> Bool:
        """Whether `make` came to its end."""
        ...

    def give_back(mut self, call: QnCallP):
        """The member is left to its lone fit: its state as that fit has to find it."""
        ...

    def ask(self, mut qn: QnMembers, group: Bool):
        """Its requests, behind the others of `qn`; `group`: a new fold group first, of this member's rows."""
        ...

    def done(mut self, call: QnCallP, qn: QnMembers, first: Int) raises:
        """Every request of it, from number `first` on, is fitted: its state as its lone fit leaves it."""
        ...


def qn_rows_shape(call: QnCallP) -> Int:
    """How a GPU member's dense rows are named (QN_*), or -1: a fit output, a column index, the CPU. No word is changed."""
    if call[].fit_output != 0 or call[].column_index.rows > 0 or call[].route.device != DEVICE_GPU:
        return -1
    if member_is_handoff(call[].x):
        return QN_HANDED if call[].row_index.rows == 0 else -1
    if call[].row_index.rows > 0:
        return QN_INDEXED
    return QN_WHOLE


@always_inline
def qn_view_same(a: MemberMatrix, b: MemberMatrix) -> Bool:
    """Two views name the same words in the same layout."""
    return (a.data == b.data and a.rows == b.rows and a.cols == b.cols and a.stride == b.stride and a.offset == b.offset
        and a.dtype == b.dtype and a.home == b.home)


def qn_calls_same(a: QnCallP, b: QnCallP) -> Bool:
    """Two members' calls name the same rows, targets and sample weights by the same words, with the same flags and classes
    (one fold's candidates). Two dozen compares."""
    return (qn_view_same(a[].x, b[].x) and qn_view_same(a[].row_index, b[].row_index) and qn_view_same(a[].y, b[].y)
        and qn_view_same(a[].weights, b[].weights) and a[].scope == b[].scope and a[].flags == b[].flags
        and a[].classes == b[].classes and qn_view_same(a[].y_given, b[].y_given))


def qn_words_same(a: List[Float64], b: List[Float64], first: Int) -> Bool:
    """Two members' parameter words are the same from `first` on (a class-weight tail: a word a class)."""
    if len(a) != len(b):
        return False
    for i in range(first, len(a)):  # small-loop(the class-weight tail)
        if a[i] != b[i]:
            return False
    return True


@no_inline
def _request(route: DeviceRoute, mut qn: QnMembers) raises -> Int:
    """QN_NATIVE_FIT_MEMBERS of the route's entry. Out of line, so that `qn` is real memory across the entry's call: the
    entry writes its status and iteration words, `waits` and `queued` through the address."""
    return QnNativeDriver(route.entry.call).fit_members(Int(MutPointer(to=qn)))


def qn_fit_members[G: QnGathered](carrier: QnCallP) raises:
    """The fits of the members the carrier call names (the module note). Never refuses the whole request."""
    var request = member_members_of(carrier)
    var count = request[].count
    # 1. the members the request fits, and their fold groups
    var group_of = List[Int](length=count, fill=-1)
    var shapes = List[Int](length=count, fill=-1)
    var leads = List[Int]()  # per group: its first member
    for i in range(count):  # driver-loop: over the members (which the request fits, and whose rows they share)
        var call = member_members_call(request, i)
        var shape = G.shape(call)
        if shape < 0:
            continue
        shapes[i] = shape
        var group = -1
        for k in range(len(leads)):  # driver-loop: over the groups so far (a set's folds)
            if G.alike(member_members_call(request, leads[k]), call):
                group = k
                break
        if group < 0:
            leads.append(i)
            group = len(leads) - 1
        group_of[i] = group
    var groups = len(leads)
    if groups == 0:
        return
    # 2. how many groups a run takes (THE ROOM): all of them where none is taken on the device here. The whole X the
    # rows are taken from lies there too: no more than two folds' rows, of two folds or more (glm/linear_member.mojo)
    var item = 0
    for k in range(groups):  # driver-loop: over the fold groups (the bytes their rows take)
        var lead = member_members_call(request, leads[k])
        if shapes[leads[k]] == QN_INDEXED:
            item = max(item, 4 * lead[].row_index.rows * lead[].x.cols)
    var per = groups
    if item > 0:
        per = max(session_room(groups + 2, item) - 2, 1)
    var from_group = 0
    while from_group < groups:  # driver-loop: over the runs of fold groups that the device's room holds
        var to_group = min(groups, from_group + per)
        _members_run[G](carrier, from_group, to_group, leads, group_of, shapes)
        from_group = to_group


def _members_run[G: QnGathered](carrier: QnCallP, from_group: Int, to_group: Int, leads: List[Int], group_of: List[Int],
                                shapes: List[Int]) raises:
    """One run of `qn_fit_members`: the fold groups from_group .. to_group - 1, their rows made ready, their members made
    ready by the family's `_fit`, ONE request of the entry, their members' answers, their rows given back. `leads`: per
    group its first member; per member `group_of` (-1: none) and `shapes` (QN_*)."""
    var request = member_members_of(carrier)
    var count = request[].count
    var groups = to_group - from_group
    var refusals = List[String](length=groups, fill=String(""))
    var ready = List[Bool](length=groups, fill=False)
    var folds = List[MemberFoldX]()
    var taken_y = List[List[Int64]]()  # per group: its targets through the index (8 bytes a row: every dtype)
    var taken_w = List[List[Float32]]()
    var saved = List[MemberHandoffSaved]()
    var entered = List[Bool](length=groups, fill=False)
    # per group: its first member's views as the caller made them (that call holds the group's views to the run's end)
    var xs0 = List[MemberMatrix]()
    var ys0 = List[MemberMatrix]()
    var ws0 = List[MemberMatrix]()
    var indexes0 = List[MemberMatrix]()
    var gathered = List[G](capacity=count)  # per member asked to be made ready: its requests, what they name
    var order = List[Int](capacity=count)  # the request's members, by their numbers in the caller's
    var order_at = List[Int](capacity=count)  # by their places in `gathered`
    var order_first = List[Int](capacity=count)  # and by the numbers of their first requests in `qn`
    var qn = QnMembers()
    var takes = 0
    for k in range(groups):  # driver-loop: over the run's fold groups (their rows, once each; then their members)
        var first = leads[from_group + k]
        var lead = member_members_call(request, first)
        var fold = MemberFoldX()
        var host_y = List[Int64]()
        var host_w = List[Float32]()
        var x0 = lead[].x
        var y0 = lead[].y
        var w0 = lead[].weights
        var index0 = lead[].row_index
        var keep = MemberHandoffSaved(x0, lead[].flags)
        try:
            if shapes[first] == QN_HANDED:
                keep = member_handoff_enter(lead, G.name(), G.entry_tests())
                entered[k] = True
            elif shapes[first] == QN_INDEXED:
                # a family's `_fold_op`: the fold's rows on the device, the targets and the weights through the index
                member_fold_x_open(lead, fold, G.name())
                takes += 1
                lead[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
                if y0.rows > 0:
                    if y0.rows != x0.rows or y0.cols != 1 or y0.home != 0 or y0.offset != 0 or y0.stride != y0.cols:
                        raise Error("ValueError: X and y have different numbers of rows")
                    host_y = List[Int64](length=fold.rows, fill=0)
                    member_fold_take_view(y0, fold.index, fold.rows, Int(host_y.unsafe_ptr()))
                    lead[].y = MemberMatrix(Int(host_y.unsafe_ptr()), fold.rows, 1, y0.dtype)
                if w0.rows > 0:
                    member_weight_rows(w0, x0.rows, G.name())
                    host_w = List[Float32](length=fold.rows, fill=0.0)
                    member_fold_take_view(w0, fold.index, fold.rows, Int(host_w.unsafe_ptr()))
                    lead[].weights = MemberMatrix(Int(host_w.unsafe_ptr()), fold.rows, 1)
                lead[].row_index = MemberMatrix()
            ready[k] = True
        except:
            pass  # (MEMBERS_ALONE: the group's members' lone fits say what is refused, or fit with the device to themselves)
        # the group's views, as its first member's call holds them now; each member is made ready over them
        var gx = lead[].x
        var gy = lead[].y
        var gw = lead[].weights
        var gflags = lead[].flags
        var begun = False  # a ready member has named the group's rows to the entry
        if ready[k]:
            for i in range(first, count):  # driver-loop: over the members (this group's, in the caller's order)
                if group_of[i] != from_group + k:
                    continue
                var call = member_members_call(request, i)
                var cx = call[].x
                var cy = call[].y
                var cw = call[].weights
                var cindex = call[].row_index
                var cflags = call[].flags
                call[].x = gx
                call[].y = gy
                call[].weights = gw
                call[].row_index = MemberMatrix()
                call[].flags = gflags
                gathered.append(G())
                var j = len(gathered) - 1
                var made = False
                try:
                    G.make(call, Int(Pointer(to=gathered[j])))
                    made = gathered[j].made()
                except:
                    pass  # (MEMBERS_ALONE: its lone fit raises its own words)
                if not made:
                    gathered[j].give_back(call)
                if i != first:
                    # (the first member's call holds the group's views to the end of the run)
                    call[].x = cx
                    call[].y = cy
                    call[].weights = cw
                    call[].row_index = cindex
                    call[].flags = cflags
                if not made:
                    continue  # (its place in `gathered` stays, unread)
                order.append(i)
                order_at.append(j)
                order_first.append(len(qn.requests))
                gathered[j].ask(qn, not begun)
                begun = True
        folds.append(fold^)
        taken_y.append(host_y^)
        taken_w.append(host_w^)
        saved.append(keep)
        xs0.append(x0)
        ys0.append(y0)
        ws0.append(w0)
        indexes0.append(index0)
    # ONE request of the entry: every group and member of the run in its rounds
    var served = 1
    if len(order) > 0:
        try:
            served = _request(carrier[].route, qn)
        except:
            served = 1  # (each member's lone fit says what the entry refused)
    # the members' states, as the family's `_fit` keeps a result
    for r in range(len(order)):  # driver-loop: over the request's members (their fitted states)
        var i = order[r]
        var call = member_members_call(request, i)
        var end = order_first[r + 1] if r + 1 < len(order) else len(qn.requests)
        var fitted = served == 0
        for m in range(order_first[r], end):  # small-loop(a member's requests: one, or one a class)
            fitted = fitted and qn.status[m] == QN_MEMBER_FITTED
        if not fitted:
            gathered[order_at[r]].give_back(call)
            continue  # MEMBERS_ALONE: its lone fit
        try:
            gathered[order_at[r]].done(call, qn, order_first[r])
            member_members_answer(request, i, MEMBERS_FITTED)
        except error:
            member_members_refuse(request, i, String(error))
    # the groups' rows given back (after the request's waits: its rounds read them)
    for k in range(groups):  # driver-loop: over the run's fold groups (their slots freed, their calls put back)
        var lead = member_members_call(request, leads[from_group + k])
        if entered[k]:
            saved[k].restore(lead)
        else:
            lead[].x = xs0[k]
            lead[].y = ys0[k]
            lead[].weights = ws0[k]
            lead[].row_index = indexes0[k]
        try:
            member_fold_x_close(folds[k])
        except error:
            if ready[k]:
                refusals[k] = "RuntimeError: a " + G.name() + " member's fold slot was not freed: " + String(error)
    for i in range(count):  # driver-loop: over the members (a group's whose slot was not freed, as its lone fit)
        var k = group_of[i] - from_group
        if group_of[i] >= 0 and k >= 0 and k < groups and refusals[k].byte_length() > 0:
            member_members_refuse(request, i, refusals[k].copy())
    request[].waits += qn.waits + takes
    request[].queued = max(request[].queued, qn.queued)
    # read through their addresses by the request above
    _ = len(gathered)
    _ = len(taken_y)
    _ = len(taken_w)
    _ = len(qn.status)

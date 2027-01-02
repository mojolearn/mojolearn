# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QN_NATIVE_FIT_MEMBERS (lane w1431): the request of several quasi-Newton fits in one call of the entry
(glm/logistic_native_api.mojo; core/abi/abi_members.mojo is the members' operation it serves). A leaf: the member that
builds the request (glm/qn_members_run.mojo) and the device column that reads it (glm/impl/qn/qn_members.mojo) import
it, and neither imports the other.

FOLD GROUPS: members that read the same rows, targets and sample weights. A group's X, its targets and its weights are
on the device ONCE for all its members; the finite word of its X is taken once.
A MEMBER is the lone fit's own request (`QnFitRequest`): its coefficients' and info's addresses, its penalties,
tolerances and limits. Its `x`, `y`, `weights` and `status` words are not read (its group's are).
A GROUP OF CLASS CODES (lane w1448, LinearSVC's one-vs-rest machines): its `fold_y` words are int32 class codes, and a
member's targets are 1 where the code is its `target` and 0 elsewhere, made on the device once a class of the group.

WHAT COMES BACK: per member `status` (QN_MEMBER_ALONE: nothing of it was written, its lone fit is owed; QN_MEMBER_FITTED:
its coefficients and info words are written as the lone fit writes them) and `iterations` (the lone fit's return value)."""
from glm.logistic_native_api import QnFitRequest

comptime QN_MEMBER_ALONE = 0
comptime QN_MEMBER_FITTED = 1


struct QnMembers(Movable):
    #: per fold group: THE FOLD X WORD or host address of its rows, of its float32 targets, of its sample weights
    #: (0: none); its rows, columns and classes; its first member and how many follow it
    var fold_x: List[Int]
    var fold_y: List[Int]
    var fold_w: List[Int]
    var fold_rows: List[Int]
    var fold_cols: List[Int]
    var fold_classes: List[Int]
    var fold_first: List[Int]
    var fold_count: List[Int]
    #: whether the group's targets are class codes (A GROUP OF CLASS CODES)
    var fold_coded: List[Bool]
    #: per member, group by group
    var requests: List[QnFitRequest]
    #: the class a member of a group of class codes separates; not read of any other
    var target: List[Int]
    var status: List[Int]
    var iterations: List[Int]
    #: the waits the request took and the most members one queue held
    var waits: Int
    var queued: Int

    def __init__(out self):
        self.fold_x = List[Int]()
        self.fold_y = List[Int]()
        self.fold_w = List[Int]()
        self.fold_rows = List[Int]()
        self.fold_cols = List[Int]()
        self.fold_classes = List[Int]()
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.fold_coded = List[Bool]()
        self.requests = List[QnFitRequest]()
        self.target = List[Int]()
        self.status = List[Int]()
        self.iterations = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, of: QnFitRequest, coded: Bool = False):
        """A new fold group, of the rows, targets and weights the request `of` names; its members follow by `member`."""
        self.fold_x.append(of.x)
        self.fold_y.append(of.y)
        self.fold_w.append(of.weights)
        self.fold_rows.append(of.rows)
        self.fold_cols.append(of.features)
        self.fold_classes.append(of.classes)
        self.fold_first.append(len(self.requests))
        self.fold_count.append(0)
        self.fold_coded.append(coded)

    def member(mut self, var request: QnFitRequest, target: Int = 0):
        """One more member of the last group; `target`: its class, in a group of class codes."""
        self.target.append(target)
        self.requests.append(request^)
        self.status.append(QN_MEMBER_ALONE)
        self.iterations.append(0)
        self.fold_count[len(self.fold_count) - 1] += 1


struct QnCodesMembers(Movable):
    """QN_NATIVE_CODES_MEMBERS (lane w1445): the class codes several fitted models say of ONE set of dense rows. Per model the
    words of its lone query (`QnQueryRequest`): its weight block's host address, its target count (1: the sign; more than 2:
    the row argmax) and its intercept. What comes back: `codes`, rows int64 words a model, model after model; `finite` not 0:
    the rows are refused and no code is to be read."""
    var x: Int
    var rows: Int
    var features: Int
    var coefficients: List[Int]
    var targets: List[Int]
    var intercept: List[Bool]
    var codes: List[Int64]
    var finite: Int
    var waits: Int

    def __init__(out self, x: Int, rows: Int, features: Int):
        self.x = x
        self.rows = rows
        self.features = features
        self.coefficients = List[Int]()
        self.targets = List[Int]()
        self.intercept = List[Bool]()
        self.codes = List[Int64]()
        self.finite = 0
        self.waits = 0

    def model(mut self, coefficients: Int, targets: Int, intercept: Bool):
        self.coefficients.append(coefficients)
        self.targets.append(targets)
        self.intercept.append(intercept)


def qn_codes_members_at(address: Int) -> MutPointer[QnCodesMembers, MutUntrackedOrigin]:
    """The codes' request at the address the entry was handed."""
    return MutPointer[QnCodesMembers, MutUntrackedOrigin](unsafe_from_address=address)


def qn_members_at(address: Int) -> MutPointer[QnMembers, MutUntrackedOrigin]:
    """The request at the address the entry was handed."""
    return MutPointer[QnMembers, MutUntrackedOrigin](unsafe_from_address=address)

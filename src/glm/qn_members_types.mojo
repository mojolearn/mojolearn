# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""QN_NATIVE_FIT_MEMBERS (lane w1431): the request of several quasi-Newton fits in one call of the entry
(glm/logistic_native_api.mojo; core/abi/abi_members.mojo is the members' operation it serves). A leaf: the member that
builds the request (glm/logistic_member.mojo) and the device column that reads it (glm/impl/qn/qn_members.mojo) import
it, and neither imports the other.

FOLD GROUPS: members that read the same rows, targets and sample weights. A group's X, its targets and its weights are
on the device ONCE for all its members; the finite word of its X is taken once.
A MEMBER is the lone fit's own request (`QnFitRequest`): its coefficients' and info's addresses, its penalties,
tolerances and limits. Its `x`, `y`, `weights` and `status` words are not read (its group's are).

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
    #: per member, group by group
    var requests: List[QnFitRequest]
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
        self.requests = List[QnFitRequest]()
        self.status = List[Int]()
        self.iterations = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, x: Int, y: Int, w: Int, rows: Int, cols: Int, classes: Int):
        """A new fold group; its members follow by `member`."""
        self.fold_x.append(x)
        self.fold_y.append(y)
        self.fold_w.append(w)
        self.fold_rows.append(rows)
        self.fold_cols.append(cols)
        self.fold_classes.append(classes)
        self.fold_first.append(len(self.requests))
        self.fold_count.append(0)

    def member(mut self, var request: QnFitRequest):
        """One more member of the last group."""
        self.requests.append(request^)
        self.status.append(QN_MEMBER_ALONE)
        self.iterations.append(0)
        self.fold_count[len(self.fold_count) - 1] += 1


def qn_members_at(address: Int) -> MutPointer[QnMembers, MutUntrackedOrigin]:
    """The request at the address the entry was handed."""
    return MutPointer[QnMembers, MutUntrackedOrigin](unsafe_from_address=address)

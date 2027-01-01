# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XF_FIT_MEMBERS (lane w1443): the request of several tree or forest fits in one call of a forest image's entry
(ensemble/forest_entry.mojo; core/abi/abi_members.mojo is the members' operation it serves). A leaf: the member that
builds the request (ensemble/forest_member_run.mojo) and the device body that reads it (ensemble/forest_members.mojo)
import it, and neither imports the other.

FOLD GROUPS: members that read the same rows and targets. A MEMBER is the lone fit's own request (`ForestFitArgs`). Its
`x`, `y` and `session` words are its group's: read from the group's first member.

WHAT COMES BACK, per member: `status` (FOREST_MEMBER_ALONE: nothing of it is to be read, its lone fit is owed;
FOREST_MEMBER_FITTED: `handles` holds its export handle, which the caller reads and releases as an XF_FIT's)."""
from ensemble.forest_fit_request import ForestFitArgs

comptime FOREST_MEMBER_ALONE = 0
comptime FOREST_MEMBER_FITTED = 1


struct ForestMembers(Movable):
    #: every member is a classifier (int32 codes) or every one a regressor (float32 targets)
    var classifier: Bool
    #: per fold group: its first member, how many follow it, and whether its rows are XF_FIT_ROWS's (`x` int64 row numbers of
    #: the store slot `session`), else `x` is the rows themselves, row-major (host words or a hand-off slot's word)
    var fold_first: List[Int]
    var fold_count: List[Int]
    var fold_rows: List[Bool]
    #: per member, group by group
    var args: List[ForestFitArgs]
    var status: List[Int]
    var handles: List[Int]
    #: the waits the request's rounds took and the most members one queue held
    var waits: Int
    var queued: Int

    def __init__(out self, classifier: Bool):
        self.classifier = classifier
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.fold_rows = List[Bool]()
        self.args = List[ForestFitArgs]()
        self.status = List[Int]()
        self.handles = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, by_rows: Bool):
        """A new fold group; its members follow by `member`."""
        self.fold_first.append(len(self.args))
        self.fold_count.append(0)
        self.fold_rows.append(by_rows)

    def member(mut self, var args: ForestFitArgs):
        """One more member of the last group."""
        self.args.append(args^)
        self.status.append(FOREST_MEMBER_ALONE)
        self.handles.append(0)
        self.fold_count[len(self.fold_count) - 1] += 1


def forest_members_at(address: Int) -> MutPointer[ForestMembers, MutUntrackedOrigin]:
    """The request at the address the entry was handed."""
    return MutPointer[ForestMembers, MutUntrackedOrigin](unsafe_from_address=address)

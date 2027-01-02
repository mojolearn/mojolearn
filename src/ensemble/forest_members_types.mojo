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


struct ForestAnswers(Movable):
    """XF_ANSWER_MEMBERS (lane w1448): what several fitted forests, kept as snapshots on the device, say of ONE set of rows.
    The rows are rows `index` (host int64) of the store slot `store_id`, or (`store_id` -1) the rows at `x`, host words or a
    slot's word. With `truth` (host int32 codes) every model is a classifier and its answer is the count of the rows whose
    code is the true one, in `hits`; without, every model's vote or values are written at its `outs` (host words or a slot's).
    `status`: FOREST_MEMBER_FITTED where the model's answer is there, else its lone request is owed."""
    var store_id: Int
    var index: Int
    var x: Int
    var rows: Int
    var features: Int
    var truth: Int
    #: per model: its snapshot's handle, its leaf width, where its values go, and what comes back
    var handles: List[Int]
    var outputs: List[Int]
    var outs: List[Int]
    var status: List[Int]
    var hits: List[Int]
    var waits: Int
    var queued: Int

    def __init__(out self, store_id: Int, index: Int, x: Int, rows: Int, features: Int, truth: Int):
        self.store_id = store_id
        self.index = index
        self.x = x
        self.rows = rows
        self.features = features
        self.truth = truth
        self.handles = List[Int]()
        self.outputs = List[Int]()
        self.outs = List[Int]()
        self.status = List[Int]()
        self.hits = List[Int]()
        self.waits = 0
        self.queued = 0

    def model(mut self, handle: Int, outputs: Int, dst: Int):
        """One more model; `dst`: where its values go (0: it is scored)."""
        self.handles.append(handle)
        self.outputs.append(outputs)
        self.outs.append(dst)
        self.status.append(FOREST_MEMBER_ALONE)
        self.hits.append(0)


def forest_answers_at(address: Int) -> MutPointer[ForestAnswers, MutUntrackedOrigin]:
    """The answers' request at the address the entry was handed."""
    return MutPointer[ForestAnswers, MutUntrackedOrigin](unsafe_from_address=address)


def forest_members_at(address: Int) -> MutPointer[ForestMembers, MutUntrackedOrigin]:
    """The request at the address the entry was handed."""
    return MutPointer[ForestMembers, MutUntrackedOrigin](unsafe_from_address=address)

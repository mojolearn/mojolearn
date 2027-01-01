# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KMEANS_FIT_MEMBERS (lane w1443): the request of several k-means fits in one call of the KMeans entry
(cluster/kmeans_native_api.mojo; core/abi/abi_members.mojo is the members' operation it serves). A leaf beside that
file: the member that builds the request (cluster/kmeans_member.mojo) and the device body that reads it
(cluster/kmeans_members.mojo) import it, and neither imports the other.

FOLD GROUPS: members that read the same rows and sample weights. What is made of those alone is made ONCE a group.
A MEMBER is the lone fit's own request (`KMeansFitRequest`), word for word; the words that name its rows and weights
are the same for every member of a group, and are read from the group's first member.

WHAT COMES BACK, per member: `status` (KMEANS_MEMBER_ALONE: nothing of it is to be read, its lone fit is owed;
KMEANS_MEMBER_FITTED: its centers and labels are at its request's addresses and its result words in `results`)."""
from cluster.kmeans_native_api import KMeansFitRequest, KMeansFitResult
from core.fit_loop_clock import FitLoop

comptime KMEANS_MEMBER_ALONE = 0
comptime KMEANS_MEMBER_FITTED = 1


struct KMeansMembers(Movable):
    #: per fold group: its first member, and how many follow it
    var fold_first: List[Int]
    var fold_count: List[Int]
    #: per member, group by group
    var requests: List[KMeansFitRequest]
    var status: List[Int]
    var results: List[KMeansFitResult]
    #: the waits the request's rounds took and the most members one queue held
    var waits: Int
    var queued: Int

    def __init__(out self):
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.requests = List[KMeansFitRequest]()
        self.status = List[Int]()
        self.results = List[KMeansFitResult]()
        self.waits = 0
        self.queued = 0

    def fold(mut self):
        """A new fold group; its members follow by `member`."""
        self.fold_first.append(len(self.requests))
        self.fold_count.append(0)

    def member(mut self, var request: KMeansFitRequest):
        """One more member of the last group."""
        self.requests.append(request^)
        self.status.append(KMEANS_MEMBER_ALONE)
        self.results.append(KMeansFitResult(0.0, 0, 0.0, 0.0, 0, 0, FitLoop.empty()))
        self.fold_count[len(self.fold_count) - 1] += 1


def kmeans_members_at(address: Int) -> MutPointer[KMeansMembers, MutUntrackedOrigin]:
    """The request at the address the entry was handed."""
    return MutPointer[KMeansMembers, MutUntrackedOrigin](unsafe_from_address=address)

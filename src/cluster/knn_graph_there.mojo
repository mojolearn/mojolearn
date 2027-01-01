# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""kneighbors_graph'S THREE ARRAYS IN SLOTS (lane w1179): the one body of the CSR graph that NearestNeighbors and the k-NN
estimators (cluster/neighbors_member.mojo `_member_kneighbors_graph`) and LocalOutlierFactor (cluster/xneighbors_member.mojo
`_lof_kneighbors_graph`) answer when the rows they search lie on the device. The member's own search writes its row numbers
and its distances in two slots; the row starts i * k are made beside them, and 'connectivity' writes 1.0 over the distances.
The state holds the graph until its next one: the export gives a caller that keeps answers there a view of each array, and
any other caller host words, read home once.

A graph of k entries a row needs no sort and no scan: entry j of row i lies at i * k + j, as the search left it.

COST: once a graph query, two or three slots and one or two launches, in the place of the arrays' way home and up again.
Nothing for a query of host rows. No device import; no unsafe operation but the addresses the store's read takes."""
from std.memory import ArcPointer
from core.device_route import DeviceRoute
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_I32
from core.io.io_core import member_handoff_read
from neighbors.handed_slot import HandedSlot
from neighbors.neighbors_native_driver import XnDriver

#: the graph as a state holds it: none, or one, which a copy of the state shares (a slot has one owner and is never copied)
comptime KnnGraphKept = List[ArcPointer[KnnGraphThere]]


def knn_graph_kept(var graph: KnnGraphThere) -> KnnGraphKept:
    var kept = KnnGraphKept(capacity=1)
    kept.append(ArcPointer(graph^))
    return kept^


struct KnnGraphThere(Movable):
    """The graph of `rows` queries by k neighbours: `starts` (rows + 1 int32 words), `columns` (rows * k int32 row numbers)
    and `values` (rows * k float32 words), each a slot this value owns."""
    var starts: HandedSlot
    var columns: HandedSlot
    var values: HandedSlot
    var rows: Int
    var k: Int

    def __init__(out self, route: DeviceRoute, rows: Int, k: Int) raises:
        """The three slots of a graph the search is about to fill: its row numbers in `columns`, its distances in
        `values`."""
        var starts = HandedSlot()
        var columns = HandedSlot()
        var values = HandedSlot()
        _ = starts.make(route, 1, rows + 1)
        _ = columns.make(route, 1, rows * k)
        _ = values.make(route, 1, rows * k)
        self.starts = starts^
        self.columns = columns^
        self.values = values^
        self.rows = rows
        self.k = k

    def finish(self, driver: XnDriver, distances: Bool) raises:
        """After the search: the row starts, and without `distances` 1.0 for each entry. One launch each."""
        var a: Array[Int, 1] = [self.starts.word()]
        var p: Array[Int, 2] = [self.rows + 1, self.k]
        var none: Array[Float64, 0] = []
        _ = driver.run("p2m_iota", a, p, none)
        if distances:
            return
        var ones_at: Array[Int, 1] = [self.values.word()]
        var ones_n: Array[Int, 1] = [self.rows * self.k]
        var one: Array[Float64, 1] = [1.0]
        _ = driver.run("p2m_fill", ones_at, ones_n, one)

    def view(self, which: Int) -> MemberMatrix:
        """Array `which` (0 the starts, 1 the columns, 2 the values) as a view of its slot, 1 x its count."""
        if which == 2:
            return self.values.slot.view()
        var m = self.starts.slot.view() if which == 0 else self.columns.slot.view()
        m.dtype = MEMBER_I32
        return m

    def home(self, mut starts: List[Int32], mut columns: List[Int32], mut values: List[Float32]) raises:
        """The three arrays as host words, for a caller that asks for numbers: three counted downloads."""
        var edges = self.rows * self.k
        starts = List[Int32](length=self.rows + 1, fill=Int32(0))
        columns = List[Int32](length=edges, fill=Int32(0))
        values = List[Float32](length=edges, fill=Float32(0.0))
        member_handoff_read(self.starts.slot, Int(starts.unsafe_ptr()))
        member_handoff_read(self.columns.slot, Int(columns.unsafe_ptr()))
        member_handoff_read(self.values.slot, Int(values.unsafe_ptr()))

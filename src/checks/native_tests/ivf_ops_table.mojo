# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The IVF-Flat operations (ivf/ivf_entry_table.mojo), driven by typed
requests (checks/native_tests/ivf_query_run.mojo), on the CPU column.

The suite drives the CPU entry the route rows name (ivf/ops_entry_host_build.mojo
`ivf_ops_host_v1`) with plain words over four rows: the span checks of the
fourteen operations, the life of a prepared index (prepare, search by handle and
by arrays with the same words out, release, a released handle refused), the
build and an exact search of what it built, the operations the CPU refuses,
and extend. Independent fixtures run across the host's cores; the handle
registry is locked.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.native_descriptor_abi import NativeDescriptorCall
from ivf.ivf_entry_table import (
    IVF_OPERATION_COUNT, IVF_OP_BUILD, IVF_OP_BUILD_RESIDENT, IVF_OP_EXTEND,
    IVF_OP_INDEX_EXPORT, IVF_OP_INDEX_PREPARE, IVF_OP_INDEX_RELEASE, IVF_OP_INDEX_SEARCH, IVF_OP_SEARCH,
    IVF_OP_PARTS_ADMIT, IVF_OP_PART_PREPARE, IVF_OP_PARTS_ROOM, IVF_OP_PART_SEARCH, IVF_OP_PARTS_MERGE,
    IVF_OP_PARTS_ROOM_FREE,
    IvfIndexSpans, IvfIndexWords, ivf_ops_check_spans, ivf_parts_room_call,
)
from checks.native_tests.ivf_query_run import (
    IVF_NO_HANDLE, IvfBuildRequest, IvfExtendRequest, IvfSearchRequest, ivf_build_run,
    ivf_export_run, ivf_extend_run, ivf_prepare_run, ivf_release_run, ivf_search_run,
)
from ivf.ops_entry_host_build import ivf_ops_host_v1

comptime IVF_OPS_TABLE_FIXTURES = 5


def _entry() -> NativeDescriptorCall:
    return ivf_ops_host_v1


def _spans_refused(operation: Int, na: Int, np: Int, nf: Int, has_result: Bool) raises -> Bool:
    var words = List[Int](length=16, fill=0)
    var result = 0
    var refused = False
    try:
        ivf_ops_check_spans(operation, Int(words.unsafe_ptr()), na, Int(words.unsafe_ptr()), np, nf,
                            Int(MutPointer(to=result)) if has_result else 0)
    except:
        refused = True
    _ = words^
    return refused


struct TinyIndex(Movable):
    """Four rows in two features, two lists: rows 0 and 1 near (0, 0), rows
    2 and 3 near (10, 10)."""
    var centers: List[Float32]
    var norms: List[Float32]
    var offsets: List[Int32]
    var indices: List[Int32]
    var data: List[Float32]

    def __init__(out self):
        self.centers = List[Float32](length=4, fill=Float32(0.0))
        self.centers[2] = Float32(10.0)
        self.centers[3] = Float32(10.0)
        self.norms = List[Float32](length=2, fill=Float32(0.0))
        self.norms[1] = Float32(200.0)
        self.offsets = List[Int32](length=3, fill=Int32(0))
        self.offsets[1] = Int32(2)
        self.offsets[2] = Int32(4)
        self.indices = List[Int32](length=4, fill=Int32(0))
        self.indices[1] = Int32(1)
        self.indices[2] = Int32(2)
        self.indices[3] = Int32(3)
        self.data = List[Float32](length=8, fill=Float32(0.0))
        self.data[2] = Float32(1.0)
        self.data[4] = Float32(10.0)
        self.data[5] = Float32(10.0)
        self.data[6] = Float32(11.0)
        self.data[7] = Float32(10.0)

    def spans(self) -> IvfIndexSpans:
        return IvfIndexSpans(Int(self.centers.unsafe_ptr()), Int(self.norms.unsafe_ptr()),
                             Int(self.offsets.unsafe_ptr()), Int(self.indices.unsafe_ptr()),
                             Int(self.data.unsafe_ptr()))

    def words(self) -> IvfIndexWords:
        return IvfIndexWords(4, 2, 2, 0)


def _queries() -> List[Float32]:
    var q = List[Float32](length=4, fill=Float32(0.0))
    q[0] = Float32(0.25)
    q[2] = Float32(10.5)
    q[3] = Float32(10.0)
    return q^


def fixture(unit: Int) raises:
    if unit == 0:
        # every operation's layout is accepted; a wrong count, a float span,
        # a null result word and an unknown operation are refused
        require(not _spans_refused(IVF_OP_BUILD, 6, 6, 0, True), "build spans")
        require(not _spans_refused(IVF_OP_BUILD_RESIDENT, 5, 6, 0, True), "resident build spans")
        require(not _spans_refused(IVF_OP_SEARCH, 10, 7, 0, True), "search spans")
        require(not _spans_refused(IVF_OP_INDEX_PREPARE, 5, 4, 0, True), "prepare spans")
        require(not _spans_refused(IVF_OP_INDEX_SEARCH, 5, 8, 0, True), "index search spans")
        require(not _spans_refused(IVF_OP_INDEX_RELEASE, 0, 1, 0, True), "release spans")
        require(not _spans_refused(IVF_OP_INDEX_EXPORT, 1, 2, 0, True), "export spans")
        require(not _spans_refused(IVF_OP_EXTEND, 10, 5, 0, True), "extend spans")
        require(not _spans_refused(IVF_OP_PARTS_ADMIT, 4, 4, 0, True), "parts admission spans")
        require(not _spans_refused(IVF_OP_PART_PREPARE, 5, 7, 0, True), "part spans")
        require(not _spans_refused(IVF_OP_PARTS_ROOM, 0, 3, 0, True), "room spans")
        require(not _spans_refused(IVF_OP_PART_SEARCH, 1, 8, 0, True), "part search spans")
        require(not _spans_refused(IVF_OP_PARTS_MERGE, 3, 2, 0, True), "merge spans")
        require(not _spans_refused(IVF_OP_PARTS_ROOM_FREE, 0, 1, 0, True), "room release spans")
        require(_spans_refused(IVF_OP_SEARCH, 9, 7, 0, True), "search with 9 addresses")
        require(_spans_refused(IVF_OP_INDEX_SEARCH, 5, 7, 0, True), "index search with 7 words")
        require(_spans_refused(IVF_OP_INDEX_RELEASE, 0, 1, 1, True), "a float span")
        require(_spans_refused(IVF_OP_INDEX_RELEASE, 0, 1, 0, False), "a null result word")
        require(_spans_refused(IVF_OPERATION_COUNT, 0, 0, 0, True), "an unknown operation")
        require(_spans_refused(-1, 0, 0, 0, True), "a negative operation")
    elif unit == 1:
        # a prepared index answers as the arrays do; released, it is refused
        var key = _entry()
        var index = TinyIndex()
        var q = _queries()
        var d_arrays = List[Float32](length=4, fill=Float32(-1.0))
        var i_arrays = List[Int32](length=4, fill=Int32(-7))
        var c_arrays = List[Int32](length=2, fill=Int32(-7))
        ivf_search_run(key, IvfSearchRequest(
            index.words(), IVF_NO_HANDLE, index.spans(), Int(q.unsafe_ptr()), Int(d_arrays.unsafe_ptr()),
            Int(i_arrays.unsafe_ptr()), Int(c_arrays.unsafe_ptr()), 0, 2, 2, 2))
        require(i_arrays[0] == 0 and i_arrays[1] == 1 and i_arrays[2] == 2 and i_arrays[3] == 3, "nearest ids")
        require(c_arrays[0] >= 2 and c_arrays[1] >= 2, "candidate counts are written")
        var handle = ivf_prepare_run(key, index.spans(), index.words())
        require(handle >= 1 and handle != IVF_NO_HANDLE, "a minted handle")
        var d_handle = List[Float32](length=4, fill=Float32(-1.0))
        var i_handle = List[Int32](length=4, fill=Int32(-7))
        var c_handle = List[Int32](length=2, fill=Int32(-7))
        var by_handle = IvfSearchRequest(
            index.words(), handle, IvfIndexSpans(0, 0, 0, 0, 0), Int(q.unsafe_ptr()), Int(d_handle.unsafe_ptr()),
            Int(i_handle.unsafe_ptr()), Int(c_handle.unsafe_ptr()), 0, 2, 2, 2)
        ivf_search_run(key, by_handle)
        for slot in range(4):
            require(d_handle[slot] == d_arrays[slot] and i_handle[slot] == i_arrays[slot], "same words by handle")
        require(c_handle[0] == c_arrays[0] and c_handle[1] == c_arrays[1], "same candidate counts by handle")
        # the handle names another index than the call
        var other = IvfSearchRequest(
            IvfIndexWords(5, 2, 2, 0), handle, IvfIndexSpans(0, 0, 0, 0, 0), Int(q.unsafe_ptr()),
            Int(d_handle.unsafe_ptr()), Int(i_handle.unsafe_ptr()), Int(c_handle.unsafe_ptr()), 0, 2, 2, 2)
        var refused = False
        try:
            ivf_search_run(key, other)
        except:
            refused = True
        require(refused, "a handle of another index is refused")
        # a sample filter removes row 0 from the first query's answer
        var keep = List[Int32](length=4, fill=Int32(1))
        keep[0] = Int32(0)
        var filtered = IvfSearchRequest(
            index.words(), handle, IvfIndexSpans(0, 0, 0, 0, 0), Int(q.unsafe_ptr()), Int(d_handle.unsafe_ptr()),
            Int(i_handle.unsafe_ptr()), Int(c_handle.unsafe_ptr()), Int(keep.unsafe_ptr()), 2, 2, 2)
        ivf_search_run(key, filtered)
        require(i_handle[0] == 1, "the filtered row is not returned")
        ivf_release_run(key, handle)
        refused = False
        try:
            ivf_search_run(key, by_handle)
        except:
            refused = True
        require(refused, "a released handle is refused by a search")
        refused = False
        try:
            ivf_release_run(key, handle)
        except:
            refused = True
        require(refused, "a released handle is refused by a second release")
        _ = keep^
        _ = d_arrays^
        _ = i_arrays^
        _ = c_arrays^
        _ = d_handle^
        _ = i_handle^
        _ = c_handle^
        _ = q^
        _ = index^
    elif unit == 2:
        # what the entry does not carry is refused in words
        var key = _entry()
        var index = TinyIndex()
        var x = List[Float32](length=8, fill=Float32(0.0))
        var refused = False
        try:
            ivf_export_run(key, 1, Int(x.unsafe_ptr()), 8)
        except:
            refused = True
        require(refused, "a CPU image refuses the device list-data export")
        refused = False
        try:
            _ = ivf_prepare_run(key, index.spans(), IvfIndexWords(4, 2, 0, 0))
        except:
            refused = True
        require(refused, "an index with no list is refused before any buffer is read")
        refused = False
        try:
            _ = ivf_parts_room_call(key, 2, 1, 2)
        except:
            refused = True
        require(refused, "a CPU image is one device: it refuses the search over several")
        _ = x^
        _ = index^
    elif unit == 3:
        # the build lays every row in one list, whatever the two lists are;
        # probing both lists is an exact search: from (0.25, 0) rows 0 and 1
        # lie at 0.0625 and 0.5625, from (10.5, 10) rows 2 and 3 both at 0.25
        var key = _entry()
        var rows = TinyIndex()
        var index = TinyIndex()
        for slot in range(4):
            index.indices[slot] = Int32(-7)
        _ = ivf_build_run(key, IvfBuildRequest(Int(rows.data.unsafe_ptr()), index.spans(), index.words(), 2, 0))
        require(index.offsets[0] == 0 and index.offsets[2] == 4, "the lists hold the four rows")
        var seen = List[Int32](length=4, fill=Int32(0))
        for slot in range(4):
            var row = Int(index.indices[slot])
            require(row >= 0 and row < 4, "a list names a row")
            seen[row] += 1
            require(index.data[2 * slot] == rows.data[2 * row] and index.data[2 * slot + 1] == rows.data[2 * row + 1],
                    "a list holds its row's words")
        for row in range(4):
            require(seen[row] == 1, "each row is in one list")
        var q = _queries()
        var d = List[Float32](length=4, fill=Float32(-1.0))
        var ids = List[Int32](length=4, fill=Int32(-7))
        var counts = List[Int32](length=2, fill=Int32(-7))
        ivf_search_run(key, IvfSearchRequest(
            index.words(), IVF_NO_HANDLE, index.spans(), Int(q.unsafe_ptr()), Int(d.unsafe_ptr()),
            Int(ids.unsafe_ptr()), Int(counts.unsafe_ptr()), 0, 2, 2, 2))
        require(ids[0] == 0 and ids[1] == 1, "the built index's nearest ids")
        require((ids[2] == 2 and ids[3] == 3) or (ids[2] == 3 and ids[3] == 2), "the second query's two rows")
        require(d[0] == Float32(0.0625) and d[1] == Float32(0.5625) and d[2] == Float32(0.25) and d[3] == Float32(0.25),
                "the built index's squared distances")
        _ = q^
        _ = d^
        _ = ids^
        _ = counts^
        _ = rows^
        _ = index^
    else:
        # extend: one new row near the first centre joins the first list
        var key = _entry()
        var index = TinyIndex()
        var new_x = List[Float32](length=2, fill=Float32(0.5))
        var offsets = List[Int32](length=3, fill=Int32(-1))
        var indices = List[Int32](length=5, fill=Int32(-1))
        var data = List[Float32](length=10, fill=Float32(-1.0))
        var labels = List[Int32](length=1, fill=Int32(-1))
        ivf_extend_run(key, IvfExtendRequest(
            index.words(), index.spans(), Int(new_x.unsafe_ptr()), 1, Int(offsets.unsafe_ptr()),
            Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), Int(labels.unsafe_ptr())))
        require(offsets[0] == 0 and offsets[1] == 3 and offsets[2] == 5, "extended offsets")
        require(labels[0] == 0, "the new row's list")
        require(indices[0] == 4 or indices[1] == 4 or indices[2] == 4, "the new row's id is in the first list")
        var refused = False
        try:
            ivf_extend_run(key, IvfExtendRequest(
                index.words(), index.spans(), Int(new_x.unsafe_ptr()), 0, Int(offsets.unsafe_ptr()),
                Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()), Int(labels.unsafe_ptr())))
        except:
            refused = True
        require(refused, "an extend by no row is refused")
        _ = new_x^
        _ = offsets^
        _ = indices^
        _ = data^
        _ = labels^
        _ = index^


def test_fixture() raises:
    check_cases("fixture", IVF_OPS_TABLE_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

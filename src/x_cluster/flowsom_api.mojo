# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The typed FlowSOM request and its native descriptor ABI (lane flowsom-1, 2026-11-29).

Both x_cluster bindings export `flowsom_native_api_v1` (x_cluster/flowsom_device.mojo, x_cluster/flowsom_host.mojo);
the door (bindings/flowsom_native_door.mojo) connects the selected binding's table once per call and runs one
operation with the GIL released: FLOWSOM_SOM (train the self-organizing map, then map the rows), FLOWSOM_FIT (the
same, then the codes' minimum spanning tree and the consensus metaclustering, the codes and labels kept on the
column) or FLOWSOM_MAP (rows to their nearest codes and metaclusters). The work is x_cluster/flowsom.mojo on that
binding's ops. No Python import."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed

comptime FLOWSOM_COUNT = 4
comptime FLOWSOM_MODE = 0
comptime FLOWSOM_SOM = 1
comptime FLOWSOM_FIT = 2
comptime FLOWSOM_MAP = 3

#: the request's word counts (addresses, integers, reals)
comptime FLOWSOM_NA = 6  # address 5: store_history's FitHistory, 0 none (lane w530-t11b)
comptime FLOWSOM_NP = 18
comptime FLOWSOM_NF = 4

#: `init` words
comptime FLOWSOM_INIT_SAMPLE = 0
comptime FLOWSOM_INIT_PCA = 1
comptime FLOWSOM_INIT_GIVEN = 2
comptime FLOWSOM_INIT_SPREAD = 3  # well-spread rows (R's Initialize_KWSP; lane w1289c)


@fieldwise_init
struct FlowsomRequest(Copyable, Movable):
    """`x`: the n x d float32 rows (row-major); `codes`: m x d float32 codes (the given initial codes of a fit with
    init GIVEN, the fitted codes of a map; 0 when none); `importance`: d float32 column weights (0 when none);
    `meta`: m int32 metacluster labels of the codes (a map with metaclusters; 0 when none). `m` is xdim * ydim.
    `r0` < 0 asks for the default radius (the 0.67 quantile of the grid distances, to 0). The door keeps every
    buffer alive through the call."""
    var x: Int
    var codes: Int
    var importance: Int
    var meta: Int
    var n: Int
    var d: Int
    var xdim: Int
    var ydim: Int
    var rlen: Int
    var mst: Int
    var distf: Int
    var gauss: Int
    var online: Int
    var init: Int
    var seed: Int
    var map: Int
    var n_clusters: Int
    var k_inner: Int
    var reps: Int
    var ms: Int
    var linkage: Int
    var m: Int
    var a0: Float64
    var a1: Float64
    var r0: Float64
    var r1: Float64
    # THE FIT HISTORY (lane w530-t11b, store_history): the member's core FitHistory address (the request's address
    # 5; x_cluster/flowsom.mojo `som_train`), 0 none (every fit that did not ask). A MAP's (lane w1132b): the negative word
    # of the hand-off slot its int32 labels stay in (`flowsom_map`), 0: the labels come home in the result
    var history: Int


struct FlowsomResult(Movable):
    """codes m x d (on the input's scale); labels, dist n (the rows' codes and distances, when mapped); meta m
    (each code's metacluster) and meta_labels n; parent, order m and lengths m (the tree: order[0] is code 0,
    each later node joins its parent by an edge of that euclidean length); consensus m x m; radius the start
    radius used."""
    var codes: List[Float32]
    var labels: List[Int32]
    var dist: List[Float32]
    var meta: List[Int32]
    var meta_labels: List[Int32]
    var parent: List[Int32]
    var order: List[Int32]
    var lengths: List[Float32]
    var consensus: List[Float32]
    var radius: Float64
    var labels_there: Int  # (lane w1149, a fit's; cluster/kmeans_variants_api.mojo VariantsResult's)

    def __init__(out self):
        self.labels_there = 0
        self.codes = List[Float32]()
        self.labels = List[Int32]()
        self.dist = List[Float32]()
        self.meta = List[Int32]()
        self.meta_labels = List[Int32]()
        self.parent = List[Int32]()
        self.order = List[Int32]()
        self.lengths = List[Float32]()
        self.consensus = List[Float32]()
        self.radius = 0.0


struct FlowsomResultSlot(Movable):
    # A retained heap slot: its address stays valid through the call into the separately compiled binding and
    # through the door's packing.
    var storage: List[FlowsomResult]

    def __init__(out self):
        self.storage = List[FlowsomResult]()
        self.storage.append(FlowsomResult())

    def address(self) -> Int:
        return Int(self.storage.unsafe_ptr())


@fieldwise_init
struct FlowsomDriver(Copyable, Movable):
    var entry: NativeDescriptorCall

    def mode(self) raises -> Int:
        var a: Array[Int, 0] = []
        var p: Array[Int, 0] = []
        var f: Array[Float64, 0] = []
        return native_descriptor_call_fixed(self.entry, FLOWSOM_MODE, a, p, f)

    def run(self, operation: Int, r: FlowsomRequest, mut result: FlowsomResultSlot) raises:
        var a: Array[Int, FLOWSOM_NA] = [r.x, r.codes, r.importance, r.meta, result.address(), r.history]
        var p: Array[Int, FLOWSOM_NP] = [r.n, r.d, r.xdim, r.ydim, r.rlen, r.mst, r.distf, r.gauss, r.online, r.init,
                                         r.seed, r.map, r.n_clusters, r.k_inner, r.reps, r.ms, r.linkage, r.m]
        var f: Array[Float64, FLOWSOM_NF] = [r.a0, r.a1, r.r0, r.r1]
        _ = native_descriptor_call_fixed(self.entry, operation, a, p, f)
        _ = result

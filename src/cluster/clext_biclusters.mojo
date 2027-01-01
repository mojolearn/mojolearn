# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SPECTRALCOCLUSTERING AND SPECTRALBICLUSTERING, the member's part (lane w738, 2026-12-23): the settings from the NEW
words, the fit over cluster/bicluster_run.mojo, and what scikit-learn's BiclusterMixin answers from the labels
(rows_, columns_, get_indices, get_shape, get_submatrix; sklearn/base.py 1.9.1).

BICLUSTER b. A co-clustering's bicluster b is the rows and the columns labelled b. A biclustering has a bicluster for
each pair: b = r C + c, the rows labelled r and the columns labelled c, C the column clusters. Nothing but the labels
is kept: the indicator matrices are written at each read, a bicluster's positions at each query (serial by nature: one
short pass over the labels, in order)."""
from std.memory import unsafe_memcpy
from cluster.bicluster_run import (
    BC_INIT_ARRAY, BC_METHOD_LOG, BC_SVD_ARPACK, BiclusterOptions, bicluster_fit,
    bicluster_start_refused, cocluster_fit,
)
from cluster.clext_words import (
    CX_BICLUSTER_WORDS, CX_KIND_COCLUSTERING, CX_ROUTE_KIT_SHIFT, CX_ROUTE_PRESENT_SHIFT, CX_ROUTE_RESIDENT,
    cx_estimator_name,
)
from core.cluster_member_words import member_words_take_f32
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import MemberCall
from core.member_dtypes import MEMBER_F32
from core.member_admit_words import member_value_error_finite
from core.member_history import fit_option
from x_decomp.decomp_kit_run import DKit

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


struct BiclusterState(Copyable, Movable, Defaultable):
    """One biclustering: its settings, its labels, and the last read's or query's words."""
    var row_clusters: Int
    var column_clusters: Int
    var method: Int
    var components: Int
    var best: Int
    var options: BiclusterOptions
    var rows: Int
    var columns: Int
    var row_labels: List[Int32]
    var column_labels: List[Int32]
    var shown: List[Float32]
    var row_indices: List[Int64]
    var column_indices: List[Int64]
    # the last bicluster's row and column counts
    var extents: List[Int64]
    var submatrix: List[Float32]

    def __init__(out self):
        self.row_clusters = 3
        self.column_clusters = 3
        self.method = 0
        self.components = 6
        self.best = 3
        self.options = BiclusterOptions()
        self.rows = 0
        self.columns = 0
        self.row_labels = List[Int32]()
        self.column_labels = List[Int32]()
        self.shown = List[Float32]()
        self.row_indices = List[Int64]()
        self.column_indices = List[Int64]()
        self.extents = List[Int64](length=2, fill=Int64(0))
        self.submatrix = List[Float32]()

    def forget(mut self):
        """The last read's and query's words dropped."""
        self.shown = List[Float32]()
        self.row_indices = List[Int64]()
        self.column_indices = List[Int64]()
        self.extents = List[Int64](length=2, fill=Int64(0))
        self.submatrix = List[Float32]()


# ---------------------------------------------------------------- the settings


def bicluster_take(kind: Int, words: _F64P, count: Int) raises -> BiclusterState:
    """The settings of the NEW words (cluster/clext_words.mojo). Once per construction."""
    var name = cx_estimator_name(kind)
    var state = BiclusterState()
    state.row_clusters = Int(words[unsafe_offset=1])
    state.column_clusters = Int(words[unsafe_offset=1] if kind == CX_KIND_COCLUSTERING else words[unsafe_offset=2])
    state.method = Int(words[unsafe_offset=12])
    state.components = Int(words[unsafe_offset=13])
    state.best = Int(words[unsafe_offset=14])
    state.options.svd_method = Int(words[unsafe_offset=3])
    state.options.svd_vectors = Int(words[unsafe_offset=4])
    state.options.mini_batch = words[unsafe_offset=5] != 0.0
    state.options.init = Int(words[unsafe_offset=6])
    state.options.restarts = Int(words[unsafe_offset=10])
    state.options.seed = Int(words[unsafe_offset=11])
    if state.options.init == BC_INIT_ARRAY:
        if words[unsafe_offset=7] != 1.0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + name + " member's init travels as its values")
        state.options.start_rows = Int(words[unsafe_offset=8])
        state.options.start_cols = Int(words[unsafe_offset=9])
        var held = state.options.start_rows * state.options.start_cols
        if held < 1 or count < CX_BICLUSTER_WORDS + (held + 1) // 2:
            raise Error("ValueError: " + name + ": init must be a matrix of starting centers, one a row")
        state.options.start = member_words_take_f32(Int(words), CX_BICLUSTER_WORDS, held)
    return state^


# ---------------------------------------------------------------- FIT


def bicluster_state_fit[DEVICE: Bool](mut state: BiclusterState, kind: Int, call: _Call) raises:
    """The fit; the state keeps its old labels when it is refused."""
    var x = call[].x
    var name = cx_estimator_name(kind)
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads X as a dense host float32 view")
    var n = x.rows
    var m = x.cols
    if n < 1 or m < 1:
        raise Error("ValueError: Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", " + String(m)
            + ")) while a minimum of 1 is required by " + name + ".")
    if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), n * m):
        raise Error(member_value_error_finite(name, "X"))
    # the words of a state made without the schema's checks (a named state's were refused in its words before this)
    if (state.row_clusters < 1 or state.column_clusters < 1 or state.method < 0 or state.method > BC_METHOD_LOG
            or state.components < 1 or state.best < 1
            or state.options.svd_method < 0 or state.options.svd_method > BC_SVD_ARPACK or state.options.init < 0
            or state.options.init > BC_INIT_ARRAY or state.options.restarts < 1 or state.options.svd_vectors < -1):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + name + " member's parameter words are out of range")
    # scikit-learn's _check_parameters
    if kind == CX_KIND_COCLUSTERING or state.row_clusters == state.column_clusters:
        if state.row_clusters > n:
            raise Error("ValueError: n_clusters should be <= n_samples=" + String(n) + ". Got "
                + String(state.row_clusters) + " instead.")
    elif state.row_clusters > n or state.column_clusters > n:
        raise Error("ValueError: Incorrect parameter n_clusters has value: (" + String(state.row_clusters) + ", "
            + String(state.column_clusters) + "). It should either be a single integer or an iterable with two "
            + "integers: (n_row_clusters, n_column_clusters) And the values are should be in the range: "
            + "(1, n_samples)")
    if kind != CX_KIND_COCLUSTERING and state.best > state.components:
        raise Error("ValueError: n_best=" + String(state.best) + " must be <= n_components="
            + String(state.components) + ".")
    var refused = bicluster_start_refused(state.options)
    if refused.byte_length() > 0:
        raise Error(refused)
    var route = call[].route
    if not route.has_third or not route.has_fourth or not route.has_fifth:
        raise Error("mojolearn: internal error (please report it): a " + name + " member needs the matrix and k-means entries of its route")
    var row_labels = List[Int32]()
    var column_labels = List[Int32]()
    var words = route.flags >> CX_ROUTE_KIT_SHIFT
    var kit = DKit(route.third, True, (words & CX_ROUTE_RESIDENT) != 0, words >> CX_ROUTE_PRESENT_SHIFT)
    try:
        if kind == CX_KIND_COCLUSTERING:
            cocluster_fit[DEVICE](kit, route, x.data, n, m, state.row_clusters, state.options, row_labels,
                                  column_labels)
        else:
            bicluster_fit[DEVICE](kit, route, x.data, n, m, state.row_clusters, state.column_clusters, state.method,
                                  state.components, state.best, state.options, row_labels, column_labels)
    finally:
        kit.close()
    state.forget()
    state.rows = n
    state.columns = m
    state.row_labels = row_labels^
    state.column_labels = column_labels^


# ---------------------------------------------------------------- what the labels answer


def _biclusters(state: BiclusterState, kind: Int) -> Int:
    return state.row_clusters if kind == CX_KIND_COCLUSTERING else state.row_clusters * state.column_clusters


def _row_label(state: BiclusterState, kind: Int, b: Int) -> Int32:
    return Int32(b if kind == CX_KIND_COCLUSTERING else b // state.column_clusters)


def _column_label(state: BiclusterState, kind: Int, b: Int) -> Int32:
    return Int32(b if kind == CX_KIND_COCLUSTERING else b % state.column_clusters)


@always_inline
def _mark(labels: List[Int32], label: Int32, n: Int, at: Int, mut words: List[Float32]):
    """1 at `words[at + i]` where label i is `label`."""
    for i in range(n):  # native data loop (one side's labels)
        if labels[i] == label:
            words[at + i] = Float32(1.0)


def bicluster_indicators(mut state: BiclusterState, kind: Int, of_rows: Bool) -> Int:
    """rows_ (`of_rows`) or columns_ into `state.shown`, biclusters x n words of 0 and 1; returns the biclusters."""
    var count = _biclusters(state, kind)
    var n = state.rows if of_rows else state.columns
    var words = List[Float32](length=max(count * n, 1), fill=Float32(0.0))
    var tasks = max(host_predict_task_count_work(count, count * n), 1)
    var chunk = host_predict_chunk(count, tasks)

    def _marks(t: Int) {imm state, mut words, imm kind, imm of_rows, imm n, imm count, imm chunk}:
        for b in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's biclusters)
            var label = _row_label(state, kind, b) if of_rows else _column_label(state, kind, b)
            if of_rows:
                _mark(state.row_labels, label, n, b * n, words)
            else:
                _mark(state.column_labels, label, n, b * n, words)

    host_parallelize(_marks, tasks)
    state.shown = words^
    return count


def bicluster_positions(mut state: BiclusterState, kind: Int, call: _Call) raises:
    """get_indices(i): the positions of bicluster i's rows and columns, ascending; option word 0 is i, counted from the
    end when negative."""
    var count = _biclusters(state, kind)
    var asked = Int(fit_option(call, 0))
    var b = asked + count if asked < 0 else asked
    if b < 0 or b >= count:
        raise Error("IndexError: index " + String(asked) + " is out of bounds for axis 0 with size " + String(count))
    state.forget()
    var row = _row_label(state, kind, b)
    var column = _column_label(state, kind, b)
    for i in range(state.rows):  # native data loop (the row labels, once per query: an ordered list)
        if state.row_labels[i] == row:
            state.row_indices.append(Int64(i))
    for j in range(state.columns):  # native data loop (the column labels, once per query: an ordered list)
        if state.column_labels[j] == column:
            state.column_indices.append(Int64(j))
    state.extents[0] = Int64(len(state.row_indices))
    state.extents[1] = Int64(len(state.column_indices))


def bicluster_submatrix(mut state: BiclusterState, kind: Int, call: _Call) raises:
    """get_submatrix(i, data): data's words at bicluster i's rows and columns."""
    var x = call[].x
    var name = cx_estimator_name(kind)
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + name + " member reads data as a dense host float32 view")
    if not host_all_finite_f32(_F32P(unsafe_from_address=x.data), x.rows * x.cols):
        raise Error(member_value_error_finite(name, "data"))
    bicluster_positions(state, kind, call)
    var r = len(state.row_indices)
    var c = len(state.column_indices)
    if r > 0 and Int(state.row_indices[r - 1]) >= x.rows:
        raise Error("IndexError: index " + String(Int(state.row_indices[r - 1])) + " is out of bounds for axis 0 with "
            + "size " + String(x.rows))
    if c > 0 and Int(state.column_indices[c - 1]) >= x.cols:
        raise Error("IndexError: index " + String(Int(state.column_indices[c - 1])) + " is out of bounds for axis 1 "
            + "with size " + String(x.cols))
    var words = List[Float32](length=max(r * c, 1), fill=Float32(0.0))
    var src = _F32P(unsafe_from_address=x.data)
    var tasks = max(host_predict_task_count_work(r, r * c), 1)
    var chunk = host_predict_chunk(r, tasks)

    def _take(t: Int) {imm state, imm src, mut words, imm r, imm c, imm chunk, imm x}:
        ref columns = state.column_indices
        for i in range(t * chunk, min((t + 1) * chunk, r)):  # native data loop (this task's rows)
            var row = src.unsafe_offset(Int(state.row_indices[i]) * x.cols)
            for j in range(c):  # native data loop (one row's kept columns)
                words[i * c + j] = row[unsafe_offset=Int(columns[j])]

    if r > 0:
        host_parallelize(_take, tasks)
    state.submatrix = words^


def bicluster_labels_of(address: Int, count: Int) -> List[Int32]:
    """An imported block's int32 words, copied."""
    var words = List[Int32](length=count, fill=Int32(0))
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address),
                      count=count)
    return words^

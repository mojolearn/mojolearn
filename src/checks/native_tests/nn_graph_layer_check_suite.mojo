# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GCNConv, SAGEConv, MoEBlock and Embedding built in core (lane nn-graph, 2026-12-07): the construction of
sequence/nn_graph_layer_member.mojo against the doors' draws and copies, recomputed here from the core functions the
doors call (bindings/xcnn_graph_native_door.mojo `_graph_init` / `_linear_init`, bindings/sequence_moe_native_door.mojo
`_initialize`, bindings/embedding_layer_native_door.mojo `_initialize`; file:line beside each check). No kernel run:
the words a state holds after NEW, which every forward, backward and digest reads.

  * GCNConv(3, 2, random_state=5): weight_ is uniform_init_f32 at counter 0 of seed 5, bound sqrt(6 / (d + f))
    (`_graph_init` :1092-1094); bias_ zeros (:1096).
  * SAGEConv(3, 2, random_state=5): lin_l.weight_ is the child stream (splitmix of seed 5, counter 0) at counter 0,
    bound 1 / sqrt(d) (`_graph_init` :1105, `_linear_init` :989-993); weight_r_ the seed's stream at counter 1 (:1109-1111).
  * MoEBlock(3, 4, 4, 2, random_state=5): router is normal_init_f32(0, 0.02) at counter 0 (`_initialize` :300-306).
  * Embedding(4, 3, padding_idx=-1, weight=table): the table's float32 words in order; padding_idx -1 is row 3
    (`_initialize` :734-739).
  * (lane core-asks) `embedding_device_tensor_check`: Embedding.forward(ids, device=True, session=S) on a session of
    the column (a host session on the CPU library, a device session on a GPU column), the gathered words against
    hand-derived rows (CPU: `run_checks`; GPU driver: checks/native_tests/nn_graph_layer_device_check.mojo).
"""
from std.math import sqrt
from checks.native_tests.testsuite_cases import require
from core.default_stream import DefaultStream, default_stream_get, default_stream_put
from core.hotpath_impl_rows import uniform_init_f32, normal_init_f32
from sequence.xseq_native_common_run import xseq_stream_child_seed
from sequence.nn_graph_layer_member import nn_graph_new, nn_moe_new, nn_embedding_new
# lane nn-graph2 / lane core-asks (item 6): the session-tensor form on a session of the column (a host session on the
# CPU library, a device session on a GPU column)
from std.memory import UnsafePointer
from sequence.nn_graph_layer_member import NnGraphSlot, _embedding_forward_tensor
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from autograd.ops_api import ops_session_open, ops_session, ops_session_close, OPS_DEVICE, OPS_HOST
from autograd.session_tensor_io import session_at
from checks.native_tests.ops_higher_common import values
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.cluster_member_words import member_words_append_f32

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _words(values: List[Float64]) -> _F64P:
    return _F64P(unsafe_from_address=Int(values.unsafe_ptr()))


def _emb_words(head: List[Float64], table: List[Float32]) -> List[Float64]:
    """An Embedding construction's words as the schema reader packs them (rt-cnn): the nine header words, then the
    table's float32 values two per word (core/member_schema.mojo `_array_pack`, matrix_words)."""
    var w = head.copy()
    member_words_append_f32(w, Int(table.unsafe_ptr()), len(table))
    _ = len(table)  # read through the address above: named again past the copy
    return w^


def _same(got: List[Float32], want: List[Float32], count: Int, what: String) raises:
    require(len(got) >= count, what + ": too few words")
    for i in range(count):  # small-loop(a check's few words)
        require(got[i] == want[i], what + ": word " + String(i) + " differs")


def _gcn() raises:
    # [12, d, f, improved, add_self_loops, normalize, bias, seed lo, seed hi, None flag, cached]
    var w: List[Float64] = [12.0, 3.0, 2.0, 0.0, 1.0, 1.0, 1.0, 5.0, 0.0, 0.0, 0.0]
    var slot = nn_graph_new(_words(w), len(w), False)
    var want = List[Float32](length=6, fill=0)
    var bound = sqrt(6.0 / 5.0)
    _ = uniform_init_f32(Int(want.unsafe_ptr()), 6, -bound, bound, UInt64(5), UInt64(0))
    _same(slot.w, want, 6, "GCNConv weight_")
    for j in range(2):  # small-loop(f)
        require(slot.b[j] == 0, "GCNConv bias_ is zeros")
    _ = w^


def _sage() raises:
    # [13, d, f, aggr, normalize, root_weight, bias, project, seed lo, seed hi, None flag, cached]
    var w: List[Float64] = [13.0, 3.0, 2.0, 1.0, 0.0, 1.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0]
    var slot = nn_graph_new(_words(w), len(w), True)
    var bound = 1.0 / sqrt(3.0)
    var child = xseq_stream_child_seed(UInt64(5), 0)
    var want = List[Float32](length=6, fill=0)
    _ = uniform_init_f32(Int(want.unsafe_ptr()), 6, -bound, bound, child, UInt64(0))
    _same(slot.w, want, 6, "SAGEConv lin_l.weight_")
    var want_r = List[Float32](length=6, fill=0)
    _ = uniform_init_f32(Int(want_r.unsafe_ptr()), 6, -bound, bound, UInt64(5), UInt64(1))
    _same(slot.wr, want_r, 6, "SAGEConv weight_r_")
    _ = w^


def _moe() raises:
    # [15, D, F, E, k, norm, act, seed lo, seed hi, None flag]
    var w: List[Float64] = [15.0, 3.0, 4.0, 4.0, 2.0, 1.0, 0.0, 5.0, 0.0, 0.0]
    var slot = nn_moe_new(_words(w), len(w))
    var want = List[Float32](length=12, fill=0)
    _ = normal_init_f32(Int(want.unsafe_ptr()), 12, 0.0, 0.02, UInt64(5), UInt64(0))
    _same(slot.router, want, 12, "MoEBlock router")
    _ = w^


def _embedding() raises:
    # [16, V, d, pad given, pad, plan, table given, rows, cols, then the table]
    var head: List[Float64] = [16.0, 4.0, 3.0, 1.0, -1.0, 2.0, 1.0, 4.0, 3.0]
    var table: List[Float32] = [0.5, -1.0, 0.25, 1.5, 0.0, -0.5, -0.75, 2.0, 1.0, 0.125, -0.25, 0.75]
    var w = _emb_words(head, table)
    var slot = nn_embedding_new(_words(w), len(w))
    require(slot.e_pad == 3, "Embedding padding_idx -1 is row V - 1")
    for i in range(12):  # small-loop(the table's words)
        require(slot.table[i] == table[i], "Embedding weight word " + String(i) + " differs")
    _ = w^


def _unseeded() raises:
    """Lane w714 (core/default_stream.mojo): GCNConv, SAGEConv, MoEBlock and Embedding made with no seed take the first
    four seeds of the default sequence in turn (SplitMix64's published first outputs from seed 0 shifted right by one
    bit), and the same layers filled by a model file (`loaded`) take none."""
    var gcn: List[Float64] = [12.0, 3.0, 2.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    var sage: List[Float64] = [13.0, 3.0, 2.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    var moe: List[Float64] = [15.0, 3.0, 4.0, 4.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    var emb: List[Float64] = [16.0, 4.0, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0]
    var callers = default_stream_get()
    default_stream_put(DefaultStream())
    _ = nn_graph_new(_words(gcn), len(gcn), False, loaded=True)
    _ = nn_graph_new(_words(sage), len(sage), True, loaded=True)
    _ = nn_moe_new(_words(moe), len(moe), loaded=True)
    _ = nn_embedding_new(_words(emb), len(emb), loaded=True)
    var untouched = default_stream_get().next
    var g = nn_graph_new(_words(gcn), len(gcn), False)
    var s = nn_graph_new(_words(sage), len(sage), True)
    var m = nn_moe_new(_words(moe), len(moe))
    var e = nn_embedding_new(_words(emb), len(emb))
    var taken = default_stream_get().next
    default_stream_put(callers)
    require(untouched == 0, "a layer a model file fills took a draw of the default sequence")
    require(taken == 4, "four unseeded layers took " + String(taken) + " draws")
    var want = List[Float32](length=12, fill=0)
    var bound = sqrt(6.0 / 5.0)
    _ = uniform_init_f32(Int(want.unsafe_ptr()), 6, -bound, bound, UInt64(8147104208329303767), UInt64(0))
    _same(g.w, want, 6, "unseeded GCNConv weight_ (draw 0)")
    bound = 1.0 / sqrt(3.0)
    _ = uniform_init_f32(Int(want.unsafe_ptr()), 6, -bound, bound, UInt64(3980143261097177850), UInt64(1))
    _same(s.wr, want, 6, "unseeded SAGEConv weight_r_ (draw 1)")
    _ = normal_init_f32(Int(want.unsafe_ptr()), 12, 0.0, 0.02, UInt64(243808509735772839), UInt64(0))
    _same(m.router, want, 12, "unseeded MoEBlock router (draw 2)")
    _ = normal_init_f32(Int(want.unsafe_ptr()), 12, 0.0, 1.0, UInt64(8954805688390271222), UInt64(0))
    _same(e.table, want, 12, "Embedding made with no table (draw 3)")
    _ = gcn^
    _ = sage^
    _ = moe^
    _ = emb^


def embedding_device_tensor_check() raises:
    """lane core-asks (item 6; the patches lane's open row: the nn-graph layers' GPU embedding gather had no check to
    carry a fault arm). Embedding.forward(ids, device=True, session=S) on a session of the column: the gather
    (sequence/nn_graph_layer_member.mojo `_embedding_forward_tensor`: on a GPU column
    embedding_forward_words_dev_released on the session's own queue into a new device tensor; on the CPU library the
    host gather into the host words of a host session's new tensor), read back with Session.numpy's download.
    HAND-DERIVED: the table (V 4, D 3, no padding_idx) rows r0 (0.5, -1, 0.25), r1 (1.5, 0, -0.5), r2 (-0.75, 2, 1),
    r3 (0.125, -0.25, 0.75); ids (0, 2, 2, 3) then 1 gather r0, r2, r2, r3, r1, every word exact (a gather moves bits).
    Fault arms (tools/identity_lanes/native_faults.checks): on a GPU column
    faults-nngraph-embedding-tensor-gather-gpu (the gather reads ids one position late, so word 0 is r2's -0.75, not
    0.5); on the CPU library faults-nngraph2-embedding-tensor-positions (the gather stops one position short, so words
    12 to 14 stay 0, not r1's). Serial by nature: one gather of 15 words."""
    var head: List[Float64] = [16.0, 4.0, 3.0, 0.0, 0.0, 2.0, 1.0, 4.0, 3.0]
    var table: List[Float32] = [0.5, -1.0, 0.25, 1.5, 0.0, -0.5, -0.75, 2.0, 1.0, 0.125, -0.25, 0.75]
    var w = _emb_words(head, table)
    var slot = nn_embedding_new(_words(w), len(w))
    var sp = MutPointer[NnGraphSlot, MutUntrackedOrigin](unsafe_from_address=Int(UnsafePointer(to=slot)))
    var ids: List[Int32] = [0, 2, 2, 3, 1]
    var want: List[Float32] = [0.5, -1.0, 0.25, -0.75, 2.0, 1.0, -0.75, 2.0, 1.0, 0.125, -0.25, 0.75, 1.5, 0.0, -0.5]
    var wp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(slot.table.unsafe_ptr()))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var sid = ops_session_open[HostExec, OPS_HOST](HostExec(), False)
        try:
            var sess = Int(ops_session[HostExec, OPS_HOST](sid))
            var dims: List[Int] = [5, 3]
            var h = _embedding_forward_tensor(sp, sess, wp, Int(ids.unsafe_ptr()), 5, dims)
            var got = values[HostExec](session_at[HostExec](sess)[], h, dims)
            for i in range(15):  # small-loop(the gathered words)
                require(got[i] == want[i], "Embedding session-tensor forward word " + String(i) + " is "
                        + String(got[i]) + ", the hand-derived gather is " + String(want[i]))
        finally:
            ops_session_close[HostExec, OPS_HOST](sid)
        _ = slot^
        _ = ids^
        _ = w^
    else:
        var sid = ops_session_open[DeviceExec, OPS_DEVICE](DeviceExec(), False)
        try:
            var sess = Int(ops_session[DeviceExec, OPS_DEVICE](sid))
            var dims: List[Int] = [5, 3]
            var h = _embedding_forward_tensor(sp, sess, wp, Int(ids.unsafe_ptr()), 5, dims)
            var got = values[DeviceExec](session_at[DeviceExec](sess)[], h, dims)
            for i in range(15):  # small-loop(the gathered words)
                require(got[i] == want[i], "Embedding device-tensor forward word " + String(i) + " is "
                        + String(got[i]) + ", the hand-derived gather is " + String(want[i]))
        finally:
            ops_session_close[DeviceExec, OPS_DEVICE](sid)
        _ = slot^
        _ = ids^
        _ = w^


def run_checks() raises:
    _gcn()
    _sage()
    _moe()
    _embedding()
    _unseeded()
    # the session-tensor forward: here on the CPU library (a host session); on a GPU column by its own driver
    # (checks/native_tests/nn_graph_layer_device_check.mojo, lane core-asks item 6)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        embedding_device_tensor_check()

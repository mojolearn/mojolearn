# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GCNConv, SAGEConv, MoEBlock AND Embedding AS A MEMBER OF THE C LIBRARY (family 64 NN_LAYER, kinds 12, 13, 15, 16;
lane nn-graph, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.2, 4.3, 12). One entry, `nn_graph_layer_member_v2`,
routed by core/member_route_rows_nngraph.mojo (the kind's entry of the column in `call.route.entry`).

WHAT MOVED HERE (the Python doors' logic, over typed values; the doors stay until the generated Python adapter serves
the family, AGENTS.md "The order"):
  GCNConv / SAGEConv  bindings/xcnn_graph_native_door.mojo: `_graph_init` (the seeded draws), `xcnn_gcn_forward` /
      `xcnn_sage_forward` (the edge admission, the graph cache and its key, the host form and the resident form),
      `_gcn_backward*` / `_sage_backward*`, `xcnn_graph_state` / `xcnn_graph_parameters`, the `cached` property. The
      RUN bodies are the door's: x_cnn/graph_layer_run.mojo, x_cnn/graph_dev_run.mojo, x_cnn/graph_run.mojo.
  MoEBlock            bindings/sequence_moe_native_door.mojo: `_initialize`, `_run` (host arrays), `_weights` (the
      resident weight copy per weight version), `_load`, the weight assignment of `seqmoe_setattr`, `_routing`.
  Embedding           bindings/embedding_layer_native_door.mojo: `_initialize` / `_pretrained`, `_ids`, `_forward`,
      `_backward`, the `weight` assignment, `_token` / `_drop_table`; the bodies are the image entries' word
      functions' (bindings/_mojolearn_embedding.mojo, _mojolearn_embedding_host.mojo): embedding/embedding_words_run.mojo
      on a GPU column, embedding/host/embedding_host_words_run.mojo on the CPU column.

ONE BODY. Every number comes from the entries and bodies the doors call, with the doors' words in the doors' order,
so a C call and a Python call of the same layer on the same column give the same bits. No kernel or order changed.

THE ARRAYS a method reads and writes are the method's array block and dst block (C54 / C59, core/member_abi.mojo
appended words `arrays` .. `result_sink`; docs/plans/WIRE_WAVE1_CONTRACT.md A2, A3): borrowed for the call, never
copied unless the door copies too. An output goes into the caller's dst when given (no allocation), else into a
RESULT field of the call. MoEBlock.forward is a TRANSFORM over X (`call.x`, `call.dst`), as LayerNorm's.

HELD VIEWS (Care; the Python layer keeps the array OBJECT, the C member keeps its VIEW): the forward's x of GCNConv
/ SAGEConv and SAGEConv's normalized output (`SageSaved.y`, the forward's dst) are read again by the next backward
on the host form; the caller keeps those buffers alive and unchanged until then (the adapter holds the language
object). Nothing is copied for it, except where the buffer is the CORE's copy of this call (a cast or a column-major
admission, MemberCall.array_is_copy), which dies with the call: that x is copied once into the state (`nn_kept_f32`,
lane w27-core; THE LIFETIME RULE).

RESIDENT FORM (a GPU column; the door's `_gcn_forward_dev` / `_sage_forward_dev` and backwards): the layer's
resident arrays live in the state's table (fixed slots, `_R_*`; the door's named `XcnnResidentTable`), each
reallocated only when its size changes; the graph's CSR views and values are uploaded once per graph; x goes up
once and the output comes down once per forward. The graph route bit (x_cnn/device.mojo IDN_GRAPH_M) is on in every
GPU image and off on the host image, as the door reads it.

THE STORE: `MojolearnNnGraphLayerMemberStoreV1` (fixed chunks; the lock covers mint, free and lookup only). SECOND
BINARY: compiled into the C library only; no Python image reads it. The Embedding table TOKEN counter is the
door's process-wide one (`MojolearnEmbeddingLayerTokensV1`, the same one-Int layout): a C layer and a Python layer
in one process never share a token, so the shared resident-table pool (embedding/embedding_words_run.mojo) keys
them apart. SERIAL BY NATURE: the store's bookkeeping and per-call admission; the numbers are the entries' kernels.
"""
from std.memory import unsafe_memcpy
from std.memory import bitcast  # lane w995: max_norm's and norm_type's float32 bits in the saved words
from core.default_stream import default_stream_layer_seed
from std.atomic import Atomic
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8,
    MEMBER_NONE, MEMBER_DTYPE_MASK,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_STEPS, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
    MEMBER_NEW_LOADED,
)
from core.member_abi import MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE  # lane w776: a layer handed whole to a save and back
from core.member_walk import walk_row_f32, walk_take_f32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, MEMBER_NEW_BLANK, saved_part, saved_row_i64, saved_damaged,
    saved_row_u8, saved_take_u8,
)
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from core.member_store import MemberStore
from core.entry_table import EntryRef
from core.result_array import ResultArray
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED
from core.host_bytes_equal import host_bytes_equal
from core.same_ints import same_ints
from core.hotpath_impl_rows import uniform_init_f32, normal_init_f32
from core.hotpath_impl import cast_elements
from training.training_embedding_inputs import embedding_cast_refusal
from x_cnn.xcnn_entry_table import XC_RES_ALLOC, XC_RES_FREE
from core.stream_child_seed import xseq_stream_child_seed
from sequence.neural_model_ops import (  # the leaf (split-stack-nn)
    SEQ_MOE_FORWARD, SEQ_MOE_BACKWARD, SEQ_MOE_WEIGHTS_PUT, SEQ_MOE_WEIGHTS_FREE,
)
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from neuralops.gcn_loops_rule import gcn_adds_loops
from x_cnn.door_run import xcnn_run_call, xcnn_run_upload
from x_cnn.graph_run import (
    graph_run_check_graph_x, graph_run_check_edge_layout, graph_run_check_gradient, graph_run_check_channels,
    graph_run_check_features, graph_run_gcn_bound, graph_run_fan_in_bound, graph_run_csr_words,
)
from x_cnn.graph_layer_run import (
    GraphTableCalls, GraphEdgeWords, GraphStore, SageShape, SageEntries, SageWeights, SageSaved, SageBackwardHost,
    graph_edges_words_run, gcn_graph_weights, gcn_graph_store_finish, sage_graph_store_finish,
    gcn_forward_host_run, gcn_backward_host_run, sage_forward_host_run, sage_backward_host_run,
)
from x_cnn.graph_dev_run import (
    GraphDevAttach, SageDevIo, graph_dev_attach_run, gcn_forward_dev_run, gcn_backward_dev_run,
    sage_forward_dev_run, sage_backward_dev_run,
)
from x_cnn.shape_words import (
    GRAPH_OP_LSTM, GRAPH_OP_SOFTMAX, sage_lstm_state_words, sage_lstm_steps, sage_lstm_weights,
)
from embedding.checks.embedding_oracle import (
    EMB_NO_PADDING_IDX, emb_refuse_shape, emb_refuse_ids, refuse_nonfinite_at,
)
from embedding.host.embedding_host import HOST_PLAN_SCAN, HOST_PLAN_SORT
from embedding.host.embedding_host_words_run import (
    embedding_host_config, embedding_host_forward_released, embedding_host_backward_released,
)
from embedding.embedding_words_run import (
    _config as emb_device_config, embedding_forward_released, embedding_backward_released,
    embedding_table_release_words,
)
from embedding.checks.embedding_identical import emb_resolve_plan
from core.hostptr import read_i32
from core.cluster_member_words import member_words_f32_slots, member_words_take_f32
# lane nn-graph2: device tensors through C are session tensor ids (autograd/session_tensor_io.mojo).
# lane w58-finish (2026-12-13): the four helpers that read a call's Session handle and tensor ids and write an id or
# a copied field moved word for word to the leaf sequence/nn_call_values.mojo (a member that only reads and writes
# ids imports the leaf and compiles none of this file); imported back, so this file's own calls and every importer
# of this module find them where they did
from sequence.nn_call_values import nn_put_copy, _value_handle, _value_id, nn_put_id
from sequence.ops import FP
from autograd.embedding_ops import (
    AG_EMB_PLAN_SORT, embedding_backward_into, embedding_forward_into, embedding_perm_words, embedding_plan,
    embedding_renorm_into,
)
from core.hostptr import f32_ptr
from embedding.checks.embedding_oracle import emb_refuse_ids_at
from embedding.embedding_words_run import (
    embedding_forward_renorm_host_released, embedding_forward_renorm_words_released,
)
from sequence.exec_trait import Exec
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.layer_ops_impl import moe_forward_core
from sequence.moe_act_words import moe_options
from sequence.moe_weights import moe_weights_ptrs
from autograd.route_ops import moe_backward_io
from autograd.session_tensor_io import (
    session_address_of, session_at, session_tensor_dims, session_tensor_words, session_tensor_new,
    session_tensor_upload,
)
from embedding.embedding_words_run import embedding_forward_words_dev_released, embedding_backward_words_dev_released

# ---------------------------------------------------------------------------------------------------------------
# kinds, method queries, words, blocks

comptime NN_GRAPH_KIND_GCN = 12
comptime NN_GRAPH_KIND_SAGE = 13
# SAGEConv's aggregation words with a body of their own beside sum, mean and max (lane w1088)
comptime _AGGR_SOFTMAX = 4
comptime _AGGR_LSTM = 5
comptime NN_GRAPH_KIND_MOE = 15
comptime NN_GRAPH_KIND_EMBEDDING = 16

# GCNConv / SAGEConv method queries (core/schema/nn_graph_layers.json)
comptime _G_Q_FORWARD = 0
comptime _G_Q_BACKWARD = 1
comptime _G_Q_STATE_DICT = 2
comptime _G_Q_PARAMETERS = 3
comptime _G_Q_NAMED_PARAMETERS = 4
comptime _G_Q_LOAD_STATE_DICT = 5
comptime _G_Q_CACHED_SET = 6
# MoEBlock
comptime _M_Q_FORWARD = 0
comptime _M_Q_BACKWARD = 1
comptime _M_Q_LOAD_STATE_DICT = 2
comptime _M_Q_SET_WEIGHTS = 3
# Embedding
comptime _E_Q_FORWARD = 0
comptime _E_Q_BACKWARD = 1
comptime _E_Q_SET_WEIGHTS = 2
comptime _E_Q_TO_DEVICE = 3          # lane nn-graph2: to_device(a, session=)
comptime _E_Q_RESET_PARAMETERS = 4   # lane w1107: reset_parameters()
# MoEBlock's device-tensor methods (lane nn-graph2; core/schema/nn_graph_layers.json)
comptime _M_Q_TO_DEVICE = 4
comptime _M_Q_FORWARD_TENSOR = 5
comptime _M_Q_BACKWARD_TENSOR = 6
# Embedding's and MoEBlock's calls on a session's tensors are served on every column: a CPU session's tensors are host
# words and the host bodies run on them in place (`_embedding_forward_tensor`, `_embedding_backward_tensor`,
# `_moe_forward_tensor`, `_moe_backward_tensor`, `_to_device`). The CPU library's two Embedding refusals ("no device
# I/O entries", the words of Python's CPU build) are gone with their constants.

# NEW words. GCNConv: [0] 12, [1] in_channels, [2] out_channels, [3] improved, [4] add_self_loops (0, 1 or, for
# None, -1: neuralops/gcn_loops_rule.mojo), [5] normalize, [6] bias, [7] [8] random_state's two 32-bit halves,
# [9] 1 when random_state is None, [10] cached.
comptime _GCN_WORDS = 11
# SAGEConv: [0] 13, [1] in_channels, [2] out_channels, [3] aggr (0 sum, 1 mean, 2 max, 3 add), [4] normalize,
# [5] root_weight, [6] bias, [7] project, [8] [9] random_state, [10] None flag, [11] cached.
comptime _SAGE_WORDS = 12
# MoEBlock: [0] 15, [1] hidden_size, [2] intermediate_size, [3] num_experts, [4] top_k, [5] norm_topk_prob,
# [6] hidden_act's code (sequence/moe_act.mojo; 0 silu), [7] [8] random_state, [9] None flag.
comptime _MOE_WORDS = 10
# Embedding: [0] 16, [1] num_embeddings (-1: the table's rows, from_pretrained), [2] embedding_dim (-1: its
# columns), [3] 1 when padding_idx is given, [4] padding_idx, [5] plan (0 scan, 1 sort, 2 auto), [6] 1 when the
# table is given, [7] its rows, [8] its columns, then rows * columns float32 values packed two per word (pack
# matrix_words 6: core/cluster_member_words.mojo member_words_append_f32).
# lane w995 (2026-12-28): torch.nn.Embedding's max_norm, norm_type and scale_grad_by_freq are served. The schema's
# rows pack _EMB_WORDS = 14 parameter words: the nine above, then [9] 1 when max_norm is given, [10] max_norm,
# [11] norm_type, [12] scale_grad_by_freq, [13] sparse; the table's values follow them. A block of the nine older
# words (_EMB_WORDS_BEFORE, then the table) is still read, as a layer with none of the four (`_embedding_base`).
comptime _EMB_WORDS = 14
comptime _EMB_WORDS_BEFORE = 9

comptime _BLOCK_F0 = MEMBER_BLOCK_FAMILY
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _COLUMN_MAJOR = 256   # the dtype word's column-major bit (MOJOLEARN_LAYOUT_COLUMN_MAJOR)
comptime _INT32_MAX = 2147483647

# the resident arrays of a graph layer on a GPU column (the door's `XcnnResidentTable` names)
comptime _R_X = 0
comptime _R_H = 1
comptime _R_O = 2
comptime _R_VALS_F = 3
comptime _R_VALS_T = 4
comptime _R_CSR_F = 5
comptime _R_CSR_T = 6
comptime _R_G = 7
comptime _R_ONES = 8
comptime _R_DH = 9
comptime _R_AGG = 10
comptime _R_MAXAUX = 11
comptime _R_PRE = 12
comptime _R_OL = 13
comptime _R_R = 14
comptime _R_DEN = 15
comptime _R_Y = 16
comptime _R_G2 = 17
comptime _R_DAGG = 18
comptime _R_DXS = 19
comptime _R_DSC = 20
comptime _R_GR = 21
# SAGE's projection (lane w1088): its linear and ReLU outputs, their gradients, and its dx before the root's joins it
comptime _R_HP = 22
comptime _R_XS = 23
comptime _R_DHP = 24
comptime _R_DXS_P = 25
comptime _R_DX_P = 26
comptime _R_COUNT = 27

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]
comptime _CSTR = MutPointer[UInt8, MutUntrackedOrigin]


struct NnGraphSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var kind: Int
    # ---- GCNConv / SAGEConv: configuration
    var d: Int
    var f: Int
    var improved: Bool
    var add_self_loops: Bool
    var normalize: Bool
    var bias: Bool
    var cached: Bool
    var aggr: Int          # SAGE: 0 sum and add, 1 mean, 2 max, 4 softmax, 5 LSTM (the tape's word: graph_run_aggr_kind)
    var root: Bool
    var project: Bool
    # parameters: GCN weight_ (f, d) and bias_ (f); SAGE lin_l (f, d) / (f), lin_r (f, d), lin (d, d) / (d)
    var w: List[Float32]
    var b: List[Float32]
    var wr: List[Float32]
    var wp: List[Float32]
    var bp: List[Float32]
    # gradients of the last backward (GCN grad_weight_ / grad_bias_; SAGE lin_l's, grad_weight_r_, lin's)
    var gw: List[Float32]
    var gb: List[Float32]
    var gwr: List[Float32]
    var gwp: List[Float32]
    var gbp: List[Float32]
    # SAGE's LSTM aggregation (lane w1088): its four weight arrays, then their gradients (x_cnn/shape_words.mojo
    # `sage_lstm_weights` words each); empty for every other layer
    var lw: List[Float32]
    var has_grad: Bool
    # the graph kept from a forward (x_cnn/graph_layer_run.mojo GraphStore's lists) and what it was made from: the edge
    # index's dtype word, edge count and bytes, the edge weights (given or not, their count and bytes)
    var has_graph: Bool
    var g_n: Int
    var g_nnz: Int
    var g_steps: Int       # the most neighbours a node has, for SAGE's LSTM aggregation (0 for every other layer)
    var src: List[Int32]
    var dst: List[Int32]
    var csr_f: List[Int32]
    var order_f: List[Int32]
    var csr_t: List[Int32]
    var order_t: List[Int32]
    var vals: List[Float32]
    var k_edge_dtype: Int
    var k_edge_count: Int
    var k_weighted: Bool
    var k_weight_count: Int
    var k_snapshot: List[UInt8]
    var k_weight_snapshot: List[UInt8]
    var k_loaded: Bool     # a load brought a cached graph's node count, edges and weights: the next forward makes it
    # the forward's held views and SAGE's saved buffers (SageSaved's lists)
    var has_fwd: Bool
    var fwd_resident: Bool
    var x_data: Int
    var x_n: Int
    var x_copy: List[Float32]
    var s_hp: List[Float32]
    var s_xs: List[Float32]
    var s_agg: List[Float32]
    var s_aux: List[Float32]
    var s_pre: List[Float32]
    var s_den: List[Float32]
    var s_nograph: List[Int32]
    var s_y: Int
    # the resident table (GPU column): handle and word count per `_R_*` slot; the graph attached
    var res_h: List[Int]
    var res_n: List[Int]
    var dev_attached: Bool
    var ones: List[Float32]
    # ---- MoEBlock
    var m_d: Int
    var m_f: Int
    var m_e: Int
    var m_k: Int
    var m_norm: Int
    var m_options: Int  # norm_topk_prob + 2 * hidden_act's code (sequence/moe_act.mojo): the word the entries take
    var router: List[Float32]
    var gate_up: List[Float32]
    var down: List[Float32]
    var version: Int
    var w_handle: Int
    var w_version: Int
    var m_t: Int
    var logits: List[Float32]
    var sel: List[Float32]
    var sel_i64: List[Int64]
    var has_sel_i64: Bool
    var routing: List[Float32]
    var has_routing: Bool
    var router_grad: List[Float32]
    var gate_up_grad: List[Float32]
    var down_grad: List[Float32]
    var y_scratch: List[Float32]
    # lane nn-graph2: the assigned weights' extents (Python's `layer.router = a` takes any shape; the forward checks
    # them: `_check`), and whether they are the block's (computed once per assignment, read once per call)
    var r_dims: List[Int]
    var gu_dims: List[Int]
    var dn_dims: List[Int]
    var m_shape_ok: Bool
    # lane nn-graph2: the routing outputs of a forward of a session tensor stay on the session's executor (Python
    # keeps them as device tensors): the session's C handle and the addresses of the three buffers (logits, picks,
    # weights) the layer allocated on that executor; read back on an attribute read only. They are the layer's own
    # buffers, never tensors of the session (`_moe_routing_drop` says why)
    var routing_dev: Bool
    var m_dev_session: Int
    var m_dev_bufs: List[Int]
    # ---- Embedding
    var e_v: Int
    var e_d: Int
    var e_pad: Int
    var e_plan: Int
    # lane w995: max_norm (e_renorm False: None), norm_type and scale_grad_by_freq, read once per call
    var e_renorm: Bool
    var e_max_norm: Float32
    var e_norm_type: Float32
    var e_freq: Bool
    var e_sparse: Bool  # sparse=True: kept, exported and saved; the gradient `backward` returns is dense, the same values
    var table: List[Float32]
    var token: Int
    var ids_scratch: List[Int32]
    var dy_scratch: List[Float32]
    # ---- every kind
    var scalars: List[Float64]
    var f32_scratch: List[Float32]
    var saved: List[Int64]  # lane w776: the words of one save

    def __init__(out self):
        self.saved = List[Int64]()
        self.kind = -1
        self.d = 0
        self.f = 0
        self.improved = False
        self.add_self_loops = True
        self.normalize = False
        self.bias = True
        self.cached = False
        self.aggr = 1
        self.root = True
        self.project = False
        self.w = List[Float32]()
        self.b = List[Float32]()
        self.wr = List[Float32]()
        self.wp = List[Float32]()
        self.bp = List[Float32]()
        self.gw = List[Float32]()
        self.gb = List[Float32]()
        self.gwr = List[Float32]()
        self.gwp = List[Float32]()
        self.gbp = List[Float32]()
        self.lw = List[Float32]()
        self.has_grad = False
        self.has_graph = False
        self.g_n = 0
        self.g_nnz = 0
        self.g_steps = 0
        self.src = List[Int32]()
        self.dst = List[Int32]()
        self.csr_f = List[Int32]()
        self.order_f = List[Int32]()
        self.csr_t = List[Int32]()
        self.order_t = List[Int32]()
        self.vals = List[Float32]()
        self.k_edge_dtype = -1
        self.k_edge_count = 0
        self.k_weighted = False
        self.k_weight_count = 0
        self.k_snapshot = List[UInt8]()
        self.k_weight_snapshot = List[UInt8]()
        self.k_loaded = False
        self.has_fwd = False
        self.fwd_resident = False
        self.x_data = 0
        self.x_n = 0
        self.x_copy = List[Float32]()
        self.s_hp = List[Float32]()
        self.s_xs = List[Float32]()
        self.s_agg = List[Float32]()
        self.s_aux = List[Float32]()
        self.s_pre = List[Float32]()
        self.s_den = List[Float32]()
        self.s_nograph = List[Int32]()
        self.s_y = 0
        self.res_h = List[Int]()
        self.res_n = List[Int]()
        self.dev_attached = False
        self.ones = List[Float32]()
        self.m_d = 0
        self.m_f = 0
        self.m_e = 0
        self.m_k = 0
        self.m_norm = 1
        self.m_options = 1
        self.router = List[Float32]()
        self.gate_up = List[Float32]()
        self.down = List[Float32]()
        self.version = 0
        self.w_handle = 0
        self.w_version = -1
        self.m_t = 0
        self.logits = List[Float32]()
        self.sel = List[Float32]()
        self.sel_i64 = List[Int64]()
        self.has_sel_i64 = False
        self.routing = List[Float32]()
        self.has_routing = False
        self.router_grad = List[Float32]()
        self.gate_up_grad = List[Float32]()
        self.down_grad = List[Float32]()
        self.y_scratch = List[Float32]()
        self.r_dims = List[Int]()
        self.gu_dims = List[Int]()
        self.dn_dims = List[Int]()
        self.m_shape_ok = True
        self.routing_dev = False
        self.m_dev_session = 0
        self.m_dev_bufs = List[Int]()
        self.e_v = 0
        self.e_d = 0
        self.e_pad = EMB_NO_PADDING_IDX
        self.e_plan = 2
        self.e_renorm = False
        self.e_max_norm = Float32(0.0)
        self.e_norm_type = Float32(2.0)
        self.e_freq = False
        self.e_sparse = False
        self.table = List[Float32]()
        self.token = 0
        self.ids_scratch = List[Int32]()
        self.dy_scratch = List[Float32]()
        self.scalars = List[Float64]()
        self.f32_scratch = List[Float32]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as NnGraphStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V2: the store became MemberStoreTable[NnGraphSlot] (generation / live moved from the slot
# to the store's cell); name and version moved together.
# V4 (lane w776): the slot gained `saved`. V5 (lane w995): Embedding's max_norm, norm_type, scale_grad_by_freq and sparse.
# V6 (lane w1030): the graph's key holds no address (`k_edge`, `k_weight`, `k_cached` out, `k_weighted`, `k_loaded` in).
# V7 (lane w1088): `lw`, `g_steps`.
comptime _STORE = MemberStore[NnGraphSlot, "MojolearnNnGraphLayerMemberStoreV7", 7, "layer", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[NnGraphSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


struct EmbeddingLayerTokens(Defaultable, Movable):
    """The door's resident-table token counter (bindings/embedding_layer_native_door.mojo `_EmbeddingTokens`, the
    same one-Int layout and the same process-wide name): one token per layer and per assignment of `weight`."""
    var next: Int

    def __init__(out self):
        self.next = 1


comptime _EMBEDDING_TOKENS = SharedSlot[EmbeddingLayerTokens, "MojolearnEmbeddingLayerTokensV1"]


def _mint(var slot_value: NnGraphSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_value^)


# ---------------------------------------------------------------------------------------------------------------
# the call's array block, dst block and values (WIRE_WAVE1_CONTRACT.md A2): read in place, once per call


struct NnArray(Copyable, Movable):
    """Array i of the call's block: its address (0: not given), rank, extents, MEMBER dtype, column-major bit and
    element count."""
    var data: Int
    var rank: Int
    var dims: List[Int]
    var dtype: Int
    var column_major: Bool
    var count: Int
    var copied: Bool  # lane w27-core: the core's copy for this call (MemberCall.array_is_copy), dies with the call

    def __init__(out self):
        self.data = 0
        self.rank = 0
        self.dims = List[Int]()
        self.dtype = MEMBER_F32
        self.column_major = False
        self.count = 0
        self.copied = False

    def given(self) -> Bool:
        return self.data != 0


def nn_array(call: _CallP, i: Int) raises -> NnArray:
    var a = NnArray()
    if i >= call[].array_count or call[].arrays == 0:
        return a^
    var at = _IP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if at == 0:
        return a^
    a.data = at
    a.copied = call[].array_is_copy(i)
    a.rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if call[].array_ranks != 0 else 0
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if call[].array_dtypes != 0 else MEMBER_F32
    a.dtype = word & MEMBER_DTYPE_MASK
    a.column_major = (word & _COLUMN_MAJOR) != 0
    if a.rank < 0 or a.rank > 8:
        raise Error("ValueError: mojolearn core: an array's rank must be in [0, 8]")
    var count = 1
    if a.rank > 0:
        if call[].array_shapes == 0 or _IP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i] == 0:
            raise Error("ValueError: mojolearn core: an array of rank " + String(a.rank) + " needs its shape")
        var extents = _I64P(unsafe_from_address=_IP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
        for k in range(a.rank):  # small-loop(rank: at most eight axes)
            var e = Int(extents[unsafe_offset=k])
            if e < 0:
                raise Error("ValueError: mojolearn core: an array extent must be nonnegative")
            a.dims.append(e)
            count *= e
    a.count = count
    return a^


def _array_key(call: _CallP, i: Int) -> String:
    """The caller's name of array i of a named block (`array_keys`), or "" when the block is positional."""
    if call[].array_keys == 0:
        return String("")
    var at = _IP(unsafe_from_address=call[].array_keys)[unsafe_offset=i]
    if at == 0:
        return String("")
    var p = _CSTR(unsafe_from_address=at)
    var text = String("")
    var k = 0
    while p[unsafe_offset=k] != 0:  # small-loop(the bytes of one array name)
        text += chr(Int(p[unsafe_offset=k]))
        k += 1
    return text^


def _value_truthy(call: _CallP, k: Int) -> Bool:
    """Python's truth of the method's final value k (`call.values`, C59): a BOOL / INT its integer, a FLOAT its
    number, a TEXT its length, None False."""
    if call[].values == 0 or k >= call[].value_count:
        return False
    ref v = _VP(unsafe_from_address=call[].values)[unsafe_offset=k]
    if v.kind == SCHEMA_VALUE_NONE:
        return False
    if v.kind == SCHEMA_VALUE_FLOAT:
        return v.number != 0.0
    if v.kind == SCHEMA_VALUE_TEXT:
        return v.text.byte_length() > 0
    return v.integer != 0


@always_inline
def _extent_text(dims: List[Int]) -> String:
    var text = String("(")
    for k in range(len(dims)):  # small-loop(rank)
        if k > 0:
            text += ", "
        text += String(dims[k])
    if len(dims) == 1:
        text += ","
    return text + ")"


struct NnOut(Movable):
    """One float32 output: the caller's dst k (no allocation) or a buffer the call's RESULT field takes."""
    var addr: Int
    var given: Bool
    var held: List[UInt8]

    def __init__(out self):
        self.addr = 0
        self.given = False
        self.held = List[UInt8]()


def nn_out_f32(call: _CallP, k: Int, count: Int, what: String) raises -> NnOut:
    """Output k of `count` float32 values: the caller's dst when given (its dtype float32 and its element count
    `count`, refused in words otherwise), else a zeroed buffer for a RESULT field (`nn_out_finish`)."""
    var o = NnOut()
    if call[].dsts != 0 and k < call[].dst_count:
        var at = _IP(unsafe_from_address=call[].dsts)[unsafe_offset=k]
        if at != 0:
            if call[].dst_dtypes != 0:
                var dt = Int(_I64P(unsafe_from_address=call[].dst_dtypes)[unsafe_offset=k]) & MEMBER_DTYPE_MASK
                if dt != MEMBER_F32:
                    raise Error("TypeError: mojolearn core: the output " + what
                        + " is float32; its dst dtype is MOJOLEARN_DTYPE_F32")
            if call[].dst_ranks != 0 and call[].dst_shapes != 0:
                var rank = Int(_I64P(unsafe_from_address=call[].dst_ranks)[unsafe_offset=k])
                var held = 1
                var sp = _IP(unsafe_from_address=call[].dst_shapes)[unsafe_offset=k]
                if sp != 0:
                    var extents = _I64P(unsafe_from_address=sp)
                    for j in range(rank):  # small-loop(rank)
                        held *= Int(extents[unsafe_offset=j])
                if rank > 0 and held != count:
                    raise Error("ValueError: mojolearn core: the output " + what + " holds " + String(count)
                        + " values; its dst holds " + String(held))
            o.addr = at
            o.given = True
            return o^
    o.held = List[UInt8](length=max(count, 1) * 4, fill=0)
    o.addr = Int(o.held.unsafe_ptr())
    return o^


def nn_out_finish(call: _CallP, var o: NnOut, var name: String, rows: Int, cols: Int) raises:
    """A RESULT field of an output the caller gave no dst for (rank 2 rows x cols; cols 0: a vector)."""
    if o.given or call[].result_sink == 0:
        return
    var held = List[UInt8]()
    swap(held, o.held)  # swap, not a field move: the aggregate stays whole (AGENTS.md part 6)
    var field = ResultArray(name^, MEMBER_F32, 2 if cols > 0 else 1, rows, cols, held^)
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


# ---------------------------------------------------------------------------------------------------------------
# input conversion (the doors' casts, where the door casts too)


def _col_strides(dims: List[Int]) -> List[Int]:
    """The column-major element stride of each axis (the product of the extents before it); once per call."""
    var strides = List[Int](length=len(dims), fill=1)
    var s = 1
    for a in range(len(dims)):  # small-loop(rank)
        strides[a] = s
        s *= dims[a] if dims[a] > 0 else 1
    return strides^


@always_inline
def _col_major_offset(dims: List[Int], strides: List[Int], flat: Int) -> Int:
    """The column-major element offset of C-order element `flat` of an array of extents `dims` (`strides` from
    `_col_strides`): the C-order digits from the last axis, each times its column-major stride. No allocation."""
    var offset = 0
    var rest = flat
    for a in range(len(dims) - 1, -1, -1):  # small-loop(rank)
        var e = dims[a] if dims[a] > 0 else 1
        offset += (rest % e) * strides[a]
        rest //= e
    return offset


def nn_real_to_f32(a: NnArray, mut scratch: List[Float32], what: String, refuse_double: Bool) raises -> Int:
    """Array `a` as C-ordered float32: its own address when it is float32 row-major (no copy), else a cast into
    `scratch` (its capacity kept across calls), as the doors cast a non-float32 or non-contiguous input
    (bindings/sequence_layer_buffer_pyapi_unpack.mojo `SequenceFloatBuffer`, embedding `_float_owned`). Float64 is
    refused when `refuse_double` (the sequence layers' rule)."""
    if a.dtype == MEMBER_F32 and not a.column_major:
        return a.data
    if refuse_double and a.dtype == MEMBER_F64:
        raise Error("TypeError: sequence layer: float64 is refused; pass float32")
    var n = a.count
    if len(scratch) != max(n, 1):
        scratch = List[Float32](length=max(n, 1), fill=0)
    var dst = scratch.unsafe_ptr()
    var dt = a.dtype
    if (dt != MEMBER_F32 and dt != MEMBER_F64 and dt != MEMBER_I32 and dt != MEMBER_I64 and dt != MEMBER_U8
            and dt != MEMBER_U32 and dt != MEMBER_I8):
        raise Error("TypeError: " + what + " requires an ordinary numeric buffer")
    var strides = _col_strides(a.dims) if a.column_major else List[Int]()
    # audit-nn: the dtype resolved ONCE, outside the element loop (was a six-way dtype branch per element)
    var out = Int(dst)
    if dt == MEMBER_F32:
        _cast_run[DType.float32](a, out, n, strides)
    elif dt == MEMBER_F64:
        _cast_run[DType.float64](a, out, n, strides)
    elif dt == MEMBER_I32:
        _cast_run[DType.int32](a, out, n, strides)
    elif dt == MEMBER_I64:
        _cast_run[DType.int64](a, out, n, strides)
    elif dt == MEMBER_U8:
        _cast_run[DType.uint8](a, out, n, strides)
    elif dt == MEMBER_U32:
        _cast_run[DType.uint32](a, out, n, strides)
    else:
        _cast_run[DType.int8](a, out, n, strides)
    return out


@always_inline
def _cast_run[dt: DType](a: NnArray, dst_address: Int, n: Int, strides: List[Int]):
    """One cast pass of `a`'s n elements of dtype `dt` into the float32 words at `dst_address` (C order; a
    column-major source read through its strides)."""
    var src = MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=a.data)
    var dst = _F32P(unsafe_from_address=dst_address)
    if a.column_major:
        for i in range(n):  # data movement of a cast input, as the door's cast (a column-major input)
            dst[unsafe_offset=i] = src[unsafe_offset=_col_major_offset(a.dims, strides, i)].cast[DType.float32]()
    else:
        for i in range(n):  # data movement of a cast input, as the door's cast (a non-float32 input)
            dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()


def nn_f32_only(a: NnArray, mut scratch: List[Float32], what: String) raises -> Int:
    """The graph door's `xcnn_f32(value, name)`: float32 only (refused by name, never converted), C-ordered (a
    column-major array copied, as the door copies a non-contiguous one)."""
    if a.dtype != MEMBER_F32:
        raise Error("TypeError: mojolearn: " + what
            + " must be native float32; convert it yourself so the bits that ran are bits you made")
    return nn_real_to_f32(a, scratch, what, False)


def nn_kept_f32(address: Int, count: Int, copied: Bool, mut kept: List[Float32]) -> Int:
    """THE LIFETIME RULE (lane w27-core; SAGEConv kept a column-major x's admitted copy for its next backward and the
    backward's gradient buffer landed on the freed storage): the float32 words at `address` as the state may read them
    AFTER this call. The caller's own buffer (`copied` False) stays borrowed (the C contract: kept alive until the next
    backward); the core's copy of this call (`copied`: it dies with the call) is copied once into `kept`, the state's
    own list (capacity kept across calls). A `kept` address is already the state's. One compare for a borrowed input."""
    if not copied or address == Int(kept.unsafe_ptr()):
        return address
    if len(kept) != max(count, 1):
        kept = List[Float32](length=max(count, 1), fill=0)
    if count > 0:
        unsafe_memcpy(dest=kept.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
    return Int(kept.unsafe_ptr())


# ---------------------------------------------------------------------------------------------------------------
# seeds


def _seed(w: _F64P, low: Int, loaded: Bool) raises -> UInt64:
    """random_state's 64-bit word from its two split32 halves (words low, low + 1), or, when the None flag (word
    low + 2) is set, the next of the process's default sequence (core/default_stream.mojo), so two layers of one shape
    differ and every run makes the same ones. A layer a model file fills (`loaded`, MEMBER_NEW_LOADED) takes none of
    it: seed 0, its draws replaced by the file's arrays. Once per construction."""
    if w[unsafe_offset=low + 2] != 0.0 and not loaded:
        return default_stream_layer_seed()
    return (UInt64(Int(w[unsafe_offset=low + 1])) << 32) | UInt64(Int(w[unsafe_offset=low]))


# ---------------------------------------------------------------------------------------------------------------
# GCNConv / SAGEConv: construction (bindings/xcnn_graph_native_door.mojo `_graph_init`, `_linear_init`)


def _uniform(mut values: List[Float32], count: Int, bound: Float64, seed: UInt64, offset: Int) raises -> Int:
    """`XseqStream.fill_uniform`: `count` float32 draws U(-bound, bound) at counter `offset`; the advanced counter."""
    values = List[Float32](length=max(count, 1), fill=0)
    if count:
        _ = uniform_init_f32(Int(values.unsafe_ptr()), count, -bound, bound, seed, UInt64(offset))
    return offset + count


def nn_graph_new(w: _F64P, count: Int, sage: Bool, loaded: Bool = False) raises -> NnGraphSlot:
    var slot = NnGraphSlot()
    slot.kind = NN_GRAPH_KIND_SAGE if sage else NN_GRAPH_KIND_GCN
    if count != (_SAGE_WORDS if sage else _GCN_WORDS):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + (String("SAGEConv") if sage else String("GCNConv")) + " member takes "
            + String(_SAGE_WORDS if sage else _GCN_WORDS) + " parameters")
    var d = Int(w[unsafe_offset=1])
    var f = Int(w[unsafe_offset=2])
    graph_run_check_channels(d, f)
    slot.d = d
    slot.f = f
    var seed = _seed(w, 8 if sage else 7, loaded)
    if not sage:
        slot.improved = w[unsafe_offset=3] != 0.0
        slot.normalize = w[unsafe_offset=5] != 0.0
        slot.add_self_loops = gcn_adds_loops(Int(w[unsafe_offset=4]), slot.normalize)
        slot.bias = w[unsafe_offset=6] != 0.0
        slot.cached = w[unsafe_offset=10] != 0.0
        # weight_ U(-b, b), b the Glorot bound, at counter 0; bias_ zeros
        _ = _uniform(slot.w, d * f, graph_run_gcn_bound(d, f), seed, 0)
        slot.b = List[Float32](length=f, fill=0)
    else:
        var code = Int(w[unsafe_offset=3])
        slot.aggr = 0 if code == 3 else code
        slot.normalize = w[unsafe_offset=4] != 0.0
        slot.root = w[unsafe_offset=5] != 0.0
        slot.bias = w[unsafe_offset=6] != 0.0
        slot.project = w[unsafe_offset=7] != 0.0
        slot.cached = w[unsafe_offset=11] != 0.0
        var bound = graph_run_fan_in_bound(d)
        # lin_l = Linear(d, f) on the child stream at counter 0 (weight_ then bias_), the stream advanced by one
        var child = xseq_stream_child_seed(seed, 0)
        graph_run_check_features(d, f)
        var lin_offset = _uniform(slot.w, f * d, bound, child, 0)
        _ = _uniform(slot.b, f, bound, child, lin_offset)
        if not slot.bias:
            slot.b = List[Float32](length=f, fill=0)
        # weight_r_ at counter 1
        var offset = _uniform(slot.wr, d * f, bound, seed, 1)
        if slot.project:
            var child_p = xseq_stream_child_seed(seed, offset)
            graph_run_check_features(d, d)
            var p_offset = _uniform(slot.wp, d * d, bound, child_p, 0)
            _ = _uniform(slot.bp, d, bound, child_p, p_offset)
        if slot.aggr == _AGGR_LSTM:
            # torch.nn.LSTM(d, d): every weight and bias U(-1 / sqrt(d), 1 / sqrt(d)), the fan-in bound, on a child
            # stream of its own
            var lstm = sage_lstm_weights(d)
            _ = _uniform(slot.lw, lstm, bound, xseq_stream_child_seed(seed, offset + 1), 0)
            slot.lw.extend(List[Float32](length=lstm, fill=0))
    slot.res_h = List[Int](length=_R_COUNT, fill=0)
    slot.res_n = List[Int](length=_R_COUNT, fill=0)
    _graph_scalars(slot)
    return slot^


def _graph_scalars(mut slot: NnGraphSlot):
    """SCALARS: [in_channels, out_channels, bias, cached, improved, add_self_loops, normalize, aggr, root_weight,
    project]."""
    slot.scalars = [Float64(slot.d), Float64(slot.f), Float64(Int(slot.bias)), Float64(Int(slot.cached)),
                    Float64(Int(slot.improved)), Float64(Int(slot.add_self_loops)), Float64(Int(slot.normalize)),
                    Float64(slot.aggr), Float64(Int(slot.root)), Float64(Int(slot.project))]


# ---------------------------------------------------------------------------------------------------------------
# GCNConv / SAGEConv: the resident table (GPU column)


def _res(slot: _SlotP, entry: EntryRef, which: Int, count: Int) raises -> Int:
    """`xcnn_res_get`: resident array `which` of `count` words (at least one), reallocated only when its size
    changes (the old one freed first). A fixed slot, no name lookup."""
    var n = max(count, 1)
    if slot[].res_h[which] != 0 and slot[].res_n[which] == n:
        return slot[].res_h[which]
    if slot[].res_h[which] != 0:
        var old: List[Int] = [slot[].res_h[which]]
        _ = xcnn_run_call(entry, XC_RES_FREE, old, List[Int]())
        slot[].res_h[which] = 0
        slot[].res_n[which] = 0
    var words: List[Int] = [n]
    var handle = xcnn_run_call(entry, XC_RES_ALLOC, List[Int](), words)
    slot[].res_h[which] = handle
    slot[].res_n[which] = n
    return handle


def _res_free_all(slot: _SlotP, entry: EntryRef):
    """`_Dev.free`: every resident array of the layer, best effort (a release never raises)."""
    for which in range(len(slot[].res_h)):  # driver-loop: over the layer's resident array slots
        var h = slot[].res_h[which]
        if h != 0:
            try:
                var old: List[Int] = [h]
                _ = xcnn_run_call(entry, XC_RES_FREE, old, List[Int]())
            except:
                pass
            slot[].res_h[which] = 0
            slot[].res_n[which] = 0


def _graph_attach(slot: _SlotP, entry: EntryRef, gcn: Bool) raises:
    """`_graph_dev`: the resident CSR views and values of the cached graph, uploaded once per graph. GCN's
    transposed values are computed from its forward values; SAGE's values are ones (both views)."""
    if slot[].dev_attached:
        return
    var n = slot[].g_n
    var nnz = slot[].g_nnz
    var vt = List[Float32](length=max(nnz, 1), fill=0)
    var ones = List[Float32]()
    var vf_addr = Int(slot[].vals.unsafe_ptr())
    var vt_addr = Int(vt.unsafe_ptr())
    if not gcn:
        ones = List[Float32](length=max(nnz, 1), fill=0)
        for i in range(nnz):  # data fill of the SAGE graph's ones, once per graph (the door's `_ones(nnz)`)
            ones[i] = 1
        vf_addr = Int(ones.unsafe_ptr())
        vt_addr = vf_addr
    var count = max(nnz, 1)
    var vf_h = _res(slot, entry, _R_VALS_F, count)
    var vt_h = _res(slot, entry, _R_VALS_T, count)
    var attach = GraphDevAttach(
        slot[].res_h[_R_CSR_F], slot[].res_h[_R_CSR_T], Int(slot[].csr_f.unsafe_ptr()),
        Int(slot[].csr_t.unsafe_ptr()), n, nnz, vf_addr if gcn else 0, gcn,
        Int(slot[].order_f.unsafe_ptr()) if gcn else 0, Int(slot[].order_t.unsafe_ptr()) if gcn else 0,
        vt_addr if gcn else 0, vf_addr, count, vf_h, vt_addr, count, vt_h)
    # the old views leave the table before the run that frees them
    slot[].res_h[_R_CSR_F] = 0
    slot[].res_n[_R_CSR_F] = 0
    slot[].res_h[_R_CSR_T] = 0
    slot[].res_n[_R_CSR_T] = 0
    var made = graph_dev_attach_run(entry, attach)
    var words = max(graph_run_csr_words(n, nnz), 1)
    slot[].res_h[_R_CSR_F] = made[0]
    slot[].res_n[_R_CSR_F] = words
    slot[].res_h[_R_CSR_T] = made[1]
    slot[].res_n[_R_CSR_T] = words
    slot[].dev_attached = True
    _ = vt^
    _ = ones^


# ---------------------------------------------------------------------------------------------------------------
# GCNConv / SAGEConv: the edge index and the graph cache (`_edge_view`, `_graph_key`, `_key_matches`)


@fieldwise_init
struct NnEdges(Copyable, Movable):
    var words: GraphEdgeWords
    var dtype_word: Int
    var nbytes: Int


def _edge_view(e: NnArray) raises -> NnEdges:
    """The admitted (2, E) edge index as `GraphEdgeWords` (address, byte strides of a row and of an edge, E, the
    item width, the cast kind of its dtype, little-endian): the door's `_edge_view` / `_edge_words`. Integer and
    float dtypes are taken (`cast_in_kind`); a column-major array is read through its strides."""
    if not e.given():
        raise Error("TypeError: forward() missing required argument: 'edge_index'")
    graph_run_check_edge_layout(e.dims)
    return _edge_words(e.data, e.dims[1], e.dtype, e.column_major)


def _edge_words(data: Int, count: Int, dt: Int, column_major: Bool) raises -> NnEdges:
    """`_edge_view` over `count` edges at `data`: a call's array, or the bytes a loaded layer keeps."""
    var item: Int
    var kind: Int
    if dt == MEMBER_I64:
        item = 8
        kind = CAST_KIND_SIGNED
    elif dt == MEMBER_I32:
        item = 4
        kind = CAST_KIND_SIGNED
    elif dt == MEMBER_I8:
        item = 1
        kind = CAST_KIND_SIGNED
    elif dt == MEMBER_U8:
        item = 1
        kind = CAST_KIND_UNSIGNED
    elif dt == MEMBER_U32:
        item = 4
        kind = CAST_KIND_UNSIGNED
    elif dt == MEMBER_F32:
        item = 4
        kind = CAST_KIND_FLOAT
    elif dt == MEMBER_F64:
        item = 8
        kind = CAST_KIND_FLOAT
    else:
        raise Error("TypeError: edge_index requires a real numeric buffer")
    var row_step = count * item
    var edge_step = item
    if column_major:
        row_step = item
        edge_step = 2 * item
    var words = GraphEdgeWords(data, row_step, edge_step, count, item, kind, True)
    return NnEdges(words, dt | (_COLUMN_MAJOR if column_major else 0), 2 * count * item)


def _snapshot(address: Int, nbytes: Int) -> List[UInt8]:
    var bytes = List[UInt8](length=max(nbytes, 1), fill=0)
    if nbytes > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=_CSTR(unsafe_from_address=address), count=nbytes)
    return bytes^


@always_inline
def _bytes_at(kept: List[UInt8]) -> Int:
    """The address of the state's own bytes of an edge index or of edge weights (`_snapshot`)."""
    return Int(kept.unsafe_ptr())


def _key_matches(slot: _SlotP, n: Int, edges: NnEdges, weight: Int, weight_count: Int) -> Bool:
    """Whether the kept graph is this call's: the node count, the edge index's layout and the weights' count, then every
    byte of both against the state's copies (`host_bytes_equal`, split across the host pool). Where the arrays lie
    decides nothing: the same edges in a new array are the same graph, other edges in a reused one are not. Once per
    forward."""
    if not slot[].has_graph or slot[].g_n != n:
        return False
    if slot[].k_edge_dtype != edges.dtype_word or slot[].k_edge_count != edges.words.count:
        return False
    if slot[].k_weighted != (weight != 0) or slot[].k_weight_count != weight_count:
        return False
    if edges.nbytes > 0 and not host_bytes_equal(edges.words.base, _bytes_at(slot[].k_snapshot), edges.nbytes):
        return False
    if weight != 0 and weight_count > 0:
        if not host_bytes_equal(weight, _bytes_at(slot[].k_weight_snapshot), weight_count * 4):
            return False
    return True


@always_inline
def _graph_keeps(slot: _SlotP) -> Bool:
    """cached=True, PyTorch Geometric's meaning: the graph of the first forward serves every later one, whatever edges
    they are given. GCNConv keeps its normalized adjacency, so with normalize=False it keeps nothing (gcn_conv.py
    `forward`); SAGEConv, whose reference has no such option, keeps the graph's structure."""
    return slot[].cached and (slot[].kind != NN_GRAPH_KIND_GCN or slot[].normalize)


def _graph_ready(slot: _SlotP, entry: EntryRef, n: Int, edges: NnEdges, weight: Int, weight_count: Int) raises:
    """The graph a forward of n nodes runs over, in the state: the kept one (`_graph_keeps`), else this call's, made when
    it is not the last one's. `weight`: the float32 edge weights (0: none). Once per forward."""
    var gcn = slot[].kind == NN_GRAPH_KIND_GCN
    if _graph_keeps(slot) and (slot[].has_graph or slot[].k_loaded):
        if slot[].g_n != n:
            raise Error("ValueError: mojolearn." + _name(slot[].kind) + ": cached=True keeps the graph of the first "
                + "forward, which had " + String(slot[].g_n) + " nodes, and x has " + String(n)
                + "; set cached to False for a layer that is given different graphs")
        if slot[].k_loaded:
            # a loaded layer: its graph made from the edges and weights it was saved with
            var kept = _edge_words(_bytes_at(slot[].k_snapshot), slot[].k_edge_count,
                                   slot[].k_edge_dtype & ~_COLUMN_MAJOR, (slot[].k_edge_dtype & _COLUMN_MAJOR) != 0)
            var kept_weight = _bytes_at(slot[].k_weight_snapshot) if slot[].k_weighted else 0
            _graph_build(slot, entry, n, kept, kept_weight, slot[].k_weight_count, gcn)
        return
    if not _key_matches(slot, n, edges, weight, weight_count):
        _graph_build(slot, entry, n, edges, weight, weight_count, gcn)


def _graph_build(slot: _SlotP, entry: EntryRef, n: Int, edges: NnEdges, weight: Int, weight_count: Int,
                 gcn: Bool) raises:
    """The graph built over native storage (`GraphTableCalls`; the door's `_gcn_graph` / the SAGE branch), its lists
    taken by the state (swapped: no copy), and the state's copies of the edges and weights it was made from."""
    var calls = GraphTableCalls(entry)
    var built = graph_edges_words_run(calls, edges.words, n)
    var store = GraphStore()
    comptime graph_route = not MEMBER_ROUTE_COLUMN_HOST
    if gcn:
        var wv = gcn_graph_weights(calls, built, weight, weight_count)
        store = gcn_graph_store_finish(calls, built, wv[0], wv[1], n, slot[].normalize, slot[].add_self_loops,
                                       slot[].improved, graph_route)
    else:
        store = sage_graph_store_finish(calls, built, n)
        if slot[].aggr == _AGGR_LSTM:
            slot[].g_steps = sage_lstm_steps(store.csr_f, n)
    slot[].g_n = store.n
    slot[].g_nnz = store.nnz
    swap(slot[].src, store.src)
    swap(slot[].dst, store.dst)
    swap(slot[].csr_f, store.csr_f)
    swap(slot[].order_f, store.order_f)
    swap(slot[].csr_t, store.csr_t)
    swap(slot[].order_t, store.order_t)
    if store.has_vals:
        swap(slot[].vals, store.vals)
    slot[].k_edge_dtype = edges.dtype_word
    slot[].k_edge_count = edges.words.count
    slot[].k_weighted = weight != 0
    slot[].k_weight_count = weight_count
    if not slot[].k_loaded:  # (a loaded layer's copies are the ones the graph was just made from)
        slot[].k_snapshot = _snapshot(edges.words.base, edges.nbytes)
        slot[].k_weight_snapshot = _snapshot(weight, weight_count * 4) if weight != 0 else List[UInt8]()
    slot[].k_loaded = False
    slot[].has_graph = True
    slot[].dev_attached = False


def _graph_x(slot: _SlotP, call: _CallP) raises -> Tuple[Int, Int]:
    """The forward's x: (address, n). Float32 only, (n, in_channels) (the door's `graph_run_check_graph_x`)."""
    var x = nn_array(call, 0)
    if not x.given():
        raise Error("TypeError: forward() missing required argument: 'x'")
    var address = nn_f32_only(x, slot[].x_copy, "x")
    # GCNConv / SAGEConv keep x for the next backward (`x_data`): a copy the core made for this call is owned
    address = nn_kept_f32(address, x.count, x.copied, slot[].x_copy)
    graph_run_check_graph_x(x.dims, slot[].d)
    return (address, x.dims[0])


# ---------------------------------------------------------------------------------------------------------------
# GCNConv


def _gcn_forward(slot: _SlotP, call: _CallP) raises:
    var entry = call[].route.entry
    var xn = _graph_x(slot, call)
    var x_addr = xn[0]
    var n = xn[1]
    var edges = _edge_view(nn_array(call, 1))
    var weight = 0
    var weight_count = 0
    var ew = nn_array(call, 2)
    if ew.given():
        weight = nn_f32_only(ew, slot[].f32_scratch, "edge_weight")
        weight_count = ew.count
    _graph_ready(slot, entry, n, edges, weight, weight_count)
    var f = slot[].f
    var d = slot[].d
    var nnz = slot[].g_nnz
    var o = nn_out_f32(call, 0, n * f, "out")
    var b_addr = Int(slot[].b.unsafe_ptr()) if slot[].bias else 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        gcn_forward_host_run(entry, x_addr, Int(slot[].w.unsafe_ptr()), b_addr, Int(slot[].vals.unsafe_ptr()),
                             Int(slot[].csr_f.unsafe_ptr()), o.addr, n, f, d, nnz)
        slot[].fwd_resident = False
    else:
        # the resident form (`_gcn_forward_dev`): the graph attached once, x up, h and o resident, y down
        _graph_attach(slot, entry, True)
        var xh = _res(slot, entry, _R_X, n * d)
        var hh = _res(slot, entry, _R_H, n * f)
        var oh = _res(slot, entry, _R_O, n * f)
        gcn_forward_dev_run(entry, x_addr, n * d, xh, Int(slot[].w.unsafe_ptr()), hh, slot[].res_h[_R_VALS_F],
                            slot[].res_h[_R_CSR_F], oh, slot[].bias, b_addr, o.addr, False, n, f, d, nnz)
        slot[].fwd_resident = True
    # the held view of x (module note: the door keeps the array object)
    slot[].x_data = x_addr
    slot[].x_n = n
    slot[].has_fwd = True
    nn_out_finish(call, o^, "out", n, f)  # the schema's output name (lane fix-csmoke)


def _graph_gradient(slot: _SlotP, call: _CallP) raises -> Int:
    """`_graph_gradient`: after a forward, grad_out float32 (n, out_channels)."""
    if not slot[].has_fwd or not slot[].has_graph:
        raise Error("RuntimeError: graph backward requires a prior forward")
    var g = nn_array(call, 0)
    if not g.given():
        raise Error("TypeError: backward() missing required argument: 'grad_out'")
    var address = nn_f32_only(g, slot[].f32_scratch, "grad_out")
    graph_run_check_gradient([slot[].x_n, slot[].d], g.dims, slot[].f)
    return address


@always_inline
def _sized(mut values: List[Float32], count: Int):
    """`values` holding `count` zeroed words (no allocation when its length already is `count`)."""
    if len(values) != count:
        values = List[Float32](length=count, fill=0)
    else:
        for i in range(count):  # data fill of a reused gradient buffer (the door allocated a zeroed array)
            values[i] = 0


def _gcn_backward(slot: _SlotP, call: _CallP) raises:
    var entry = call[].route.entry
    var g = _graph_gradient(slot, call)
    var n = slot[].x_n
    var d = slot[].d
    var f = slot[].f
    var nnz = slot[].g_nnz
    _sized(slot[].gw, f * d)
    _sized(slot[].gb, f)
    var dx = nn_out_f32(call, 0, n * d, "grad_x")
    var bias = slot[].bias
    var b_addr = Int(slot[].b.unsafe_ptr()) if bias else 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var calls = GraphTableCalls(entry)
        gcn_backward_host_run(calls, Int(slot[].csr_t.unsafe_ptr()), Int(slot[].order_f.unsafe_ptr()),
                              Int(slot[].order_t.unsafe_ptr()), Int(slot[].vals.unsafe_ptr()), nnz, n, d, f, g,
                              slot[].x_data, Int(slot[].w.unsafe_ptr()), bias, b_addr, Int(slot[].gw.unsafe_ptr()),
                              Int(slot[].gb.unsafe_ptr()), dx.addr)
    else:
        if not slot[].fwd_resident:
            raise Error("RuntimeError: graph backward requires a prior forward")
        var gh = _res(slot, entry, _R_G, n * f)
        var ones_h = 0
        if bias:
            # `_resident_ones`: n ones, uploaded only when the size changes
            var words = max(n, 1)
            if slot[].res_h[_R_ONES] == 0 or slot[].res_n[_R_ONES] != words:
                slot[].ones = List[Float32](length=words, fill=1)
                var h = _res(slot, entry, _R_ONES, words)
                xcnn_run_upload(entry, h, Int(slot[].ones.unsafe_ptr()), words)
            ones_h = slot[].res_h[_R_ONES]
        var hh = _res(slot, entry, _R_H, n * f)
        var oh = _res(slot, entry, _R_O, n * f)
        var dh = _res(slot, entry, _R_DH, n * f)
        var addrs: List[Int] = [
            gh, slot[].res_h[_R_X], hh, oh, Int(slot[].w.unsafe_ptr()), Int(slot[].gw.unsafe_ptr()), dx.addr, dh,
            slot[].res_h[_R_VALS_T], slot[].res_h[_R_CSR_T], b_addr, Int(slot[].gb.unsafe_ptr()) if bias else 0,
            ones_h,
        ]
        gcn_backward_dev_run(entry, g, n * f, addrs, n, d, f, nnz, bias, False, 1 if bias else 0)
    slot[].has_grad = True
    nn_out_finish(call, dx^, "grad_x", n, d)  # the schema's output name (lane fix-csmoke)


# ---------------------------------------------------------------------------------------------------------------
# SAGEConv


def _sage_resident() -> Bool:
    """Whether the layer runs on resident arrays: a GPU image, whatever its configuration."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return True


def _sage_forward(slot: _SlotP, call: _CallP) raises:
    var entry = call[].route.entry
    var xn = _graph_x(slot, call)
    var x_addr = xn[0]
    var n = xn[1]
    var edges = _edge_view(nn_array(call, 1))
    _graph_ready(slot, entry, n, edges, 0, 0)
    var d = slot[].d
    var f = slot[].f
    var nnz = slot[].g_nnz
    var o = nn_out_f32(call, 0, n * f, "out")
    var wl = Int(slot[].w.unsafe_ptr())
    var bl = Int(slot[].b.unsafe_ptr())
    var wr = Int(slot[].wr.unsafe_ptr()) if slot[].root else 0
    var lstm = slot[].aggr == _AGGR_LSTM
    if lstm and nnz < 1:
        raise Error("ValueError: SAGEConv: aggr='lstm' needs at least one edge (an LSTM runs over the neighbours)")
    if _sage_resident():
        # `_sage_forward_dev`
        _graph_attach(slot, entry, False)
        var xh = _res(slot, entry, _R_X, n * d)
        var aggh = _res(slot, entry, _R_AGG, n * d)
        var graph_kind = -1  # sum and mean: SpMM; the others: a graph operation, over a block its backward reads
        var auxh = 0
        if slot[].aggr == 2 or slot[].aggr == _AGGR_SOFTMAX:
            graph_kind = 0 if slot[].aggr == 2 else GRAPH_OP_SOFTMAX
            auxh = _res(slot, entry, _R_MAXAUX, 2 * n * d)
        elif lstm:
            graph_kind = GRAPH_OP_LSTM
            auxh = _res(slot, entry, _R_MAXAUX, sage_lstm_state_words(n, d, slot[].g_steps))
        var project = slot[].project
        var vals_word = 0 if graph_kind >= 0 else slot[].res_h[_R_VALS_F]
        var csr_word = slot[].res_h[_R_CSR_F]
        var norm = slot[].normalize
        var root = slot[].root
        var pre_word = _res(slot, entry, _R_PRE, n * f) if norm else 0
        var ol_word = pre_word if (norm and not root) else _res(slot, entry, _R_OL, n * f)
        var r_word = _res(slot, entry, _R_R, n * f) if root else 0
        var den_word = _res(slot, entry, _R_DEN, n) if norm else 0
        var y_word = _res(slot, entry, _R_Y, n * f) if norm else 0
        var io = SageDevIo(x_addr, n * d, xh, aggh, auxh, vals_word, csr_word, wl, bl, ol_word, wr, r_word, pre_word,
                           den_word, y_word, o.addr, Int(slot[].wp.unsafe_ptr()) if project else 0,
                           Int(slot[].bp.unsafe_ptr()) if project else 0,
                           _res(slot, entry, _R_HP, n * d) if project else 0,
                           _res(slot, entry, _R_XS, n * d) if project else 0,
                           Int(slot[].lw.unsafe_ptr()) if lstm else 0, slot[].g_steps)
        sage_forward_dev_run(entry, io, graph_kind, slot[].aggr == 1, norm, root, False, n, d, f, nnz)
        slot[].fwd_resident = True
    else:
        # the host form, the CPU column's (x_cnn/graph_layer_run.mojo `sage_forward_host_run`)
        var saved = SageSaved(SageShape(n, d, f, nnz, slot[].aggr, slot[].normalize, slot[].root, slot[].project,
                                        slot[].g_steps))
        var entries = SageEntries(entry, entry, entry, entry)
        var weights = SageWeights(wl, bl, wr, Int(slot[].wp.unsafe_ptr()) if slot[].project else 0,
                                  Int(slot[].bp.unsafe_ptr()) if slot[].project else 0,
                                  Int(slot[].lw.unsafe_ptr()) if lstm else 0)
        sage_forward_host_run(entries, x_addr, Int(slot[].csr_f.unsafe_ptr()), weights, o.addr, saved)
        swap(slot[].s_hp, saved.hp)
        swap(slot[].s_xs, saved.xs)
        swap(slot[].s_agg, saved.agg)
        swap(slot[].s_aux, saved.aux)
        swap(slot[].s_pre, saved.pre)
        swap(slot[].s_den, saved.den)
        swap(slot[].s_nograph, saved.nograph)
        # with normalize, the backward reads the returned output: the caller's dst, a HELD VIEW (module note); a
        # RESULT-field output is the call's own buffer, so it is kept in the state's scratch instead
        slot[].s_y = saved.y
        slot[].fwd_resident = False
    slot[].x_data = x_addr
    slot[].x_n = n
    slot[].has_fwd = True
    if not slot[].fwd_resident and slot[].normalize and not o.given:
        slot[].y_scratch = List[Float32](length=max(n * f, 1), fill=0)
        if n * f > 0:
            unsafe_memcpy(dest=slot[].y_scratch.unsafe_ptr(), src=_F32P(unsafe_from_address=o.addr), count=n * f)
        slot[].s_y = Int(slot[].y_scratch.unsafe_ptr())
    nn_out_finish(call, o^, "out", n, f)  # the schema's output name (lane fix-csmoke)


def _sage_backward(slot: _SlotP, call: _CallP) raises:
    var entry = call[].route.entry
    var g = _graph_gradient(slot, call)
    var n = slot[].x_n
    var d = slot[].d
    var f = slot[].f
    var nnz = slot[].g_nnz
    var kind = slot[].aggr
    var norm = slot[].normalize
    var root = slot[].root
    _sized(slot[].gw, f * d)
    _sized(slot[].gb, f)
    if root:
        _sized(slot[].gwr, f * d)
    var dx = nn_out_f32(call, 0, n * d, "grad_x")
    var wl = Int(slot[].w.unsafe_ptr())
    var bl = Int(slot[].b.unsafe_ptr())
    var wr = Int(slot[].wr.unsafe_ptr()) if root else 0
    var gwr = Int(slot[].gwr.unsafe_ptr()) if root else 0
    var project = slot[].project
    if project:
        _sized(slot[].gwp, d * d)
        _sized(slot[].gbp, d)
    var lstm = Int(slot[].lw.unsafe_ptr()) if kind == _AGGR_LSTM else 0
    if slot[].fwd_resident:
        # `_sage_backward_dev`
        var gh = _res(slot, entry, _R_G, n * f)
        var outh = 0
        var preh = 0
        var gpre = 0
        var denh = 0
        if norm:
            outh = slot[].res_h[_R_Y]
            denh = slot[].res_h[_R_DEN]
            preh = _res(slot, entry, _R_PRE, n * f)
            gpre = _res(slot, entry, _R_G2, n * f)
        else:
            outh = _res(slot, entry, _R_OL, n * f)
        var dagg = _res(slot, entry, _R_DAGG, n * d)
        var dxs = _res(slot, entry, _R_DXS, n * d)
        var dsc = _res(slot, entry, _R_DSC, n * d) if kind == 1 else 0
        var maxaux = slot[].res_h[_R_MAXAUX] if kind >= 2 else 0
        var grh = _res(slot, entry, _R_GR, n * d) if root else 0
        var addrs: List[Int] = [
            gh, slot[].res_h[_R_X], slot[].res_h[_R_AGG], outh, wl, bl, Int(slot[].gw.unsafe_ptr()),
            Int(slot[].gb.unsafe_ptr()), dagg, dx.addr, dxs, slot[].res_h[_R_VALS_F], slot[].res_h[_R_CSR_F],
            slot[].res_h[_R_VALS_T], slot[].res_h[_R_CSR_T], maxaux, dsc, wr, gwr, grh, preh, gpre, denh,
            slot[].res_h[_R_XS] if project else 0, slot[].res_h[_R_HP] if project else 0,
            Int(slot[].wp.unsafe_ptr()) if project else 0, Int(slot[].bp.unsafe_ptr()) if project else 0,
            Int(slot[].gwp.unsafe_ptr()) if project else 0, Int(slot[].gbp.unsafe_ptr()) if project else 0,
            _res(slot, entry, _R_DXS_P, n * d) if project else 0, _res(slot, entry, _R_DHP, n * d) if project else 0,
            0, _res(slot, entry, _R_DX_P, n * d) if project and root else 0, lstm,
        ]
        sage_backward_dev_run(entry, g, n * f, addrs, n, d, f, nnz, kind, norm, root, False, project, slot[].g_steps)
    else:
        var io = SageBackwardHost(
            g, slot[].x_data, Int(slot[].s_agg.unsafe_ptr()), wl, bl, Int(slot[].gw.unsafe_ptr()),
            Int(slot[].gb.unsafe_ptr()), dx.addr, slot[].s_y if norm else 0,
            Int(slot[].s_pre.unsafe_ptr()) if norm else 0, Int(slot[].s_den.unsafe_ptr()) if norm else 0,
            Int(slot[].s_nograph.unsafe_ptr()) if norm else 0, Int(slot[].s_aux.unsafe_ptr()) if kind >= 2 else 0,
            wr, gwr, Int(slot[].s_xs.unsafe_ptr()) if project else 0, Int(slot[].s_hp.unsafe_ptr()) if project else 0,
            Int(slot[].wp.unsafe_ptr()) if project else 0, Int(slot[].bp.unsafe_ptr()) if project else 0,
            Int(slot[].gwp.unsafe_ptr()) if project else 0, Int(slot[].gbp.unsafe_ptr()) if project else 0, lstm,
            slot[].g_steps)
        var calls = GraphTableCalls(entry)
        sage_backward_host_run(calls, Int(slot[].csr_f.unsafe_ptr()), Int(slot[].csr_t.unsafe_ptr()), nnz, n, d, f,
                               kind, norm, root, project, io)
    if not slot[].bias:
        # lin_l.grad_bias_ is zeros without a bias (the door replaces db)
        for i in range(f):  # data fill of f words
            slot[].gb[i] = 0
    slot[].has_grad = True
    nn_out_finish(call, dx^, "grad_x", n, d)  # the schema's output name (lane fix-csmoke)


# ---------------------------------------------------------------------------------------------------------------
# GCNConv / SAGEConv: state_dict, parameters, load_state_dict, cached (`xcnn_graph_state`, `_graph_cached_set`)


struct _Tensors(Movable):
    """The layer's named tensors in PyG's order: names, which state list each is (`_T_*`), rows and columns."""
    var names: List[String]
    var which: List[Int]
    var rows: List[Int]
    var cols: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.which = List[Int]()
        self.rows = List[Int]()
        self.cols = List[Int]()

    def add(mut self, var name: String, which: Int, rows: Int, cols: Int):
        self.names.append(name^)
        self.which.append(which)
        self.rows.append(rows)
        self.cols.append(cols)


comptime _T_W = 0
comptime _T_B = 1
comptime _T_WR = 2
comptime _T_WP = 3
comptime _T_BP = 4
comptime _T_LSTM = 5  # and 6, 7, 8: weight_ih_l0, weight_hh_l0, bias_ih_l0, bias_hh_l0, one after another in `lw`


def _lstm_at(d: Int, which: Int) -> Int:
    """Where the LSTM's array `which` (0 .. 3) starts in `lw`; 4: the arrays' end, where their gradients start."""
    if which <= 2:
        return 4 * d * d * which
    return 8 * d * d + 4 * d * (which - 2)


def _tensors(slot: _SlotP) -> _Tensors:
    var t = _Tensors()
    var d = slot[].d
    var f = slot[].f
    if slot[].kind == NN_GRAPH_KIND_GCN:
        if slot[].bias:
            t.add("bias", _T_B, f, 0)
        t.add("lin.weight", _T_W, f, d)
        return t^
    if slot[].aggr == _AGGR_LSTM:
        t.add("aggr_module.lstm.weight_ih_l0", _T_LSTM, 4 * d, d)
        t.add("aggr_module.lstm.weight_hh_l0", _T_LSTM + 1, 4 * d, d)
        t.add("aggr_module.lstm.bias_ih_l0", _T_LSTM + 2, 4 * d, 0)
        t.add("aggr_module.lstm.bias_hh_l0", _T_LSTM + 3, 4 * d, 0)
    if slot[].project:
        t.add("lin.weight", _T_WP, d, d)
        t.add("lin.bias", _T_BP, d, 0)
    t.add("lin_l.weight", _T_W, f, d)
    if slot[].bias:
        t.add("lin_l.bias", _T_B, f, 0)
    if slot[].root:
        t.add("lin_r.weight", _T_WR, f, d)
    return t^


def _put_tensor(slot: _SlotP, call: _CallP, which: Int, var name: String, rows: Int, cols: Int) raises:
    """One named tensor of the layer as a RESULT copy (a branch per state list: no pointer to a field kept)."""
    if which == _T_W:
        nn_put_copy(call, name^, slot[].w, rows, cols)
    elif which == _T_B:
        nn_put_copy(call, name^, slot[].b, rows, cols)
    elif which == _T_WR:
        nn_put_copy(call, name^, slot[].wr, rows, cols)
    elif which == _T_WP:
        nn_put_copy(call, name^, slot[].wp, rows, cols)
    elif which >= _T_LSTM:
        var part = List[Float32](capacity=rows * max(cols, 1))
        var at = _lstm_at(slot[].d, which - _T_LSTM)
        for i in range(rows * max(cols, 1)):  # small-loop(one weight array of the layer, copied once a state_dict call)
            part.append(slot[].lw[at + i])
        nn_put_copy(call, name^, part, rows, cols)
    else:
        nn_put_copy(call, name^, slot[].bp, rows, cols)


def _swap_tensor(slot: _SlotP, which: Int, mut values: List[Float32]):
    """The checked copy `values` published as the state list `which` (a swap: no copy)."""
    if which == _T_W:
        swap(slot[].w, values)
    elif which == _T_B:
        swap(slot[].b, values)
    elif which == _T_WR:
        swap(slot[].wr, values)
    elif which == _T_WP:
        swap(slot[].wp, values)
    elif which >= _T_LSTM:
        var at = _lstm_at(slot[].d, which - _T_LSTM)
        for i in range(_lstm_at(slot[].d, which - _T_LSTM + 1) - at):  # small-loop(one weight array, once a load)
            slot[].lw[at + i] = values[i]
    else:
        swap(slot[].bp, values)


def _graph_state_dict(slot: _SlotP, call: _CallP) raises:
    """state_dict / parameters / named_parameters: the tensors by PyG's names, as copies (RESULT fields in PyG's
    order). A cold API call."""
    var t = _tensors(slot)
    for k in range(len(t.names)):  # driver-loop: over the layer's named tensors
        _put_tensor(slot, call, t.which[k], t.names[k].copy(), t.rows[k], t.cols[k])


def _repr_keys(call: _CallP) -> String:
    """Python's repr of the list of the given keys: ['a', 'b']."""
    var text = String("[")
    for i in range(call[].array_count):  # small-loop(the given state-dict keys)
        if i > 0:
            text += ", "
        text += "'" + _array_key(call, i) + "'"
    return text + "]"


def _graph_load_state_dict(slot: _SlotP, call: _CallP) raises:
    """load_state_dict(sd), torch's strict=True: every name the layer has, no other, each float32 of its exact
    shape, all checked before any tensor changes (`xcnn_state_mapping`, `xcnn_graph_state`). A cold API call."""
    var what = String("GCNConv") if slot[].kind == NN_GRAPH_KIND_GCN else String("SAGEConv")
    if call[].array_keys == 0 and call[].array_count > 0:
        raise Error("TypeError: " + what + ".load_state_dict requires a dict of name to array")
    var t = _tensors(slot)
    var at = List[Int](length=len(t.names), fill=-1)
    for k in range(len(t.names)):  # driver-loop: over the layer's parameter names
        for i in range(call[].array_count):  # small-loop(the given keys)
            if _array_key(call, i) == t.names[k]:
                at[k] = i
        if at[k] < 0:
            raise Error("ValueError: " + what + ".load_state_dict: no entry '" + t.names[k] + "'")
    if call[].array_count != len(t.names):
        raise Error("ValueError: " + what + ".load_state_dict: unexpected keys in " + _repr_keys(call)
            + "; the layer takes " + String(len(t.names)) + " entries")
    var values = List[List[Float32]]()
    for k in range(len(t.names)):  # driver-loop: over the layer's named tensors (checked before any write)
        var a = nn_array(call, at[k])
        var scratch = List[Float32]()
        var address = nn_f32_only(a, scratch, t.names[k])
        var want = List[Int]()
        want.append(t.rows[k])
        if t.cols[k] > 0:
            want.append(t.cols[k])
        var same = len(a.dims) == len(want)
        if same:
            for j in range(len(want)):  # small-loop(rank 1 or 2)
                same = same and a.dims[j] == want[j]
        if not same:
            raise Error("ValueError: " + what + ".load_state_dict: '" + t.names[k] + "' has the wrong shape")
        var count = a.count
        var copy = List[Float32](length=max(count, 1), fill=0)
        if count > 0:
            unsafe_memcpy(dest=copy.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=count)
        values.append(copy^)
    for k in range(len(t.names)):  # driver-loop: over the checked tensors
        _swap_tensor(slot, t.which[k], values[k])


def _graph_cached_set(slot: _SlotP, call: _CallP) raises:
    """`layer.cached = value`: a new value is stored and the kept graph dropped, so the next forward makes its own; the
    value it already has changes nothing (a cached graph is kept). PyTorch Geometric's plain attribute leaves a kept
    graph in use after False; here False means what it says."""
    var cached = _value_truthy(call, 0)
    if cached == slot[].cached:
        return
    slot[].cached = cached
    slot[].has_graph = False
    slot[].k_loaded = False
    slot[].dev_attached = False
    _graph_scalars(slot[])


def _graph_export(slot: _SlotP, call: _CallP) raises:
    """EXPORT. SCALARS (`_graph_scalars`); FAMILY+0 weight_ (GCN) / lin_l.weight_ (SAGE) (f x d); +1 bias_ / lin_l
    bias_ (1 x f); +2 grad_weight_ / lin_l grad_weight_; +3 grad_bias_ / lin_l grad_bias_ (None before a
    backward); SAGE: +4 weight_r_ (None without root_weight); +5 grad_weight_r_; +6 lin weight_ (d x d; None without
    project); +7 lin bias_; +8 lin grad_weight_; +9 lin grad_bias_; +10 .. +13 the gradients of the LSTM aggregation's
    weight_ih_l0, weight_hh_l0 (4 d x d), bias_ih_l0 and bias_hh_l0 (1 x 4 d; None for another aggregation)."""
    var blocks = 5 if slot[].kind == NN_GRAPH_KIND_GCN else 15
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this layer member has " + String(blocks) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else _BLOCK_F0 + block - 1
    var none = MemberMatrix(0, 0, 0, MEMBER_NONE)
    var d = slot[].d
    var f = slot[].f
    var grad = slot[].has_grad
    var sage = slot[].kind == NN_GRAPH_KIND_SAGE
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_F0:
        call[].dst = MemberMatrix(Int(slot[].w.unsafe_ptr()), f, d)
    elif block == _BLOCK_F0 + 1:
        call[].dst = MemberMatrix(Int(slot[].b.unsafe_ptr()), 1, f)
    elif block == _BLOCK_F0 + 2:
        call[].dst = MemberMatrix(Int(slot[].gw.unsafe_ptr()), f, d) if grad else none
    elif block == _BLOCK_F0 + 3:
        call[].dst = MemberMatrix(Int(slot[].gb.unsafe_ptr()), 1, f) if grad else none
    elif sage and block == _BLOCK_F0 + 4:
        call[].dst = MemberMatrix(Int(slot[].wr.unsafe_ptr()), f, d) if slot[].root else none
    elif sage and block == _BLOCK_F0 + 5:
        call[].dst = MemberMatrix(Int(slot[].gwr.unsafe_ptr()), f, d) if (grad and slot[].root) else none
    elif sage and block == _BLOCK_F0 + 6:
        call[].dst = MemberMatrix(Int(slot[].wp.unsafe_ptr()), d, d) if slot[].project else none
    elif sage and block == _BLOCK_F0 + 7:
        call[].dst = MemberMatrix(Int(slot[].bp.unsafe_ptr()), 1, d) if slot[].project else none
    elif sage and block == _BLOCK_F0 + 8:
        call[].dst = MemberMatrix(Int(slot[].gwp.unsafe_ptr()), d, d) if (grad and slot[].project) else none
    elif sage and block == _BLOCK_F0 + 9:
        call[].dst = MemberMatrix(Int(slot[].gbp.unsafe_ptr()), 1, d) if (grad and slot[].project) else none
    elif sage and block > _BLOCK_F0 + 9 and block <= _BLOCK_F0 + 13:
        var which = block - _BLOCK_F0 - 10
        var at = Int(slot[].lw.unsafe_ptr()) + 4 * (_lstm_at(d, 4) + _lstm_at(d, which)) if len(slot[].lw) > 0 else 0
        if not grad or slot[].aggr != _AGGR_LSTM:
            call[].dst = none
        elif which < 2:
            call[].dst = MemberMatrix(at, 4 * d, d)
        else:
            call[].dst = MemberMatrix(at, 1, 4 * d)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: this layer member has no block " + String(block))
    call[].block = block
    call[].out_cols = blocks


# ---------------------------------------------------------------------------------------------------------------
# MoEBlock (bindings/sequence_moe_native_door.mojo)


def _moe_shape(slot: NnGraphSlot, index: Int) -> Tuple[Int, Int]:
    """`_shapes(words, index)` as (rows, columns of the flattened trailing axes): router (E, D), gate_up_proj
    (E, 2F * D), down_proj (E, D * F)."""
    if index == 0:
        return (slot.m_e, slot.m_d)
    if index == 1:
        return (slot.m_e, 2 * slot.m_f * slot.m_d)
    return (slot.m_e, slot.m_d * slot.m_f)


def nn_moe_new(w: _F64P, count: Int, loaded: Bool = False) raises -> NnGraphSlot:
    """`_initialize`: the dimensions (`_words`' checks, in its words), hidden_act's code, the three weights
    N(0, 0.02**2) from one counter-based stream (router, gate_up_proj, down_proj in turn)."""
    if count != _MOE_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MoEBlock member takes " + String(_MOE_WORDS) + " parameters")
    var slot = NnGraphSlot()
    slot.kind = NN_GRAPH_KIND_MOE
    var dims = List[Int]()
    for i in range(4):  # small-loop(the four dimensions D, F, E, k)
        var v = Int(w[unsafe_offset=1 + i])
        if v < 1 or v > _INT32_MAX:
            raise Error("ValueError: MoEBlock dimensions must be positive native sizes")
        dims.append(v)
    if dims[3] > dims[2] or dims[1] > _INT32_MAX // 2:
        raise Error("ValueError: MoEBlock: 1 <= top_k <= num_experts and valid intermediate size")
    var total = 1
    var sizes: List[Int] = [dims[0], 2 * dims[1], dims[2]]
    for i in range(3):  # small-loop(the weight extents)
        if total > _INT32_MAX // sizes[i]:
            raise Error("ValueError: MoEBlock weights exceed signed 32-bit indexing")
        total *= sizes[i]
    slot.m_d = dims[0]
    slot.m_f = dims[1]
    slot.m_e = dims[2]
    slot.m_k = dims[3]
    slot.m_norm = 1 if w[unsafe_offset=5] != 0.0 else 0
    slot.m_options = slot.m_norm + 2 * Int(w[unsafe_offset=6])
    _ = moe_options(slot.m_options)  # (refuses a code that is no activation's)
    var seed = _seed(w, 7, loaded)
    var offset = UInt64(0)
    for i in range(3):  # driver-loop: over the three initialized weight tensors
        var shape = _moe_shape(slot, i)
        var n = shape[0] * shape[1]
        var values = List[Float32](length=max(n, 1), fill=0)
        _ = normal_init_f32(Int(values.unsafe_ptr()), n, 0.0, 0.02, seed, offset)
        offset += UInt64(n)
        if i == 0:
            slot.router = values^
        elif i == 1:
            slot.gate_up = values^
        else:
            slot.down = values^
    slot.version = 3
    slot.r_dims = _moe_expected(slot, 0)
    slot.gu_dims = _moe_expected(slot, 1)
    slot.dn_dims = _moe_expected(slot, 2)
    slot.m_shape_ok = True
    slot.scalars = [Float64(slot.m_d), Float64(slot.m_f), Float64(slot.m_e), Float64(slot.m_k),
                    Float64(slot.m_norm)]
    return slot^


def _moe_expected(slot: NnGraphSlot, index: Int) -> List[Int]:
    """`_shapes(words, index)`: router (E, D), gate_up_proj (E, 2F, D), down_proj (E, D, F)."""
    if index == 0:
        return [slot.m_e, slot.m_d]
    if index == 1:
        return [slot.m_e, 2 * slot.m_f, slot.m_d]
    return [slot.m_e, slot.m_d, slot.m_f]


def _moe_shapes_ok(slot: NnGraphSlot) -> Bool:
    """`_check`'s shape test of the three held weights against the block (once per assignment)."""
    return (same_ints(slot.r_dims, _moe_expected(slot, 0)) and same_ints(slot.gu_dims, _moe_expected(slot, 1))
            and same_ints(slot.dn_dims, _moe_expected(slot, 2)))


def _moe_check(slot: _SlotP) raises:
    """`_check` at the forward / backward (bindings/sequence_moe_native_door.mojo :229-231): Python checks the
    weights' shapes when they are used, not when they are assigned. One Bool read per call."""
    if not slot[].m_shape_ok:
        raise Error("ValueError: MoEBlock weight shape does not match the block")


def _moe_weights(slot: _SlotP, entry: XseqNeuralEntry) raises -> Int:
    """`_weights`: the block's resident weight handle on a GPU column, made once per weight version (the old one
    freed first). The host image takes no handle (0: the entry reads the three host arrays)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    else:
        if slot[].w_handle != 0 and slot[].w_version == slot[].version:
            return slot[].w_handle
        _moe_release(slot, entry)
        var addresses: List[Int] = [Int(slot[].router.unsafe_ptr()), Int(slot[].gate_up.unsafe_ptr()),
                                    Int(slot[].down.unsafe_ptr())]
        var ints: List[Int] = [slot[].m_e, slot[].m_d, slot[].m_f]
        var handle = xseq_neural_run_call(entry, SEQ_MOE_WEIGHTS_PUT, addresses, ints, List[Float64]())
        slot[].w_handle = handle
        slot[].w_version = slot[].version
        return handle


def _moe_release(slot: _SlotP, entry: XseqNeuralEntry):
    """`_release`: the one resident weight handle freed, best effort."""
    if slot[].w_handle == 0:
        return
    try:
        var ints: List[Int] = [slot[].w_handle]
        _ = xseq_neural_run_call(entry, SEQ_MOE_WEIGHTS_FREE, List[Int](), ints, List[Float64]())
    except:
        pass
    slot[].w_handle = 0
    slot[].w_version = -1


def _moe_tokens(slot: _SlotP, count: Int, last: Int) raises -> Int:
    """`_input_shape` then the routing outputs' 32-bit bound: the token count."""
    var d = slot[].m_d
    if count > _INT32_MAX:
        # the old door's buffer bound (bindings/sequence_layer_buffer_pyapi_unpack.mojo:88): the MoE kernels index x
        # with Int32 words (sequence/moe_grouped.mojo n_cells = n_tok * D, sequence/moe_reg.mojo); once per call
        raise Error("ValueError: sequence layer input exceeds signed 32-bit indexing")
    if last != d or count == 0:
        raise Error("ValueError: MoEBlock: x must have nonempty shape (..., " + String(d) + ")")
    var t = count // d
    if t > _INT32_MAX // slot[].m_e or t > _INT32_MAX // slot[].m_k:
        raise Error("ValueError: MoEBlock routing output exceeds signed 32-bit indexing")
    return t


def _moe_routing_sized(slot: _SlotP, t: Int):
    """The routing outputs of `t` tokens (the door allocates three arrays per call; the state's lists are reused)."""
    var e = slot[].m_e
    var k = slot[].m_k
    if len(slot[].logits) != max(t * e, 1):
        slot[].logits = List[Float32](length=max(t * e, 1), fill=0)
    if len(slot[].sel) != max(t * k, 1):
        slot[].sel = List[Float32](length=max(t * k, 1), fill=0)
    if len(slot[].routing) != max(t * k, 1):
        slot[].routing = List[Float32](length=max(t * k, 1), fill=0)
    slot[].m_t = t
    slot[].has_sel_i64 = False
    _moe_routing_drop(slot)  # a host forward after a device one: the device routing buffers go (lane nn-graph2)


def _moe_forward(slot: _SlotP, call: _CallP) raises:
    """forward(x) (`_run`, host arrays): y, and the routing outputs kept."""
    _moe_check(slot)
    ref x = call[].x
    if not x.dense_host(MEMBER_F32):
        raise Error("TypeError: sequence layer: float64 is refused; pass float32")
    var count = x.rows * x.cols
    var last = (x.cols // x.steps) if x.steps > 1 else x.cols
    var t = _moe_tokens(slot, count, last)
    ref dst = call[].dst
    if not dst.dense_host(MEMBER_F32) or dst.rows * dst.cols != count:
        raise Error("ValueError: the MoEBlock output holds x's shape")
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    var ip: List[Int] = [t, slot[].m_d, slot[].m_f, slot[].m_e, slot[].m_k, slot[].m_options]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        ip.append(_moe_weights(slot, entry))
    _moe_routing_sized(slot, t)
    var addresses: List[Int] = [x.data, Int(slot[].router.unsafe_ptr()), Int(slot[].gate_up.unsafe_ptr()),
                                Int(slot[].down.unsafe_ptr()), dst.data, Int(slot[].logits.unsafe_ptr()),
                                Int(slot[].sel.unsafe_ptr()), Int(slot[].routing.unsafe_ptr())]
    _ = xseq_neural_run_call(entry, SEQ_MOE_FORWARD, addresses, ip, List[Float64]())
    slot[].has_routing = True


def _moe_backward(slot: _SlotP, call: _CallP) raises:
    """backward(x, dy) (`_run` backward, host arrays): dx, the three weight gradients and the routing outputs."""
    _moe_check(slot)
    var xa = nn_array(call, 0)
    var da = nn_array(call, 1)
    if not xa.given() or not da.given():
        raise Error("TypeError: backward() missing required arguments: 'x' and 'dy'")
    var x_addr = nn_real_to_f32(xa, slot[].f32_scratch, "sequence layer input", True)
    var last = xa.dims[len(xa.dims) - 1] if xa.rank > 0 else 1
    var t = _moe_tokens(slot, xa.count, last)
    var same = len(da.dims) == len(xa.dims)
    if same:
        for k in range(len(xa.dims)):  # small-loop(rank)
            same = same and da.dims[k] == xa.dims[k]
    if not same:
        raise Error("ValueError: MoEBlock: dy must have x's shape")
    var dy_addr = nn_real_to_f32(da, slot[].dy_scratch, "sequence layer input", True)
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    var ip: List[Int] = [t, slot[].m_d, slot[].m_f, slot[].m_e, slot[].m_k, slot[].m_options]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        ip.append(_moe_weights(slot, entry))
    _moe_routing_sized(slot, t)
    var dx = nn_out_f32(call, 0, xa.count, "dx")
    if len(slot[].y_scratch) != max(xa.count, 1):
        slot[].y_scratch = List[Float32](length=max(xa.count, 1), fill=0)
    var r = _moe_shape(slot[], 0)
    var g = _moe_shape(slot[], 1)
    var dn = _moe_shape(slot[], 2)
    _sized(slot[].router_grad, r[0] * r[1])
    _sized(slot[].gate_up_grad, g[0] * g[1])
    _sized(slot[].down_grad, dn[0] * dn[1])
    var addresses: List[Int] = [x_addr, Int(slot[].router.unsafe_ptr()), Int(slot[].gate_up.unsafe_ptr()),
        Int(slot[].down.unsafe_ptr()), dy_addr, dx.addr, Int(slot[].router_grad.unsafe_ptr()),
        Int(slot[].gate_up_grad.unsafe_ptr()), Int(slot[].down_grad.unsafe_ptr()), Int(slot[].y_scratch.unsafe_ptr()),
        Int(slot[].logits.unsafe_ptr()), Int(slot[].sel.unsafe_ptr()), Int(slot[].routing.unsafe_ptr())]
    _ = xseq_neural_run_call(entry, SEQ_MOE_BACKWARD, addresses, ip, List[Float64]())
    slot[].has_routing = True
    slot[].has_grad = True
    var rows = xa.count // slot[].m_d
    nn_out_finish(call, dx^, "dx", rows, slot[].m_d)  # the schema's output name (lane fix-csmoke)


def _moe_take(slot: _SlotP, call: _CallP, i: Int, index: Int, name: String, mut pending: List[Float32],
              mut dims: List[Int], check: Bool) raises:
    """One weight given by name: any real dtype cast to float32 (the door's MoEBuffer(copy=True)), its extents kept.
    `check` (load_state_dict, the door's `_load`): the exact shape checked here in its words; an attribute assignment
    (`seqmoe_setattr`) takes any shape and the forward checks it (`_moe_check`, lane nn-graph2)."""
    var a = nn_array(call, i)
    var scratch = List[Float32]()
    var address = nn_real_to_f32(a, scratch, "sequence layer input", False)
    if check and not same_ints(a.dims, _moe_expected(slot[], index)):
        raise Error("ValueError: MoEBlock: " + name + " has the wrong shape")
    pending = List[Float32](length=max(a.count, 1), fill=0)
    if a.count > 0:
        unsafe_memcpy(dest=pending.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=a.count)
    dims = a.dims.copy()


def _moe_set(slot: _SlotP, call: _CallP, require_all: Bool) raises:
    """load_state_dict(sd) (`require_all`: router, gate_up_proj and down_proj, each shape checked before any is
    published, `_load`) and set_weights (the door's attribute assignment: any of the three). Each publication
    bumps the weight version, so the next forward makes a new resident copy."""
    var names: List[String] = ["router", "gate_up_proj", "down_proj"]
    var at = List[Int](length=3, fill=-1)
    if call[].array_keys == 0:
        # rt-cnn (C smoke cfcc7709c5 p3nngraph2 :378): set_weights DECLARES router, gate_up_proj, down_proj (all
        # optional), so the C library hands the block in that declared order with no keys (capi `_block_into`: a given
        # name is matched there, an absent one is a null array); read by position. The by-name reading below found
        # no key, assigned nothing, and a wrong-shaped router was never refused at the forward
        for j in range(min(3, call[].array_count)):  # small-loop(the three declared weights)
            if nn_array(call, j).given():
                at[j] = j
    for i in range(call[].array_count if call[].array_keys != 0 else 0):  # small-loop(the given names)
        var key = _array_key(call, i)
        for j in range(3):  # small-loop(the three weight names)
            if key == names[j]:
                at[j] = i
    var pending = List[List[Float32]]()
    var pending_dims = List[List[Int]]()
    for j in range(3):  # driver-loop: over the three weights (checked before any is published)
        var values = List[Float32]()
        var dims = List[Int]()
        if at[j] < 0:
            if require_all:
                raise Error("KeyError: '" + names[j] + "'")
        else:
            _moe_take(slot, call, at[j], j, names[j], values, dims, require_all)
        pending.append(values^)
        pending_dims.append(dims^)
    for j in range(3):  # driver-loop: over the three weights
        if at[j] < 0:
            continue
        if j == 0:
            swap(slot[].router, pending[j])
            swap(slot[].r_dims, pending_dims[j])
        elif j == 1:
            swap(slot[].gate_up, pending[j])
            swap(slot[].gu_dims, pending_dims[j])
        else:
            swap(slot[].down, pending[j])
            swap(slot[].dn_dims, pending_dims[j])
        slot[].version += 1
    slot[].m_shape_ok = _moe_shapes_ok(slot[])


def _held_rows_cols(dims: List[Int]) -> Tuple[Int, Int]:
    """A held weight's (rows, columns of the flattened trailing axes): the array as assigned (any shape)."""
    if len(dims) == 0:
        return (1, 1)
    var rows = dims[0]
    var cols = 1
    for k in range(1, len(dims)):  # small-loop(rank)
        cols *= dims[k]
    return (rows, cols)


def _moe_export(slot: _SlotP, call: _CallP) raises:
    """EXPORT. SCALARS [D, F, E, k, norm_topk_prob]; FAMILY+0 router (E x D); +1 gate_up_proj (E x 2F*D); +2
    down_proj (E x D*F); +3 router_logits_ (t x E); +4 selected_experts_ (int64 t x k); +5 routing_weights_ (t x k)
    (asked by name before a forward: the door's AttributeError; by index: None); +6 router_grad_; +7
    gate_up_proj_grad_; +8 down_proj_grad_ (None before a backward)."""
    var blocks = 10
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    if by_index:
        if block < 0 or block >= blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MoEBlock member has " + String(blocks) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else _BLOCK_F0 + block - 1
    var none = MemberMatrix(0, 0, 0, MEMBER_NONE)
    var r = _moe_shape(slot[], 0)
    var g = _moe_shape(slot[], 1)
    var dn = _moe_shape(slot[], 2)
    var t = slot[].m_t
    if block >= _BLOCK_F0 + 3 and block <= _BLOCK_F0 + 5 and slot[].routing_dev:
        _moe_routing_fetch(slot)  # lane nn-graph2: a device forward's routing read back on this read only
    if block >= _BLOCK_F0 + 3 and block <= _BLOCK_F0 + 5 and not slot[].has_routing:
        if not by_index:
            raise Error("AttributeError: MoEBlock: call forward first")
        call[].dst = none
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_F0:
        var held = _held_rows_cols(slot[].r_dims)
        call[].dst = MemberMatrix(Int(slot[].router.unsafe_ptr()), held[0], held[1])
    elif block == _BLOCK_F0 + 1:
        var held = _held_rows_cols(slot[].gu_dims)
        call[].dst = MemberMatrix(Int(slot[].gate_up.unsafe_ptr()), held[0], held[1])
    elif block == _BLOCK_F0 + 2:
        var held = _held_rows_cols(slot[].dn_dims)
        call[].dst = MemberMatrix(Int(slot[].down.unsafe_ptr()), held[0], held[1])
    elif block == _BLOCK_F0 + 3:
        call[].dst = MemberMatrix(Int(slot[].logits.unsafe_ptr()), t, slot[].m_e)
    elif block == _BLOCK_F0 + 4:
        # `_routing(3)`: the picks as int64, cast once per forward on first read (the door caches it)
        if not slot[].has_sel_i64:
            var n = t * slot[].m_k
            slot[].sel_i64 = List[Int64](length=max(n, 1), fill=0)
            for i in range(n):  # data movement: the picks' float words to int64, once per forward
                slot[].sel_i64[i] = Int64(Int(slot[].sel[i]))
            slot[].has_sel_i64 = True
        call[].dst = MemberMatrix(Int(slot[].sel_i64.unsafe_ptr()), t, slot[].m_k, MEMBER_I64)
    elif block == _BLOCK_F0 + 5:
        call[].dst = MemberMatrix(Int(slot[].routing.unsafe_ptr()), t, slot[].m_k)
    elif block == _BLOCK_F0 + 6:
        call[].dst = MemberMatrix(Int(slot[].router_grad.unsafe_ptr()), r[0], r[1]) if slot[].has_grad else none
    elif block == _BLOCK_F0 + 7:
        call[].dst = MemberMatrix(Int(slot[].gate_up_grad.unsafe_ptr()), g[0], g[1]) if slot[].has_grad else none
    elif block == _BLOCK_F0 + 8:
        call[].dst = MemberMatrix(Int(slot[].down_grad.unsafe_ptr()), dn[0], dn[1]) if slot[].has_grad else none
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a MoEBlock member has no block " + String(block))
    call[].block = block
    call[].out_cols = blocks


# ---------------------------------------------------------------------------------------------------------------
# Embedding (bindings/embedding_layer_native_door.mojo; the image entries' word functions)


def nn_embedding_new(w: _F64P, count: Int, loaded: Bool = False) raises -> NnGraphSlot:
    """`_initialize` / `_pretrained`: the table's own float32 copy (pack matrix_words), its shape (V, d) checked,
    padding_idx within [-V, V) (a negative index counts from the end), the plan word. num_embeddings / embedding_dim
    -1: from the table (from_pretrained). No table (weight=None): N(0, 1) from the next seed of the process's default
    sequence (core/default_stream.mojo; seed 0 when a model file brings the table, `loaded`), the padding row zeroed,
    as torch.nn.Embedding initializes its own. max_norm, norm_type and scale_grad_by_freq (lane w995) are kept for
    the forward and the backward: max_norm a positive number (None: no renormalization), norm_type any number but
    a NaN (torch.norm's p), read only with max_norm, as torch reads it."""
    if count < _EMB_WORDS_BEFORE:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Embedding member takes at least " + String(_EMB_WORDS_BEFORE) + " parameters")
    var base = _embedding_base(w, count)
    if count < base:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Embedding member takes at least " + String(base) + " parameters")
    var slot = NnGraphSlot()
    if base == _EMB_WORDS:
        if w[unsafe_offset=9] != 0.0:
            var max_norm = w[unsafe_offset=10]
            if not (max_norm > 0.0) or max_norm - max_norm != 0.0:
                raise Error("ValueError: mojolearn Embedding: max_norm must be a positive finite number or None")
            var norm_type = w[unsafe_offset=11]
            if norm_type != norm_type:
                raise Error("ValueError: mojolearn Embedding: norm_type must be a number (the p of the p-norm; "
                    + "inf, -inf and 0 are served), not NaN")
            slot.e_renorm = True
            slot.e_max_norm = Float32(max_norm)
            slot.e_norm_type = Float32(norm_type)
            if not (slot.e_max_norm > Float32(0.0)) or slot.e_max_norm - slot.e_max_norm != Float32(0.0):
                raise Error("ValueError: mojolearn Embedding: max_norm must be a positive finite float32 number")
        elif w[unsafe_offset=11] == w[unsafe_offset=11]:
            slot.e_norm_type = Float32(w[unsafe_offset=11])  # (kept and saved; read only with max_norm)
        slot.e_freq = w[unsafe_offset=12] != 0.0
        slot.e_sparse = w[unsafe_offset=13] != 0.0
    slot.kind = NN_GRAPH_KIND_EMBEDDING
    var rows = Int(w[unsafe_offset=7])
    var cols = Int(w[unsafe_offset=8])
    var given = w[unsafe_offset=6] != 0.0
    var v = Int(w[unsafe_offset=1])
    var d = Int(w[unsafe_offset=2])
    if v == -1 and d == -1:
        if not given:
            raise Error("ValueError: mojolearn Embedding: weight is required; pass a table or use from_pretrained")
        if cols < 1:
            raise Error("ValueError: mojolearn Embedding: embeddings must be two-dimensional")
        v = rows
        d = cols
    if v < 1 or d < 1:
        raise Error("ValueError: mojolearn Embedding: num_embeddings and embedding_dim must be at least 1")
    if v > _INT32_MAX // d:
        raise Error("ValueError: mojolearn Embedding: the table exceeds native indexing")
    var pad = EMB_NO_PADDING_IDX
    if w[unsafe_offset=3] != 0.0:
        var index = Int(w[unsafe_offset=4])
        if index < -v or index >= v:
            raise Error("ValueError: mojolearn Embedding: padding_idx must be within [-V, V)")
        pad = index + v if index < 0 else index
    if given:
        # rt-cnn (C smoke cfcc7709c5 p3nngraph :180): the schema reader packs a matrix_words table as float32 values
        # TWO PER WORD (core/member_schema.mojo `_array_pack`, core/cluster_member_words.mojo
        # `member_words_append_f32`); this read one float64 per element and refused every table ("weight has an
        # unexpected shape")
        if rows != v or cols != d or count != base + member_words_f32_slots(v * d):
            raise Error("ValueError: mojolearn Embedding: weight has an unexpected shape")
    slot.e_v = v
    slot.e_d = d
    slot.e_pad = pad
    slot.e_plan = Int(w[unsafe_offset=5])
    if given:
        # the table's own float32 copy, one memcpy of its packed words, once per construction (the door's own copy)
        slot.table = member_words_take_f32(Int(w), base, v * d)
    else:
        # Embedding(num_embeddings, embedding_dim) with weight=None: torch.nn.Embedding's default table, N(0, 1),
        # drawn on the host by the core's counter-based generator (core/hotpath_impl_rows.mojo `normal_init_f32`)
        # at counter 0 of the process's next default seed, as Conv2d's unseeded weights are: the same bits on every
        # device and every run, and two tables of one shape differ (lane w714; the fixed seed 0 before).
        # torch also zeroes the padding_idx row of its default table (`_fill_padding_idx_with_zero`).
        slot.table = _embedding_table_drawn(v, d, pad, UInt64(0) if loaded else default_stream_layer_seed())
    _embedding_scalars(slot)
    return slot^


def _embedding_table_drawn(v: Int, d: Int, pad: Int, seed: UInt64) raises -> List[Float32]:
    """A (v, d) table of N(0, 1) draws at counter 0 of `seed`, its padding row zero (`nn_embedding_new`, `_embedding_reset`).
    Once per construction or reset."""
    var table = List[Float32](length=v * d, fill=0)
    _ = normal_init_f32(Int(table.unsafe_ptr()), v * d, 0.0, 1.0, seed, UInt64(0))
    if pad != EMB_NO_PADDING_IDX:
        for c in range(d):  # small-loop(the padding row's embedding_dim values, once per table)
            table[pad * d + c] = Float32(0)
    return table^


def _embedding_reset(slot: _SlotP) raises:
    """`reset_parameters()` as torch's: a new table from N(0, 1), the padding row zero, drawn from the next seed of the
    process's default sequence as a layer made with weight=None; the resident table is released, so the next forward
    uploads the new one under a new token."""
    var table = _embedding_table_drawn(slot[].e_v, slot[].e_d, slot[].e_pad, default_stream_layer_seed())
    _embedding_drop(slot)
    swap(slot[].table, table)


def _embedding_base(w: _F64P, count: Int) -> Int:
    """Where the table's values start in an Embedding's parameter words: _EMB_WORDS (the schema's rows since lane
    w995), or _EMB_WORDS_BEFORE for a block of the nine older words (the count tells them apart: the table's packed
    values follow the parameter words, and the two layouts differ by four words). Once per construction."""
    var slots = 0
    if w[unsafe_offset=6] != 0.0:
        var rows = Int(w[unsafe_offset=7])
        var cols = Int(w[unsafe_offset=8])
        if rows > 0 and cols > 0 and rows <= _INT32_MAX // cols:
            slots = member_words_f32_slots(rows * cols)
    if count == _EMB_WORDS_BEFORE + slots:
        return _EMB_WORDS_BEFORE
    return _EMB_WORDS


def _embedding_scalars(mut slot: NnGraphSlot):
    """SCALARS: [num_embeddings, embedding_dim, padding_idx (-1: None), plan (0 scan, 1 sort, 2 auto), max_norm (-1:
    None), norm_type, scale_grad_by_freq, sparse]."""
    slot.scalars = [Float64(slot.e_v), Float64(slot.e_d), Float64(slot.e_pad), Float64(slot.e_plan),
                    Float64(slot.e_max_norm) if slot.e_renorm else -1.0, Float64(slot.e_norm_type),
                    1.0 if slot.e_freq else 0.0, 1.0 if slot.e_sparse else 0.0]


def _embedding_drop(slot: _SlotP):
    """`_drop_table`: this layer's resident device table released (a GPU column), best effort; the next forward
    takes a new token."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if slot[].token > 0:
            try:
                _ = embedding_table_release_words(slot[].token)
            except:
                pass
    slot[].token = 0


def _embedding_token(slot: _SlotP) raises -> Int:
    """`_token`: this layer's table token from the process-wide counter (made once per layer and per weight
    assignment)."""
    if slot[].token == 0:
        var counter = _EMBEDDING_TOKENS.get_or_create_ptr()
        # lane concurrency: one atomic fetch-and-add (was a read then an increment with no lock: two layers on two
        # threads, or a layer and the Python door, could take the same token and share one resident table)
        var word = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=counter[].next)))
        slot[].token = Int(Atomic[Int64].fetch_add(word, Int64(1)))
    return slot[].token


def _embedding_ids(slot: _SlotP, a: NnArray) raises -> Int:
    """`_ids`: integer ids, any shape, nonempty, as int32 (an int32 row-major array read in place; any other
    integer dtype or layout cast into the state's scratch, its capacity kept: the door casts every call). Float and
    bool ids are refused."""
    if not a.given():
        raise Error("TypeError: forward() missing required argument: 'ids'")
    var dt = a.dtype
    if dt == MEMBER_F32 or dt == MEMBER_F64:
        raise Error("TypeError: mojolearn Embedding: ids must be integers; float and bool ids are refused")
    if dt != MEMBER_I32 and dt != MEMBER_I64 and dt != MEMBER_U8 and dt != MEMBER_U32 and dt != MEMBER_I8:
        raise Error("TypeError: Embedding requires native real numeric buffers")
    if a.count == 0:
        raise Error("ValueError: embedding indices must be nonempty")
    if dt == MEMBER_I32 and not a.column_major:
        return a.data
    var n = a.count
    if len(slot[].ids_scratch) != n:
        slot[].ids_scratch = List[Int32](length=n, fill=0)
    var source = a.data
    var packed = List[UInt8]()
    var code: Int
    var width: Int
    if dt == MEMBER_I8:
        code = 7
        width = 1
    elif dt == MEMBER_I32:
        code = 2
        width = 4
    elif dt == MEMBER_I64:
        code = 3
        width = 8
    elif dt == MEMBER_U8:
        code = 5
        width = 1
    else:
        code = 4
        width = 4
    if a.column_major:
        # C order first (the door packs a non-contiguous buffer)
        packed = List[UInt8](length=n * width, fill=0)
        var strides = _col_strides(a.dims)
        for i in range(n):  # data movement of a column-major id array into C order
            var at = _col_major_offset(a.dims, strides, i)
            unsafe_memcpy(dest=packed.unsafe_ptr().unsafe_offset(i * width), src=_CSTR(unsafe_from_address=a.data).unsafe_offset(at * width),
                          count=width)
        source = Int(packed.unsafe_ptr())
    var status = cast_elements(source, code, Int(slot[].ids_scratch.unsafe_ptr()), 2, n)
    if status != 0:
        embedding_cast_refusal(source, code, n)
    _ = packed^
    return Int(slot[].ids_scratch.unsafe_ptr())


# ---------------------------------------------------------------------------------------------------------------
# max_norm / norm_type and scale_grad_by_freq (lane w995, 2026-12-28; plan B.5, torch.nn.Embedding's parameters,
# refused before). A layer built without them takes none of the code below: `e_renorm` and `e_freq` are read once a
# call and its forward and backward are the bodies they were. The statements are autograd/embedding_ops.mojo's on
# every column:
#   max_norm            forward: torch.embedding_renorm_ first (the rows the ids name, scaled in place when their
#                       norm_type-norm exceeds max_norm), then the gather. A GPU column renormalizes the layer's
#                       resident device table (embedding/embedding_words_run.mojo embedding_forward_renorm_released:
#                       nothing uploaded a call but the ids); the CPU library works on the layer's own words.
#   scale_grad_by_freq  backward: the contract's fold with every term divided by its row's count in the batch, in the
#                       backward each column runs (a GPU column), or on the host executor (the CPU library).
# The refusals are the plain forward's and backward's, in their order.


def _embedding_forward_renorm_host(slot: _SlotP, ids: _I32P, t: Int, y: FP) raises:
    """max_norm's forward on the CPU library, in place: the rows the ids name renormalized in the layer's table, then
    the gather (the host-array forward's refusals of the ids and of the table are made before a row is scaled; the
    shape's are the caller's)."""
    var v = slot[].e_v
    var d = slot[].e_d
    emb_refuse_ids_at(ids, t, embedding_host_config(v, d, EMB_NO_PADDING_IDX, False))
    var table = slot[].table.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    refuse_nonfinite_at(String("W"), table, v * d)
    var ex = HostExec()
    var marks = ex.alloc(v + 1)
    embedding_renorm_into(ex, table, ids.unsafe_bitcast[Float32](), t, v, d, slot[].e_max_norm, slot[].e_norm_type,
                          marks)
    embedding_forward_into(ex, table, ids.unsafe_bitcast[Float32](), y, t, d)
    ex.sync()
    _ = len(slot[].table)  # the table's words were read and written through the pointer above


def _embedding_backward_freq_host(slot: _SlotP, ids: _I32P, t: Int, dy: FP, dw: FP, accumulate: Bool) raises:
    """scale_grad_by_freq=True's backward on the CPU library, in the caller's words: dy (t x d) folded into dW (V x d,
    holding the carried gradient when `accumulate`)."""
    var v = slot[].e_v
    var d = slot[].e_d
    var cfg = embedding_host_config(v, d, slot[].e_pad, accumulate)
    emb_refuse_shape(cfg, t)
    emb_refuse_ids_at(ids, t, cfg)
    refuse_nonfinite_at(String("dY"), dy, t * d)
    if accumulate:
        refuse_nonfinite_at(String("the carried dW"), dw, v * d)
    var plan = embedding_plan(slot[].e_plan, v, t)
    var words = embedding_perm_words(plan, t)
    var ex = HostExec()
    var begin = ex.alloc(v + 1)
    var perm = ex.alloc(words)
    var keys = ex.alloc(words if plan == AG_EMB_PLAN_SORT else 1)
    embedding_backward_into(ex, ids.unsafe_bitcast[Float32](), dy, dw, t, v, d, slot[].e_pad, accumulate, plan, begin,
                            perm, keys, True)
    ex.sync()


def _embedding_forward(slot: _SlotP, call: _CallP) raises:
    """forward(ids, device=False, session=None): y = weight[ids], shape ids.shape + (d,). device=True (lane
    nn-graph2): y is a new tensor of `session` (output 1, a tensor id), written in place, nothing downloaded; on
    every column (on the CPU library the session's tensor is host words and the host gather writes them). With
    max_norm (lane w995) the rows the ids name are renormalized first, as torch.nn.Embedding's forward does."""
    var a = nn_array(call, 0)
    var ids = _embedding_ids(slot, a)
    var t = a.count
    var v = slot[].e_v
    var d = slot[].e_d
    var wp = _F32P(unsafe_from_address=Int(slot[].table.unsafe_ptr()))
    if _value_truthy(call, 0):
        var dims = a.dims.copy()
        dims.append(d)
        var sess = session_address_of(_value_handle(call, 1), "Embedding.forward(device=True)")
        nn_put_id(call, 1, "tensor", _embedding_forward_tensor(slot, sess, wp, ids, t, dims))
        _ = slot[].table.unsafe_ptr()
        return
    var y = nn_out_f32(call, 0, t * d, "y")
    var idp = _I32P(unsafe_from_address=ids)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var cfg = embedding_host_config(v, d, EMB_NO_PADDING_IDX, False)
        emb_refuse_shape(cfg, t)
        if slot[].e_renorm:
            _embedding_forward_renorm_host(slot, idp, t, f32_ptr(y.addr))
        else:
            embedding_host_forward_released(wp, idp, t, cfg, y.addr)
    else:
        var cfg = emb_device_config(v, d, EMB_NO_PADDING_IDX, False)
        emb_refuse_shape(cfg, t)
        var token = _embedding_token(slot)
        if slot[].e_renorm:
            embedding_forward_renorm_host_released(wp, idp, t, cfg, f32_ptr(y.addr), token, slot[].e_max_norm,
                                                   slot[].e_norm_type)
        else:
            embedding_forward_released(wp, idp, t, cfg, y.addr, t * d <= 0, token, Int(wp))
    _ = slot[].table.unsafe_ptr()
    nn_out_finish(call, y^, "y", t, d)  # the schema's output name (lane fix-csmoke)


def _embedding_backward(slot: _SlotP, call: _CallP) raises:
    """backward(ids, dy, grad=None): the dense (V, d) gradient; `grad` a carried accumulator (copied, not
    modified). Lane nn-graph2: a DEVICE dy (`dy_tensor`, a tensor id of `session`) keeps the computation and the
    result on the device: dW is a new tensor of the session (output 1), a carried `grad` (a device tensor or an
    array) its starting words; a device `grad` with a host dy is read back first, as the door downloads it. Every
    column serves the session forms (on the CPU library a session's tensors are host words)."""
    var a = nn_array(call, 0)
    var ids = _embedding_ids(slot, a)
    var t = a.count
    var v = slot[].e_v
    var d = slot[].e_d
    var expected = a.dims.copy()
    expected.append(d)
    var dy_id = _value_id(call, 0)
    var grad_id = _value_id(call, 1)
    if dy_id != 0:
        var sess = session_address_of(_value_handle(call, 2), "Embedding.backward of a device dy")
        nn_put_id(call, 1, "tensor", _embedding_backward_tensor(slot, call, sess, ids, t, expected, dy_id, grad_id))
        return
    var dya = nn_array(call, 1)
    if not dya.given():
        raise Error("TypeError: backward() missing required argument: 'dy'")
    var same = len(dya.dims) == len(expected)
    if same:
        for k in range(len(expected)):  # small-loop(rank)
            same = same and dya.dims[k] == expected[k]
    if not same:
        raise Error("ValueError: mojolearn Embedding: dy has an unexpected shape")
    var dy = nn_real_to_f32(dya, slot[].dy_scratch, "dy", False)
    var ga = nn_array(call, 2)
    var accumulate = ga.given() or grad_id != 0
    var dw = nn_out_f32(call, 0, v * d, "dW")
    if grad_id != 0:
        # a device `grad` with a host dy: read back into dW (the door's OPTIMIZER_OPN_SEQDEV_HOST download)
        var sess = session_address_of(_value_handle(call, 2), "Embedding.backward of a device grad")
        _session_read(sess, grad_id, [v, d], dw.addr, "Embedding grad must have (V, D) on this layer's binding")
    elif accumulate:
        var scratch = List[Float32]()
        var g = nn_real_to_f32(ga, scratch, "grad", False)
        if not (ga.rank == 2 and ga.dims[0] == v and ga.dims[1] == d):
            raise Error("ValueError: mojolearn Embedding: grad has an unexpected shape")
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dw.addr), src=_F32P(unsafe_from_address=g), count=v * d)
    _embedding_backward_run(slot, ids, t, dy, dw.addr, accumulate)
    nn_out_finish(call, dw^, "dW", v, d)  # the schema's output name (lane fix-csmoke)


def _embedding_backward_run(slot: _SlotP, ids: Int, t: Int, dy: Int, dw_addr: Int, accumulate: Bool) raises:
    """The column's backward body on host words: dy (t x d) folded into dW (V x d) at `dw_addr` (from its words when
    `accumulate`). scale_grad_by_freq=True (lane w995): the same backward, every term divided by its row's count."""
    var v = slot[].e_v
    var d = slot[].e_d
    var plan = slot[].e_plan
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if slot[].e_freq:
            _embedding_backward_freq_host(slot, _I32P(unsafe_from_address=ids), t, f32_ptr(dy), f32_ptr(dw_addr),
                                          accumulate)
            return
        # the host binding (bindings/_mojolearn_embedding_host.mojo `embedding_host_backward_words`): plan 'auto'
        # is PLAN_SCAN there (the door's `plan = 0` without a table release)
        var host_plan = HOST_PLAN_SCAN if plan == 2 else (HOST_PLAN_SORT if plan == 1 else HOST_PLAN_SCAN)
        var cfg = embedding_host_config(v, d, slot[].e_pad, accumulate)
        emb_refuse_shape(cfg, t)
        var ids_list = read_i32(ids, t)
        emb_refuse_ids(ids_list, cfg)
        refuse_nonfinite_at(String("dY"), _F32P(unsafe_from_address=dy), t * d)
        if accumulate:
            refuse_nonfinite_at(String("the carried dW"), _F32P(unsafe_from_address=dw_addr), v * d)
        embedding_host_backward_released(_F32P(unsafe_from_address=dw_addr), _F32P(unsafe_from_address=dy),
                                         ids_list, t, cfg, host_plan, v * d)
    else:
        var resolved = emb_resolve_plan(plan, v, t)
        var cfg = emb_device_config(v, d, slot[].e_pad, accumulate)
        emb_refuse_shape(cfg, t)
        embedding_backward_released(_F32P(unsafe_from_address=dy), _I32P(unsafe_from_address=ids), t, cfg, dw_addr,
                                    v * d <= 0, resolved, slot[].e_freq)


def _embedding_set_weights(slot: _SlotP, call: _CallP) raises:
    """`layer.weight = table`: the layer's own float32 copy of (V, d) (any real dtype cast), the resident table
    released so the next forward uploads the new one under a new token."""
    var a = nn_array(call, 0)
    if not a.given():
        raise Error("TypeError: set_weights() missing required argument: 'weight'")
    var scratch = List[Float32]()
    var address = nn_real_to_f32(a, scratch, "weight", False)
    if not (a.rank == 2 and a.dims[0] == slot[].e_v and a.dims[1] == slot[].e_d):
        raise Error("ValueError: mojolearn Embedding: weight has an unexpected shape")
    var n = a.count
    var copy = List[Float32](length=max(n, 1), fill=0)
    unsafe_memcpy(dest=copy.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=n)
    _embedding_drop(slot)
    swap(slot[].table, copy)


def _embedding_export(slot: _SlotP, call: _CallP) raises:
    """EXPORT. SCALARS (`_embedding_scalars`); FAMILY+0 weight (V x d)."""
    var blocks = 2
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= blocks:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Embedding member has " + String(blocks) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else _BLOCK_F0 + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_F0:
        call[].dst = MemberMatrix(Int(slot[].table.unsafe_ptr()), slot[].e_v, slot[].e_d)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an Embedding member has no block " + String(block))
    call[].block = block
    call[].out_cols = blocks


# ---------------------------------------------------------------------------------------------------------------
# DEVICE TENSORS (lane nn-graph2, 2026-12-07): a device tensor through C is a tensor id of an ops.Session state
# (autograd/session_tensor_io.mojo, the one mechanism of lane NN1). A method's `session` param is that Session (an
# ESTIMATOR value), its tensor params are ids of that session, a tensor output is a new id of that session. The
# layer reads and writes the session tensor's own words: nothing is downloaded or uploaded that the Python device
# route does not move. Only the column's executor is instantiated (`comptime if MEMBER_ROUTE_COLUMN_HOST`): on the
# CPU library a session's tensors are host words and the host bodies run on them in place.
# (`_value_handle`, `_value_id` and `nn_put_id`, which stood here, are in the leaf sequence/nn_call_values.mojo:
# lane w58-finish, imported back at the top of this file.)


def _count_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(rank)
        n *= dims[k]
    return n


def _session_read_on[E: Exec & Movable & Deinitable](sess: Int, h: Int, dims: List[Int], dst: Int,
                                                     refusal: String) raises:
    var s = session_at[E](sess)
    if not same_ints(session_tensor_dims[E](s, h), dims):
        raise Error("ValueError: " + refusal)
    var n = _count_of(dims)
    var src = session_tensor_words[E](s, h, n, "the tensor")
    s[].ex.download(FP(unsafe_from_address=dst), FP(unsafe_from_address=src), n)


def _session_read(sess: Int, h: Int, dims: List[Int], dst: Int, refusal: String) raises:
    """Tensor `h` of the session (extents `dims`, refused in `refusal` otherwise) read into the host words at `dst`:
    only where the Python door downloads too (Embedding.backward's device `grad` with a host dy). On the CPU library
    the session's tensor is host words and the read is one copy."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _session_read_on[HostExec](sess, h, dims, dst, refusal)
    else:
        _session_read_on[DeviceExec](sess, h, dims, dst, refusal)


def _to_device(slot: _SlotP, call: _CallP, what: String) raises:
    """to_device(a, session=): array `a` as float32 (any real dtype cast, as the doors' `_float_owned` /
    MoEBuffer) uploaded once into a new tensor of `session`; its id is output 0. On the CPU library it is a tensor
    of the CPU session (host words, one copy), for MoEBlock and Embedding as for LayerNorm
    (sequence/nn_layer_member.mojo `_ln_to_device`)."""
    var a = nn_array(call, 0)
    if not a.given():
        raise Error("TypeError: to_device() missing required argument: 'a'")
    if slot[].kind == NN_GRAPH_KIND_MOE and a.count > _INT32_MAX:
        # MoEBlock's buffer: the old door's bound (bindings/sequence_layer_buffer_pyapi_unpack.mojo:88), before
        # the cast and upload; the MoE kernels index with Int32 words (`_moe_tokens`)
        raise Error("ValueError: sequence layer input exceeds signed 32-bit indexing")
    var addr = nn_real_to_f32(a, slot[].f32_scratch, "a", False)
    var dims = a.dims.copy()
    if len(dims) == 0:
        dims.append(1)
    var sess = session_address_of(_value_handle(call, 0), what)
    var id: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        id = session_tensor_upload[HostExec](session_at[HostExec](sess), addr, dims)
    else:
        id = session_tensor_upload[DeviceExec](session_at[DeviceExec](sess), addr, dims)
    nn_put_id(call, 0, "tensor", id)


def _embedding_forward_tensor(slot: _SlotP, sess: Int, wp: _F32P, ids: Int, t: Int, dims: List[Int]) raises -> Int:
    """forward(ids, device=True): the gather into a new tensor of the session (the door's EMB_OP_FORWARD_DEV into a
    new resident tensor), its id answered. A refusal frees the new tensor. On the CPU library the session's tensor
    is host words and the gather is the host-array forward's body on them (`embedding_host_forward_released`, its
    refusals of ids and of a non-finite table first, as `_embedding_forward` runs it into the caller's y): the same
    words, and a gather only moves words, so they are the GPU columns' words too."""
    var v = slot[].e_v
    var d = slot[].e_d
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var s = session_at[HostExec](sess)
        var cfg = embedding_host_config(v, d, EMB_NO_PADDING_IDX, False)
        emb_refuse_shape(cfg, t)
        var made = session_tensor_new[HostExec](s, dims)
        try:
            if slot[].e_renorm:
                _embedding_forward_renorm_host(slot, _I32P(unsafe_from_address=ids), t, f32_ptr(made[1]))
            else:
                embedding_host_forward_released(wp, _I32P(unsafe_from_address=ids), t, cfg, made[1])
        except error:
            s[].free(made[0])
            raise error^
        return made[0]
    else:
        var s = session_at[DeviceExec](sess)
        var cfg = emb_device_config(v, d, EMB_NO_PADDING_IDX, False)
        emb_refuse_shape(cfg, t)
        var made = session_tensor_new[DeviceExec](s, dims)
        try:
            # on the session's own queue: no drain before (leftovers 2026-12-07; was session_tensor_ready)
            var token = _embedding_token(slot)
            if slot[].e_renorm:
                embedding_forward_renorm_words_released(s[].ex.ctx, wp, _I32P(unsafe_from_address=ids), t, cfg,
                                                        f32_ptr(made[1]), token, slot[].e_max_norm, slot[].e_norm_type)
            else:
                embedding_forward_words_dev_released(s[].ex.ctx, wp, _I32P(unsafe_from_address=ids), t, cfg, made[1],
                                                     t * d <= 0, token, Int(wp))
        except error:
            s[].free(made[0])
            raise error^
        return made[0]


def _embedding_backward_words(slot: _SlotP, sess: Int, ids: Int, t: Int, dy: Int, dw: Int, carry: Int,
                              accumulate: Bool) raises:
    """The column's fold of a session's dy words (t x d at `dy`) into the session's new dW words (V x d at `dw`),
    `carry` the words of a carried `grad` tensor of the session (0: none). A GPU column: the device body on the
    session executor's context (its own queue: an upload queued before it and the body are ordered with no drain
    between them; leftovers 2026-12-07, was session_tensor_ready), the carried tensor copied in on the device. The
    CPU library: the carried words copied into dW (one copy of V x d words), then `_embedding_backward_run`, the
    body and the refusals the host-array backward runs, on the session's host words in place."""
    var v = slot[].e_v
    var d = slot[].e_d
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if carry != 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=dw), src=_F32P(unsafe_from_address=carry), count=v * d)
        _embedding_backward_run(slot, ids, t, dy, dw, accumulate)
    else:
        var s = session_at[DeviceExec](sess)
        var resolved = emb_resolve_plan(slot[].e_plan, v, t)
        var cfg = emb_device_config(v, d, slot[].e_pad, accumulate)
        emb_refuse_shape(cfg, t)
        embedding_backward_words_dev_released(s[].ex.ctx, _I32P(unsafe_from_address=ids), t, cfg, dy, dw, resolved,
                                              carry, slot[].e_freq)


def _embedding_backward_tensor_on[E: Exec & Movable & Deinitable](
    slot: _SlotP, call: _CallP, sess: Int, ids: Int, t: Int, expected: List[Int], dy_id: Int, grad_id: Int,
) raises -> Int:
    """The session's tensors of one backward on the column's executor `E`: dy and a carried grad checked and read in
    place, dW a new (V, d) tensor (a host `grad` array uploaded into it once), the fold by
    `_embedding_backward_words`. A refusal frees the new tensor."""
    var v = slot[].e_v
    var d = slot[].e_d
    var n = v * d
    var s = session_at[E](sess)
    if not same_ints(session_tensor_dims[E](s, dy_id), expected):
        raise Error("ValueError: Embedding dy must have ids.shape + (D,) on this layer's binding")
    var dy = session_tensor_words[E](s, dy_id, t * d, "dy")
    var carry = 0
    if grad_id != 0:
        if not same_ints(session_tensor_dims[E](s, grad_id), [v, d]):
            raise Error("ValueError: Embedding grad must have (V, D) on this layer's binding")
        carry = session_tensor_words[E](s, grad_id, n, "grad")
    var ga = nn_array(call, 2)
    var accumulate = grad_id != 0 or ga.given()
    var scratch = List[Float32]()
    var g = 0
    if grad_id == 0 and ga.given():
        g = nn_real_to_f32(ga, scratch, "grad", False)
        if not (ga.rank == 2 and ga.dims[0] == v and ga.dims[1] == d):
            raise Error("ValueError: mojolearn Embedding: grad has an unexpected shape")
    var made = session_tensor_new[E](s, [v, d])
    try:
        if g != 0:
            # a host `grad` array: the new tensor's starting words (a queued upload on a GPU column, one copy on the
            # CPU library)
            s[].ex.upload(FP(unsafe_from_address=made[1]), FP(unsafe_from_address=g), n)
        _embedding_backward_words(slot, sess, ids, t, dy, made[1], carry, accumulate)
    except error:
        s[].free(made[0])
        raise error^
    _ = scratch^
    return made[0]


def _embedding_backward_tensor(slot: _SlotP, call: _CallP, sess: Int, ids: Int, t: Int, expected: List[Int],
                               dy_id: Int, grad_id: Int) raises -> Int:
    """backward(ids, dy=<device>, grad=None|<device>|array): the fold into a new (V, d) tensor of the session (the
    door's `_backward` device branch: a device grad copied in on the device, a host grad uploaded once). On the CPU
    library the session's executor is the host one and the fold is the host-array backward's body on the session's
    words, so the numbers are that method's."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _embedding_backward_tensor_on[HostExec](slot, call, sess, ids, t, expected, dy_id, grad_id)
    else:
        return _embedding_backward_tensor_on[DeviceExec](slot, call, sess, ids, t, expected, dy_id, grad_id)


def _moe_routing_drop(slot: _SlotP):
    """The routing buffers of the previous forward of a session tensor returned to their session's executor.

    THEY ARE EXECUTOR BUFFERS, NOT SESSION TENSORS. A tensor of a session is a leaf on the session's tape, and
    `OpsSession.free` only retires its storage until `Session.reset()` or `close()` (autograd/ops_api.mojo
    `_retire`): the tape's node names the storage until the tape resets (a recorded graph may read it, and
    autograd/tape.mojo `_refuse_overlap` compares every later destination with it), so it cannot go back earlier.
    The routing outputs were three such tensors a forward, and a loop of forwards in one session kept three more
    buffers every call until the caller reset it. Nothing outside this layer ever names them (no id is answered, no
    operation of the session reads them), so they are allocated on the session's executor directly
    (`_moe_forward_tensor_on`) and freed here with the executor's own `free`: at once on the CPU library (the host
    executor has run every launch), and on a GPU column at the executor's next wait, after every queued kernel
    (sequence/exec_device.mojo `free`, `sync`): no wait is added to any call.

    NO OTHER SESSION'S STORAGE CAN BE FREED. `m_dev_session` is the session's C handle, resolved again here: a state
    handle carries its slot's generation, which every mint of the slot raises (core/member_state_table.mojo), so the
    handle of a released session never names a later one, and a closed session stays closed for its handle's life
    (autograd/session_member.mojo sets its address to 0 and nothing sets it again): both are refused here and
    nothing is freed (the executor's end returned its buffers). While the session is open its executor still holds
    these three buffers: only this function frees them (`_moe_scratch_free` frees only what a body allocated after
    its mark, and `Session.reset()` frees only the session's own retired tensors)."""
    if not slot[].routing_dev:
        return
    slot[].routing_dev = False
    try:
        var sess = session_address_of(slot[].m_dev_session, "MoEBlock")
        for j in range(len(slot[].m_dev_bufs)):  # small-loop(the three routing buffers)
            try:
                # the column's executor (routing_dev is set only by `_moe_forward_tensor_on` of that executor)
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    session_at[HostExec](sess)[].ex.free(FP(unsafe_from_address=slot[].m_dev_bufs[j]))
                else:
                    session_at[DeviceExec](sess)[].ex.free(FP(unsafe_from_address=slot[].m_dev_bufs[j]))
            except:
                pass
    except:
        pass
    slot[].m_dev_bufs = List[Int]()
    slot[].m_dev_session = 0


def _moe_routing_read(sess: Int, src: Int, dst: Int, n: Int) raises:
    """`n` words of one routing buffer of the session's executor (`src`) into the host words at `dst`: one download
    on a GPU column (as the Python door downloads a routing attribute), one copy on the CPU library."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        session_at[HostExec](sess)[].ex.download(FP(unsafe_from_address=dst), FP(unsafe_from_address=src), n)
    else:
        session_at[DeviceExec](sess)[].ex.download(FP(unsafe_from_address=dst), FP(unsafe_from_address=src), n)


def _moe_routing_fetch(slot: _SlotP) raises:
    """A routing attribute read after a forward of a session tensor: the three routing buffers read back into the
    state's lists once (Python's attribute answers the device tensor; its host words are read here only when
    asked), then returned to the session's executor."""
    if not slot[].routing_dev:
        return
    var t = slot[].m_t
    var e = slot[].m_e
    var k = slot[].m_k
    _sized(slot[].logits, t * e)
    _sized(slot[].sel, t * k)
    _sized(slot[].routing, t * k)
    var sess = session_address_of(slot[].m_dev_session, "MoEBlock routing attributes")
    _moe_routing_read(sess, slot[].m_dev_bufs[0], Int(slot[].logits.unsafe_ptr()), t * e)
    _moe_routing_read(sess, slot[].m_dev_bufs[1], Int(slot[].sel.unsafe_ptr()), t * k)
    _moe_routing_read(sess, slot[].m_dev_bufs[2], Int(slot[].routing.unsafe_ptr()), t * k)
    slot[].has_sel_i64 = False
    _moe_routing_drop(slot)


def _moe_scratch_mark(sess: Int) -> Int:
    """The count of buffers the session's executor has allocated and not freed (the host executor's `bufs`, the
    device executor's `base`: one entry per `alloc`, appended at the end): taken after a call's own session tensors
    and a forward's three routing buffers are made (so they sit below it), and after the previous forward's routing
    buffers were dropped (`_moe_routing_drop` removes entries below the count, so it never runs between a mark and
    its `_moe_scratch_free`), just before the MoE body runs on that executor."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return len(session_at[HostExec](sess)[].ex.bufs)
    else:
        return len(session_at[DeviceExec](sess)[].ex.base)


def _moe_scratch_free(sess: Int, mark: Int):
    """The buffers the MoE body allocated on the session's executor since `mark` and did not free itself, freed,
    newest first, on every column: the workspace of sequence/ops_impl.mojo `moe_forward_core` (and, on a device, of
    the grouped products' launches), and at a backward autograd/route_ops.mojo `moe_backward_io`'s weight
    gradients, forward outputs and (CPU library) weight copies. Those bodies free none of them: the host-array
    methods and the Python door run them on an executor that ends with the call, but a session's executor lives
    until the session closes, so without this every tensor call kept its workspace until then (on a GPU column
    eight to eleven device buffers a call).

    WHY THE COUNT IS EXACT. The C library runs one call at a time (capi/mojolearn_core.h THREADS), so between the
    mark and this free only the body touches the executor. Both lists only grow at the end (`alloc`) and `free`
    removes one entry without moving the ones before it. The body frees only what it allocated itself (its own
    `ex.free` calls and its local tape's `release`, which leaves caller-owned storage alone), all of it after the
    mark, so the entries below `mark` are the ones that were there, in place: the session's tensors (this call's x,
    dy and outputs among them) and this call's routing buffers are never freed here. A body that raised midway
    leaves only its own unfreed buffers above the mark. `mark` < 0: the body did not start. The MoE bodies keep no
    buffer on the executor for a later call (no `kept` table).

    NOTHING STILL READS THEM. The host executor runs every launch before it returns. The device executor's `free`
    only retires the buffer: its storage goes back to the pool at the next sync, after every queued kernel
    (sequence/exec_device.mojo `free`, `sync`), and the bodies' downloads have each waited already."""
    if mark < 0:
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var s = session_at[HostExec](sess)
        while len(s[].ex.bufs) > mark:  # small-loop(the body's buffers of one call, under twenty)
            var p = FP(unsafe_from_address=Int(s[].ex.bufs[len(s[].ex.bufs) - 1]))
            try:
                s[].ex.free(p)
            except:
                return
    else:
        var s = session_at[DeviceExec](sess)
        while len(s[].ex.base) > mark:  # small-loop(the body's buffers of one call, under twenty)
            var p = FP(unsafe_from_address=s[].ex.base[len(s[].ex.base) - 1])
            try:
                s[].ex.free(p)
            except:
                return


def _moe_forward_tensor_on[E: Exec & Movable & Deinitable](slot: _SlotP, call: _CallP, sess: Int, handle: Int,
                                                         x_id: Int) raises -> Int:
    var s = session_at[E](sess)
    var dims = session_tensor_dims[E](s, x_id)
    var count = _count_of(dims)
    var last = dims[len(dims) - 1] if len(dims) > 0 else 0
    var t = _moe_tokens(slot, count, last)
    var x = session_tensor_words[E](s, x_id, count, "x")
    var e = slot[].m_e
    var k = slot[].m_k
    var wg = FP(unsafe_from_address=Int(slot[].router.unsafe_ptr()))
    var gu = FP(unsafe_from_address=Int(slot[].gate_up.unsafe_ptr()))
    var dn = FP(unsafe_from_address=Int(slot[].down.unsafe_ptr()))
    comptime if E.IS_DEVICE:
        var dev_w = moe_weights_ptrs(_moe_weights(slot, XseqNeuralEntry(call[].route.entry.call,
                                                                        call[].route.entry.word)))
        wg = dev_w[0]
        gu = dev_w[1]
        dn = dev_w[2]
    var held_tensors = slot[].routing_dev
    _moe_routing_drop(slot)
    var y_id = 0
    # the routing buffers: the layer's own, on the session's executor (zero-filled by `alloc`, as a new tensor's
    # storage is), not tensors of the session (`_moe_routing_drop`)
    var bufs = List[Int]()
    var mark = -1
    try:
        var y = session_tensor_new[E](s, dims)
        y_id = y[0]
        var logits = s[].ex.alloc(t * e)
        bufs.append(Int(logits))
        var sel = s[].ex.alloc(t * k)
        bufs.append(Int(sel))
        var rw = s[].ex.alloc(t * k)
        bufs.append(Int(rw))
        mark = _moe_scratch_mark(sess)
        # the session's own executor: one queue with the tensors it made, no drain (session_tensor_io ORDER)
        moe_forward_core(s[].ex, FP(unsafe_from_address=x), FP(unsafe_from_address=y[1]), logits, sel, rw, t,
                         slot[].m_d, slot[].m_f, e, k, slot[].m_options, wg, gu, dn)
    except error:
        _moe_scratch_free(sess, mark)
        for j in range(len(bufs)):  # small-loop(the three routing buffers)
            try:
                s[].ex.free(FP(unsafe_from_address=bufs[j]))
            except:
                pass
        if y_id != 0:
            try:
                s[].free(y_id)
            except:
                pass
        if held_tensors:
            # the previous forward's routing was three buffers on its session, dropped above, and this forward
            # answered none: the state's routing lists were not sized or written for those tokens (only a routing
            # read or a host-array call sizes them), so a routing attribute now refuses ("call forward first") and
            # does not read `m_t` rows out of them
            slot[].has_routing = False
        raise error^
    _moe_scratch_free(sess, mark)
    _ = slot[].router.unsafe_ptr()
    _ = slot[].gate_up.unsafe_ptr()
    _ = slot[].down.unsafe_ptr()
    slot[].m_t = t
    slot[].has_routing = True
    slot[].has_sel_i64 = False
    slot[].routing_dev = True
    slot[].m_dev_session = handle
    slot[].m_dev_bufs = bufs^
    return y_id


def _moe_forward_tensor(slot: _SlotP, call: _CallP) raises:
    """forward(x) of a device x (`_run`'s resident branch, the door's SEQ_MOE_FORWARD_DEV_ALLOC): y is a new tensor
    of the session and the routing outputs three buffers of the layer on the session's executor, run on that
    executor by the entry's own launches (sequence/layer_ops_impl.mojo `moe_forward_core`): y's id is output 0, the
    routing outputs stay on the executor until an attribute is read or the next forward replaces them (`_moe_routing_drop`). On the CPU library the session's executor is the host one and its
    tensors are host words: `moe_forward_core` is the body the host-array forward runs there too
    (`moe_forward_impl` -> `moe_forward_run_impl`), on the same words, so the numbers are the array forward's."""
    _moe_check(slot)
    var x_id = _value_id(call, 0)
    if x_id == 0:
        raise Error("TypeError: forward() missing required argument: 'x'")
    var handle = _value_handle(call, 1)
    var sess = session_address_of(handle, "MoEBlock.forward of a device x")
    var y: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        y = _moe_forward_tensor_on[HostExec](slot, call, sess, handle, x_id)
    else:
        y = _moe_forward_tensor_on[DeviceExec](slot, call, sess, handle, x_id)
    nn_put_id(call, 0, "y", y)


def _moe_backward_tensor_on[E: Exec & Movable & Deinitable](slot: _SlotP, call: _CallP, sess: Int, x_id: Int,
                                                          dy_id: Int) raises -> Int:
    var s = session_at[E](sess)
    var dims = session_tensor_dims[E](s, x_id)
    var count = _count_of(dims)
    var last = dims[len(dims) - 1] if len(dims) > 0 else 0
    var t = _moe_tokens(slot, count, last)
    var x = session_tensor_words[E](s, x_id, count, "x")
    var dy = 0
    var temp = 0
    if dy_id != 0:
        if not same_ints(session_tensor_dims[E](s, dy_id), dims):
            raise Error("ValueError: MoEBlock: dy must have x's shape")
        dy = session_tensor_words[E](s, dy_id, count, "dy")
    else:
        # a host dy beside a device x: uploaded once into a tensor of the session (the door's `_new` + put)
        var da = nn_array(call, 0)
        if not da.given():
            raise Error("TypeError: backward() missing required argument: 'dy'")
        if not same_ints(da.dims, dims):
            raise Error("ValueError: MoEBlock: dy must have x's shape")
        var addr = nn_real_to_f32(da, slot[].dy_scratch, "sequence layer input", True)
        temp = session_tensor_upload[E](s, addr, dims)
        dy = session_tensor_words[E](s, temp, count, "dy")
    var resident = List[Int]()
    var ip: List[Int] = [t, slot[].m_d, slot[].m_f, slot[].m_e, slot[].m_k, slot[].m_options]
    comptime if E.IS_DEVICE:
        var h = _moe_weights(slot, XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word))
        var w = moe_weights_ptrs(h)
        resident = [Int(w[0]), Int(w[1]), Int(w[2])]
        ip.append(h)
    _moe_routing_drop(slot)
    _moe_routing_sized(slot, t)
    var r = _moe_shape(slot[], 0)
    var g = _moe_shape(slot[], 1)
    var dn = _moe_shape(slot[], 2)
    _sized(slot[].router_grad, r[0] * r[1])
    _sized(slot[].gate_up_grad, g[0] * g[1])
    _sized(slot[].down_grad, dn[0] * dn[1])
    if len(slot[].y_scratch) != max(count, 1):
        slot[].y_scratch = List[Float32](length=max(count, 1), fill=0)
    var dx = session_tensor_new[E](s, dims)
    var mark = -1
    try:
        var addresses: List[Int] = [0, Int(slot[].router.unsafe_ptr()), Int(slot[].gate_up.unsafe_ptr()),
            Int(slot[].down.unsafe_ptr()), 0, 0, Int(slot[].router_grad.unsafe_ptr()),
            Int(slot[].gate_up_grad.unsafe_ptr()), Int(slot[].down_grad.unsafe_ptr()),
            Int(slot[].y_scratch.unsafe_ptr()), Int(slot[].logits.unsafe_ptr()), Int(slot[].sel.unsafe_ptr()),
            Int(slot[].routing.unsafe_ptr())]
        var io: List[Int] = [x, dy, dx[1]]
        mark = _moe_scratch_mark(sess)
        _ = moe_backward_io(s[].ex, addresses, ip, resident, io)
    except error:
        _moe_scratch_free(sess, mark)
        try:
            s[].free(dx[0])
        except:
            pass
        if temp != 0:
            try:
                s[].free(temp)
            except:
                pass
        raise error^
    _moe_scratch_free(sess, mark)
    if temp != 0:
        s[].free(temp)
    slot[].has_routing = True
    slot[].has_grad = True
    return dx[0]


def _moe_backward_tensor(slot: _SlotP, call: _CallP) raises:
    """backward(x, dy) of a device x (the door's `_backward_resident`): x and a device dy read in place, dx a new
    tensor of the session (output 0); the weight gradients and the routing outputs are the state's host lists, as
    the door's host arrays. Run on the session's executor by the entry's tape step (autograd/route_ops.mojo
    `moe_backward_io`, the body the device dispatch runs for resident x, dy and dx). On the CPU library the
    session's executor is the host one: `moe_backward_io` is the body the host-array backward runs there too
    (`moe_backward_addrs`), with x, dy and dx the session's host words read and written in place and the weights
    copied from the layer's lists as that entry copies them, so the numbers are the array backward's."""
    _moe_check(slot)
    var x_id = _value_id(call, 0)
    if x_id == 0:
        raise Error("TypeError: backward() missing required argument: 'x'")
    var dy_id = _value_id(call, 1)
    var sess = session_address_of(_value_handle(call, 2), "MoEBlock.backward of a device x")
    var dx: Int
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dx = _moe_backward_tensor_on[HostExec](slot, call, sess, x_id, dy_id)
    else:
        dx = _moe_backward_tensor_on[DeviceExec](slot, call, sess, x_id, dy_id)
    nn_put_id(call, 0, "dx", dx)


# ---------------------------------------------------------------------------------------------------------------
# the entry


def _name(kind: Int) -> String:
    if kind == NN_GRAPH_KIND_GCN:
        return String("GCNConv")
    if kind == NN_GRAPH_KIND_SAGE:
        return String("SAGEConv")
    if kind == NN_GRAPH_KIND_MOE:
        return String("MoEBlock")
    return String("Embedding")


def _free(slot: _SlotP, call: _CallP):
    """The state's device resources released before its slot (best effort, as the doors' finalizers)."""
    var kind = slot[].kind
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE:
            _res_free_all(slot, call[].route.entry)
        elif kind == NN_GRAPH_KIND_MOE:
            _moe_release(slot, XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word))
    if kind == NN_GRAPH_KIND_MOE:
        _moe_routing_drop(slot)  # lane nn-graph2: a device forward's routing buffers, freed on their session's executor
    if kind == NN_GRAPH_KIND_EMBEDDING:
        _embedding_drop(slot)


def _query(slot: _SlotP, call: _CallP, operation: Int) raises:
    var kind = slot[].kind
    var q = call[].block
    if kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE:
        var sage = kind == NN_GRAPH_KIND_SAGE
        if q == _G_Q_FORWARD:
            if sage:
                _sage_forward(slot, call)
            else:
                _gcn_forward(slot, call)
        elif q == _G_Q_BACKWARD:
            if sage:
                _sage_backward(slot, call)
            else:
                _gcn_backward(slot, call)
        elif q == _G_Q_STATE_DICT or q == _G_Q_PARAMETERS or q == _G_Q_NAMED_PARAMETERS:
            _graph_state_dict(slot, call)
        elif q == _G_Q_LOAD_STATE_DICT:
            _graph_load_state_dict(slot, call)
        elif q == _G_Q_CACHED_SET:
            _graph_cached_set(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: " + _name(kind) + " has no method query " + String(q))
    elif kind == NN_GRAPH_KIND_MOE:
        if q == _M_Q_FORWARD and operation == MEMBER_OP_TRANSFORM:
            _moe_forward(slot, call)
        elif q == _M_Q_BACKWARD:
            _moe_backward(slot, call)
        elif q == _M_Q_LOAD_STATE_DICT:
            _moe_set(slot, call, True)
        elif q == _M_Q_SET_WEIGHTS:
            _moe_set(slot, call, False)
        elif q == _M_Q_TO_DEVICE:
            _to_device(slot, call, "MoEBlock.to_device")
        elif q == _M_Q_FORWARD_TENSOR:
            _moe_forward_tensor(slot, call)
        elif q == _M_Q_BACKWARD_TENSOR:
            _moe_backward_tensor(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: MoEBlock has no method query " + String(q))
    else:
        if q == _E_Q_FORWARD:
            _embedding_forward(slot, call)
        elif q == _E_Q_BACKWARD:
            _embedding_backward(slot, call)
        elif q == _E_Q_SET_WEIGHTS:
            _embedding_set_weights(slot, call)
        elif q == _E_Q_TO_DEVICE:
            _to_device(slot, call, "Embedding.to_device")
        elif q == _E_Q_RESET_PARAMETERS:
            _embedding_reset(slot)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Embedding has no method query " + String(q))


# ---------------------------------------------------------------------------------------------------------------
# THE SAVED PARTS (lane w776; core/saved_parts.mojo)
#
#   GCNConv, SAGEConv  part 0 int64 [kind, cached, whether a backward left gradients]; then the five tensors (weight, bias,
#                      root weight, projection weight and bias; an absent one empty) and their five gradients; for
#                      SAGEConv's LSTM aggregation its weights and their gradient, one list. A cached
#                      layer that has its graph: part 0 goes on with [n, the edges' dtype word, their count, weights
#                      given, their count], and the edges' and the weights' bytes are the last two parts
#   MoEBlock           part 0 int64 [kind, gradients, then the three weights' extents, each after its rank]; the three
#                      weights; their three gradients
#   Embedding          part 0 int64 [kind, V, d, the padding row, the plan]; the table
# A cached layer's graph is part of what it computes (`_graph_keeps`; a pickled PyTorch Geometric layer carries it too): the
# loaded layer makes it from the same edges at its next forward. Another layer's graph is its next call's. The routing of
# the last forward and a forward's input are asked for in words.

comptime _GRAPH_TENSORS = 5


def _graph_lists(slot: _SlotP) -> Int:
    """A GCNConv's or SAGEConv's float lists: the five tensors, their gradients, and for the LSTM aggregation (lane w1088)
    its weights with theirs."""
    return 2 * _GRAPH_TENSORS + (1 if slot[].aggr == _AGGR_LSTM else 0)


def _saved_list(slot: _SlotP, which: Int) -> MemberMatrix:
    """Tensor `which` of the layer's saved order (0 .. 9 GCNConv / SAGEConv; 0 .. 5 MoEBlock; 0 Embedding)."""
    if slot[].kind == NN_GRAPH_KIND_EMBEDDING:
        return walk_row_f32(slot[].table)
    if slot[].kind == NN_GRAPH_KIND_MOE:
        if which == 0:
            return walk_row_f32(slot[].router)
        if which == 1:
            return walk_row_f32(slot[].gate_up)
        if which == 2:
            return walk_row_f32(slot[].down)
        if which == 3:
            return walk_row_f32(slot[].router_grad)
        if which == 4:
            return walk_row_f32(slot[].gate_up_grad)
        return walk_row_f32(slot[].down_grad)
    if which == 0:
        return walk_row_f32(slot[].w)
    if which == 1:
        return walk_row_f32(slot[].b)
    if which == 2:
        return walk_row_f32(slot[].wr)
    if which == 3:
        return walk_row_f32(slot[].wp)
    if which == 4:
        return walk_row_f32(slot[].bp)
    if which == 5:
        return walk_row_f32(slot[].gw)
    if which == 6:
        return walk_row_f32(slot[].gb)
    if which == 7:
        return walk_row_f32(slot[].gwr)
    if which == 8:
        return walk_row_f32(slot[].gwp)
    if which == 2 * _GRAPH_TENSORS:
        return walk_row_f32(slot[].lw)
    return walk_row_f32(slot[].gbp)


def _saved_list_take(slot: _SlotP, which: Int, mut values: List[Float32]):
    """`_saved_list`'s other way, a swap."""
    if slot[].kind == NN_GRAPH_KIND_EMBEDDING:
        swap(slot[].table, values)
    elif slot[].kind == NN_GRAPH_KIND_MOE:
        if which == 0:
            swap(slot[].router, values)
        elif which == 1:
            swap(slot[].gate_up, values)
        elif which == 2:
            swap(slot[].down, values)
        elif which == 3:
            swap(slot[].router_grad, values)
        elif which == 4:
            swap(slot[].gate_up_grad, values)
        else:
            swap(slot[].down_grad, values)
    elif which < _GRAPH_TENSORS:
        _swap_tensor(slot, which, values)
    elif which == 5:
        swap(slot[].gw, values)
    elif which == 6:
        swap(slot[].gb, values)
    elif which == 7:
        swap(slot[].gwr, values)
    elif which == 8:
        swap(slot[].gwp, values)
    elif which == 2 * _GRAPH_TENSORS:
        swap(slot[].lw, values)
    else:
        swap(slot[].gbp, values)


def _saved_graph(slot: _SlotP) -> Bool:
    """Whether the layer's parts hold a kept graph: a cached GCNConv / SAGEConv that has one (`_graph_keeps`)."""
    return (slot[].kind == NN_GRAPH_KIND_GCN or slot[].kind == NN_GRAPH_KIND_SAGE) and _graph_keeps(slot) and (
        slot[].has_graph or slot[].k_loaded)


def _saved_lists(slot: _SlotP) -> Int:
    """The parts after part 0."""
    if slot[].kind == NN_GRAPH_KIND_EMBEDDING:
        return 1
    if slot[].kind == NN_GRAPH_KIND_MOE:
        return 6
    return _graph_lists(slot) + (2 if _saved_graph(slot) else 0)


def _saved_graph_words_take(slot: _SlotP, words: List[Int64], owner: String) raises:
    """Part 0's words of a kept graph (node count, the edges' dtype word and count, the weights given and their count)
    into the state; its edges and weights follow as the last two parts and the next forward makes it. Once per load."""
    var n = words[3]
    var count = words[5]
    var weights = words[7]
    if (not _graph_keeps(slot) or n < 0 or n > Int64(_INT32_MAX) or count < 0 or count > Int64(_INT32_MAX) or weights < 0
            or weights > Int64(_INT32_MAX) or (words[6] == 0 and weights != 0)):
        raise saved_damaged(owner, "its graph has no size")
    slot[].g_n = Int(n)
    slot[].k_edge_dtype = Int(words[4])
    slot[].k_edge_count = Int(count)
    slot[].k_weighted = words[6] != 0
    slot[].k_weight_count = Int(weights)
    slot[].k_loaded = True


def _saved_graph_take(slot: _SlotP, which: Int, var bytes: List[UInt8], owner: String) raises:
    """The kept graph's edges (`which` 0) or weights (1), of the size part 0's words give. `_snapshot`'s form: an array
    of no value is one byte."""
    var need = 0
    if which == 0:
        need = max(_edge_words(0, slot[].k_edge_count, slot[].k_edge_dtype & ~_COLUMN_MAJOR, False).nbytes, 1)
    elif slot[].k_weighted:
        need = max(4 * slot[].k_weight_count, 1)
    if len(bytes) != need:
        raise saved_damaged(owner, "its graph's edges or weights are not of their count")
    if which == 0:
        swap(slot[].k_snapshot, bytes)
    else:
        swap(slot[].k_weight_snapshot, bytes)


def _export_saved(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved = List[Int64]()
        return
    var part = saved_part(call[])
    if part == 0:
        var words: List[Int64] = [Int64(kind)]
        if kind == NN_GRAPH_KIND_EMBEDDING:
            words.append(Int64(slot[].e_v))
            words.append(Int64(slot[].e_d))
            words.append(Int64(slot[].e_pad))
            words.append(Int64(slot[].e_plan))
            if slot[].e_renorm or slot[].e_freq or slot[].e_sparse or slot[].e_norm_type != Float32(2.0):
                # lane w995: max_norm (its flag and float32 bits), norm_type's bits, scale_grad_by_freq and sparse; a
                # layer with none of them saves the five words it saved before
                words.append(Int64(1 if slot[].e_renorm else 0))
                words.append(Int64(bitcast[DType.uint32](slot[].e_max_norm)))
                words.append(Int64(bitcast[DType.uint32](slot[].e_norm_type)))
                words.append(Int64(1 if slot[].e_freq else 0))
                words.append(Int64(1 if slot[].e_sparse else 0))
        elif kind == NN_GRAPH_KIND_MOE:
            words.append(Int64(1 if slot[].has_grad else 0))
            var dims = List[List[Int]]()
            dims.append(slot[].r_dims.copy())
            dims.append(slot[].gu_dims.copy())
            dims.append(slot[].dn_dims.copy())
            for j in range(3):  # small-loop(the three weights)
                words.append(Int64(len(dims[j])))
                for a in range(len(dims[j])):  # small-loop(a weight's rank)
                    words.append(Int64(dims[j][a]))
        else:
            words.append(Int64(1 if slot[].cached else 0))
            words.append(Int64(1 if slot[].has_grad else 0))
            if _saved_graph(slot):
                words.append(Int64(slot[].g_n))
                words.append(Int64(slot[].k_edge_dtype))
                words.append(Int64(slot[].k_edge_count))
                words.append(Int64(1 if slot[].k_weighted else 0))
                words.append(Int64(slot[].k_weight_count))
        swap(slot[].saved, words)
        call[].dst = saved_row_i64(slot[].saved)
    elif _saved_graph(slot) and part == _graph_lists(slot) + 1:
        call[].dst = saved_row_u8(slot[].k_snapshot)
    elif _saved_graph(slot) and part == _graph_lists(slot) + 2:
        call[].dst = saved_row_u8(slot[].k_weight_snapshot)
    else:
        call[].dst = _saved_list(slot, part - 1)
    call[].out_cols = 1 + _saved_lists(slot)


def _saved_dims(words: List[Int64], mut at: Int, owner: String) raises -> List[Int]:
    """One weight's extents of a saved MoEBlock's words, their product within int32."""
    var rank = Int(words[at]) if at < len(words) else -1
    if rank < 0 or rank > 8 or at + 1 + rank > len(words):
        raise saved_damaged(owner, "a weight has no shape")
    var dims = List[Int](capacity=rank)
    var n = 1
    for a in range(rank):  # small-loop(a weight's rank)
        var e = Int(words[at + 1 + a])
        if e < 0 or (e > 0 and n > _INT32_MAX // e):
            raise saved_damaged(owner, "a weight has no size")
        n *= e
        dims.append(e)
    at += 1 + rank
    return dims^


def _import_saved(slot: _SlotP, call: _CallP) raises:
    var kind = slot[].kind
    var owner = _name(kind)
    var part = saved_part(call[])
    var last = (call[].flags & MEMBER_IMPORT_DONE) != 0
    var lists = _saved_lists(slot)  # (part 0's words say whether a kept graph's two follow the tensors)
    if last != (part == lists) or part > lists:
        raise saved_damaged(owner, "it has not its tensors")
    if part == 0:
        var words = walk_take_i64(call[].x, owner, "words")
        if len(words) < 3 or words[0] != Int64(kind):
            raise saved_damaged(owner, "its words are not a " + owner + "'s")
        if kind == NN_GRAPH_KIND_EMBEDDING:
            var v = Int(words[1])
            var d = Int(words[2])
            if (len(words) != 5 and len(words) != 10) or v < 1 or d < 1 or v > _INT32_MAX // d or words[4] < 0 or (
                    words[4] > 2) or not (
                    Int(words[3]) == EMB_NO_PADDING_IDX or (words[3] >= 0 and Int(words[3]) < v)):
                raise saved_damaged(owner, "its table has no shape")
            slot[].e_v = v
            slot[].e_d = d
            slot[].e_pad = Int(words[3])
            slot[].e_plan = Int(words[4])
            slot[].e_renorm = False
            slot[].e_max_norm = Float32(0.0)
            slot[].e_norm_type = Float32(2.0)
            slot[].e_freq = False
            slot[].e_sparse = False
            if len(words) == 10:
                # lane w995: the five words `_export_saved` adds for max_norm, norm_type, scale_grad_by_freq and sparse
                var max_norm = bitcast[DType.float32](UInt32(Int(words[6]) & 0xFFFFFFFF))
                var norm_type = bitcast[DType.float32](UInt32(Int(words[7]) & 0xFFFFFFFF))
                var renorm = words[5] != 0
                if (renorm and (not (max_norm > Float32(0.0)) or max_norm - max_norm != Float32(0.0))) or (
                        norm_type != norm_type):
                    raise saved_damaged(owner, "its max_norm or norm_type is no number it could hold")
                slot[].e_renorm = renorm
                slot[].e_max_norm = max_norm
                slot[].e_norm_type = norm_type
                slot[].e_freq = words[8] != 0
                slot[].e_sparse = words[9] != 0
            _embedding_scalars(slot[])
        elif kind == NN_GRAPH_KIND_MOE:
            slot[].has_grad = words[1] != 0
            var at = 2
            slot[].r_dims = _saved_dims(words, at, owner)
            slot[].gu_dims = _saved_dims(words, at, owner)
            slot[].dn_dims = _saved_dims(words, at, owner)
            slot[].m_shape_ok = _moe_shapes_ok(slot[])
        else:
            if len(words) != 3 and len(words) != 8:
                raise saved_damaged(owner, "its words are not a " + owner + "'s")
            slot[].cached = words[1] != 0
            slot[].has_grad = words[2] != 0
            slot[].has_graph = False
            slot[].k_loaded = False
            slot[].dev_attached = False
            if len(words) == 8:
                _saved_graph_words_take(slot, words, owner)
            _graph_scalars(slot[])
        return
    if (kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE) and part > _graph_lists(slot):
        _saved_graph_take(slot, part - _graph_lists(slot) - 1, saved_take_u8(call[].x, owner, "graph"), owner)
        return
    var values = walk_take_f32(call[].x, owner, "tensors")
    var which = part - 1
    if kind == NN_GRAPH_KIND_EMBEDDING:
        if len(values) != slot[].e_v * slot[].e_d:
            raise saved_damaged(owner, "its table is not of its shape")
        _embedding_drop(slot)
    elif kind == NN_GRAPH_KIND_MOE:
        var held = _moe_shape(slot[], which % 3)
        if which < 3:
            if which == 0:  # (each list read where it lies: a conditional expression would copy it)
                held = _held_rows_cols(slot[].r_dims)
            elif which == 1:
                held = _held_rows_cols(slot[].gu_dims)
            else:
                held = _held_rows_cols(slot[].dn_dims)
        var need = held[0] * held[1]
        if (which < 3 and len(values) < need) or (which >= 3 and slot[].has_grad and len(values) < need):
            raise saved_damaged(owner, "tensor " + String(which) + " is not of its shape")
        slot[].version += 1
    elif which < _GRAPH_TENSORS or which == 2 * _GRAPH_TENSORS:
        if len(values) != _saved_list(slot, which).cols:
            raise saved_damaged(owner, "tensor " + String(which) + " is not of its shape")
    elif slot[].has_grad:
        # (a gradient the last backward did not fill is as long as its tensor, zeros, for the reads of it)
        values.resize(max(len(values), _saved_list(slot, which - _GRAPH_TENSORS).cols), Float32(0))
    _saved_list_take(slot, which, values)


def _nn_graph_layer_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return MEMBER_CAN_PREDICT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_STEPS
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 1 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a layer member takes its kind word")
        var w = _F64P(unsafe_from_address=call[].params)
        var kind = Int(w[unsafe_offset=0])
        var loaded = (call[].flags & MEMBER_NEW_LOADED) != 0
        var blank_asked = (call[].flags & MEMBER_NEW_BLANK) != 0
        if blank_asked and kind == NN_GRAPH_KIND_EMBEDDING:
            var blank = NnGraphSlot()  # lane w776: an Embedding.from_pretrained, whose table its saved parts bring
            blank.kind = kind
            call[].state = _mint(blank^)
            return 0
        if kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE:
            call[].state = _mint(nn_graph_new(w, call[].param_count, kind == NN_GRAPH_KIND_SAGE, loaded))
        elif kind == NN_GRAPH_KIND_MOE:
            call[].state = _mint(nn_moe_new(w, call[].param_count, loaded))
        elif kind == NN_GRAPH_KIND_EMBEDDING:
            call[].state = _mint(nn_embedding_new(w, call[].param_count, loaded))
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown layer member kind " + String(kind))
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FREE:
        _free(slot, call)
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    var kind = slot[].kind
    if operation == MEMBER_OP_TRANSFORM or operation == MEMBER_OP_PREDICT:
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported(_name(kind), operation)
        _query(slot, call, operation)
    elif operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _export_saved(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        if kind == NN_GRAPH_KIND_GCN or kind == NN_GRAPH_KIND_SAGE:
            _graph_export(slot, call)
        elif kind == NN_GRAPH_KIND_MOE:
            _moe_export(slot, call)
        else:
            _embedding_export(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        # MoEBlock.forward writes x's width (float32); every other method sizes its outputs by its dst block
        call[].out_cols = call[].x.cols if kind == NN_GRAPH_KIND_MOE else 0
        call[].out_dtype = MEMBER_F32
        # lane rt4-neural (smoke 3347bc5613: "MoEBlock.forward's output is not sized by the core"): the core sizes a
        # query only when its member answers the rows (core/member_host_door.mojo `member_host_call_result`); forward
        # writes x's shape, so x's rows. One compare per OUTPUTS call
        if kind == NN_GRAPH_KIND_MOE and call[].x.rows > 0:
            call[].dst.rows = call[].x.rows
    else:
        member_unsupported(_name(kind), operation)
    return 0


def nn_graph_layer_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of NN_LAYER kinds 12 (GCNConv), 13 (SAGEConv), 15 (MoEBlock), 16 (Embedding)."""
    try:
        var word = _nn_graph_layer_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

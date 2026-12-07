# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAUSAL LANGUAGE MODEL IN CORE (lane lm3b, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7, 12 row C11, 14 row
LM3): `models.CausalLM`, its decode state `models.CausalLMState` and its continuation `models.GenerationStream`
(bindings/mojolearn/models/causal_lm.py) as typed Mojo records, with no Python object, built and driven in core over
the block bodies lane NN3 serves (mamba/nn_block_member.mojo: one body per block).

WHAT THE PYTHON DOOR DOES AND WHERE IT IS HERE (bindings/causal_lm_construct_door.mojo, bindings/causal_lm_public_door.mojo):

  door                                              core (this file)
  `_causal_model_prepare_snapshot` :896-967         `causal_core_build`: weight_format / dimensions / max_positions
                                                    refusals in the door's words, the three top tensors' shape and
                                                    finite checks (`causal_lm_check_finite`)
  `_model_block` :542-760                           the layer's NNBlockSlot configured from the plan's block options
                                                    (the interface defaults, then the plan's) and loaded by NN3's
                                                    `_load_from` (its refusals: the door's `causal_transformer_block`)
  `_causal_model_read_weights` :1066-1158           `causal_core_load`: the checkpoint's tensors by the plan's names
                                                    (transformer/safetensors_core.mojo), the phi3 row slices
                                                    (`causal_row_slice_copy`'s copy), the unused names
  `causal_lm_allocate_binding` :863, `_state` :915  `causal_core_allocate`, `causal_core_admit`
  `_run_snapshot` :2452 (per layer `_causal_layer_   `causal_core_forward`: the embedding, every layer's carried-state
  run_owned`), the head :1656                       call (NN3's `_carried_lists` / `_carried_run`), the norm and head
  `_read_typed` :3582 (the typed host decode loop)  `causal_core_read`: transformer/causal_host_decode_run.mojo
                                                    `causal_host_decode_run`, THE SAME LOOP the door runs, over a plan
                                                    built once per read from the layers' words
  `_options` :2935, `_read` :3845, `_generate_      `causal_stream_options`, `causal_core_read`, `causal_core_generate`
  complete` :4076, the text stream :4132-4186
  `_causal_digest_members` :4268                    `causal_core_digest` (the same members in the same order, hashed
                                                    by core/fitted_digest.mojo)
  `causal_lm_snapshot_binding` :4446, `causal_lm_   `causal_stream_snapshot` / `causal_stream_resume`: THE CHECKPOINT
  resume_binding` :4550                             IN THE PYTHON FORM (lane lm3c): one field per key of the door's
                                                    dict (schema, sampling_policy (v2), model, maximum, produced,
                                                    positions, prompt, current, lengths, finished, text, tokenizer,
                                                    pending_bytes, options (the list as JSON text), layers.<i>.<key>,
                                                    checksum); the checksum is the door's own body
                                                    (transformer/causal_checkpoint_hash.mojo), so a checkpoint crosses
                                                    between the Python door and the C library both ways

ROUTES. One route per column, chosen at compile time: the CPU library runs the host block images
(MEMBER_ROUTE_COLUMN_HOST), a GPU library the device images (the transformer layers through each block's device
session, opened once per block). A READ on a GPU column is the door's DECODE PROGRAM (lane lm3c, `_read_program`: the
door's `_read_program` descriptor from the core's words, the same session entry, one kept program per model under the
door's lease): the door's measured route, not a second one. The typed per-layer loop (`causal_host_decode_run`, the
door's `_read_typed`) serves what the door's `_read` sends it: the CPU column and sampled reads. The embedding / norm
/ head primitives are the door's own entry on each column (`_prim_entry`). `resident=True` keeps its admission
refusals (greedy, no eos, a GPU model) and returns the ids the default decode returns, which is what the Python
docstring promises.

NUMERIC PROFILE. A transformer model's None is the inference default 'fixed15_v1' (bindings/causal_lm_construct_door.mojo
`_model_profile`): its layers run NN3's fixed15 entries (the parts mask and, on a GPU column, the projections' int15
planes made once per load by NN3's `_load_from`), its head the int15 GEMM over planes made once at the build (the
door's `_head_int15`); 'fp32_v1' computes every product in float32. Mamba models have no parts: their profile is
'fp32_v1', and a named 'fixed15_v1' is refused in the door's words.

CARE (AGENTS.md "Care", "No refactor adds cost on a hot path"):
  per token of a read: NOTHING is looked up, allocated, uploaded or copied that the door did once per read. The read
    builds its layer requests, its scratch (activations, logits, two token rows, the Mamba-2 reports) once; per token
    the loop rewrites the input / output addresses, the length and the counter words, and makes the entry calls
    (causal_host_decode_run.mojo). A GPU transformer layer's session call puts its handle in front of the words in a
    fixed envelope on the frame (no heap: the door's `transformer_block_session_run_words` built two Lists per call).
  per forward / step: the layer requests are built once per call (the door's `_causal_layer_run_owned` builds them per
    call too); the activations are two buffers reused across the layers.
  per model: the weights are read once at load and copied once into each block's own words (NN3's `_load_from`); a
    GPU block's weights travel with each entry call as the device images take them (the images' own residency).
Driver loops: over layers and over decode steps (`# driver-loop:` tags); every kernel is the images' own, parallel
inside. Serial by nature: each token's forward reads the previous token's pick, each layer the previous layer's
output.

SECOND BINARY: compiled into the C library only. The records here are owned by transformer/causal_member.mojo's store
(heap records addressed from its slots); the block sessions a GPU column opens are closed when their model is freed.
"""
from std.math import isfinite, inf
from std.memory import alloc, unsafe_memcpy, unsafe_memset_zero
from std.sys.info import size_of
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from core.device_plan import device_plan_enter, device_plan_exit
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_DTYPE_MASK, member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.member_schema_text import schema_float_repr
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_parse, json_member, json_kind, json_count, json_item, json_string, json_number_int, json_write,
    json_add_object, json_add_array, json_add_int, json_add_string, json_add_bool, json_add_float, json_add_null,
    json_push, json_put,
)
from core.hostptr import f32_ptr, i32_ptr
from core.sha256 import Sha256
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_text_bytes, archive_contiguous_strides
from core.generation_buffers_impl import generation_ids_into
from core.generation_policy_impl import GenerationSamplingScratch
from core.causal_layer_run import CAUSAL_LAYER_TRANSFORMER, CAUSAL_LAYER_MAMBA1, CAUSAL_LAYER_MAMBA2
from core.causal_owner import (
    causal_positions_admit, CausalModelWords, CausalLeaseWord, causal_lease_take, causal_lease_release,
    CAUSAL_LEASE_TAKEN,
)
from core.causal_lm_entry_table_sessions import CAUSAL_SESSION_PROGRAM_READ, CAUSAL_SESSION_PROGRAM_RELEASE
from autograd.block_step_ops import OPS_ATTN_STEP, OPS_M1_STEP, OPS_M2_STEP
from transformer.causal_session_entry import causal_sessions_transformer_v1
from mamba.causal_session_entry import causal_sessions_mamba_v1
from core.causal_lm_entry_table import (
    CAUSAL_PRIM_EMBED_FORWARD, CAUSAL_PRIM_NORM_FORWARD, CAUSAL_PRIM_LINEAR_FORWARD, CAUSAL_MAMBA1_FORWARD,
    CAUSAL_MAMBA2_FORWARD, CAUSAL_BLOCK_HOST_FORWARD, CAUSAL_BLOCK_HOST_FORWARD_INT15, CAUSAL_LIN_QUANTIZE_INT15,
    CAUSAL_LIN_GEMM_INT15, CAUSAL_LIN_QUANTIZE_INT8, CAUSAL_LIN_DEQUANTIZE_INT8, CAUSAL_LIN_TO_BF16,
    CAUSAL_LIN_FROM_BF16,
)
from core.neural_entry_table import (
    NEURAL_BLOCK_RESERVE, NEURAL_BLOCK_RELEASE, NEURAL_BLOCK_SESSION_FORWARD, NEURAL_BLOCK_SESSION_FORWARD_INT15,
)
from core.import_formats_table import (
    IMPORT_HF_OPTION_ROWS, IMPORT_VALUE_NONE, IMPORT_VALUE_BOOL, IMPORT_VALUE_INT, IMPORT_VALUE_FLOAT,
    IMPORT_VALUE_TEXT, import_hf_option, import_hf_default_kind, import_hf_default_int, import_hf_default_float,
    import_hf_default_text,
)
from transformer.causal_host_decode_run import (
    CausalHostDecodeCalls, CausalHostDecodeLayer, CausalHostDecodePlan, causal_host_decode_run,
    causal_lm_decode_done,
)
from transformer.causal_lm_public_impl import (
    causal_lm_pick_step, causal_lm_tokens_row_major, causal_lm_join_continuation, causal_lm_drop_eos,
    causal_lm_utf8_cut,
)
from transformer.hf_config_plan import CausalLayerEntry, causal_layer_weights, causal_checkpoint_names
from transformer.safetensors_core import StCheckpoint, StTensor, st_checkpoint_open, st_checkpoint_index, st_checkpoint_read, st_checkpoint_close
from transformer.causal_lm_construct_impl import causal_lm_check_finite
from transformer.causal_options_core import causal_options_admit
from transformer.causal_read_core import causal_program_forwards, causal_program_failure
from transformer.causal_checkpoint_hash import (
    CausalCheckpointHashInput, CausalCheckpointItem, causal_checkpoint_checksum, causal_py_bool, causal_py_ints,
    causal_py_bools, causal_py_shape, causal_py_options,
)
from mamba.nn_block_member import (
    NNBlockSlot, NNB_MAMBA1, NNB_MAMBA2, NNB_TRANSFORMER, NNB_STATE, nn_block_weight_names,
    _load_from, _carried_lists, _carried_run, _fresh, _new_state, _transformer_session, _transformer_session_close,
    _transformer_entry, _mamba_state_entry, _base_count, _layer15_entry, _weight_shapes, _w, _plane, _report,
)
from training.neural_host_dispatch import neural_host_dispatch
from training.native_primitive_dispatch import native_primitive_v1
from gemm.host.linalg_dispatch import linalg_native_v1 as causal_linalg_host_v1
from gemm.linalg_dispatch import linalg_native_v1 as causal_linalg_device_v1
from core.numeric_profile_parts import NP_MASK_FIXED15_V1, NP_MASK_FP32_V1, NP_PART_HEAD, np_part_on
from core.numeric_profile_parts_sabotage import np_parts_sabotage_device, np_block_parts

comptime _SlotPtr = MutPointer[NNBlockSlot, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: The generation checkpoint's schema words (the door's: v1, and v2 for a stream under the FP32-compensated sampling
#: policy, which a Python checkpoint may carry; lane lm3c reads and writes both, as the door does).
comptime CAUSAL_CHECKPOINT_SCHEMA = "mojolearn.generation.v1"
comptime CAUSAL_CHECKPOINT_SCHEMA_V2 = "mojolearn.generation.v2"
comptime CAUSAL_SAMPLING_POLICY_V2 = "mojolearn.sampling.fp32-compensated.v1"


@always_inline
def _prim_entry() -> EntryRef:
    """The embedding / RMSNorm / linear primitives of this library's column: THE DOOR'S OWN ENTRY (lane lm3c, one
    body): on the CPU column the inference primitives of training/neural_host_dispatch.mojo family 0 (the table
    training/causal_entry_neural_host.mojo publishes as CAUSAL_TABLE_PRIMITIVES, which the door's CPU route calls; lane
    lm3b had taken nn2b's training table `host_primitive_v1`, a second body of the same ops 0 / 2 / 4); on a GPU column
    the device primitive table the door's GPU route calls."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(neural_host_dispatch[0], 0)
    else:
        return EntryRef(native_primitive_v1, 0)


@always_inline
def _lin_entry() -> EntryRef:
    """The int15 quantizer and GEMM of this library's column (the door's CAUSAL_TABLE_LINALG: ops 6 and 5)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(causal_linalg_host_v1, 0)
    else:
        return EntryRef(causal_linalg_device_v1, 0)


def _quantize15(rows: Int, cols: Int, source: Int, mut hi: List[Int8], mut lo: List[Int8], mut ex: List[Int32]) raises:
    """One weight's int15 planes (the door's `_model_quantize15`: hi, lo (rows, cols) int8, exponents (rows,) int32)."""
    hi = List[Int8](length=max(rows * cols, 1), fill=Int8(0))
    lo = List[Int8](length=max(rows * cols, 1), fill=Int8(0))
    ex = List[Int32](length=max(rows, 1), fill=Int32(0))
    var a: List[Int] = [Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(ex.unsafe_ptr()), source]
    var words: List[Int] = [rows, cols]
    _ = entry_ref_call(_lin_entry(), CAUSAL_LIN_QUANTIZE_INT15, a, words, List[Float64]())


def _slot_ptr(layers: List[NNBlockSlot], i: Int) -> _SlotPtr:
    return _SlotPtr(unsafe_from_address=Int(layers.unsafe_ptr()) + i * size_of[NNBlockSlot]())


# ---------------------------------------------------------------- the model


struct CausalCoreModel(Movable):
    """One CausalLM (module note). `layers` is never resized after the build (its slots are addressed)."""
    var kind: Int                 # NNB_TRANSFORMER / NNB_MAMBA1 / NNB_MAMBA2
    var layer_kind: Int           # CAUSAL_LAYER_* (the decode loop's word)
    var kind_name: String         # "transformer" / "mamba1" / "mamba2"
    var model_type: String
    var plan_text: String         # the ModelPlan as JSON (models.plan_for's answer)
    var n_layers: Int
    var d: Int
    var v: Int
    var norm_eps: Float64
    var has_norm: Bool
    var tied: Bool
    var limited: Bool
    var max_positions: Int
    var embed: List[Float32]
    var norm: List[Float32]
    var head: List[Float32]
    var layers: List[NNBlockSlot]
    #: per layer, per weight slot (NN3's state_dict order): the tensor's shape as given (empty: absent)
    var shapes: List[List[List[Int]]]
    #: per layer: the checkpoint name of each weight slot ("" absent), its row slice (begin, end; -1: whole)
    var slot_names: List[List[String]]
    var slot_rows: List[List[Int]]
    var embed_name: String
    var norm_name: String
    var head_name: String
    var unused: List[String]
    var weight_format: String
    var profile: String
    var device: String
    var model_id: Int             # the store handle that owns it (a state's / stream's owner word)
    #: numeric_profile 'fixed15_v1' (a transformer model): the model's parts mask (the door's `_model_parts_mask`, on a
    #: GPU column after the device sabotage arms), and the head's int15 planes when the head part is on (made once at
    #: the build: the door's `_head_int15`)
    var parts: Int
    #: a per-part dict's mask as given (-1: a preset name; lane lm3c), kept for a reload
    var profile_mask: Int
    #: GPU column: the decode program serving this model's reads (its handle word in the session image's registry, 0
    #: none yet) and the session family that owns it (lane lm3c: the door's `_decode_program`)
    var program: Int
    var program_family: Int
    #: the lease on `program` (one int64 word, never resized: core/causal_owner.mojo `causal_lease_take`): only its
    #: holder reads on the kept program; a read that loses runs a private program released when it returns (the door's
    #: lane gs-fix-3 rule)
    var program_lease: List[Int64]
    var head_packed: Bool
    var head_hi: List[Int8]
    var head_lo: List[Int8]
    var head_ex: List[Int32]
    #: ParallelCausalLM (leftovers 2026-12-07, FOLLOWUPS p1c2): a Mamba layer's owner device as a one-device plan
    #: (core/device_plan.mojo), one per layer, empty for a layer on the process device (owner 0, or no placement).
    #: Built once at the placement; the layer's calls run with it bound (`_owner_enter`), so every context its Mamba
    #: entries take (`neural_ctx` / `process_ctx`) is the owner's. A Transformer layer is placed by its block session.
    var owners: List[List[Int]]

    def __init__(out self):
        self.kind = NNB_TRANSFORMER
        self.layer_kind = CAUSAL_LAYER_TRANSFORMER
        self.kind_name = String()
        self.model_type = String()
        self.plan_text = String()
        self.n_layers = 0
        self.d = 0
        self.v = 0
        self.norm_eps = 0.0
        self.has_norm = False
        self.tied = False
        self.limited = False
        self.max_positions = 0
        self.embed = List[Float32]()
        self.norm = List[Float32]()
        self.head = List[Float32]()
        self.layers = List[NNBlockSlot]()
        self.shapes = List[List[List[Int]]]()
        self.slot_names = List[List[String]]()
        self.slot_rows = List[List[Int]]()
        self.embed_name = String()
        self.norm_name = String()
        self.head_name = String()
        self.unused = List[String]()
        self.owners = List[List[Int]]()
        self.weight_format = String("float32")
        self.profile = String("fp32_v1")
        self.device = String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")
        self.model_id = 0
        self.parts = 0
        self.profile_mask = -1
        self.program = 0
        self.program_family = 0
        self.program_lease = List[Int64](length=1, fill=Int64(0))
        self.head_packed = False
        self.head_hi = List[Int8]()
        self.head_lo = List[Int8]()
        self.head_ex = List[Int32]()

    def head_address(self) -> Int:
        if self.tied:
            return Int(self.embed.unsafe_ptr())
        return Int(self.head.unsafe_ptr())

    def words(self) -> CausalModelWords:
        """The typed words the position rule reads (core/causal_owner.mojo)."""
        var w = CausalModelWords()
        w.kind = self.layer_kind
        w.width = self.d
        w.vocab = self.v
        w.layers = self.n_layers
        w.limited = self.limited
        w.max_positions = self.max_positions
        w.norm = self.has_norm
        w.norm_eps = self.norm_eps
        return w^


@always_inline
def _owner_enter(m: CausalCoreModel, i: Int) raises -> Bool:
    """Layer i's owner plan bound to this thread when it has one (a ParallelCausalLM Mamba layer on a device other than
    the process device; `CausalCoreModel.owners`): True, and the caller exits it after the layer's call. One compare
    for an unplaced model."""
    if i < len(m.owners) and len(m.owners[i]) > 0:
        device_plan_enter(m.owners[i])
        return True
    return False


def causal_core_close(mut m: CausalCoreModel):
    """A GPU column's block sessions and its kept decode program closed (the model's free, or a reload)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        for i in range(len(m.layers)):  # driver-loop: over the model's layers (its free)
            _transformer_session_close(_slot_ptr(m.layers, i))
        _program_release(m.program_family, m.program)
        m.program = 0


def _program_entry(family: Int) -> EntryRef:
    """The decode program's session entry of a GPU column (the door's `program_read` family word: 0 the transformer
    image's, 1 the Mamba image's; core/causal_lm_entry_table_sessions.mojo), called directly: the C library links the
    image (no table lookup)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return entry_ref_unresolved()
    else:
        if family == 0:
            return EntryRef(causal_sessions_transformer_v1, 0)
        return EntryRef(causal_sessions_mamba_v1, 0)


def _program_release(family: Int, handle: Int):
    """PROGRAM_RELEASE of a held program (best effort: a free reports nothing)."""
    if handle == 0:
        return
    try:
        var none = List[Int]()
        var words: List[Int] = [handle]
        _ = entry_ref_call(_program_entry(family), CAUSAL_SESSION_PROGRAM_RELEASE, none, words, List[Float64]())
    except:
        pass


# ---------------------------------------------------------------- the plan's words


struct CausalPlanView(Movable):
    """The plan's JSON document and the fields the build reads (models.plan_for's answer, or a ModelPlan's fields)."""
    var doc: JsonDoc
    var root: Int

    def __init__(out self):
        self.doc = JsonDoc()
        self.root = -1

    def node(self, name: String) -> Int:
        return json_member(self.doc, self.root, name)

    def text(self, name: String) raises -> String:
        var n = self.node(name)
        if n < 0 or self.doc.kind[n] != JSON_STRING:
            raise Error("TypeError: model metadata requires an exact string (" + name + ")")
        return self.doc.text[n].copy()

    def text_or_none(self, name: String, mut present: Bool) raises -> String:
        var n = self.node(name)
        if n < 0 or self.doc.kind[n] == JSON_NULL:
            present = False
            return String()
        if self.doc.kind[n] != JSON_STRING:
            raise Error("TypeError: model metadata requires an exact string (" + name + ")")
        present = True
        return self.doc.text[n].copy()

    def int(self, name: String) raises -> Int:
        var n = self.node(name)
        if n < 0 or self.doc.kind[n] != JSON_NUMBER:
            raise Error("TypeError: model metadata requires an exact integer (" + name + ")")
        return json_number_int(self.doc, n)

    def number(self, name: String) raises -> Float64:
        var n = self.node(name)
        if n < 0 or self.doc.kind[n] != JSON_NUMBER:
            raise Error("TypeError: model metadata requires a number (" + name + ")")
        return _json_float(self.doc, n)

    def truth(self, name: String) -> Bool:
        var n = self.node(name)
        return n >= 0 and self.doc.kind[n] == JSON_TRUE


def _json_float(doc: JsonDoc, node: Int) raises -> Float64:
    ref token = doc.text[node]
    if token == "Infinity":
        return inf[DType.float64]()
    if token == "-Infinity":
        return -inf[DType.float64]()
    return atof(token)


def causal_plan_view(text: String) raises -> CausalPlanView:
    var v = CausalPlanView()
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the plan's bytes, once per build)
        raw.append(view[i])
    v.root = json_parse(v.doc, raw)
    if v.doc.kind[v.root] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    return v^


def causal_plan_layer_map(p: CausalPlanView) raises -> List[CausalLayerEntry]:
    """The plan's layer map ([key, name, [begin, end] or null] entries; the door's `causal_layer_map_unpack` words)."""
    var node = p.node("layer_map")
    if node < 0 or p.doc.kind[node] != JSON_ARRAY:
        raise Error("TypeError: model metadata requires exact list or tuple storage")
    var out = List[CausalLayerEntry](capacity=json_count(p.doc, node))
    for k in range(json_count(p.doc, node)):  # driver-loop: over the plan's layer map entries (once per build)
        var e = json_item(p.doc, node, k)
        if p.doc.kind[e] != JSON_ARRAY or json_count(p.doc, e) != 3:
            raise Error("ValueError: model layer map requires name, checkpoint name and row slice")
        var key = json_item(p.doc, e, 0)
        var name = json_item(p.doc, e, 1)
        if p.doc.kind[key] != JSON_STRING or p.doc.kind[name] != JSON_STRING:
            raise Error("TypeError: model metadata requires an exact string")
        var rows = json_item(p.doc, e, 2)
        var begin = 0
        var end = 0
        var has = p.doc.kind[rows] != JSON_NULL
        if has:
            if p.doc.kind[rows] != JSON_ARRAY or json_count(p.doc, rows) != 2:
                raise Error("ValueError: model weight row slice requires two offsets")
            begin = json_number_int(p.doc, json_item(p.doc, rows, 0))
            end = json_number_int(p.doc, json_item(p.doc, rows, 1))
        out.append(CausalLayerEntry(p.doc.text[key].copy(), p.doc.text[name].copy(), has, begin, end))
    return out^


def causal_plan_checkpoint_names(p: CausalPlanView) raises -> List[String]:
    """`ModelPlan.checkpoint_names()` (the door's `model_checkpoint_names_snapshot`)."""
    var outer = List[String]()
    outer.append(p.text("embed_name"))
    var present = False
    var norm = p.text_or_none("norm_name", present)
    if present:
        outer.append(norm)
    var head = p.text_or_none("head_name", present)
    if present:
        outer.append(head)
    return causal_checkpoint_names(outer, causal_plan_layer_map(p), p.int("n_layers"))


# ---------------------------------------------------------------- block configuration from the plan


def _option_node(p: CausalPlanView, options: Int, name: String) -> Int:
    if options < 0:
        return -1
    return json_member(p.doc, options, name)


def _transformer_config(p: CausalPlanView, profile_code: Int) raises -> List[Float64]:
    """The NEW words NN3's TransformerBlock reads (mamba/nn_block_member.mojo module note), from the interface
    defaults (INTERFACE_DEFAULTS: the generated import table) updated by the plan's block options, as the door's
    `_model_block` builds `options` (:580-581) before `causal_transformer_block`."""
    var options = p.node("block_options")
    # the defaults first (by name), then the plan's value when it names the option
    var n_kv_given = False
    var n_kv = 0
    var hd_given = False
    var hd = 0
    var window = 0
    var theta = 10000.0
    var rope_dim_given = False
    var rope_dim = 0
    var max_positions = 8192
    var qkv_bias = False
    var o_bias = False
    var norm_code = 0
    var norm_eps = 1e-6
    var norm_bias = False
    var mlp_code = 0
    var mlp_bias = False
    var qk_norm = False
    var softcap_given = False
    var softcap = 0.0
    for row in range(IMPORT_HF_OPTION_ROWS):  # small-loop(the sixteen interface options, defaults' order)
        var name = import_hf_option(row)
        var node = _option_node(p, options, name)
        var kind = import_hf_default_kind(row)
        var is_none: Bool
        var b = False
        var i = 0
        var f = 0.0
        var t = String()
        if node >= 0:
            var nk = p.doc.kind[node]
            is_none = nk == JSON_NULL
            if nk == JSON_TRUE or nk == JSON_FALSE:
                b = nk == JSON_TRUE
                i = 1 if b else 0
                f = Float64(i)
            elif nk == JSON_NUMBER:
                f = _json_float(p.doc, node)
                try:
                    i = json_number_int(p.doc, node)
                except:
                    i = Int(f)
                b = f != 0.0
            elif nk == JSON_STRING:
                t = p.doc.text[node].copy()
            elif nk == JSON_OBJECT or nk == JSON_ARRAY:
                if name == "rope_scaling":
                    raise Error("CausalLM: unsupported rope_scaling through the C library's plan; rope_scaling is refused by plan_for")
                raise Error("TypeError: model metadata: block option " + name + " is not a scalar")
        else:
            is_none = kind == IMPORT_VALUE_NONE
            if kind == IMPORT_VALUE_BOOL:
                b = import_hf_default_int(row) != 0
                i = 1 if b else 0
            elif kind == IMPORT_VALUE_INT:
                i = import_hf_default_int(row)
                f = Float64(i)
            elif kind == IMPORT_VALUE_FLOAT:
                f = import_hf_default_float(row)
            elif kind == IMPORT_VALUE_TEXT:
                t = import_hf_default_text(row)
        if name == "n_kv_heads":
            n_kv_given = not is_none
            n_kv = i
        elif name == "head_dim":
            hd_given = not is_none
            hd = i
        elif name == "window":
            window = i
        elif name == "rope_theta":
            theta = f if f != 0.0 else Float64(i)
        elif name == "rope_dim":
            rope_dim_given = not is_none
            rope_dim = i
        elif name == "max_positions":
            max_positions = i
        elif name == "qkv_bias":
            qkv_bias = b
        elif name == "o_bias":
            o_bias = b
        elif name == "norm":
            if t == "rmsnorm":
                norm_code = 0
            elif t == "layernorm":
                norm_code = 1
            elif t == "rmsnorm_offset":
                norm_code = 2
            else:
                raise Error("CausalLM: unsupported norm='" + t + "'; norm is 'rmsnorm', 'layernorm' or 'rmsnorm_offset'")
        elif name == "norm_eps":
            norm_eps = f if f != 0.0 else Float64(i)
        elif name == "norm_bias":
            norm_bias = b
        elif name == "mlp":
            if t == "swiglu":
                mlp_code = 0
            elif t == "gelu":
                mlp_code = 1
            elif t == "gelu_tanh":
                mlp_code = 2
            elif t == "geglu":
                mlp_code = 3
            elif t == "geglu_tanh":
                mlp_code = 4
            else:
                raise Error("CausalLM: unsupported mlp='" + t
                            + "'; mlp is 'swiglu', 'gelu', 'gelu_tanh', 'geglu' or 'geglu_tanh'")
        elif name == "mlp_bias":
            mlp_bias = b
        elif name == "qk_norm":
            qk_norm = b
        elif name == "attn_softcap":
            softcap_given = not is_none
            softcap = f if f != 0.0 else Float64(i)
    # 27 words: [21] the profile (NN3: 0 None, 1 'fixed15_v1', 2 'fp32_v1'), [22 .. 26] rope_scaling None (the planner
    # refuses a rope_scaling, `_config_transformer`)
    # lane lm3c: [27] a per-part dict's parts mask + 1 (0: the preset's; the caller writes it after this)
    var w = List[Float64](length=28, fill=0.0)
    w[0] = Float64(NNB_TRANSFORMER)
    w[1] = Float64(p.int("n_heads"))
    w[2] = Float64(n_kv)
    w[3] = 1.0 if n_kv_given else 0.0
    w[4] = Float64(hd)
    w[5] = 1.0 if hd_given else 0.0
    w[6] = Float64(window)
    w[7] = theta
    w[8] = Float64(rope_dim)
    w[9] = 1.0 if rope_dim_given else 0.0
    w[10] = Float64(max_positions)
    w[11] = 1.0 if qkv_bias else 0.0
    w[12] = 1.0 if o_bias else 0.0
    w[13] = Float64(norm_code)
    w[14] = norm_eps
    w[15] = 1.0 if norm_bias else 0.0
    w[16] = Float64(mlp_code)
    w[17] = 1.0 if mlp_bias else 0.0
    w[18] = 1.0 if qk_norm else 0.0
    w[19] = softcap
    w[20] = 1.0 if softcap_given else 0.0
    w[21] = Float64(profile_code)
    return w^


def _dt_limit(p: CausalPlanView, mut lo: Float64, mut hi: Float64):
    """Mamba-2's dt_limit from the plan's block_kwargs (`_model_recurrent_shapes` :503-509: absent, (0.0, inf))."""
    lo = 0.0
    hi = inf[DType.float64]()
    var kwargs = p.node("block_kwargs")
    if kwargs < 0 or p.doc.kind[kwargs] != JSON_OBJECT:
        return
    var limit = json_member(p.doc, kwargs, "dt_limit")
    if limit < 0 or p.doc.kind[limit] != JSON_ARRAY or json_count(p.doc, limit) != 2:
        return
    try:
        lo = _json_float(p.doc, json_item(p.doc, limit, 0))
        hi = _json_float(p.doc, json_item(p.doc, limit, 1))
    except:
        pass


# ---------------------------------------------------------------- the tensors a build takes


struct CausalTensor(Copyable, Movable):
    """One named float32 tensor of a build: its shape and its words (a checkpoint read widened, or a caller's array
    copied once)."""
    var shape: List[Int]
    var data: List[Float32]

    def __init__(out self, var shape: List[Int], var data: List[Float32]):
        self.shape = shape^
        self.data = data^


def _count(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):  # small-loop(a tensor's rank)
        n *= shape[i]
    return n


def _shape_text(shape: List[Int]) -> String:
    """Python's str of a shape tuple."""
    var s = String("(")
    for i in range(len(shape)):  # small-loop(a tensor's rank)
        if i > 0:
            s += ", "
        s += String(shape[i])
    if len(shape) == 1:
        s += ","
    return s + ")"


def causal_tensor_from_read(var t: StTensor, name: String) raises -> CausalTensor:
    """A checkpoint read (bf16 'widen': float32 words, or an integer tensor the model refuses by name, as the door's
    `_model_f32`)."""
    if t.dtype != 0:  # ST_F32 (F16 / BF16 widened by the reader)
        raise Error("TypeError: CausalLM: tensor " + name + " must be floating point")
    var n = _count(t.shape)
    var data = List[Float32](unsafe_uninit_length=max(n, 1))
    if n > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=_F32P(unsafe_from_address=Int(t.data.unsafe_ptr())), count=n)
    data.resize(n, Float32(0))
    var shape = t.shape.copy()
    _ = len(t.data)
    return CausalTensor(shape^, data^)


# ---------------------------------------------------------------- building a model


def _is_projection(kind: Int, key: String) -> Bool:
    """The block keys a packed weight format packs (models/causal_lm.py `_PROJECTIONS`)."""
    if kind == NNB_TRANSFORMER:
        return (key == "q_proj.weight" or key == "k_proj.weight" or key == "v_proj.weight" or key == "o_proj.weight"
                or key == "gate_proj.weight" or key == "up_proj.weight" or key == "down_proj.weight")
    if kind == NNB_MAMBA1:
        return key == "in_proj.weight" or key == "x_proj.weight" or key == "dt_proj.weight" or key == "out_proj.weight"
    return key == "in_proj.weight" or key == "out_proj.weight"


def _pack_roundtrip(format: String, shape: List[Int], mut values: List[Float32]) raises:
    """weight_format 'bfloat16' / 'int8' (the door's `_model_pack` at the read, `_model_unpack` at the block's
    construction, bindings/causal_lm_construct_door.mojo :150-210): the projection packed by the column's linalg
    entry (bf16 bits, or int8 codes and row exponents) and unpacked to the float32 words the block computes with,
    once per build. (A BF16 checkpoint tensor read widened and packed again gives the bits the door reads directly.)"""
    if len(shape) != 2:
        raise Error("CausalLM: packed projection weights require two dimensions")
    var rows = shape[0]
    var cols = shape[1]
    var n = rows * cols
    var out = List[Float32](length=max(n, 1), fill=Float32(0))
    var lin = _lin_entry()
    var no_floats = List[Float64]()
    if format == "bfloat16":
        var bits = List[UInt16](length=max(n, 1), fill=UInt16(0))
        var pa: List[Int] = [Int(bits.unsafe_ptr()), Int(values.unsafe_ptr())]
        var pw: List[Int] = [n]
        _ = entry_ref_call(lin, CAUSAL_LIN_TO_BF16, pa, pw, no_floats)
        var ua: List[Int] = [Int(out.unsafe_ptr()), Int(bits.unsafe_ptr())]
        _ = entry_ref_call(lin, CAUSAL_LIN_FROM_BF16, ua, pw, no_floats)
        _ = len(bits)
    else:
        var codes = List[Int8](length=max(n, 1), fill=Int8(0))
        var exponents = List[Int32](length=max(rows, 1), fill=Int32(0))
        var qa: List[Int] = [Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr()), Int(values.unsafe_ptr())]
        var qw: List[Int] = [rows, cols]
        _ = entry_ref_call(lin, CAUSAL_LIN_QUANTIZE_INT8, qa, qw, no_floats)
        var da: List[Int] = [Int(out.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr())]
        _ = entry_ref_call(lin, CAUSAL_LIN_DEQUANTIZE_INT8, da, qw, no_floats)
        _ = len(codes)
        _ = len(exponents)
    out.resize(n, Float32(0))
    swap(values, out)


def _profile_code(kind_name: String, requested: String, given: Bool, mask: Int) raises -> String:
    """The canonical profile (module note; the door's `_model_profile` :236-284): a transformer model's None is the
    inference default 'fixed15_v1' (its layers through NN3's fixed15 entries, its head through the int15 GEMM);
    'fp32_v1' computes every product in float32; a Mamba model with None runs 'fp32_v1' (the profile row does not reach
    its family) and refuses a named 'fixed15_v1' in the door's words. The process default (`set_numeric_profile`,
    MOJOLEARN_NUMERIC_PROFILE) is the Python process's (spec Q8): the C library's None is the inference default.
    lane lm3c: `mask` >= 0 is a per-part dict already resolved by core/numeric_profile_spec.mojo (`requested` its
    canonical text): the 'mamba1' / 'mamba2' families have no parts, so a dict is refused for them in the door's
    family words."""
    if given and mask >= 0:
        if kind_name != "transformer":
            raise Error("ValueError: mojolearn: numeric_profile " + requested + " sets parts that are not parts of the '"
                        + kind_name + "' family (its parts: )")
        return requested.copy()
    var name = String(requested.strip())
    if given and name != "fp32_v1" and name != "fixed15_v1":
        raise Error("numeric_profile=" + name + " is not offered: not a registered numeric profile")
    if given and name == "fixed15_v1" and kind_name != "transformer":
        raise Error("NotImplementedError: numeric_profile=fixed15_v1 does not compute the " + kind_name + " family")
    if given:
        return name^
    return String("fixed15_v1") if kind_name == "transformer" else String("fp32_v1")


def causal_core_build(p: CausalPlanView, var tensors: Dict[String, CausalTensor], weight_format: String,
                      max_positions_given: Bool, max_positions: Int, device: String, profile: String,
                      profile_given: Bool, var unused: List[String], plan_text: String,
                      profile_mask: Int = -1) raises -> CausalCoreModel:
    """`_causal_model_prepare_snapshot` + `_causal_model_init` (module note) over named tensors (checkpoint names).
    `profile_mask` >= 0: a per-part dict's parts mask (core/numeric_profile_spec.mojo; `profile` its canonical text)."""
    if weight_format != "float32" and weight_format != "bfloat16" and weight_format != "int8":
        raise Error("CausalLM: weight_format must be one of float32, bfloat16 or int8; unsupported weight_format "
                    + weight_format)
    var dev = device
    if dev == "" or dev == "auto":
        dev = String("cpu") if MEMBER_ROUTE_COLUMN_HOST else String("gpu")
    if dev != "cpu" and dev != "gpu":
        raise Error("ValueError: device must be 'gpu', 'cpu' or None, got '" + device + "'")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if dev == "gpu":
            raise Error("ValueError: mojolearn core C API: device='gpu' is served by a GPU library; this library is "
                        + "the CPU column")
    else:
        if dev == "cpu":
            raise Error("ValueError: mojolearn core C API: device='cpu' is served by the CPU library; this library is "
                        + "a GPU column")
    var m = CausalCoreModel()
    m.kind_name = p.text("kind")
    if m.kind_name == "transformer":
        m.kind = NNB_TRANSFORMER
        m.layer_kind = CAUSAL_LAYER_TRANSFORMER
    elif m.kind_name == "mamba1":
        m.kind = NNB_MAMBA1
        m.layer_kind = CAUSAL_LAYER_MAMBA1
    elif m.kind_name == "mamba2":
        m.kind = NNB_MAMBA2
        m.layer_kind = CAUSAL_LAYER_MAMBA2
    else:
        raise Error("UnsupportedModel: model kind " + m.kind_name + " is not a CausalLM layer kind")
    m.profile = _profile_code(m.kind_name, profile, profile_given, profile_mask)
    m.profile_mask = profile_mask if profile_given else -1
    # the model's parts mask (0: fp32_v1); fixed15 layers when it sets a block part
    var model_mask = NP_MASK_FP32_V1
    if profile_given and profile_mask >= 0:
        model_mask = profile_mask
    elif m.profile == "fixed15_v1":
        model_mask = NP_MASK_FIXED15_V1
    m.weight_format = weight_format
    m.device = dev
    m.plan_text = plan_text
    var present = False
    m.model_type = p.text_or_none("model_type", present)
    m.d = p.int("d_model")
    m.v = p.int("vocab_size")
    m.n_layers = p.int("n_layers")
    m.norm_eps = p.number("norm_eps")
    if m.d < 1 or m.v < 1 or m.n_layers < 1:
        raise Error("CausalLM: model dimensions and layer count must be positive")
    # max_positions (:926-939)
    if m.kind_name == "transformer":
        var cap_node = p.node("max_position_embeddings")
        var config_cap = 8192
        if cap_node >= 0 and p.doc.kind[cap_node] == JSON_NUMBER:
            config_cap = json_number_int(p.doc, cap_node)
        var cap = min(config_cap, 8192)
        var mp = max_positions if max_positions_given else cap
        if mp < 1:
            raise Error("CausalLM: max_positions must be positive")
        if mp > config_cap or mp > 8192:
            raise Error("UnsupportedModel: max_positions exceeds max_position_embeddings or transformer ceiling 8192")
        m.limited = True
        m.max_positions = mp
    elif max_positions_given:
        m.limited = True
        m.max_positions = max_positions
    # the three top tensors (:941-963)
    m.embed_name = p.text("embed_name")
    m.norm_name = p.text_or_none("norm_name", m.has_norm)
    var has_head = False
    m.head_name = p.text_or_none("head_name", has_head)
    m.tied = not has_head
    var embed = tensors.pop(m.embed_name)
    if len(embed.shape) != 2 or embed.shape[0] != m.v or embed.shape[1] != m.d:
        raise Error("UnsupportedModel: model_type " + m.model_type + ": vocab_size=" + String(m.v) + " and hidden_size="
                    + String(m.d) + " but " + m.embed_name + " has shape " + _shape_text(embed.shape))
    swap(m.embed, embed.data)
    if m.has_norm:
        var norm = tensors.pop(m.norm_name)
        if len(norm.shape) != 1 or norm.shape[0] != m.d:
            raise Error("UnsupportedModel: tensor " + m.norm_name + " has shape " + _shape_text(norm.shape)
                        + ", want hidden_size=" + String(m.d))
        swap(m.norm, norm.data)
    if has_head:
        var head = tensors.pop(m.head_name)
        if len(head.shape) != 2 or head.shape[0] != m.v or head.shape[1] != m.d:
            raise Error("UnsupportedModel: tensor " + m.head_name + " has shape " + _shape_text(head.shape)
                        + ", want vocab_size=" + String(m.v) + " and hidden_size=" + String(m.d))
        swap(m.head, head.data)
    causal_lm_check_finite(f32_ptr(Int(m.embed.unsafe_ptr())), len(m.embed))
    if m.has_norm:
        causal_lm_check_finite(f32_ptr(Int(m.norm.unsafe_ptr())), len(m.norm))
    if has_head:
        causal_lm_check_finite(f32_ptr(Int(m.head.unsafe_ptr())), len(m.head))
    # the layers (`_model_block` per layer, NN3's `_load_from`)
    var entries = causal_plan_layer_map(p)
    var names = nn_block_weight_names(m.kind)
    var config = List[Float64]()
    if m.kind == NNB_TRANSFORMER:
        config = _transformer_config(p, 1 if np_block_parts(model_mask) != 0 else 2)
        if profile_mask >= 0:
            config[27] = Float64(profile_mask + 1)
    var lo = 0.0
    var hi = 0.0
    if m.kind == NNB_MAMBA2:
        _dt_limit(p, lo, hi)
    m.layers = List[NNBlockSlot](capacity=m.n_layers)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per build)
        var blk = NNBlockSlot()
        blk.kind = m.kind
        blk.live = True
        blk.config = config.copy()
        blk.dt_lo = lo
        blk.dt_hi = hi
        m.layers.append(blk^)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per build)
        var mapping = causal_layer_weights(entries, i)
        var given = List[MemberMatrix](capacity=len(names))
        var shapes = List[List[Int]](capacity=len(names))
        var slot_names = List[String](capacity=len(names))
        var slot_rows = List[Int](capacity=2 * len(names))
        var held = List[List[Float32]](capacity=len(names))
        for k in range(len(names)):  # small-loop(the block's weight slots)
            var found = -1
            for e in range(len(mapping)):  # small-loop(the layer's map entries)
                if mapping[e].key == names[k]:
                    found = e
            if found < 0:
                given.append(MemberMatrix())
                shapes.append(List[Int]())
                slot_names.append(String())
                slot_rows.append(-1)
                slot_rows.append(-1)
                held.append(List[Float32]())
                continue
            ref entry = mapping[found]
            var tensor_shape = List[Int]()
            var values = List[Float32]()
            if entry.has_rows:
                # the phi3 fused projection: a row slice of the checkpoint tensor (the door's :1126-1147)
                if entry.name not in tensors:
                    raise Error("UnsupportedModel: checkpoint lacks tensor " + entry.name)
                ref w = tensors[entry.name]
                if len(w.shape) != 2 or entry.begin < 0 or entry.end < entry.begin or entry.end > w.shape[0]:
                    raise Error("UnsupportedModel: checkpoint tensor " + entry.name
                                + " is too small for projection row slice")
                var cols = w.shape[1]
                var rows = entry.end - entry.begin
                values = List[Float32](unsafe_uninit_length=max(rows * cols, 1))
                if rows * cols > 0:
                    unsafe_memcpy(dest=values.unsafe_ptr(), src=w.data.unsafe_ptr() + entry.begin * cols,
                                  count=rows * cols)
                values.resize(rows * cols, Float32(0))
                tensor_shape = [rows, cols]
                slot_rows.append(entry.begin)
                slot_rows.append(entry.end)
            else:
                var t = tensors.pop(entry.name)
                tensor_shape = t.shape.copy()
                swap(values, t.data)
                slot_rows.append(-1)
                slot_rows.append(-1)
            if weight_format != "float32" and _is_projection(m.kind, names[k]):
                _pack_roundtrip(weight_format, tensor_shape, values)
            var rows_v = tensor_shape[0] if len(tensor_shape) > 0 else 1
            var cols_v = _count(tensor_shape) // rows_v if rows_v > 0 else 0
            if len(tensor_shape) == 1:
                rows_v = 1
                cols_v = tensor_shape[0]
            given.append(MemberMatrix(Int(values.unsafe_ptr()), rows_v, cols_v, MEMBER_F32))
            shapes.append(tensor_shape^)
            slot_names.append(entry.name.copy())
            held.append(values^)
        _load_from(_slot_ptr(m.layers, i), given)
        _ = len(held)  # the given views read `held` above
        m.shapes.append(shapes^)
        m.slot_names.append(slot_names^)
        m.slot_rows.append(slot_rows^)
    # the phi3 fused tensors were read by row slices: drop them now (each name may serve two slots)
    var rest = List[String]()
    for ref item in tensors.items():  # small-loop(the tensors the layers did not take)
        rest.append(item.key.copy())
    for ref name in rest:  # small-loop(the fused tensors' names)
        var fused = False
        for i in range(m.n_layers):  # driver-loop: over the model's layers
            for k in range(len(m.slot_names[i])):  # small-loop(the block's weight slots)
                if m.slot_names[i][k] == name and m.slot_rows[i][2 * k] >= 0:
                    fused = True
        if not fused:
            raise Error("CausalLM: unexpected weight tensor " + name)
    # fixed15_v1: the model's parts mask (`_model_parts_mask` :761: on a GPU column under the device arms) and the
    # head's planes when the head part is on (`_causal_model_init` :1028-1032), once per build; the layers took
    # theirs in NN3's `_load_from` (`_profile_parts`)
    if m.kind == NNB_TRANSFORMER and model_mask != 0:
        var mask = model_mask
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            mask = np_parts_sabotage_device(mask)
        m.parts = mask
        if np_part_on(mask, NP_PART_HEAD):
            _quantize15(m.v, m.d, m.head_address(), m.head_hi, m.head_lo, m.head_ex)
            m.head_packed = True
    m.unused = unused^
    return m^


def causal_core_load(path: String, weight_format: String, max_positions_given: Bool, max_positions: Int,
                     device: String, profile: String, profile_given: Bool, plan_text: String,
                     profile_mask: Int = -1) raises -> CausalCoreModel:
    """`CausalLM.load(path, ...)` (`causal_model_load_binding` :1161-1205): config.json planned (the caller gives the
    plan text: transformer/hf_config_plan.mojo `hf_plan_for`), the checkpoint opened, every name the plan needs read
    (float32, bf16 widened), the others recorded as unused, the model built."""
    var p = causal_plan_view(plan_text)
    var ck = st_checkpoint_open(path)
    var tensors = Dict[String, CausalTensor]()
    var unused = List[String]()
    try:
        st_checkpoint_index(ck)
        var need = causal_plan_checkpoint_names(p)
        for ref name in need:  # driver-loop: over the plan's checkpoint names (once per load)
            if name not in ck.by_name:
                raise Error("UnsupportedModel: checkpoint lacks tensor " + name)
        for ref name in need:  # driver-loop: over the plan's checkpoint names: one read each (once per load)
            tensors[name] = causal_tensor_from_read(st_checkpoint_read(ck, name, String("widen")), name)
        for ref name in ck.names:  # driver-loop: over the checkpoint's names (the unused ones)
            var wanted = False
            for ref n2 in need:  # small-loop(the plan's names)
                if n2 == name:
                    wanted = True
                    break
            if not wanted:
                unused.append(name.copy())
    except error:
        st_checkpoint_close(ck)
        raise error^
    st_checkpoint_close(ck)
    return causal_core_build(p, tensors^, weight_format, max_positions_given, max_positions, device, profile,
                             profile_given, unused^, plan_text, profile_mask)


# ---------------------------------------------------------------- the decode state


struct CausalCoreState(Movable):
    """`CausalLMState` (models/causal_lm.py:108): one block state per layer (NN3's state records), the batch, the
    capacity, the positions consumed, whether it is usable, and its model's owner word."""
    var batch: Int
    var capacity: Int
    var positions: Int
    var usable: Bool
    var owner: Int
    var layers: List[NNBlockSlot]

    def __init__(out self):
        self.batch = 0
        self.capacity = 0
        self.positions = 0
        self.usable = True
        self.owner = 0
        self.layers = List[NNBlockSlot]()


def causal_core_allocate(m: CausalCoreModel, b: Int, cap: Int) raises -> CausalCoreState:
    """`allocate_state(batch_size, max_tokens)` (:863-899): positive sizes, the position rule, one zero state per
    layer (`causal_layer_allocate_fields`: NN3's `_new_state`, the same pieces)."""
    if b < 1 or cap < 1:
        raise Error("CausalLM: batch_size and max_tokens must be positive")
    causal_positions_admit(m.words(), False, 0, 0, cap)
    var st = CausalCoreState()
    st.batch = b
    st.capacity = cap
    st.owner = m.model_id
    st.layers = List[NNBlockSlot](capacity=m.n_layers)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per allocation)
        st.layers.append(_new_state(_slot_ptr(m.layers, i), b, cap))
    return st^


def causal_core_admit(m: CausalCoreModel, st: CausalCoreState, b: Int, l: Int) raises:
    """The state check of a forward (`_state` :915-940, core/causal_owner.mojo `causal_state_admit`'s refusals)."""
    if st.owner != m.model_id:
        raise Error("CausalLM: state belongs to another model")
    if not st.usable:
        raise Error("CausalLM: state lost after a failed call; reset or restore it")
    if st.batch != b or len(st.layers) != m.n_layers:
        raise Error("CausalLM: state batch/layer counts disagree with model and input")
    causal_positions_admit(m.words(), True, st.positions, st.capacity, l)


def causal_core_reset(m: CausalCoreModel, mut st: CausalCoreState) raises:
    """`reset_state(state)` (:943-966): fresh layers of the same batch and capacity, positions 0, usable."""
    if st.owner != m.model_id:
        raise Error("CausalLM: state belongs to another model")
    var fresh = causal_core_allocate(m, st.batch, st.capacity)
    swap(st.layers, fresh.layers)
    st.positions = 0
    st.usable = True


# ---------------------------------------------------------------- the layer state's named arrays (lane lm3c)


def causal_state_array_names(kind: Int) -> List[String]:
    """A layer state's arrays, Python's attribute names in the door's order (`_state_arrays` :4367, profile 1)."""
    if kind == NNB_TRANSFORMER:
        return [String("k_cache"), String("v_cache")]
    if kind == NNB_MAMBA2:
        return [String("conv_window"), String("h"), String("buffer_xbc"), String("buffer_dtraw")]
    return [String("conv_window"), String("h")]


def causal_state_counter_names(kind: Int) -> List[String]:
    """A layer state's counters (the door's checkpoint keys :4519-4525)."""
    if kind == NNB_TRANSFORMER:
        return [String("cached_tokens")]
    if kind == NNB_MAMBA1:
        return [String("absolute_position"), String("profile_id")]
    return [String("buffered_tokens")]


def causal_state_piece_shapes(m: CausalCoreModel, i: Int, b: Int, cap: Int) -> List[List[Int]]:
    """The Python shapes of layer i's state arrays (`causal_layer_allocate_fields` :808-848): a transformer cache is
    one flat (b * n_kv_heads * slots * head_dim,) array; the Mamba states are (b, d_inner, 4) / (b, d_inner, 16) and
    (b, conv_dim, 4) / (b, nheads, 64, 128) / (b, 256, conv_dim) / (b, 256, nheads)."""
    ref blk = m.layers[i]
    if m.kind == NNB_TRANSFORMER:
        var slots = cap if blk.window == 0 else blk.window
        var n = b * blk.n_kv_heads * slots * blk.head_dim
        return [[n], [n]]
    if m.kind == NNB_MAMBA1:
        return [[b, blk.d_inner, 4], [b, blk.d_inner, 16]]
    return [[b, blk.conv_dim, 4], [b, blk.nheads, 64, 128], [b, 256, blk.conv_dim], [b, 256, blk.nheads]]


def _counter_value(kind: Int, st: NNBlockSlot, k: Int) -> Int:
    if kind == NNB_TRANSFORMER:
        return st.cached
    if kind == NNB_MAMBA1:
        return st.position if k == 0 else st.profile_id
    return st.buffered


def _counter_set(kind: Int, mut st: NNBlockSlot, k: Int, value: Int):
    if kind == NNB_TRANSFORMER:
        st.cached = value
    elif kind == NNB_MAMBA1:
        if k == 0:
            st.position = value
        else:
            st.profile_id = value
    else:
        st.buffered = value


struct CausalNamedArray(Copyable, Movable):
    """One caller array of a named block: its name, address, shape and MEMBER dtype code (a view: nothing copied)."""
    var name: String
    var address: Int
    var shape: List[Int]
    var dtype: Int

    def __init__(out self, var name: String, address: Int, var shape: List[Int], dtype: Int):
        self.name = name^
        self.address = address
        self.shape = shape^
        self.dtype = dtype


def _shape_equal(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(an array's axes)
        if a[k] != b[k]:
            return False
    return True


def causal_core_state_from_named(m: CausalCoreModel, b: Int, cap: Int, arrays: List[CausalNamedArray]) raises -> CausalCoreState:
    """`CausalLMState(batch_size, max_tokens, layers, *, owner)` through C (lane lm3c): the layers as NAMED ARRAYS,
    "<layer>.<attribute>" (Python's layer state attributes: k_cache / v_cache / cached_tokens; conv_window / h /
    absolute_position / profile_id; conv_window / h / buffer_xbc / buffer_dtraw / buffered_tokens), each array float32
    of the layer's shape, each counter an integer array of one element. A layer's counters may be left out (the fresh
    state's values); every array of every layer is required; an unknown name, a wrong shape or dtype is refused. The
    state's positions start at 0 (the door's `causal_state_init_binding` :4684). Each array copied once (the state owns
    its words, as allocate_state's)."""
    var st = causal_core_allocate(m, b, cap)
    var names = causal_state_array_names(m.kind)
    var counters = causal_state_counter_names(m.kind)
    var used = List[Bool](length=len(arrays), fill=False)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per construction)
        var shapes = causal_state_piece_shapes(m, i, b, cap)
        for k in range(len(names)):  # small-loop(a layer state's arrays)
            var key = String(i) + "." + names[k]
            var found = -1
            for j in range(len(arrays)):  # small-loop(the given arrays, once per construction)
                if arrays[j].name == key:
                    found = j
            if found < 0:
                raise Error("TypeError: CausalLMState: layers[" + String(i) + "] lacks its " + names[k]
                            + " array (named '" + key + "')")
            used[found] = True
            ref given = arrays[found]
            if (given.dtype & MEMBER_DTYPE_MASK) != MEMBER_F32 or not _shape_equal(given.shape, shapes[k]):
                raise Error("TypeError: CausalLMState: layers[" + String(i) + "]." + names[k] + " must be a float32 "
                            + "array of shape " + _shape_text(shapes[k]) + " (got shape " + _shape_text(given.shape)
                            + ")")
            var count = len(st.layers[i].pieces[k])
            if count > 0:
                unsafe_memcpy(dest=st.layers[i].pieces[k].unsafe_ptr(), src=_F32P(unsafe_from_address=given.address),
                              count=count)
        for k in range(len(counters)):  # small-loop(a layer state's counters)
            var key = String(i) + "." + counters[k]
            for j in range(len(arrays)):  # small-loop(the given arrays, once per construction)
                if arrays[j].name != key:
                    continue
                used[j] = True
                ref given = arrays[j]
                var code = given.dtype & MEMBER_DTYPE_MASK
                if _count(given.shape) != 1 or (code != MEMBER_I64 and code != MEMBER_I32):
                    raise Error("TypeError: CausalLMState: layers[" + String(i) + "]." + counters[k]
                                + " must be one integer")
                var value = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=given.address)[0]) if code == MEMBER_I64 else Int(_I32P(unsafe_from_address=given.address)[0])
                _counter_set(m.kind, st.layers[i], k, value)
    for j in range(len(arrays)):  # small-loop(the given arrays)
        if not used[j]:
            raise Error("TypeError: CausalLMState() got an unexpected layer array '" + arrays[j].name + "'")
    return st^


# ---------------------------------------------------------------- ids


def causal_core_ids(x: MemberMatrix, vocab: Int, step: Bool, mut ids: List[Int32], mut b: Int, mut l: Int) raises:
    """`generation_ids` (bindings/generation_buffers_door.mojo:350): (B, L) integer ids, or (B,) for a step (rows B,
    cols 1), every id in [0, vocab), converted once to int32."""
    if not x.given():
        raise Error("generation: ids must have shape (B, L), or (B,) for step")
    var code = x.dtype & MEMBER_DTYPE_MASK
    var item = member_dtype_bytes(code)
    var signed: Bool
    if code == MEMBER_I32 or code == MEMBER_I64 or code == 10:
        signed = True
    elif code == MEMBER_U8 or code == 9:
        signed = False
    else:
        raise Error("TypeError: generation ids must be integer (a native-endian integer buffer)")
    b = x.rows
    l = x.cols
    if b < 1 or l < 1 or (step and l != 1):
        raise Error("generation: ids must be nonempty, with one token per row for step")
    if x.stride != x.cols:
        raise Error("generation: ids must be a C-contiguous integer buffer")
    ids = List[Int32](unsafe_uninit_length=b * l)
    generation_ids_into(x.data, item, signed, b, l, (x.dtype & 256) != 0, vocab, i32_ptr(Int(ids.unsafe_ptr())))


# ---------------------------------------------------------------- forward and step


struct CausalScratch(Movable):
    """The activations of one forward, reused across its layers."""
    var x_a: List[Float32]
    var x_b: List[Float32]
    var hn: List[Float32]

    def __init__(out self, n: Int, normalize: Bool):
        # CARE (audit-lm): the normed activations are only written when the model has a final norm; without one the
        # head reads x directly, so hn is one word (the old core zero-filled n words per call for nothing).
        self.x_a = List[Float32](length=max(n, 1), fill=Float32(0))
        self.x_b = List[Float32](length=max(n, 1), fill=Float32(0))
        self.hn = List[Float32](length=max(n, 1) if normalize else 1, fill=Float32(0))


def causal_core_forward(mut m: CausalCoreModel, mut st: CausalCoreState, ids: List[Int32], b: Int, l: Int,
                        logits: Int) raises:
    """forward(ids, state) / step(ids, state): (B, L, V) logits into `logits` (`_run_prepared` + `_run_snapshot`).
    A failure marks the state unusable (the door's failure branch :2446-2449)."""
    causal_core_admit(m, st, b, l)
    var n = b * l
    var d = m.d
    var v = m.v
    var scratch = CausalScratch(n * d, m.has_norm)
    var prim = _prim_entry()
    try:
        var no_floats = List[Float64]()
        var x = Int(scratch.x_a.unsafe_ptr())
        var y = Int(scratch.x_b.unsafe_ptr())
        var emb_addresses: List[Int] = [x, Int(m.embed.unsafe_ptr()), Int(ids.unsafe_ptr())]
        var emb_words: List[Int] = [n, v, d]
        _ = entry_ref_call(prim, CAUSAL_PRIM_EMBED_FORWARD, emb_addresses, emb_words, no_floats)
        for i in range(m.n_layers):  # driver-loop: over the model's layers
            var blk = _slot_ptr(m.layers, i)
            var ls = _slot_ptr(st.layers, i)
            var addresses = List[Int]()
            var words = List[Int]()
            var floats = List[Float64]()
            _carried_lists(blk, blk, ls, x, y, b, l, False, addresses, words, floats)
            var placed = _owner_enter(m, i)  # a ParallelCausalLM Mamba layer on its owner device (one compare else)
            try:
                _carried_run(blk, blk, ls, False, addresses, words, floats, l)
            finally:
                if placed:
                    device_plan_exit()
            var t = x
            x = y
            y = t
        var hn = x
        if m.has_norm:
            hn = Int(scratch.hn.unsafe_ptr())
            var na: List[Int] = [hn, x, Int(m.norm.unsafe_ptr())]
            var nw: List[Int] = [n, d]
            var nf: List[Float64] = [m.norm_eps]
            _ = entry_ref_call(prim, CAUSAL_PRIM_NORM_FORWARD, na, nw, nf)
        unsafe_memset_zero(f32_ptr(logits), n * v)
        var lw: List[Int] = [n, v, d]
        if not m.head_packed:
            var la: List[Int] = [logits, hn, m.head_address()]
            _ = entry_ref_call(prim, CAUSAL_PRIM_LINEAR_FORWARD, la, lw, no_floats)
        else:
            # the fixed15 head (`_causal_model_head_prepared` :1680-1697): the activations quantized, the int15 GEMM
            var hi = List[Int8](length=max(n * d, 1), fill=Int8(0))
            var lo = List[Int8](length=max(n * d, 1), fill=Int8(0))
            var ex = List[Int32](length=max(n, 1), fill=Int32(0))
            var lin = _lin_entry()
            var qa: List[Int] = [Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(ex.unsafe_ptr()), hn]
            var qw: List[Int] = [n, d]
            _ = entry_ref_call(lin, CAUSAL_LIN_QUANTIZE_INT15, qa, qw, no_floats)
            var ga: List[Int] = [logits, Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(ex.unsafe_ptr()),
                                 Int(m.head_hi.unsafe_ptr()), Int(m.head_lo.unsafe_ptr()), Int(m.head_ex.unsafe_ptr())]
            _ = entry_ref_call(lin, CAUSAL_LIN_GEMM_INT15, ga, lw, no_floats)
            _ = len(hi)
            _ = len(lo)
            _ = len(ex)
        st.positions += l
        _ = len(scratch.x_a)
        _ = len(ids)
    except error:
        st.usable = False
        raise error^


# ---------------------------------------------------------------- the decode loop's calls


struct _CoreDecodeCalls(CausalHostDecodeCalls):
    """The typed loop's two calls with no Python: a table call is one entry call; a GPU transformer layer's block
    session call is reserve / run / release (core/transformer_block_session: the device image's busy admission),
    with the session's handle put in front of the words in a fixed envelope on this frame (no heap)."""

    @staticmethod
    def table_call(entry: EntryRef, operation: Int, addresses: List[Int], ints: List[Int],
                   floats: List[Float64]) raises -> Int:
        return entry_ref_call(entry, operation, addresses, ints, floats)

    @staticmethod
    def session_call(entry: EntryRef, handle: Int, operation: Int, addresses: List[Int],
                     words: List[Int]) raises -> Int:
        var envelope = Array[Int, 40](fill=0)
        var count = len(words) + 1
        if count > 40:
            raise Error("RuntimeError: CausalLM: a block session call carries " + String(count) + " words")
        envelope[0] = handle
        for k in range(len(words)):  # small-loop(one call's words: at most 28)
            envelope[k + 1] = words[k]
        var slot: Array[Int, 1] = [handle]
        var none: Array[Int, 0] = []
        var no_floats: Array[Float64, 0] = []
        _ = entry_ref_call(entry, NEURAL_BLOCK_RESERVE, none, slot, no_floats)
        var result = 0
        try:
            result = entry_ref_call(entry, operation, Int(addresses.unsafe_ptr()), len(addresses),
                                    Int(envelope.unsafe_ptr()), count, 0, 0)
        except problem:
            _ = entry_ref_call(entry, NEURAL_BLOCK_RELEASE, none, slot, no_floats)
            raise problem^
        _ = entry_ref_call(entry, NEURAL_BLOCK_RELEASE, none, slot, no_floats)
        _ = envelope[0]
        _ = len(addresses)
        return result


# ---------------------------------------------------------------- the stream


struct CausalCoreStream(Movable):
    """`GenerationStream` (the door's `GenerationHandle` :2867): the model's owner word, the stream's own state, the
    prompt, the current tokens, the sampling options, the per-row words, and a text stream's tokenizer word and
    pending bytes."""
    var owner: Int
    var state: CausalCoreState
    var prompt: List[Int32]
    var prompt_length: Int
    var current: List[Int32]
    var current_length: Int
    var max_new: Int
    var produced: Int
    var greedy: Bool
    var temperature: Float32
    var top_k: Int
    var top_p: Float64
    var seed: UInt64
    var eos: List[Int]
    var pad: Int
    var lengths: List[Int]
    var finished: List[Bool]
    var busy: Bool
    var usable: Bool
    var tokenizer: Int            # the models.Tokenizer's store handle (0: an id stream)
    var tokenizer_fingerprint: String
    var pending: List[UInt8]
    #: the door's sampling policy word (0 the default, 1 the FP32-compensated policy a v2 checkpoint carries; lane lm3c)
    var sampling_policy: Int

    def __init__(out self):
        self.owner = 0
        self.state = CausalCoreState()
        self.prompt = List[Int32]()
        self.prompt_length = 0
        self.current = List[Int32]()
        self.current_length = 0
        self.max_new = 0
        self.produced = 0
        self.greedy = True
        self.temperature = Float32(1)
        self.top_k = 0
        self.top_p = 1.0
        self.seed = UInt64(0)
        self.eos = List[Int]()
        self.pad = 0
        self.lengths = List[Int]()
        self.finished = List[Bool]()
        self.busy = False
        self.usable = True
        self.tokenizer = 0
        self.tokenizer_fingerprint = String()
        self.pending = List[UInt8]()
        self.sampling_policy = 0

    def batch(self) -> Int:
        return len(self.finished)

    def done(self) -> Bool:
        return causal_lm_decode_done(self.produced, self.max_new, self.finished)


struct CausalOptions(Copyable, Movable):
    """The seven generation options as the C call gives them (the door's `_options` tuple)."""
    var greedy: Bool
    var seed_given: Bool
    var seed: UInt64
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var eos: List[Int]
    var pad_given: Bool
    var pad: Int

    def __init__(out self):
        self.greedy = True
        self.seed_given = False
        self.seed = UInt64(0)
        self.temperature = 1.0
        self.top_k = 0
        self.top_p = 1.0
        self.eos = List[Int]()
        self.pad_given = False
        self.pad = 0


def causal_stream_options(mut s: CausalCoreStream, o: CausalOptions, vocab: Int) raises:
    """The door's `_options` (:2935-2977): ONE BODY with the door (lane lm3c: transformer/causal_options_core.mojo
    `causal_options_admit`, which the door calls after its type checks)."""
    var w = causal_options_admit(o.greedy, o.seed_given, o.seed, o.temperature, o.top_k, o.top_p, o.eos, o.pad_given,
                                 o.pad, vocab)
    s.greedy = w.greedy
    s.seed = w.seed
    s.temperature = w.temperature
    s.top_k = w.top_k
    s.top_p = w.top_p
    s.eos = w.eos.copy()
    s.pad = w.pad


def causal_stream_new(m: CausalCoreModel, var prompt: List[Int32], b: Int, l: Int, maximum: Int,
                      o: CausalOptions) raises -> CausalCoreStream:
    """`causal_lm_stream_binding` (:2980-3003): max_new_tokens nonnegative, the stream's state allocated for the
    prompt and the continuation (`GenerationHandle.__init__`), the options."""
    if maximum < 0:
        raise Error("generation: max_new_tokens must be nonnegative")
    var s = CausalCoreStream()
    s.owner = m.model_id
    s.state = causal_core_allocate(m, b, l + maximum)
    s.current = prompt.copy()
    s.current_length = l
    s.prompt = prompt^
    s.prompt_length = l
    s.max_new = maximum
    s.lengths = List[Int](length=b, fill=0)
    s.finished = List[Bool](length=b, fill=False)
    causal_stream_options(s, o, m.v)
    return s^


def _counter_of(kind: Int, st: NNBlockSlot) -> Int:
    if kind == NNB_TRANSFORMER:
        return st.cached
    if kind == NNB_MAMBA1:
        return st.position
    return st.buffered


def _counter_put(kind: Int, mut st: NNBlockSlot, value: Int):
    if kind == NNB_TRANSFORMER:
        st.cached = value
    elif kind == NNB_MAMBA1:
        st.position = value
    else:
        st.buffered = value


def _program_served(m: CausalCoreModel, s: CausalCoreStream) -> Bool:
    """`causal_program_route` (core/causal_owner.mojo) on the core's words: a GPU column; greedy, or sampling under the
    FP32-compensated policy (policy 0's sampling runs on the host: the typed loop, as the door's); a model with
    layers; a final norm with eps > 0. fixed15_v1 layers and heads are served (the program adopts their planes)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        if (not s.greedy and s.sampling_policy != 1) or m.n_layers == 0:
            return False
        if m.has_norm and not (m.norm_eps > 0):
            return False
        if len(m.owners) > 0:
            # a ParallelCausalLM with Mamba layers on several devices (leftovers 2026-12-07): the decode program runs
            # every layer on the process device; the typed loop runs each layer on its owner, as Python's class
            return False
        return True


def _read_program(mut m: CausalCoreModel, mut s: CausalCoreStream, capacity: Int, mut tokens: List[Int32]) raises -> Int:
    """THE GPU READ: one `Program.decode` of the door's decode program (bindings/causal_lm_public_door.mojo
    `_read_program` :3114-3385, transformer/causal_program_entry.mojo, transformer/causal_lm_program.mojo): the same
    read descriptor the door builds, from the core's typed words (the door reads them from its Python owner), the same
    session entry, the same kept program per model (the door's `_decode_program`, here `m.program`) under the same
    lease, the same publication of the result words. The measured winner the door runs is the one the C library runs
    ("A measured winner is never deleted on reasoning"); nothing per token is done here: the token loop is the
    program's executor's.
    CARE: per read, the descriptor's words (one List of a few words per layer, as the door's) and the token record;
    per token nothing. The weights are uploaded once per model (the program's key holds their addresses: a held
    program matches while the model lives)."""
    var b = s.batch()
    var length = s.current_length
    var positions = s.state.positions
    var cap = s.state.capacity
    var n = causal_program_forwards(capacity, positions, length, cap, m.limited, m.max_positions)
    var record = List[Int32](length=max(1, n) * b, fill=Int32(0))
    var fin = List[Int32](length=b, fill=Int32(0))
    var lens = List[Int32](length=b, fill=Int32(0))
    for r in range(b):  # small-loop(the batch rows: the row words, once per read)
        fin[r] = Int32(1 if s.finished[r] else 0)
        lens[r] = Int32(s.lengths[r])
    var a: List[Int] = [Int(m.embed.unsafe_ptr()), Int(m.norm.unsafe_ptr()) if m.has_norm else 0,
                        0 if m.head_packed else m.head_address(), Int(s.current.unsafe_ptr()),
                        Int(record.unsafe_ptr()), Int(fin.unsafe_ptr()), Int(lens.unsafe_ptr())]
    for i in range(len(s.eos)):  # small-loop(the stream's end ids: argument words)
        a.append(s.eos[i])
    if m.head_packed:
        a.append(3)
        a.append(Int(m.head_hi.unsafe_ptr()))
        a.append(Int(m.head_lo.unsafe_ptr()))
        a.append(Int(m.head_ex.unsafe_ptr()))
    else:
        a.append(0)
    var f: List[Float64] = [m.norm_eps if m.has_norm else 0.0, Float64(s.temperature), s.top_p]
    for i in range(m.n_layers):  # driver-loop: over the model's layers (the read descriptor, once per read)
        var blk = _slot_ptr(m.layers, i)
        var ls = _slot_ptr(s.state.layers, i)
        if m.kind == NNB_TRANSFORMER:
            a.append(OPS_ATTN_STEP)
            var tail_count = len(blk[].tail)
            a.append(8 + tail_count)
            a.append(b)
            a.append(blk[].d_model)
            a.append(blk[].n_heads)
            a.append(blk[].n_kv_heads)
            a.append(blk[].head_dim)
            a.append(blk[].intermediate)
            a.append(cap)
            a.append(blk[].window)
            for j in range(tail_count):  # small-loop(the block's option words)
                a.append(blk[].tail[j])
            var fixed15 = blk[].parts != 0
            a.append(20)
            for j in range(9):  # small-loop(the block's base weights; a planed projection sends 0)
                a.append(0 if (fixed15 and j >= 2 and _plane(blk, j - 2)) else _w(blk, j))
            for j in range(11):  # small-loop(the eleven optional weights; 0 absent)
                a.append(_w(blk, 9 + j))
            if fixed15:
                a.append(22)
                a.append(blk[].parts)
                for j in range(7):  # small-loop(the seven projections' plane triples)
                    if _plane(blk, j):
                        a.append(Int(blk[].planes_hi[j].unsafe_ptr()))
                        a.append(Int(blk[].planes_lo[j].unsafe_ptr()))
                        a.append(Int(blk[].planes_ex[j].unsafe_ptr()))
                    else:
                        a.append(0)
                        a.append(0)
                        a.append(0)
            else:
                a.append(0)
            a.append(2)
            a.append(Int(ls[].pieces[0].unsafe_ptr()))
            a.append(Int(ls[].pieces[1].unsafe_ptr()))
            a.append(1)
            a.append(ls[].cached)
            a.append(0)
        else:
            var mamba1 = m.kind == NNB_MAMBA1
            if mamba1 and (ls[].profile_id != 1 or not ls[].usable):
                raise Error("CausalLM: incompatible or failed Mamba1 state profile")
            a.append(OPS_M1_STEP if mamba1 else OPS_M2_STEP)
            a.append(2)
            a.append(b)
            a.append(m.d)
            var base = _base_count(m.kind)
            a.append(base)
            for j in range(base):  # small-loop(the block's weights)
                a.append(_w(blk, j))
            a.append(0)
            a.append(len(ls[].pieces))
            for k in range(len(ls[].pieces)):  # small-loop(the state's pieces)
                a.append(Int(ls[].pieces[k].unsafe_ptr()))
            if mamba1:
                a.append(0)
                a.append(0)
            else:
                f.append(blk[].dt_lo)
                f.append(blk[].dt_hi)
                a.append(1)
                a.append(ls[].buffered)
                a.append(1)
                a.append(_report(blk, 0, b * blk[].nheads * 64 * 128))
    var p: List[Int] = [b, m.v, m.d, m.n_layers, len(s.eos), s.pad, 1 if s.greedy else 0, s.top_k,
                        Int(s.seed & UInt64(0xFFFFFFFF)), Int(s.seed >> 32), length, max(0, n), s.produced]
    var family = 0 if m.kind == NNB_TRANSFORMER else 1
    var entry = _program_entry(family)
    var reply_words = 5 + 2 * m.n_layers
    var reply = List[Int](length=reply_words, fill=0)
    var lease = CausalLeaseWord(unsafe_from_address=Int(m.program_lease.unsafe_ptr()))
    var persist = causal_lease_take(lease) == CAUSAL_LEASE_TAKEN
    var held = m.program if (persist and m.program_family == family) else 0
    var read_words: List[Int] = [held, Int(reply.unsafe_ptr()), reply_words]
    for i in range(len(p)):  # small-loop(the descriptor's thirteen words)
        read_words.append(p[i])
    var ret = List[Int]()
    try:
        var served = entry_ref_call(entry, CAUSAL_SESSION_PROGRAM_READ, a, read_words, f)
        if served != held:
            if persist:
                # a new program serves these weights: the held one (another model build's, or none) is released
                _program_release(m.program_family, m.program)
                m.program = served
                m.program_family = family
            else:
                _program_release(family, served)
        for i in range(reply[0]):  # small-loop(the result words: no data)
            ret.append(reply[1 + i])
    except error:
        s.usable = False
        s.state.usable = False
        if persist:
            _program_release(m.program_family, m.program)
            m.program = 0
            _ = causal_lease_release(lease)
        raise error^
    if persist:
        _ = causal_lease_release(lease)
    var wrote = ret[0]
    var forwards = ret[1]
    var bad = ret[2]
    var alive = ret[3] != 0
    var at = 4
    for i in range(m.n_layers):  # driver-loop: over the model's layers (the counters back into the state)
        if m.kind == NNB_TRANSFORMER:
            s.state.layers[i].cached = ret[at]
            at += 1
        elif m.kind == NNB_MAMBA2:
            s.state.layers[i].buffered = ret[at]
            at += 1
        else:
            s.state.layers[i].position = s.state.layers[i].position + length + forwards - 1
    if forwards > 0:
        s.state.positions = positions + length + forwards - 1
    for r in range(b):  # small-loop(the batch rows)
        s.finished[r] = fin[r] != 0
        s.lengths[r] = Int(lens[r])
    s.produced += wrote
    if wrote > 0:
        for k in range(wrote * b):  # small-loop(the committed token record, token-major: the read's output)
            tokens.append(record[k])
        var current = List[Int32](capacity=b)
        for r in range(b):  # small-loop(the batch rows: the last committed pick)
            current.append(record[(wrote - 1) * b + r])
        s.current = current^
        s.current_length = 1
    var failure = causal_program_failure(bad, alive, wrote, capacity, n, m.limited, positions, length, forwards,
                                         m.max_positions)
    _ = len(record)
    _ = len(fin)
    _ = len(lens)
    _ = len(reply)
    if failure != "":
        s.usable = False
        raise Error(failure)
    return wrote


def causal_core_read(mut m: CausalCoreModel, mut s: CausalCoreStream, count: Int, mut tokens: List[Int32]) raises -> Int:
    """`GenerationStream.read(max_tokens)` (`_read` :3845 with its typed loop `_read_typed` :3582): up to
    min(count, max_new - produced) tokens; the plan built ONCE here, the loop transformer/causal_host_decode_run.mojo's.
    `tokens` gets the picks token-major (b per token); the count written is returned."""
    if count < 1:
        raise Error("generation: read count must be positive")
    if not s.usable:
        raise Error("generation: stream lost after a failed call; restore a checkpoint")
    if s.busy:
        raise Error("generation: stream is busy")
    if s.owner != m.model_id:
        raise Error("generation: the stream's model was released")
    var b = s.batch()
    var capacity = min(count, s.max_new - s.produced)
    if capacity < 1 or s.done():
        return 0
    s.busy = True
    var plan = CausalHostDecodePlan()
    var failed = False
    try:
        var l0 = s.current_length
        causal_core_admit(m, s.state, b, l0)
        if _program_served(m, s):
            # a GPU column: the door's decode program (`_read_program`); the typed loop below serves the rest (a
            # CPU column, sampling), as the door's `_read` routes
            var served = _read_program(m, s, capacity, tokens)
            s.busy = False
            return served
        plan.kind = m.layer_kind
        plan.b = b
        plan.d = m.d
        plan.v = m.v
        plan.l = l0
        var d = m.d
        var device_mamba = False
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_mamba = m.kind != NNB_TRANSFORMER
        var span = b * l0
        plan.x_a = List[Float32](unsafe_uninit_length=max(1, span * d))
        plan.x_b = List[Float32](unsafe_uninit_length=max(1, span * d))
        plan.hn = List[Float32](unsafe_uninit_length=max(1, span * d))
        plan.logits = List[Float32](unsafe_uninit_length=max(1, span * m.v))
        if m.head_packed:
            plan.hi = List[Int8](unsafe_uninit_length=max(1, span * d))
            plan.lo = List[Int8](unsafe_uninit_length=max(1, span * d))
            plan.ex = List[Int32](unsafe_uninit_length=max(1, span))
        else:
            plan.hi = List[Int8](length=1, fill=0)
            plan.lo = List[Int8](length=1, fill=0)
            plan.ex = List[Int32](length=1, fill=0)
        plan.tokens2 = List[Int32](length=2 * b, fill=0)
        var reports = List[List[Float32]]()
        for i in range(m.n_layers):  # driver-loop: over the model's layers, once per read
            var blk = _slot_ptr(m.layers, i)
            var ls = _slot_ptr(s.state.layers, i)
            var entry = CausalHostDecodeLayer()
            entry.slot = i
            entry.zero_fill = not device_mamba
            var addresses = List[Int]()
            var words = List[Int]()
            var floats = List[Float64]()
            _carried_lists(blk, blk, ls, 0, 0, b, l0, False, addresses, words, floats)
            if m.kind == NNB_TRANSFORMER:
                entry.y_index = 12
                entry.counter_word = 8
                # fixed15_v1 (blk.parts): the door's `_read_typed` op15 arm (:3675-3698): the host fixed15 layer entry
                # (op 34) or the block session's op 35, NN3's words (both tails and the parts mask) and addresses
                var fixed15 = blk[].parts != 0
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    entry.entry = _layer15_entry() if fixed15 else _transformer_entry()
                    entry.operation = CAUSAL_BLOCK_HOST_FORWARD_INT15 if fixed15 else CAUSAL_BLOCK_HOST_FORWARD
                    entry.words = words^
                else:
                    # the block session's words without the handle slot NN3 keeps in front (the loop's length word is
                    # words[1]); the handle goes in front at each call (`_CoreDecodeCalls.session_call`)
                    var bare = List[Int](capacity=len(words))
                    for k in range(1, len(words)):  # small-loop(one layer's words, once per read)
                        bare.append(words[k])
                    entry.session = True
                    entry.entry = _transformer_entry()
                    entry.handle = _transformer_session(blk)
                    entry.operation = NEURAL_BLOCK_SESSION_FORWARD_INT15 if fixed15 else NEURAL_BLOCK_SESSION_FORWARD
                    entry.words = bare^
                plan.reports.append(0)
                plan.reports.append(0)
            elif m.kind == NNB_MAMBA1:
                entry.entry = _mamba_state_entry()
                entry.operation = CAUSAL_MAMBA1_FORWARD
                entry.y_index = 1 + _base_count(NNB_MAMBA1) + 2
                entry.words = words^
                plan.reports.append(0)
                plan.reports.append(0)
            else:
                entry.entry = _mamba_state_entry()
                entry.operation = CAUSAL_MAMBA2_FORWARD
                entry.y_index = 1 + _base_count(NNB_MAMBA2) + 4
                entry.last_index = entry.y_index + 1
                entry.counter_word = 3
                entry.report_count = b * blk[].nheads * 64 * 128
                entry.words = words^
                entry.floats = floats^
                for _ in range(2):  # small-loop(the two alternating h_last reports of one layer)
                    reports.append(List[Float32](unsafe_uninit_length=max(1, entry.report_count)))
                    plan.reports.append(Int(reports[len(reports) - 1].unsafe_ptr()))
            entry.addresses = addresses^
            if i < len(m.owners):
                entry.owner = m.owners[i].copy()  # a placed Mamba layer's owner plan (once per read)
            plan.layers.append(entry^)
            plan.report_used.append(-1)
            plan.counters.append(_counter_of(m.kind, ls[]))
        plan.prim = _prim_entry()
        plan.embed_weight = Int(m.embed.unsafe_ptr())
        plan.normalize = m.has_norm
        plan.packed = m.head_packed
        plan.norm_eps = m.norm_eps
        # the head's words (`GenerationHeadSnapshot`: [norm, head, planes x3] for a packed head)
        plan.head_weights = [Int(m.norm.unsafe_ptr()) if m.has_norm else 0, m.head_address()]
        if m.head_packed:
            plan.lin = _lin_entry()
            plan.head_weights.append(Int(m.head_hi.unsafe_ptr()))
            plan.head_weights.append(Int(m.head_lo.unsafe_ptr()))
            plan.head_weights.append(Int(m.head_ex.unsafe_ptr()))
        plan.ids_address = Int(s.current.unsafe_ptr())
        plan.positions = s.state.positions
        plan.state_capacity = s.state.capacity
        plan.limited = m.limited
        plan.max_positions = m.max_positions if m.limited else 0
        var sampling = GenerationSamplingScratch()
        sampling.use_f32_policy = s.sampling_policy == 1  # the door's `_read` (:3898)
        try:
            causal_host_decode_run[_CoreDecodeCalls](plan, capacity, s.max_new, s.produced, s.finished,
                s.lengths, s.eos, s.pad, s.greedy, s.temperature, s.top_k, s.top_p, s.seed, tokens, sampling)
        except error:
            failed = True
            _read_pack(m, s, plan)
            raise error^
        _read_pack(m, s, plan)
        _ = len(reports)
    except error:
        s.usable = False
        s.busy = False
        raise error^
    s.busy = False
    return plan.wrote


def _read_pack(mut m: CausalCoreModel, mut s: CausalCoreStream, plan: CausalHostDecodePlan):
    """The door's `_read_typed_pack` (:3535): the counters and the position of every completed step back into the
    state; the stream's current tokens the last committed pick; a failed forward marks the state unusable."""
    for i in range(len(plan.counters)):  # driver-loop: over the model's layers, once per read
        _counter_put(m.kind, s.state.layers[i], plan.counters[i])
    s.state.positions = plan.positions
    if plan.committed >= 0:
        var b = plan.b
        s.current = List[Int32](capacity=b)
        for r in range(b):  # small-loop(the batch rows, once per read)
            s.current.append(plan.tokens2[plan.committed * b + r])
        s.current_length = 1
    if plan.forward_failed:
        s.state.usable = False


def causal_core_read_ids(mut m: CausalCoreModel, mut s: CausalCoreStream, count: Int) raises -> List[Int32]:
    """read(n) of an id stream: the new ids row-major (b, wrote) (`causal_lm_tokens_row_major`)."""
    var b = s.batch()
    var tokens = List[Int32](capacity=b * max(1, min(count, s.max_new)))
    var wrote = causal_core_read(m, s, count, tokens)
    var out = List[Int32](length=b * wrote, fill=Int32(0))
    if wrote > 0:
        causal_lm_tokens_row_major(tokens, i32_ptr(Int(out.unsafe_ptr())), b, wrote)
    return out^


def causal_core_generate(mut m: CausalCoreModel, var prompt: List[Int32], b: Int, l: Int, maximum: Int,
                         o: CausalOptions, mut wrote: Int) raises -> List[Int32]:
    """generate(ids, max_new_tokens, ...) (`causal_lm_generate_binding` :4104 / `_generate_complete` :4076): a
    stream read to the end, joined after the prompt; (b, l + wrote) int32."""
    var s = causal_stream_new(m, prompt.copy(), b, l, maximum, o)
    var tail = causal_core_read_ids(m, s, max(1, s.max_new))
    wrote = len(tail) // b if b > 0 else 0
    var out = List[Int32](length=b * (l + wrote), fill=Int32(0))
    causal_lm_join_continuation(i32_ptr(Int(out.unsafe_ptr())), i32_ptr(Int(prompt.unsafe_ptr())),
                                i32_ptr(Int(tail.unsafe_ptr())), b, l, wrote)
    _ = len(tail)
    _ = len(prompt)
    return out^


def causal_text_chunk(mut s: CausalCoreStream, ids: List[Int32], b: Int, wrote: Int, decoded: List[UInt8],
                      mut dst: List[UInt8]):
    """The door's `_decode_chunk` (:4001): the decoded bytes of the new ids (EOS dropped by the caller's decode) added
    to the pending bytes, the complete UTF-8 prefix moved out (`causal_lm_utf8_cut`), the rest kept pending."""
    for i in range(len(decoded)):  # small-loop(the decoded bytes of one read)
        s.pending.append(decoded[i])
    var size = len(s.pending)
    var cut = causal_lm_utf8_cut(_U8P(unsafe_from_address=Int(s.pending.unsafe_ptr())), size, s.done())
    dst = List[UInt8](capacity=cut)
    for i in range(cut):  # small-loop(the complete prefix's bytes)
        dst.append(s.pending[i])
    var rest = List[UInt8](capacity=size - cut)
    for i in range(cut, size):  # small-loop(the pending tail's bytes: at most three)
        rest.append(s.pending[i])
    s.pending = rest^


def causal_text_ids(s: CausalCoreStream, ids: List[Int32]) raises -> List[Int]:
    """The ids of a text read with EOS dropped (`causal_lm_drop_eos`; a text stream is one row)."""
    return causal_lm_drop_eos(i32_ptr(Int(ids.unsafe_ptr())), len(ids), s.eos)


def causal_stream_info_json(s: CausalCoreStream) raises -> List[UInt8]:
    """info() (:4060): done, generated_tokens, lengths, usable (the dict's order)."""
    var doc = JsonDoc()
    var o = json_add_object(doc)
    json_put(doc, o, "done", json_add_bool(doc, s.done()))
    json_put(doc, o, "generated_tokens", json_add_int(doc, s.produced))
    var lens = json_add_array(doc)
    for r in range(len(s.lengths)):  # small-loop(the batch rows)
        json_push(doc, lens, json_add_int(doc, s.lengths[r]))
    json_put(doc, o, "lengths", lens)
    json_put(doc, o, "usable", json_add_bool(doc, s.usable))
    var out = List[UInt8]()
    json_write(doc, o, out)
    return out^


# ---------------------------------------------------------------- digest_ (the fingerprint of a checkpoint too)


def _text_member(mut members: List[NativeArchiveMember], name: String, text: String):
    """A scalar of the model as the UTF-8 text of Python's str(value) (`_digest_scalar_member`)."""
    var raw = archive_text_bytes(text)
    var count = len(raw)
    members.append(archive_owned(name, String("U"), List[Int](length=1, fill=count), 1, raw^))


def _array_member(mut members: List[NativeArchiveMember], name: String, address: Int, shape: List[Int]) raises:
    """A float32 weight as (name, element format 'f', shape, bytes in C order), read in place (`_digest_array_member`:
    the buffer's struct format of a float32 Array is 'f')."""
    var n = _count(shape)
    members.append(NativeArchiveMember(name, String("f"), shape.copy(), archive_contiguous_strides(shape, 4, False),
                                       address, n * 4, 4, List[UInt8]()))


def _ints_text(values: List[Int]) -> String:
    """Python's str of a list of ints."""
    var s = String("[")
    for i in range(len(values)):  # small-loop(a short word list)
        if i > 0:
            s += ", "
        s += String(values[i])
    return s + "]"


def causal_core_digest(m: CausalCoreModel) raises -> String:
    """`digest_` (`_causal_digest_members` :4268, `_causal_digest_hex` :4325): the kind and profile words, the
    embedding, the final norm, the head, then every block's options and weights, in model order; hashed by
    core/fitted_digest.mojo under the class word "CausalLM". A fast library has no digest (the door's words)."""
    if member_used_mode_name(MEMBER_ROUTE_MODE) == "fast":
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, so a "
                    + "fast model has no digest")
    var members = List[NativeArchiveMember]()
    var held_hi = List[List[Int8]]()
    var held_lo = List[List[Int8]]()
    var held_ex = List[List[Int32]]()
    _text_member(members, String("kind"), m.kind_name)
    _text_member(members, String("numeric_profile"), m.profile)
    _text_member(members, String("norm_eps"), schema_float_repr(m.norm_eps))
    _text_member(members, String("max_positions"), String(m.max_positions) if m.limited else String("None"))
    var vd: List[Int] = [m.v, m.d]
    _array_member(members, String("embed"), Int(m.embed.unsafe_ptr()), vd)
    if m.has_norm:
        var dd: List[Int] = [m.d]
        _array_member(members, String("norm"), Int(m.norm.unsafe_ptr()), dd)
    _array_member(members, String("head"), m.head_address(), vd)
    for i in range(m.n_layers):  # driver-loop: over the model's layers
        ref blk = m.layers[i]
        var at = String("block") + String(i) + "."
        if m.kind == NNB_TRANSFORMER:
            _text_member(members, at + "opts_tail", _ints_text(blk.tail))
            _text_member(members, at + "n_heads", String(blk.n_heads))
            _text_member(members, at + "n_kv_heads", String(blk.n_kv_heads))
            _text_member(members, at + "window", String(blk.window))
            for j in range(11):  # small-loop(the eleven optional tensors)
                if 9 + j < len(blk.weights) and len(blk.weights[9 + j]) > 0:
                    _array_member(members, at + "wopt" + String(j), Int(blk.weights[9 + j].unsafe_ptr()),
                                  m.shapes[i][9 + j])
        elif m.kind == NNB_MAMBA2:
            _text_member(members, at + "dt_limit", "(" + schema_float_repr(blk.dt_lo) + ", "
                         + (String("inf") if blk.dt_hi > Float64.MAX else schema_float_repr(blk.dt_hi)) + ")")
        else:
            _text_member(members, at + "mamba1_profile", String(1))
        var base = 9 if m.kind == NNB_TRANSFORMER else len(blk.weights)
        for j in range(base):  # small-loop(the block's base weights)
            if j < len(blk.weights) and len(blk.weights[j]) > 0:
                _array_member(members, at + "w" + String(j), Int(blk.weights[j].unsafe_ptr()), m.shapes[i][j])
        if m.kind == NNB_TRANSFORMER and blk.parts != 0:
            # the block's `_int15` planes (the door quantizes them on every route: `_model_block` :740-745), each
            # projection whose part is on, made here by the column's quantizer (the same op, once per digest read)
            for j in range(7):  # small-loop(the seven projections q, k, v, o, gate, up, down)
                if not np_part_on(blk.parts, j) or 2 + j >= len(blk.weights) or len(blk.weights[2 + j]) == 0:
                    continue
                var rows = m.shapes[i][2 + j][0]
                var cols = m.shapes[i][2 + j][1]
                var hi = List[Int8]()
                var lo = List[Int8]()
                var ex = List[Int32]()
                _quantize15(rows, cols, Int(blk.weights[2 + j].unsafe_ptr()), hi, lo, ex)
                _plane_members(members, held_hi, held_lo, held_ex, at + "int15_" + String(j) + "_", rows, cols,
                               hi^, lo^, ex^)
    if m.head_packed:
        # the model's own head planes hashed in place (audit-lm: the old code copied all three, V*D words twice and
        # V words, per digest read; `m` outlives the hash)
        var rc: List[Int] = [m.v, m.d]
        var r: List[Int] = [m.v]
        members.append(NativeArchiveMember(String("head_int15_0"), String("b"), rc.copy(),
                                           archive_contiguous_strides(rc, 1, False), Int(m.head_hi.unsafe_ptr()),
                                           m.v * m.d, 1, List[UInt8]()))
        members.append(NativeArchiveMember(String("head_int15_1"), String("b"), rc.copy(),
                                           archive_contiguous_strides(rc, 1, False), Int(m.head_lo.unsafe_ptr()),
                                           m.v * m.d, 1, List[UInt8]()))
        members.append(NativeArchiveMember(String("head_int15_2"), String("i"), r.copy(),
                                           archive_contiguous_strides(r, 4, False), Int(m.head_ex.unsafe_ptr()),
                                           m.v * 4, 4, List[UInt8]()))
    var text = fitted_digest_hex(String("CausalLM"), members)
    _ = len(held_hi)
    _ = len(held_lo)
    _ = len(held_ex)
    return text^


def _plane_members(mut members: List[NativeArchiveMember], mut held_hi: List[List[Int8]], mut held_lo: List[List[Int8]],
                   mut held_ex: List[List[Int32]], prefix: String, rows: Int, cols: Int, var hi: List[Int8],
                   var lo: List[Int8], var ex: List[Int32]) raises:
    """One weight's int15 plane triple as three members ('b' (rows, cols), 'b' (rows, cols), 'i' (rows,): the Array
    formats `_model_quantize15` makes), the planes kept alive in `held_*` to the hash."""
    held_hi.append(hi^)
    held_lo.append(lo^)
    held_ex.append(ex^)
    var rc: List[Int] = [rows, cols]
    var r: List[Int] = [rows]
    var k = len(held_hi) - 1
    members.append(NativeArchiveMember(prefix + "0", String("b"), rc.copy(), archive_contiguous_strides(rc, 1, False),
                                       Int(held_hi[k].unsafe_ptr()), rows * cols, 1, List[UInt8]()))
    members.append(NativeArchiveMember(prefix + "1", String("b"), rc.copy(), archive_contiguous_strides(rc, 1, False),
                                       Int(held_lo[k].unsafe_ptr()), rows * cols, 1, List[UInt8]()))
    members.append(NativeArchiveMember(prefix + "2", String("i"), r.copy(), archive_contiguous_strides(r, 4, False),
                                       Int(held_ex[k].unsafe_ptr()), rows * 4, 4, List[UInt8]()))


# ---------------------------------------------------------------- state_dict / load_state_dict


struct CausalNamed(Copyable, Movable):
    """One named tensor of state_dict(): its checkpoint name, shape and float32 words (a copy)."""
    var name: String
    var shape: List[Int]
    var data: List[Float32]

    def __init__(out self, var name: String, var shape: List[Int], var data: List[Float32]):
        self.name = name^
        self.shape = shape^
        self.data = data^


def _copy_words(address: Int, n: Int) -> List[Float32]:
    var out = List[Float32](unsafe_uninit_length=max(n, 1))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=address), count=n)
    out.resize(n, Float32(0))
    return out^


def causal_core_state_dict(m: CausalCoreModel) raises -> List[CausalNamed]:
    """state_dict() (`causal_lm_parameters_binding(copies=True)` :664-766): copies, by checkpoint name, in the door's
    order: embed, norm, head, then per layer its unfused tensors and its fused (phi3) tensors rebuilt from their row
    slices."""
    var out = List[CausalNamed]()
    var vd: List[Int] = [m.v, m.d]
    out.append(CausalNamed(m.embed_name.copy(), vd.copy(), m.embed.copy()))
    if m.has_norm:
        var dd: List[Int] = [m.d]
        out.append(CausalNamed(m.norm_name.copy(), dd^, m.norm.copy()))
    if not m.tied:
        out.append(CausalNamed(m.head_name.copy(), vd.copy(), m.head.copy()))
    for i in range(m.n_layers):  # driver-loop: over the model's layers
        ref blk = m.layers[i]
        var fused_names = List[String]()
        for j in range(len(blk.weights)):  # small-loop(the block's weight slots)
            if len(blk.weights[j]) == 0 or m.slot_names[i][j].byte_length() == 0:
                continue
            if m.slot_rows[i][2 * j] < 0:
                out.append(CausalNamed(m.slot_names[i][j].copy(), m.shapes[i][j].copy(), blk.weights[j].copy()))
            else:
                var seen = False
                for ref f in fused_names:  # small-loop(this layer's fused names)
                    if f == m.slot_names[i][j]:
                        seen = True
                if not seen:
                    fused_names.append(m.slot_names[i][j].copy())
        for ref name in fused_names:  # small-loop(this layer's fused tensors)
            var rows = 0
            var cols = 0
            for j in range(len(blk.weights)):  # small-loop(the block's weight slots)
                if m.slot_names[i][j] == name and m.slot_rows[i][2 * j] >= 0:
                    rows = max(rows, m.slot_rows[i][2 * j + 1])
                    cols = m.shapes[i][j][1]
            var joined = List[Float32](length=max(rows * cols, 1), fill=Float32(0))
            for j in range(len(blk.weights)):  # small-loop(the block's weight slots)
                if m.slot_names[i][j] == name and m.slot_rows[i][2 * j] >= 0:
                    var begin = m.slot_rows[i][2 * j]
                    var end = m.slot_rows[i][2 * j + 1]
                    if end > begin:
                        unsafe_memcpy(dest=joined.unsafe_ptr() + begin * cols, src=blk.weights[j].unsafe_ptr(),
                                      count=(end - begin) * cols)
            joined.resize(rows * cols, Float32(0))
            var shape: List[Int] = [rows, cols]
            out.append(CausalNamed(name.copy(), shape^, joined^))
    return out^


# ---------------------------------------------------------------- the generation checkpoint


struct CausalCkField(Copyable, Movable):
    """One key of the checkpoint (module note THE CHECKPOINT): its name, MEMBER dtype, shape and bytes."""
    var name: String
    var dtype: Int
    var shape: List[Int]
    var data: List[UInt8]

    def __init__(out self, var name: String, dtype: Int, var shape: List[Int], var data: List[UInt8]):
        self.name = name^
        self.dtype = dtype
        self.shape = shape^
        self.data = data^


def _ck_bytes(address: Int, n: Int) -> List[UInt8]:
    var out = List[UInt8](unsafe_uninit_length=max(n, 1))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_U8P(unsafe_from_address=address), count=n)
    out.resize(n, UInt8(0))
    return out^


def _ck_text(var name: String, text: String) -> CausalCkField:
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(one short text's bytes)
        raw.append(view[i])
    var n = len(raw)
    return CausalCkField(name^, MEMBER_U8, [n], raw^)


def _ck_int(var name: String, value: Int) -> CausalCkField:
    var raw = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))[0] = Int64(value)
    return CausalCkField(name^, MEMBER_I64, List[Int](), raw^)


def _options_json(s: CausalCoreStream) -> String:
    """The options list as JSON (the C form of the door's list; the seed an exact unsigned integer)."""
    var eos = String("[")
    for k in range(len(s.eos)):  # small-loop(the eos ids)
        if k > 0:
            eos += ", "
        eos += String(s.eos[k])
    eos += "]"
    return ("[" + (String("true") if s.greedy else String("false")) + ", " + String(s.seed) + ", "
            + schema_float_repr(Float64(s.temperature)) + ", " + String(s.top_k) + ", " + schema_float_repr(s.top_p)
            + ", " + eos + ", " + String(s.pad) + "]")


def _hash_input(m: CausalCoreModel, s: CausalCoreStream, schema: String, policy: String, model: String,
                tokenizer_text: String) -> CausalCheckpointHashInput:
    """The checksum's input from the typed stream (transformer/causal_checkpoint_hash.mojo: the texts Python's str()
    gives; the arrays in place)."""
    var w = CausalCheckpointHashInput()
    w.scalars.append(schema.copy())
    w.scalars.append(model.copy())
    w.scalars.append(causal_py_options(s.greedy, s.seed, s.temperature, s.top_k, s.top_p, s.eos, s.pad))
    w.scalars.append(String(s.max_new))
    w.scalars.append(String(s.produced))
    w.scalars.append(String(s.state.positions))
    w.scalars.append(causal_py_ints(s.lengths))
    w.scalars.append(causal_py_bools(s.finished))
    w.scalars.append(causal_py_bool(s.tokenizer != 0))
    w.scalars.append(tokenizer_text.copy())
    w.policy = policy.copy()
    w.pending_address = Int(s.pending.unsafe_ptr())
    w.pending_count = len(s.pending)
    w.prompt_address = Int(s.prompt.unsafe_ptr())
    w.prompt_nbytes = 4 * len(s.prompt)
    w.current_address = Int(s.current.unsafe_ptr())
    w.current_nbytes = 4 * len(s.current)
    var names = causal_state_array_names(m.kind)
    var counters = causal_state_counter_names(m.kind)
    for i in range(len(s.state.layers)):  # driver-loop: over the state's layers
        ref ls = s.state.layers[i]
        var shapes = causal_state_piece_shapes(m, i, s.batch(), s.state.capacity)
        var items = List[CausalCheckpointItem]()
        for k in range(len(names)):  # small-loop(a layer state's arrays)
            items.append(CausalCheckpointItem(names[k].copy(), causal_py_shape(shapes[k]), String("<f4"),
                                              Int(ls.pieces[k].unsafe_ptr()), 4 * len(ls.pieces[k])))
        for k in range(len(counters)):  # small-loop(a layer state's counters)
            items.append(CausalCheckpointItem(counters[k].copy(), String(_counter_value(m.kind, ls, k))))
        w.layers.append(items^)
    return w^


def _schema_of(s: CausalCoreStream) -> String:
    return String(CAUSAL_CHECKPOINT_SCHEMA_V2) if s.sampling_policy == 1 else String(CAUSAL_CHECKPOINT_SCHEMA)


def causal_stream_snapshot(m: CausalCoreModel, s: CausalCoreStream) raises -> List[CausalCkField]:
    """GenerationStream.state_dict() (`causal_lm_snapshot_binding` :4446-4541) IN THE PYTHON FORM (lane lm3c): one
    field per key of the door's dict, the same names, values and checksum, so a checkpoint made through C is resumed
    by Python and the reverse (module note THE CHECKPOINT). Independent bytes: nothing is shared with the stream."""
    if s.busy or not s.usable:
        raise Error("generation: cannot checkpoint a busy or failed stream")
    if s.owner != m.model_id:
        raise Error("generation: the stream's model was released")
    var schema = _schema_of(s)
    var policy = String(CAUSAL_SAMPLING_POLICY_V2) if s.sampling_policy == 1 else String()
    var model = causal_core_digest(m)
    var tokenizer_text = s.tokenizer_fingerprint.copy() if s.tokenizer != 0 else String("None")
    var out = List[CausalCkField]()
    out.append(_ck_text(String("schema"), schema))
    if s.sampling_policy == 1:
        out.append(_ck_text(String("sampling_policy"), policy))
    out.append(_ck_text(String("model"), model))
    out.append(_ck_int(String("maximum"), s.max_new))
    out.append(_ck_int(String("produced"), s.produced))
    out.append(_ck_int(String("positions"), s.state.positions))
    var b = s.batch()
    var prompt_shape: List[Int] = [b, s.prompt_length]
    out.append(CausalCkField(String("prompt"), MEMBER_I32, prompt_shape^, _ck_bytes(Int(s.prompt.unsafe_ptr()), 4 * len(s.prompt))))
    var current_shape: List[Int] = [b, s.current_length]
    out.append(CausalCkField(String("current"), MEMBER_I32, current_shape^,
                             _ck_bytes(Int(s.current.unsafe_ptr()), 4 * len(s.current))))
    var lens = List[UInt8](length=max(8 * b, 1), fill=UInt8(0))
    var fins = List[UInt8](length=max(b, 1), fill=UInt8(0))
    var lp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(lens.unsafe_ptr()))
    for r in range(b):  # small-loop(the batch rows)
        lp[r] = Int64(s.lengths[r])
        fins[r] = UInt8(1 if s.finished[r] else 0)
    lens.resize(8 * b, UInt8(0))
    fins.resize(b, UInt8(0))
    out.append(CausalCkField(String("lengths"), MEMBER_I64, [b], lens^))
    out.append(CausalCkField(String("finished"), MEMBER_U8, [b], fins^))
    var text_flag = List[UInt8](length=1, fill=UInt8(1 if s.tokenizer != 0 else 0))
    out.append(CausalCkField(String("text"), MEMBER_U8, List[Int](), text_flag^))
    if s.tokenizer != 0:
        out.append(_ck_text(String("tokenizer"), s.tokenizer_fingerprint))
    out.append(CausalCkField(String("pending_bytes"), MEMBER_U8, [len(s.pending)],
                             _ck_bytes(Int(s.pending.unsafe_ptr()), len(s.pending))))
    out.append(_ck_text(String("options"), _options_json(s)))
    var names = causal_state_array_names(m.kind)
    var counters = causal_state_counter_names(m.kind)
    for i in range(len(s.state.layers)):  # driver-loop: over the state's layers
        ref ls = s.state.layers[i]
        var shapes = causal_state_piece_shapes(m, i, b, s.state.capacity)
        var at = String("layers.") + String(i) + "."
        for k in range(len(names)):  # small-loop(a layer state's arrays)
            out.append(CausalCkField(at + names[k], MEMBER_F32, shapes[k].copy(),
                                     _ck_bytes(Int(ls.pieces[k].unsafe_ptr()), 4 * len(ls.pieces[k]))))
        for k in range(len(counters)):  # small-loop(a layer state's counters)
            out.append(_ck_int(at + counters[k], _counter_value(m.kind, ls, k)))
    var w = _hash_input(m, s, schema, policy, model, tokenizer_text)
    out.append(_ck_text(String("checksum"), causal_checkpoint_checksum(w)))
    return out^


struct _CkFields:
    """The checkpoint's fields as the caller gave them (views; module note THE CHECKPOINT)."""
    var arrays: List[CausalNamedArray]

    def __init__(out self, var arrays: List[CausalNamedArray]):
        self.arrays = arrays^

    def find(self, name: String) -> Int:
        for j in range(len(self.arrays)):  # small-loop(the checkpoint's keys, once per resume)
            if self.arrays[j].name == name:
                return j
        return -1

    def has(self, name: String) -> Bool:
        return self.find(name) >= 0

    def at(self, name: String) raises -> Int:
        var j = self.find(name)
        if j < 0:
            raise Error("KeyError: " + "'" + name + "'")
        return j

    def text(self, name: String) raises -> String:
        """A str value: its UTF-8 bytes as a U8 array."""
        ref a = self.arrays[self.at(name)]
        if (a.dtype & MEMBER_DTYPE_MASK) != MEMBER_U8:
            raise Error("TypeError: generation: checkpoint " + name + " must be a str (UTF-8 bytes)")
        var n = _count(a.shape) if len(a.shape) > 0 else 1
        var raw = _ck_bytes(a.address, n)
        return String(StringSlice(unsafe_from_utf8=Span(raw)))

    def integer(self, name: String) raises -> Int:
        """An int value: one int64 (or int32) element."""
        ref a = self.arrays[self.at(name)]
        var code = a.dtype & MEMBER_DTYPE_MASK
        if _count(a.shape) != 1 or (code != MEMBER_I64 and code != MEMBER_I32):
            raise Error("TypeError: generation: checkpoint " + name + " must be an integer")
        if code == MEMBER_I64:
            return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[0])
        return Int(_I32P(unsafe_from_address=a.address)[0])

    def flag(self, name: String) raises -> Bool:
        ref a = self.arrays[self.at(name)]
        if _count(a.shape) != 1:
            raise Error("TypeError: generation: checkpoint " + name + " must be a bool")
        return _U8P(unsafe_from_address=a.address)[0] != 0

    def ints(self, name: String) raises -> List[Int]:
        ref a = self.arrays[self.at(name)]
        var code = a.dtype & MEMBER_DTYPE_MASK
        if code != MEMBER_I64 and code != MEMBER_I32:
            raise Error("TypeError: generation: checkpoint " + name + " must hold integers")
        var n = _count(a.shape)
        var out = List[Int](capacity=n)
        for r in range(n):  # small-loop(the batch rows)
            if code == MEMBER_I64:
                out.append(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[r]))
            else:
                out.append(Int(_I32P(unsafe_from_address=a.address)[r]))
        return out^

    def flags(self, name: String) raises -> List[Bool]:
        ref a = self.arrays[self.at(name)]
        var n = _count(a.shape)
        var out = List[Bool](capacity=n)
        for r in range(n):  # small-loop(the batch rows)
            out.append(_U8P(unsafe_from_address=a.address)[r] != 0)
        return out^


def _parse_options(text: String, mut oo: CausalOptions) raises:
    """The options list (JSON: [greedy, seed, temperature, top_k, top_p, [eos...], pad])."""
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the options' bytes)
        raw.append(view[i])
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if doc.kind[root] != JSON_ARRAY or json_count(doc, root) != 7:
        raise Error("generation: checkpoint options must be [greedy, seed, temperature, top_k, top_p, eos, pad]")
    var g = json_item(doc, root, 0)
    if doc.kind[g] != JSON_TRUE and doc.kind[g] != JSON_FALSE:
        raise Error("generation: greedy must be bool")
    oo.greedy = doc.kind[g] == JSON_TRUE
    oo.seed_given = True
    var seed_node = json_item(doc, root, 1)
    var seed_digits = doc.text[seed_node].as_bytes()
    var seed = UInt64(0)
    if len(seed_digits) == 0:
        raise Error("generation: seed must be an integer in [0, 2**64)")
    for k in range(len(seed_digits)):  # small-loop(the seed's decimal digits)
        var c = Int(seed_digits[k])
        if c < 48 or c > 57:
            raise Error("generation: seed must be an integer in [0, 2**64)")
        seed = seed * 10 + UInt64(c - 48)
    oo.seed = seed
    oo.temperature = _json_float(doc, json_item(doc, root, 2))
    oo.top_k = json_number_int(doc, json_item(doc, root, 3))
    oo.top_p = _json_float(doc, json_item(doc, root, 4))
    var eos = json_item(doc, root, 5)
    if doc.kind[eos] == JSON_ARRAY:
        for k in range(json_count(doc, eos)):  # small-loop(the eos ids)
            oo.eos.append(json_number_int(doc, json_item(doc, eos, k)))
    oo.pad_given = True
    oo.pad = json_number_int(doc, json_item(doc, root, 6))


def causal_stream_resume(m: CausalCoreModel, var fields: List[CausalNamedArray], tokenizer: Int,
                         tokenizer_fingerprint: String) raises -> CausalCoreStream:
    """resume_generation(checkpoint, *, tokenizer=None) (`causal_lm_resume_binding` :4550-4675) from the PYTHON FORM
    (lane lm3c; module note THE CHECKPOINT): the schema, the sampling policy, the model fingerprint, the checksum (the
    one body, transformer/causal_checkpoint_hash.mojo), the tokenizer, then the stream rebuilt and every key checked,
    in the door's order and words."""
    var f = _CkFields(fields^)
    var schema = f.text(String("schema"))
    if schema != CAUSAL_CHECKPOINT_SCHEMA and schema != CAUSAL_CHECKPOINT_SCHEMA_V2:
        raise Error("generation: unsupported checkpoint schema")
    var policy = String()
    var sampling_policy = 0
    if schema == CAUSAL_CHECKPOINT_SCHEMA_V2:
        if not f.has(String("sampling_policy")) or f.text(String("sampling_policy")) != CAUSAL_SAMPLING_POLICY_V2:
            raise Error("generation: unsupported checkpoint sampling policy")
        policy = String(CAUSAL_SAMPLING_POLICY_V2)
        sampling_policy = 1
    elif f.has(String("sampling_policy")):
        raise Error("generation: legacy checkpoint cannot declare a sampling policy")
    var model = f.text(String("model"))
    if model != causal_core_digest(m):
        raise Error("generation: checkpoint model weights/settings do not match")
    # the checksum over the fields AS GIVEN (the door hashes its dict's values: their str(), their bytes)
    if f.text(String("checksum")) != causal_checkpoint_checksum(_fields_hash_input(f, schema, policy, model)):
        raise Error("generation: checkpoint checksum differs")
    var is_text = f.flag(String("text"))
    var tokenizer_text = f.text(String("tokenizer")) if f.has(String("tokenizer")) else String("None")
    if is_text and tokenizer == 0:
        raise Error("generation: a text checkpoint requires its tokenizer")
    if is_text and tokenizer_text != tokenizer_fingerprint:
        raise Error("generation: checkpoint tokenizer differs")
    # the stream the checkpoint describes, rebuilt (`causal_lm_stream_binding` with its prompt, maximum, options)
    var ps = f.at(String("prompt"))
    ref pa = f.arrays[ps]
    if len(pa.shape) != 2 or ((pa.dtype & MEMBER_DTYPE_MASK) != MEMBER_I32 and (pa.dtype & MEMBER_DTYPE_MASK) != MEMBER_I64):
        raise Error("generation: ids must have shape (B, L), or (B,) for step")
    var b = pa.shape[0]
    var l = pa.shape[1]
    var prompt = List[Int32]()
    var pb = 0
    var pl = 0
    causal_core_ids(MemberMatrix(pa.address, b, l, pa.dtype), m.v, False, prompt, pb, pl)
    var oo = CausalOptions()
    _parse_options(f.text(String("options")), oo)
    var s = causal_stream_new(m, prompt^, b, l, f.integer(String("maximum")), oo)
    s.sampling_policy = sampling_policy
    if sampling_policy == 1 and s.greedy:
        raise Error("generation: sampled checkpoint policy requires greedy=False")
    s.produced = f.integer(String("produced"))
    if s.produced < 0 or s.produced > s.max_new:
        raise Error("generation: invalid checkpoint output position")
    var cs = f.at(String("current"))
    ref ca = f.arrays[cs]
    if len(ca.shape) != 2:
        raise Error("generation: ids must have shape (B, L), or (B,) for step")
    var current = List[Int32]()
    var cb = 0
    var cl = 0
    causal_core_ids(MemberMatrix(ca.address, ca.shape[0], ca.shape[1], ca.dtype), m.v, False, current, cb, cl)
    var lengths = f.ints(String("lengths"))
    var finished = f.flags(String("finished"))
    if cb != b or len(lengths) != b or len(finished) != b:
        raise Error("generation: checkpoint batch counts differ")
    if s.produced > 0 and cl != 1:
        raise Error("generation: continuation checkpoint must hold one pending token per row")
    s.current = current^
    s.current_length = cl
    var position = 0 if s.produced == 0 else l + s.produced - 1
    if f.integer(String("positions")) != position:
        raise Error("generation: checkpoint cache position disagrees with output count")
    s.state.positions = position
    for r in range(b):  # small-loop(the batch rows)
        s.lengths[r] = lengths[r]
        s.finished[r] = finished[r]
        if s.lengths[r] < 0 or s.lengths[r] > s.produced:
            raise Error("generation: invalid checkpoint row length")
    var names = causal_state_array_names(m.kind)
    var counters = causal_state_counter_names(m.kind)
    var keys_per_layer = len(names) + len(counters)
    var layer_keys = 0
    for j in range(len(f.arrays)):  # small-loop(the checkpoint's keys)
        if f.arrays[j].name.startswith("layers."):
            layer_keys += 1
    if layer_keys != keys_per_layer * len(s.state.layers):
        raise Error("generation: checkpoint layer count differs")
    for i in range(len(s.state.layers)):  # driver-loop: over the state's layers
        var at = String("layers.") + String(i) + "."
        var shapes = causal_state_piece_shapes(m, i, b, s.state.capacity)
        for k in range(len(names)):  # small-loop(a layer state's arrays)
            if not f.has(at + names[k]):
                raise Error("generation: checkpoint layer count differs")
            ref given = f.arrays[f.at(at + names[k])]
            if (given.dtype & MEMBER_DTYPE_MASK) != MEMBER_F32 or not _shape_equal(given.shape, shapes[k]):
                raise Error("generation: checkpoint state array shape or dtype differs")
            var count = len(s.state.layers[i].pieces[k])
            if count > 0:
                unsafe_memcpy(dest=s.state.layers[i].pieces[k].unsafe_ptr(),
                              src=_F32P(unsafe_from_address=given.address), count=count)
        if m.kind == NNB_TRANSFORMER:
            if f.integer(at + "cached_tokens") != position:
                raise Error("generation: checkpoint layer cache position differs")
            s.state.layers[i].cached = position
        elif m.kind == NNB_MAMBA1:
            if f.integer(at + "profile_id") != 1 or f.integer(at + "absolute_position") != position:
                raise Error("generation: checkpoint Mamba profile/position differs")
            s.state.layers[i].position = position
        else:
            var buffered = f.integer(at + "buffered_tokens")
            if buffered != position % 256:
                raise Error("generation: checkpoint Mamba2 buffered length differs")
            s.state.layers[i].buffered = buffered
    if f.has(String("pending_bytes")):
        ref pend = f.arrays[f.at(String("pending_bytes"))]
        s.pending = _ck_bytes(pend.address, _count(pend.shape) if len(pend.shape) > 0 else 0)
    if is_text:
        s.tokenizer = tokenizer
        s.tokenizer_fingerprint = tokenizer_text.copy()
    return s^


def _typestr(dtype: Int) -> String:
    """The Array typestr of a MEMBER dtype code (str(Array.dtype))."""
    var code = dtype & MEMBER_DTYPE_MASK
    if code == MEMBER_F32:
        return String("<f4")
    if code == MEMBER_I64:
        return String("<i8")
    if code == MEMBER_I32:
        return String("<i4")
    if code == MEMBER_U8:
        return String("<u1")
    return String("<f8")


def _fields_hash_input(f: _CkFields, schema: String, policy: String, model: String) raises -> CausalCheckpointHashInput:
    """The checksum's input from the fields as given (the door's `_snapshot_hash` over its dict): each scalar's
    Python str(), the pending / prompt / current bytes, and per layer its keys (arrays: str(shape), the typestr, the
    bytes; integers: str(value))."""
    var w = CausalCheckpointHashInput()
    var oo = CausalOptions()
    _parse_options(f.text(String("options")), oo)
    var greedy = oo.greedy
    w.scalars.append(schema.copy())
    w.scalars.append(model.copy())
    w.scalars.append(causal_py_options(greedy, oo.seed, Float32(oo.temperature), oo.top_k, oo.top_p, oo.eos, oo.pad))
    w.scalars.append(String(f.integer(String("maximum"))))
    w.scalars.append(String(f.integer(String("produced"))))
    w.scalars.append(String(f.integer(String("positions"))))
    w.scalars.append(causal_py_ints(f.ints(String("lengths"))))
    w.scalars.append(causal_py_bools(f.flags(String("finished"))))
    w.scalars.append(causal_py_bool(f.flag(String("text"))))
    w.scalars.append(f.text(String("tokenizer")) if f.has(String("tokenizer")) else String("None"))
    w.policy = policy.copy()
    if f.has(String("pending_bytes")):
        ref pend = f.arrays[f.at(String("pending_bytes"))]
        w.pending_address = pend.address
        w.pending_count = _count(pend.shape) if len(pend.shape) > 0 else 0
    ref pa = f.arrays[f.at(String("prompt"))]
    w.prompt_address = pa.address
    w.prompt_nbytes = _count(pa.shape) * member_dtype_bytes(pa.dtype & MEMBER_DTYPE_MASK)
    ref ca = f.arrays[f.at(String("current"))]
    w.current_address = ca.address
    w.current_nbytes = _count(ca.shape) * member_dtype_bytes(ca.dtype & MEMBER_DTYPE_MASK)
    var layer = 0
    while True:  # driver-loop: over the checkpoint's layers (its "layers.<i>." keys)
        var prefix = String("layers.") + String(layer) + "."
        var items = List[CausalCheckpointItem]()
        for j in range(len(f.arrays)):  # small-loop(the checkpoint's keys)
            ref a = f.arrays[j]
            if not a.name.startswith(prefix):
                continue
            var key = String(StringSlice(unsafe_from_utf8=a.name.as_bytes()[prefix.byte_length():]))
            var code = a.dtype & MEMBER_DTYPE_MASK
            if len(a.shape) == 0 and (code == MEMBER_I64 or code == MEMBER_I32):
                var v = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[0]) if code == MEMBER_I64 else Int(_I32P(unsafe_from_address=a.address)[0])
                items.append(CausalCheckpointItem(key^, String(v)))
            else:
                items.append(CausalCheckpointItem(key^, causal_py_shape(a.shape), _typestr(a.dtype), a.address,
                                                  _count(a.shape) * member_dtype_bytes(code)))
        if len(items) == 0:
            break
        w.layers.append(items^)
        layer += 1
    return w^


# ---------------------------------------------------------------- repr


def causal_core_repr(m: CausalCoreModel) -> String:
    """repr(CausalLM) (`causal_lm_repr_binding` :4718)."""
    return ("CausalLM(model_type='" + m.model_type + "', layers=" + String(m.n_layers) + ", d_model=" + String(m.d)
            + ", vocab=" + String(m.v) + ", weight_format='" + m.weight_format + "', device='" + m.device + "')")


def causal_state_repr(st: CausalCoreState) -> String:
    """repr(CausalLMState) (`causal_state_repr_binding` :4705)."""
    return ("CausalLMState(batch_size=" + String(st.batch) + ", max_tokens=" + String(st.capacity) + ", layers="
            + String(len(st.layers)) + ", positions=" + String(st.positions) + ")")

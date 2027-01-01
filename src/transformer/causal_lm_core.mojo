# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                                                    dict (schema, sampling_policy, model, maximum, produced,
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
door's `_read_typed`) serves the CPU column and a GPU model whose Mamba layers sit on several devices. The embedding / norm
/ head primitives are the door's own entry on each column (the model's `prim`). `resident=True` keeps its admission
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
from core.device_plan import DevicePlanHold, device_plan_hold, device_plan_retarget, device_plan_release
from core.abi.abi_core import MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_DTYPE_MASK, member_dtype_bytes
from core.member_dtypes import member_dtype_npy
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_rule import MEMBER_ROUTE_CPU_FORWARD_TEXT  # lane dev-cpu-audit: the shared device words
from core.device_route import DEVICE_GPU_ABSENT_TEXT
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.member_schema_text import schema_float_repr
from core.same_ints import same_ints
from core.text_utf8 import text_utf8_first_invalid  # the text rule: a generation checkpoint's texts
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
    json_parse, json_member, json_kind, json_count, json_item, json_string, json_number_int, json_write,
    json_add_object, json_add_array, json_add_int, json_add_string, json_add_bool, json_add_float, json_add_null,
    json_push, json_put,
)
from core.json_schema_value import json_number_value
from core.f32_pointer import FP, ids_of
from core.hostptr import f32_ptr, i32_ptr
from core.sha256 import Sha256
from core.fitted_digest import fitted_digest_hex
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_text_bytes, archive_contiguous_strides
from transformer.generation_buffers_impl import generation_ids_into
from transformer.generation_policy_impl import GenerationSamplingScratch, generation_ruled_scores, generation_warp_rows
from transformer.causal_layer_run import CAUSAL_LAYER_TRANSFORMER, CAUSAL_LAYER_MAMBA1, CAUSAL_LAYER_MAMBA2
from transformer.causal_owner import (
    causal_positions_admit, causal_state_refusals, CausalModelWords, CausalLeaseWord, causal_lease_take,
    causal_lease_release, causal_generation_next,
    CAUSAL_LEASE_TAKEN,
)
from transformer.causal_lm_entry_table_sessions import (
    CAUSAL_SESSION_PROGRAM_READ, CAUSAL_SESSION_PROGRAM_RELEASE, CAUSAL_SESSION_WARP, CAUSAL_SESSION_DECODE_CREATE,
    CAUSAL_SESSION_DECODE_CLOSE, CAUSAL_SESSION_LM_CREATE, CAUSAL_SESSION_LM_FORWARD, CAUSAL_SESSION_LM_CLOSE,
    CAUSAL_SESSION_SEARCH_SCORES,
)
from core.device_route import VENDOR_CUDA
from transformer.causal_route_core import (
    CAUSAL_CORE_ROUTE_LOCAL, CAUSAL_CORE_ROUTE_RESIDENT, CAUSAL_CORE_ROUTE_PLACED, causal_core_route_rule,
    causal_resident_open_layer, causal_resident_open_head, causal_resident_group_words, causal_resident_load,
    causal_resident_export,
)
from autograd.block_step_ops import OPS_ATTN_STEP, OPS_M1_STEP, OPS_M2_STEP
# audit w981a: the layers' kernel tables, the primitives and the session entries, asked once per build and held by the
# model and its layers: this unit compiles none of them
from mamba.nn_block_entries import nn_block_entries
from autograd.seam_nnrt_entries import (
    nnrt_entry_lm_primitive, nnrt_entry_sessions_transformer, nnrt_entry_sessions_mamba,
)
from transformer.causal_lm_entry_table import (
    CAUSAL_PRIM_EMBED_FORWARD, CAUSAL_PRIM_NORM_FORWARD, CAUSAL_PRIM_LINEAR_FORWARD, CAUSAL_MAMBA1_FORWARD,
    CAUSAL_MAMBA2_FORWARD, CAUSAL_BLOCK_HOST_FORWARD, CAUSAL_BLOCK_HOST_FORWARD_INT15, CAUSAL_LIN_QUANTIZE_INT15,
    CAUSAL_LIN_GEMM_INT15, CAUSAL_LIN_QUANTIZE_INT8, CAUSAL_LIN_DEQUANTIZE_INT8, CAUSAL_LIN_TO_BF16,
    CAUSAL_LIN_FROM_BF16,
)
from transformer.neural_entry_table import (
    ATTENTION_MAPS_ADDRS, ATTENTION_MAPS_WORDS, NEURAL_BLOCK_ATTENTION_MAPS,
    NEURAL_BLOCK_RESERVE, NEURAL_BLOCK_RELEASE, NEURAL_BLOCK_SESSION_FORWARD, NEURAL_BLOCK_SESSION_FORWARD_INT15,
)
from core.import_formats_table import (
    IMPORT_HF_OPTION_ROWS, IMPORT_VALUE_NONE, IMPORT_VALUE_BOOL, IMPORT_VALUE_INT, IMPORT_VALUE_FLOAT,
    IMPORT_VALUE_TEXT, import_hf_option, import_hf_default_kind, import_hf_default_int, import_hf_default_float,
    import_hf_default_text,
)
from transformer.causal_host_decode_run import (
    CausalHostDecodeCalls, CausalHostDecodeLayer, CausalHostDecodePlan, causal_host_decode_run,
    causal_lm_decode_done, CausalHeadCall,
)
from transformer.causal_lm_public_impl import (
    causal_lm_tokens_row_major, causal_lm_join_continuation, causal_lm_drop_eos,
    causal_lm_utf8_cut, causal_lm_row_flags_put, causal_lm_row_flags_take, causal_lm_last_ids,
    causal_lm_sequences_append,
)
from transformer.hf_config_plan import CausalLayerEntry, causal_layer_weights, causal_checkpoint_names
from transformer.rope_scaling_words import rope_scaling_block_words, rope_scaling_node
from transformer.safetensors_core import StCheckpoint, StTensor, st_checkpoint_open, st_checkpoint_index, st_checkpoint_read, st_checkpoint_close
from transformer.causal_lm_construct_impl import causal_lm_check_finite
from transformer.causal_options_core import causal_options_admit, causal_rules_admit
from transformer.causal_read_core import (
    causal_program_forwards, causal_program_failure, causal_program_head, causal_program_layer,
    causal_program_mamba1_admit, causal_program_read_words, causal_program_reply_words, causal_program_tail,
    CausalProgramReply,
)
from transformer.causal_search import CausalSearch
from transformer.generation_beams import (
    BEAM_EARLY_NEVER, BeamAnswer, BeamDraw, BeamPaths, BeamScratch, beam_sequences, beam_step_scores_host,
)
from transformer.generation_rules import (
    GenerationRules, RULE_COLUMNS, RULE_LAST, RULE_LENGTH, RULE_SEQUENCES, rules_ban_units,
)
from transformer.causal_checkpoint_hash import (
    CausalCheckpointHashInput, CausalCheckpointItem, causal_checkpoint_checksum, causal_py_bool, causal_py_ints,
    causal_py_bools, causal_py_shape, causal_py_options,
)
from mamba.nn_block_member import (
    NNBlockSlot, NNB_MAMBA1, NNB_MAMBA2, NNB_TRANSFORMER, NNB_STATE, nn_block_weight_names,
    _load_from, _carried_lists, _carried_run, _fresh, _new_state, _host_admit, _transformer_session, _transformer_session_close,
    _base_count, _weight_shapes, _w, _plane, _report,
)
# lane nn-gaps2: the model's layer profile a forward checks and publishes on a decode state's layers
from transformer.experiments.profile import transformer_arithmetic_profile, transformer_arithmetic_profile_changed
# the column's linalg table: the linalg stack's coarse entry (x_decomp/seam_linalg.mojo, sub-lane split-stack-linalg;
# a split build asks the linalg unit once per process): resolved per load / plan build, never per token
from x_decomp.seam_linalg import seam_linalg_native
from transformer.numeric_profile_parts import NP_MASK_FIXED15_V1, NP_MASK_FP32_V1, NP_PART_HEAD, np_block_parts, np_part_on
# audit fault-arms (2026-12-09): a model's None reads the process default (`set_numeric_profile`, the environment)
from core.numeric_profile_table import (
    np_default, np_profile_index, np_family_index, np_row_computes, np_row_default_for, NP_USE_INFERENCE,
    np_canonical,
)

comptime _SlotPtr = MutPointer[NNBlockSlot, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

#: The generation checkpoint's schema word and its sampling policy word: every stream picks with the one FP32 policy
#: (transformer/generation_sampling_f32.mojo, greedy or sampled), so every checkpoint is v2 and names it. The v1 schema
#: (the Float64 sampler, deleted) and the earlier serial FP32 policy word are refused: their tokens cannot be continued.
comptime CAUSAL_CHECKPOINT_SCHEMA_V2 = "mojolearn.generation.v2"
comptime CAUSAL_SAMPLING_POLICY_V2 = "mojolearn.sampling.fp32-tiled.v1"


@always_inline
def _lin_entry() raises -> EntryRef:
    """The int15 quantizer and GEMM of this library's column (the door's CAUSAL_TABLE_LINALG: ops 6 and 5): gemm's
    host / device `linalg_native_v1`, from the linalg stack's entry (`seam_linalg_native`)."""
    return EntryRef(seam_linalg_native(), 0)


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


struct CausalResidentSet(Movable):
    """THE RESIDENT ROUTE'S SESSIONS (lane causal-routes; the door's `CausalSessionHandles` + its kept key): the model
    session and one decode session per layer of the transformer image (core/causal_lm_entry_table_sessions.mojo),
    opened for one (batch, capacity), the weights uploaded at the open. The call lists are kept here and rewritten in
    place, so a forward on a kept set allocates nothing: `group` the grouped call's words (its last word the length),
    `group_a` its [ids, logits], `a` / `w` one layer call's lists."""
    var entry: EntryRef  # the transformer image's session entry, the model's `sessions`, taken at the open
    var primary: Int
    var layers: List[Int]
    var batch: Int
    var capacity: Int
    var group: List[Int]
    var group_a: List[Int]
    var a: List[Int]
    var w: List[Int]

    def __init__(out self):
        self.entry = entry_ref_unresolved()
        self.primary = 0
        self.layers = List[Int]()
        self.batch = 0
        self.capacity = 0
        self.group = List[Int]()
        self.group_a = List[Int]()
        self.a = List[Int]()
        self.w = List[Int]()

    def live(self) -> Bool:
        return self.primary != 0 or len(self.layers) > 0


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
    #: a transformer's position ceiling, min(max_position_embeddings, 8192), and the config's own
    #: max_position_embeddings (0 for a Mamba model: no ceiling): the build's rule, kept so the settable
    #: max_positions (transformer/causal_member.mojo `_set_max_positions`) checks the same bounds
    var position_cap: Int
    var config_cap: Int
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
    #: numeric_profile 'fixed15_v1' (a transformer model): the model's parts mask (the door's
    #: `_model_parts_mask`), and the head's int15 planes when the head part is on (made once at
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
    #: the retired layer-placed causal LM class (leftovers 2026-12-07, FOLLOWUPS p1c2): each layer's owner device, one per layer; EMPTY when
    #: every Mamba layer is on the process device (owner 0, or no placement). Built once at the placement; a forward
    #: or a decode run holds one plan (core/device_plan.mojo `device_plan_hold`) and points it at each layer's owner
    #: (`device_plan_retarget`), so every context its Mamba entries take (`neural_ctx` / `process_ctx`) is the
    #: owner's. A Transformer layer is placed by its block session.
    var owners: List[Int]
    #: lane causal-routes: the retired layer-placed causal LM class (set at its placement, `causal_core_place`); the forward route word
    #: (transformer/causal_route_core.mojo CAUSAL_CORE_ROUTE_*: the door's rule, resolved once per build and placement);
    #: the build's generation word (core/causal_owner.mojo `causal_generation_next`: a state's kept forward plan names
    #: the build it was made for); the resident session set kept for the resident route (its handles; empty: none),
    #: taken and given back under `program_lease`, the model's ONE lease (the door's: its resident sessions and its
    #: decode program are kept under the same lease word)
    var placed: Bool
    var route: Int
    var generation: Int
    var resident: CausalResidentSet
    #: audit w981a, resolved once per build (`causal_core_build`): the embedding / RMSNorm / linear primitives of the
    #: column (autograd/seam_nnrt_entries.mojo `nnrt_entry_lm_primitive`), and a GPU column's session entry of the
    #: model's kind: its decode program's, and a Transformer's resident sessions'. The layers hold their own tables
    var prim: EntryRef
    var sessions: EntryRef

    def __init__(out self):
        self.prim = entry_ref_unresolved()
        self.sessions = entry_ref_unresolved()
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
        self.position_cap = 0
        self.config_cap = 0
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
        self.owners = List[Int]()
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
        self.placed = False
        self.route = CAUSAL_CORE_ROUTE_LOCAL
        self.generation = 0
        self.resident = CausalResidentSet()

    def head_address(self) -> Int:
        if self.tied:
            return Int(self.embed.unsafe_ptr())
        return Int(self.head.unsafe_ptr())

    def words(self) -> CausalModelWords:
        """The typed words the position rule reads (core/causal_owner.mojo)."""
        var w = CausalModelWords()
        w.kind = self.layer_kind
        w.layers = self.n_layers
        w.limited = self.limited
        w.max_positions = self.max_positions
        w.norm = self.has_norm
        return w^


def causal_core_route_of(m: CausalCoreModel) -> Int:
    """THE DOOR'S ROUTE RULE on this model (transformer/causal_route_core.mojo `causal_core_route_rule`): the words the
    door's owner build reads from its entry registry are this library's facts: the resident session image is linked on
    every GPU column for a Transformer (the door admits "resident" for a requested GPU Transformer), its vendor is the
    column's; the retired layer-placed causal LM class is placed. Once per build and per placement, never per call."""
    var w = m.words()
    w.head_packed = m.head_packed
    w.parallel = m.placed
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        w.resident = m.kind == NNB_TRANSFORMER
        w.resident_cuda = MEMBER_ROUTE_VENDOR == VENDOR_CUDA
    return causal_core_route_rule(w)


def causal_core_place(mut m: CausalCoreModel):
    """The retired layer-placed causal LM class (transformer/causal_member.mojo `_parallel_place`, after its owners are kept): placed, and
    its route resolved again (the door's parallel route comes first)."""
    m.placed = True
    m.route = causal_core_route_of(m)


def causal_core_close(mut m: CausalCoreModel):
    """A GPU column's block sessions, its kept resident sessions and its kept decode program closed (the model's free,
    or a reload)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        for i in range(len(m.layers)):  # driver-loop: over the model's layers (its free)
            _transformer_session_close(_slot_ptr(m.layers, i))
        _resident_close(m.resident)
        _program_release(m.sessions, m.program)
        m.program = 0


def _program_release(entry: EntryRef, handle: Int):
    """PROGRAM_RELEASE of a held program through its model's session entry (`sessions`; best effort: a free reports
    nothing)."""
    if handle == 0:
        return
    try:
        var none = List[Int]()
        var words: List[Int] = [handle]
        _ = entry_ref_call(entry, CAUSAL_SESSION_PROGRAM_RELEASE, none, words, List[Float64]())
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
        return json_number_value(self.doc.text[n])

    def truth(self, name: String) -> Bool:
        var n = self.node(name)
        return n >= 0 and self.doc.kind[n] == JSON_TRUE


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
    var rope = List[Float64]()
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
                f = json_number_value(p.doc.text[node])
                try:
                    i = json_number_int(p.doc, node)
                except:
                    i = Int(f)
                b = f != 0.0
            elif nk == JSON_STRING:
                t = p.doc.text[node].copy()
            elif nk == JSON_OBJECT or nk == JSON_ARRAY:
                if name == "rope_scaling":
                    rope = rope_scaling_block_words(rope_scaling_node(p.doc, node))
                    continue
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
    # 27 words: [21] the profile (NN3: 0 None, 1 'fixed15_v1', 2 'fp32_v1'), [22 .. 26] rope_scaling (0: None), whose
    # dynamic, yarn or longrope form goes on from [29] (transformer/rope_scaling_words.mojo `rope_scaling_block_words`)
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
    for k in range(min(len(rope), 5)):  # small-loop(the scaling's five words)
        w[22 + k] = rope[k]
    if len(rope) > 5:
        w.append(0.0)  # [28] the order of a caller's dict, which a plan has none of
        for k in range(5, len(rope)):  # small-loop(longrope's factors, one each rotated column)
            w.append(rope[k])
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
        lo = json_number_value(p.doc.text[json_item(p.doc, limit, 0)])
        hi = json_number_value(p.doc.text[json_item(p.doc, limit, 1)])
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
        # lane gaps-core: the profile door's `_canonical` words first (an unregistered or rejected name, ValueError),
        # as the deleted door's `resolve` raised them before `_model_profile` (e8b04101e1^
        # bindings/causal_lm_construct_door.mojo:250-270); a registered name no inference row offers is a ValueError
        name = np_canonical(name, String("numeric_profile"))
        raise Error("ValueError: numeric_profile=" + name + " is not offered: not a registered numeric profile")
    if given and name == "fixed15_v1" and kind_name != "transformer":
        raise Error("NotImplementedError: numeric_profile=fixed15_v1 does not compute the " + kind_name + " family")
    if given:
        return name^
    # audit fault-arms (2026-12-09): None is the process's inference default (core/numeric_profile_table.mojo
    # `np_default`: 'fixed15_v1' until `set_numeric_profile` or MOJOLEARN_NUMERIC_PROFILE names another), as the old
    # door's `_resolve` read it (bindings/numeric_profile_native_door.mojo:511-520 at 216b2387dc); a family the default
    # does not compute, or is not the default for, takes the baseline. Was: 'fixed15_v1' for a transformer whatever the
    # default, so set_numeric_profile computed nothing (dead configuration). Once per model build, never per token.
    var key = np_default(NP_USE_INFERENCE)
    var row = np_profile_index(key)
    var family = np_family_index(kind_name)
    if row < 0 or family < 0 or not (np_row_computes(row, family) and np_row_default_for(row, family)):
        return String("fp32_v1")
    return key^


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
    # lane dev-cpu-audit (2026-12-09, brief item C): the shared words. 'gpu' on the CPU column: core/device_route.mojo
    # DEVICE_GPU_ABSENT_TEXT (a GPU installation never reaches the CPU library with 'gpu': its GPU library runs it).
    # 'cpu' on a GPU column: the device='cpu' words, which carry MEMBER_ROUTE_CPU_FORWARD_MARK, so the C root forwards
    # the call to the CPU column's library (the construction already refuses there: transformer/causal_member.mojo;
    # this covers a load whose saved device is 'cpu'). Were two refusals in words of their own.
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if dev == "gpu":
            raise Error(String(DEVICE_GPU_ABSENT_TEXT))
    else:
        if dev == "cpu":
            raise Error(String(MEMBER_ROUTE_CPU_FORWARD_TEXT))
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
        m.position_cap = cap
        m.config_cap = config_cap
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
            # The old door's refusal (bindings/causal_lm_construct_door.mojo:734-735): a per-part dict that names
            # gate_proj on a model whose MLP has no gate (config[16], the mlp code: 1 gelu, 2 gelu_tanh). `profile` is
            # the dict's canonical text (core/numeric_profile_spec.mojo), whose keys are the door's resolved dict's.
            # Once per build, only for a dict profile.
            if (config[16] == 1.0 or config[16] == 2.0) and "'gate_proj'" in profile:
                raise Error("ValueError: CausalLM: numeric_profile part gate_proj was named but this model's MLP has "
                            + "no gate")
    var lo = 0.0
    var hi = 0.0
    if m.kind == NNB_MAMBA2:
        _dt_limit(p, lo, hi)
    # the tables, once per build: every later call reads them out of the model and its layers
    var tables = nn_block_entries(m.kind == NNB_TRANSFORMER)
    m.prim = EntryRef(nnrt_entry_lm_primitive(), 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if m.kind == NNB_TRANSFORMER:
            m.sessions = EntryRef(nnrt_entry_sessions_transformer(), 0)
        else:
            m.sessions = EntryRef(nnrt_entry_sessions_mamba(), 0)
    m.layers = List[NNBlockSlot](capacity=m.n_layers)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per build)
        var blk = NNBlockSlot()
        blk.kind = m.kind
        blk.entries = tables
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
                    unsafe_memcpy(dest=values.unsafe_ptr(), src=w.data.unsafe_ptr().unsafe_offset(entry.begin * cols),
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
    # fixed15_v1: the model's parts mask (`_model_parts_mask` :761) and the
    # head's planes when the head part is on (`_causal_model_init` :1028-1032), once per build; the layers took
    # theirs in NN3's `_load_from` (`_profile_parts`)
    if m.kind == NNB_TRANSFORMER and model_mask != 0:
        var mask = model_mask
        m.parts = mask
        if np_part_on(mask, NP_PART_HEAD):
            _quantize15(m.v, m.d, m.head_address(), m.head_hi, m.head_lo, m.head_ex)
            m.head_packed = True
    m.unused = unused^
    # lane causal-routes: this build's generation word (a state's kept forward plan is valid for one build) and its
    # forward route (the door's rule; the retired layer-placed causal LM class resolves it again at its placement)
    m.generation = causal_generation_next()
    m.route = causal_core_route_of(m)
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
    #: lane causal-routes: the local route's kept forward plan (the engine's plumbing: `CausalForwardPlan`)
    var plan: CausalForwardPlan
    #: lane nn-gaps2 (checks-c row 449): each transformer layer state's `arithmetic_profile` (the old package's layer
    #: attribute, e8b04101e1^ bindings/causal_lm_public_door.mojo :1310-1315), "" for None; read and set through
    #: `causal_state_layer_*`, checked and published by every forward (`causal_state_profile_admit` / `_publish`)
    var layer_profiles: List[String]
    #: True once a forward published this binary's profile on every layer and nothing has been set since: the forward's
    #: profile check is then one Bool test per call (never a walk over the layers per decoded token)
    var profiles_published: Bool

    def __init__(out self):
        self.batch = 0
        self.capacity = 0
        self.positions = 0
        self.usable = True
        self.owner = 0
        self.layers = List[NNBlockSlot]()
        self.plan = CausalForwardPlan()
        self.layer_profiles = List[String]()
        self.profiles_published = False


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
    st.layer_profiles = List[String](length=m.n_layers, fill=String(""))  # a fresh layer's profile is None
    return st^


def causal_core_admit(m: CausalCoreModel, st: CausalCoreState, b: Int, l: Int) raises:
    """The state check of a forward (`_state` :915-940): ONE BODY with the door, core/causal_owner.mojo
    `causal_state_refusals` (lane causal-door)."""
    causal_state_refusals(m.words(), st.owner == m.model_id, st.usable, st.batch, len(st.layers), st.positions,
                          st.capacity, b, l)


def causal_core_reset(m: CausalCoreModel, mut st: CausalCoreState) raises:
    """`reset_state(state)` (:943-966): fresh layers of the same batch and capacity, positions 0, usable."""
    if st.owner != m.model_id:
        raise Error("CausalLM: state belongs to another model")
    var fresh = causal_core_allocate(m, st.batch, st.capacity)
    swap(st.layers, fresh.layers)
    swap(st.layer_profiles, fresh.layer_profiles)  # fresh layer states: their profiles None (lane nn-gaps2)
    st.profiles_published = False
    st.positions = 0
    st.usable = True
    st.plan.generation = 0  # the plan named the old pieces' addresses (rewritten per call, rebuilt here all the same)


# ---------------------------------------------------------------- the layer states' profile and counters (lane nn-gaps2)
#
# checks-c row 449: the old package's CausalLMState held Python layer state objects whose `arithmetic_profile` and
# `cached_tokens` the caller read and set (`state.layers[0].arithmetic_profile = ...`, old test
# test_resident_profile_contract.py). A forward of a transformer model then refused, per layer, before computing
# (e8b04101e1^ bindings/causal_lm_public_door.mojo :1310-1315, :3240-3246; generation_metadata_pyapi_door.mojo :690-695):
#   a layer with no profile, cached tokens and a changed binary profile  "CausalLM: cached state requires arithmetic
#                                                                         profile metadata"
#   a layer whose profile is not the model's                             "CausalLM: state arithmetic profile differs"
# and published the model's profile on every layer. The model's profile is this binary's transformer profile
# (transformer/experiments/profile.mojo, the old blocks' `_arithmetic_profile`). Cost: a forward whose layers were
# published and not set since pays one Bool test; the walk over the layers runs once per state (its first forward) and
# after each set. Mamba layers have no such profile (Mamba-1's own `profile_id` counter is checked by its step).


def _layer_kind(st: CausalCoreState, i: Int) -> Int:
    """The block kind of layer state i (NNB_TRANSFORMER, NNB_MAMBA1, NNB_MAMBA2)."""
    return st.layers[i].kind - NNB_STATE


def causal_state_profile_admit(st: CausalCoreState) raises:
    """The forward's profile refusals (module section above), every transformer layer in order, before any compute."""
    if st.profiles_published:
        return
    var profile = transformer_arithmetic_profile()
    var changed = transformer_arithmetic_profile_changed()
    for i in range(len(st.layers)):  # driver-loop: over the state's layers (once per state until published)
        if _layer_kind(st, i) != NNB_TRANSFORMER:
            continue
        var has = i < len(st.layer_profiles) and st.layer_profiles[i].byte_length() > 0
        if not has and st.layers[i].cached != 0 and changed:
            raise Error("CausalLM: cached state requires arithmetic profile metadata")
        if has and st.layer_profiles[i] != profile:
            raise Error("CausalLM: state arithmetic profile differs")


def causal_state_profile_publish(mut st: CausalCoreState):
    """After a forward: the model's profile on every transformer layer (the old door's `py_setitem(fields,
    'arithmetic_profile', profile_id)`); a Mamba layer keeps None."""
    if st.profiles_published:
        return
    var profile = transformer_arithmetic_profile()
    if len(st.layer_profiles) != len(st.layers):
        st.layer_profiles = List[String](length=len(st.layers), fill=String(""))
    for i in range(len(st.layers)):  # driver-loop: over the state's layers (once per state until published)
        if _layer_kind(st, i) == NNB_TRANSFORMER:
            st.layer_profiles[i] = profile.copy()
    st.profiles_published = True


def _layer_index(st: CausalCoreState, i: Int) raises:
    if i < 0 or i >= len(st.layers):
        raise Error("IndexError: CausalLMState: layer index " + String(i) + " is out of range for "
                    + String(len(st.layers)) + " layers")


def causal_state_layer_profile(st: CausalCoreState, i: Int) raises -> String:
    """Layer i's `arithmetic_profile`, "" for None (a Mamba layer: always None)."""
    _layer_index(st, i)
    if i < len(st.layer_profiles):
        return st.layer_profiles[i].copy()
    return String("")


def causal_state_layer_counters(st: CausalCoreState, i: Int, mut names: List[String], mut values: List[Int]) raises:
    """Layer i's counters by name, in the door's order (`causal_state_counter_names`): a transformer layer's
    cached_tokens; a Mamba-1 layer's absolute_position and profile_id; a Mamba-2 layer's buffered_tokens."""
    _layer_index(st, i)
    var kind = _layer_kind(st, i)
    names = causal_state_counter_names(kind)
    values = List[Int](capacity=len(names))
    for k in range(len(names)):  # small-loop(a layer state's counters: one or two)
        values.append(_counter_value(kind, st.layers[i], k))


def causal_state_layer_set(mut st: CausalCoreState, i: Int, cached_given: Bool, cached: Int, profile_given: Bool,
                           var profile: String) raises:
    """`state.layers[i].cached_tokens = n` / `state.layers[i].arithmetic_profile = text or None` of the old package,
    through C: a transformer layer's counter and profile ("" is None). The counter is kept inside [0, max_tokens] (the cache holds
    max_tokens positions: a larger count would read past it). Either set makes the next forward check every layer
    again (the old words above). A Mamba layer has neither: refused in words. Once per set."""
    _layer_index(st, i)
    if not cached_given and not profile_given:
        return
    if _layer_kind(st, i) != NNB_TRANSFORMER:
        raise Error("TypeError: CausalLMState: layers[" + String(i) + "] is a Mamba layer state; cached_tokens and "
                    + "arithmetic_profile are a transformer layer state's")
    if cached_given:
        if cached < 0 or cached > st.capacity:
            raise Error("ValueError: CausalLMState: layers[" + String(i) + "].cached_tokens must be in [0, "
                        + String(st.capacity) + "] (max_tokens), got " + String(cached))
        st.layers[i].cached = cached
    if profile_given:
        if len(st.layer_profiles) != len(st.layers):
            st.layer_profiles = List[String](length=len(st.layers), fill=String(""))
        st.layer_profiles[i] = profile^  # "": None
    st.profiles_published = False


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
            if (given.dtype & MEMBER_DTYPE_MASK) != MEMBER_F32 or not same_ints(given.shape, shapes[k]):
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
                var value = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=given.address)[unsafe_offset=0]) if code == MEMBER_I64 else Int(_I32P(unsafe_from_address=given.address)[unsafe_offset=0])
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


struct CausalForwardPlan(Movable):
    """THE LOCAL ROUTE'S PLUMBING: one state's forward requests for one (batch, length) of one model build.

    Kept layer descriptors whose token words are rewritten in place, and two kept activation workspaces, held BY THE
    STATE across calls (a C caller's step loop builds them once). Built by NN3's `_carried_lists`; per call only the
    input / output
    addresses, the state's pieces, the length and the counter words are rewritten (`_carried_rewrite`), the
    head's output pointed at the caller's logits (`CausalHeadCall.target`). Nothing is allocated per call once the
    plan stands (before: three lists per layer, two activation buffers and the head's lists per call)."""
    var generation: Int    # the model build it serves (`CausalCoreModel.generation`; 0: none)
    var b: Int
    var l: Int
    var x_a: List[Float32]
    var x_b: List[Float32]
    var hn: List[Float32]
    var hi: List[Int8]
    var lo: List[Int8]
    var ex: List[Int32]
    var emb_a: List[Int]
    var emb_w: List[Int]
    var addresses: List[List[Int]]
    var words: List[List[Int]]
    var floats: List[List[Float64]]
    var head: CausalHeadCall

    def __init__(out self):
        self.generation = 0
        self.b = 0
        self.l = 0
        self.x_a = List[Float32]()
        self.x_b = List[Float32]()
        self.hn = List[Float32]()
        self.hi = List[Int8]()
        self.lo = List[Int8]()
        self.ex = List[Int32]()
        self.emb_a = List[Int]()
        self.emb_w = List[Int]()
        self.addresses = List[List[Int]]()
        self.words = List[List[Int]]()
        self.floats = List[List[Float64]]()
        self.head = CausalHeadCall(entry_ref_unresolved(), entry_ref_unresolved(), False, False, 0.0, 0, 0, 0, 0, 0,
                                   0, 0, 0, 0, 0, 0)


def _plan_build(m: CausalCoreModel, st: CausalCoreState, mut plan: CausalForwardPlan, b: Int, l: Int) raises:
    """The plan for (b, l) of this build: the workspaces (`CausalScratch`'s, now kept; the normed activations only
    with a final norm, audit-lm) and every layer's request (`_carried_lists`, once)."""
    var n = b * l
    var d = m.d
    plan.x_a = List[Float32](length=max(n * d, 1), fill=Float32(0))
    plan.x_b = List[Float32](length=max(n * d, 1), fill=Float32(0))
    plan.hn = List[Float32](length=max(n * d, 1) if m.has_norm else 1, fill=Float32(0))
    plan.hi = List[Int8]()
    plan.lo = List[Int8]()
    plan.ex = List[Int32]()
    if m.head_packed:
        plan.hi = List[Int8](length=max(n * d, 1), fill=Int8(0))
        plan.lo = List[Int8](length=max(n * d, 1), fill=Int8(0))
        plan.ex = List[Int32](length=max(n, 1), fill=Int32(0))
    plan.emb_a = [0, Int(m.embed.unsafe_ptr()), 0]
    plan.emb_w = [n, m.v, d]
    plan.addresses = List[List[Int]](capacity=m.n_layers)
    plan.words = List[List[Int]](capacity=m.n_layers)
    plan.floats = List[List[Float64]](capacity=m.n_layers)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (once per plan)
        var blk = _slot_ptr(m.layers, i)
        var addresses = List[Int]()
        var words = List[Int]()
        var floats = List[Float64]()
        _carried_lists(blk, blk, _slot_ptr(st.layers, i), 0, 0, b, l, False, addresses, words, floats)
        plan.addresses.append(addresses^)
        plan.words.append(words^)
        plan.floats.append(floats^)
    # the norm and the head: ONE BODY with the door's head and the typed decode loop (`CausalHeadCall`; the fixed15
    # head quantizes the activations and runs the int15 GEMM over the planes made at the build); its output is pointed
    # at each call's logits
    plan.head = CausalHeadCall(m.prim, _lin_entry() if m.head_packed else entry_ref_unresolved(), m.has_norm,
                               m.head_packed, m.norm_eps, d, m.v, Int(m.norm.unsafe_ptr()) if m.has_norm else 0,
                               m.head_address(), 0, Int(plan.hi.unsafe_ptr()), Int(plan.lo.unsafe_ptr()),
                               Int(plan.ex.unsafe_ptr()), Int(m.head_hi.unsafe_ptr()), Int(m.head_lo.unsafe_ptr()),
                               Int(m.head_ex.unsafe_ptr()))
    plan.generation = m.generation
    plan.b = b
    plan.l = l


def _carried_rewrite(kind: Int, blk: _SlotPtr, ls: _SlotPtr, mut a: List[Int], mut w: List[Int], x: Int, y: Int,
                     b: Int, l: Int):
    """The token words of one kept layer request (the engine's in-place rewrite): in NN3's `_carried_lists` layout
    (a Transformer: x, nine weights, k, v, y, ...; words [handle on a GPU column], b, l, d, heads, kv heads, head dim,
    intermediate, capacity, cached, window, ...; a Mamba layer: x, its base weights, the state's pieces, y, a Mamba-2
    report; words b, l, d, a Mamba-2 buffered count) the input and output, the state's pieces and counters, the
    length. A Mamba-2 report is asked of its owner again (one length compare: it is resized only when the batch
    changes, and another state's call may have resized it)."""
    a[0] = x
    if kind == NNB_TRANSFORMER:
        comptime tw = 0 if MEMBER_ROUTE_COLUMN_HOST else 1
        a[10] = Int(ls[].pieces[0].unsafe_ptr())
        a[11] = Int(ls[].pieces[1].unsafe_ptr())
        a[12] = y
        w[tw + 1] = l
        w[tw + 7] = ls[].max_tokens
        w[tw + 8] = ls[].cached
        return
    var base = _base_count(kind)
    var pieces = len(ls[].pieces)
    for k in range(pieces):  # small-loop(the state's pieces)
        a[1 + base + k] = Int(ls[].pieces[k].unsafe_ptr())
    a[1 + base + pieces] = y
    w[1] = l
    if kind == NNB_MAMBA2:
        a[2 + base + pieces] = _report(blk, 0, b * blk[].nheads * 64 * 128)
        w[3] = ls[].buffered


def causal_core_forward(mut m: CausalCoreModel, mut st: CausalCoreState, ids: List[Int32], b: Int, l: Int,
                        logits: Int) raises:
    """forward(ids, state) / step(ids, state): (B, L, V) logits into `logits` (the door's `_run` / `_run_prepared`).
    The route is the model's (`m.route`, resolved once at its build: transformer/causal_route_core.mojo): the resident
    session program, or the layer walk (local, or placed on each layer's owner). A failure marks the state unusable
    (the door's failure branch :2446-2449)."""
    causal_core_admit(m, st, b, l)
    # lane nn-gaps2 (checks-c row 449): the layers' profiles checked before any compute, published after (one Bool
    # test per call once published)
    causal_state_profile_admit(st)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if m.route == CAUSAL_CORE_ROUTE_RESIDENT:
            _resident_forward(m, st, ids, b, l, logits)
            causal_state_profile_publish(st)
            return
    # the state's own plan, by address (no temporary plan per call: its head lists would be two allocations)
    var plan = MutPointer[CausalForwardPlan, MutUntrackedOrigin](unsafe_from_address=Int(Pointer(to=st.plan)))
    _forward_walk(m, st, plan[], ids, b, l, logits)
    causal_state_profile_publish(st)


def _forward_walk(mut m: CausalCoreModel, mut st: CausalCoreState, mut plan: CausalForwardPlan, ids: List[Int32],
                  b: Int, l: Int, logits: Int) raises:
    """THE LOCAL AND PLACED ROUTES' walk: the zero-filled embedding, every layer into the zero-filled other workspace,
    the norm and the head.
    The state's plan is kept across calls (`CausalForwardPlan`)."""
    var n = b * l
    var d = m.d
    var v = m.v
    if plan.generation != m.generation or plan.b != b or plan.l != l or len(plan.addresses) != m.n_layers:
        _plan_build(m, st, plan, b, l)  # once per (build, b, l) of this state
    var prim = m.prim
    var device_mamba = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        device_mamba = m.kind != NNB_TRANSFORMER
    try:
        var no_floats = List[Float64]()
        var x = Int(plan.x_a.unsafe_ptr())
        var y = Int(plan.x_b.unsafe_ptr())
        unsafe_memset_zero(f32_ptr(x), n * d)
        plan.emb_a[0] = x
        plan.emb_a[2] = Int(ids.unsafe_ptr())
        _ = entry_ref_call(prim, CAUSAL_PRIM_EMBED_FORWARD, plan.emb_a, plan.emb_w, no_floats)
        # the retired layer-placed causal LM class with Mamba layers off the process device: one held plan for the layers of this forward,
        # pointed at each layer's owner by a word compare (leftovers2: no plan enter / exit, lock or log per layer)
        var hold = DevicePlanHold()
        if len(m.owners) > 0:
            hold = device_plan_hold(0)
        try:
            for i in range(m.n_layers):  # driver-loop: over the model's layers
                var blk = _slot_ptr(m.layers, i)
                var ls = _slot_ptr(st.layers, i)
                if not device_mamba:
                    unsafe_memset_zero(f32_ptr(y), n * d)  # the engine's zero-filled next workspace
                _carried_rewrite(m.kind, blk, ls, plan.addresses[i], plan.words[i], x, y, b, l)
                if hold.slot >= 0:
                    device_plan_retarget(hold, m.owners[i])
                _carried_run(blk, blk, ls, False, plan.addresses[i], plan.words[i], plan.floats[i], l)
                var t = x
                x = y
                y = t
        finally:
            device_plan_release(hold)
        # the norm and the head (`CausalHeadCall`, kept by the plan; the typed loop's zero fills)
        var hn = Int(plan.hn.unsafe_ptr()) if m.has_norm else x
        if m.has_norm:
            unsafe_memset_zero(f32_ptr(hn), n * d)
        unsafe_memset_zero(f32_ptr(logits), n * v)
        # audit-move-b: no fill of the int15 activation planes (hi, lo, ex): the quantizer writes every one of their
        # n*d, n*d and n words (gemm/host/linalg_native.mojo and gemm/linalg_native.mojo `quantize_int15_native`), and
        # the door's engine keeps them unfilled across tokens (`head15_prepare`); the fill was 2*n*d + 4*n bytes per
        # forward the door never paid
        plan.head.target(logits)
        plan.head.run[_CoreDecodeCalls](n, x, hn)
        st.positions += l
        _ = len(ids)
    except error:
        st.usable = False
        raise error^


# ---------------------------------------------------------------- the resident route (lane causal-routes)


def _resident_close(mut rs: CausalResidentSet):
    """Close the model session, then every layer session (the door's `CausalSessionHandles.close` order); best effort
    (a free and an error path report nothing)."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var entry = rs.entry  # a set that was opened (an empty one makes no call below)
        var none = List[Int]()
        var no_floats = List[Float64]()
        if rs.primary != 0:
            try:
                var words: List[Int] = [rs.primary]
                _ = entry_ref_call(entry, CAUSAL_SESSION_LM_CLOSE, none, words, no_floats)
            except:
                pass
        for i in range(len(rs.layers)):  # driver-loop: over layer decode sessions
            try:
                var words: List[Int] = [rs.layers[i]]
                _ = entry_ref_call(entry, CAUSAL_SESSION_DECODE_CLOSE, none, words, no_floats)
            except:
                pass
    rs.primary = 0
    rs.layers = List[Int]()
    rs.batch = 0
    rs.capacity = 0


def _layer_request(blk: _SlotPtr, b: Int, l: Int, k: Int, v: Int, capacity: Int, cached: Int, mut a: List[Int],
                   mut p: List[Int]) raises:
    """One Transformer layer's words, appended to `a` and `p` (a decode session's open, once a layer; the attention
    maps' tables, once a layer of a call that asks for them). `a`, the door's `_transformer_arg_words` layout: x, the
    nine weights (0 for a projection on planes), k, v, y, the eleven optional weights, the seven plane triples on
    planes. `p`, its `_transformer_param_words`: b, l, d, heads, kv heads, head dim, intermediate, capacity, cached,
    window, the 17 option words, the parts mask on planes."""
    var layer15 = blk[].parts != 0
    a.append(0)
    for j in range(9):  # small-loop(the block's base weights)
        a.append(0 if (layer15 and j >= 2 and _plane(blk, j - 2)) else _w(blk, j))
    a.append(k)
    a.append(v)
    a.append(0)
    for j in range(11):  # small-loop(the eleven optional weights; 0 absent)
        a.append(_w(blk, 9 + j))
    p.append(b)
    p.append(l)
    p.append(blk[].d_model)
    p.append(blk[].n_heads)
    p.append(blk[].n_kv_heads)
    p.append(blk[].head_dim)
    p.append(blk[].intermediate)
    p.append(capacity)
    p.append(cached)
    p.append(blk[].window)
    for j in range(len(blk[].tail)):  # small-loop(the block's option words)
        p.append(blk[].tail[j])
    if not layer15:
        return
    for j in range(7):  # small-loop(the seven projections' plane triples)
        if _plane(blk, j):
            a.append(Int(blk[].planes_hi[j].unsafe_ptr()))
            a.append(Int(blk[].planes_lo[j].unsafe_ptr()))
            a.append(Int(blk[].planes_ex[j].unsafe_ptr()))
        else:
            a.append(0)
            a.append(0)
            a.append(0)
    p.append(blk[].parts)


def causal_core_attention_maps(m: CausalCoreModel, ids: List[Int32], b: Int, l: Int, t: Int, maps: Int) raises:
    """generate's output_attentions (lane w1065; Hugging Face's attentions): every layer's attention weights over the
    first `t` positions of the b x l `ids`, (layers, b, heads, t, t) float32 at `maps`, softmax(q k' / sqrt(head_dim) +
    mask) as the block computes it. One pass of the layers from position 0: a decode step's row is the row its position
    has here, bit for bit (a block's folds run over the absolute key index, so prefill and decode agree). The layers run
    in one entry call, the activations on the device between them (a model placed on several devices: one call a run
    of layers of one device). Once a call that asks, of a Transformer (the member refuses the others before it
    decodes); no state of the model is read or moved."""
    var n = b * t
    if n < 1:
        return
    var fed = List[Int32](capacity=n)
    for r in range(b):  # small-loop(the batch rows' ids, once a call)
        for k in range(t):  # small-loop(one row's ids)
            fed.append(ids[r * l + k])
    var x = List[Float32](length=n * m.d, fill=Float32(0))
    var no_floats = List[Float64]()
    var emb_a: List[Int] = [Int(x.unsafe_ptr()), Int(m.embed.unsafe_ptr()), Int(fed.unsafe_ptr())]
    var emb_w: List[Int] = [n, m.v, m.d]
    _ = entry_ref_call(m.prim, CAUSAL_PRIM_EMBED_FORWARD, emb_a, emb_w, no_floats)
    _ = len(fed)  # read through its address above
    var at = maps
    var i = 0
    while i < m.n_layers:  # driver-loop: over the runs of layers of one device
        var first = _slot_ptr(m.layers, i)
        var a = List[Int](capacity=ATTENTION_MAPS_ADDRS * (m.n_layers - i))
        var p = List[Int](capacity=ATTENTION_MAPS_WORDS * (m.n_layers - i))
        var count = 0
        var cells = 0
        var admitted = 0
        while i + count < m.n_layers:  # driver-loop: over the run's layers
            var blk = _slot_ptr(m.layers, i + count)
            if blk[].device != first[].device:
                break
            _layer_request(blk, b, t, 0, 0, t, 0, a, p)
            count += 1
            while len(a) < count * ATTENTION_MAPS_ADDRS:  # small-loop(a float32 layer's 21 absent plane words)
                a.append(0)
            if len(p) < count * ATTENTION_MAPS_WORDS:
                p.append(0)  # no parts mask: fp32_v1
            cells += b * blk[].n_heads * t * t
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                admitted = _host_admit(blk)  # the weights refused once a load, by name
        var top: List[Int] = [Int(x.unsafe_ptr()), Int(x.unsafe_ptr()) if i + count < m.n_layers else 0, at,
                              Int(a.unsafe_ptr()), Int(p.unsafe_ptr())]
        var words: List[Int] = [b, t, count, first[].device]
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _ = entry_ref_call(first[].entries.layer15, NEURAL_BLOCK_ATTENTION_MAPS | admitted, top, words, no_floats)
        else:
            _ = entry_ref_call(first[].entries.transformer, NEURAL_BLOCK_ATTENTION_MAPS, top, words, no_floats)
        _ = len(a)  # read through their addresses by the call
        _ = len(p)
        at += 4 * cells
        i += count
    _ = len(x)


def _resident_open(m: CausalCoreModel, st: CausalCoreState, b: Int) raises -> CausalResidentSet:
    """The door's `_resident_open_all`: the model session, one decode session per layer opened on its weights and the
    state's caches (weights and caches copied to the device here, once per set), then the model session on the
    embedding, the norm and the head. The open of each is ONE BODY with the door (transformer/causal_route_core.mojo).
    A failure closes what was opened."""
    var entry = m.sessions  # the resident route is a Transformer's (`causal_core_route_of`)
    var rs = CausalResidentSet()
    rs.entry = entry
    rs.batch = b
    rs.capacity = st.capacity
    var none = List[Int]()
    var no_floats = List[Float64]()
    try:
        rs.primary = entry_ref_call(entry, CAUSAL_SESSION_LM_CREATE, none, none, no_floats)
        for i in range(m.n_layers):  # driver-loop: over model layers
            var blk = _slot_ptr(m.layers, i)
            var ls = _slot_ptr(st.layers, i)
            # per layer its own mask decides its open (lane fixed15-parts-native): a layer with planes opens on them
            var layer15 = blk[].parts != 0
            var a = List[Int](capacity=ATTENTION_MAPS_ADDRS)
            var p = List[Int](capacity=ATTENTION_MAPS_WORDS)
            _layer_request(blk, b, 0, Int(ls[].pieces[0].unsafe_ptr()), Int(ls[].pieces[1].unsafe_ptr()),
                           ls[].max_tokens, ls[].cached, a, p)
            var handle = entry_ref_call(entry, CAUSAL_SESSION_DECODE_CREATE, none, none, no_floats)
            rs.layers.append(handle)
            causal_resident_open_layer[_CoreDecodeCalls](entry, handle, a, p, layer15)
        var top: List[Int] = [Int(m.embed.unsafe_ptr()), Int(m.norm.unsafe_ptr()) if m.has_norm else 0]
        if m.head_packed:
            top.append(Int(m.head_hi.unsafe_ptr()))
            top.append(Int(m.head_lo.unsafe_ptr()))
            top.append(Int(m.head_ex.unsafe_ptr()))
        else:
            top.append(0 if m.tied else Int(m.head.unsafe_ptr()))
        causal_resident_open_head[_CoreDecodeCalls](entry, rs.primary, top, b, m.v, m.d, m.norm_eps, m.head_packed)
    except error:
        _resident_close(rs)
        raise error^
    var length: List[Int] = [0]
    rs.group = causal_resident_group_words(rs.primary, rs.layers, length)
    rs.group_a = [0, 0]
    rs.a = List[Int](capacity=2)
    rs.w = List[Int](capacity=2)
    return rs^


def _resident_load(mut rs: CausalResidentSet, st: CausalCoreState) raises:
    """A kept set takes this state's caches (the door's `_resident_load_states`: DECODE_LOAD per layer, the weights
    stay where they are). No allocation: the set's own lists."""
    var entry = rs.entry
    for i in range(len(rs.layers)):  # driver-loop: over layer decode sessions
        causal_resident_load[_CoreDecodeCalls](entry, rs.layers[i], Int(st.layers[i].pieces[0].unsafe_ptr()),
                                               Int(st.layers[i].pieces[1].unsafe_ptr()), st.layers[i].cached, rs.a,
                                               rs.w)


def _resident_export(mut rs: CausalResidentSet, st: CausalCoreState) raises:
    """Every layer session's device caches into the state's host caches (the door's `_resident_export_states`:
    DECODE_EXPORT per layer)."""
    var entry = rs.entry
    for i in range(len(rs.layers)):  # driver-loop: over layer decode sessions
        causal_resident_export[_CoreDecodeCalls](entry, rs.layers[i], Int(st.layers[i].pieces[0].unsafe_ptr()),
                                                 Int(st.layers[i].pieces[1].unsafe_ptr()), rs.a, rs.w)


def _resident_acquire(mut m: CausalCoreModel, st: CausalCoreState, b: Int, persist: Bool) raises -> CausalResidentSet:
    """The set for this call (the door's `_resident_forward` before its run): with the lease, the kept set when it was
    opened for this batch and capacity (it takes the state's caches: `_resident_load`), else the kept set closed and a
    new one opened; without the lease (another holder runs), a private set, closed by the caller at the end."""
    if persist and m.resident.live():
        if m.resident.batch == b and m.resident.capacity == st.capacity:
            var rs = CausalResidentSet()
            swap(rs, m.resident)
            try:
                _resident_load(rs, st)
            except error:
                _resident_close(rs)
                raise error^
            return rs^
        _resident_close(m.resident)
    return _resident_open(m, st, b)


def _resident_forward(mut m: CausalCoreModel, mut st: CausalCoreState, ids: List[Int32], b: Int, l: Int,
                      logits: Int) raises:
    """THE RESIDENT ROUTE (the door's `_resident_forward` :1817): the set for this call (`_resident_acquire`), one
    grouped LM_FORWARD (embedding, every layer, norm and head on the device, the logits into `logits`), every layer's
    caches exported into the state, the cache counter published on every layer and the positions advanced; the set
    kept for the next call when this call held the lease, else closed. A failure closes the set, gives the lease back
    and marks the state unusable (the door's failure branch)."""
    var lease = CausalLeaseWord(unsafe_from_address=Int(m.program_lease.unsafe_ptr()))
    var persist = causal_lease_take(lease) == CAUSAL_LEASE_TAKEN
    var rs = CausalResidentSet()
    try:
        rs = _resident_acquire(m, st, b, persist)
        unsafe_memset_zero(f32_ptr(logits), b * l * m.v)
        rs.group_a[0] = Int(ids.unsafe_ptr())
        rs.group_a[1] = logits
        rs.group[len(rs.group) - 1] = l
        var no_floats = List[Float64]()
        var cached = entry_ref_call(rs.entry, CAUSAL_SESSION_LM_FORWARD, rs.group_a, rs.group, no_floats)
        _resident_export(rs, st)
        for i in range(m.n_layers):  # driver-loop: over the model's layers (the counter published on each)
            st.layers[i].cached = cached
        st.positions += l
        _ = len(ids)
    except error:
        _resident_close(rs)
        if persist:
            _ = causal_lease_release(lease)
        st.usable = False
        raise error^
    if persist:
        swap(m.resident, rs)
        _ = causal_lease_release(lease)
    else:
        _resident_close(rs)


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
    var rules: GenerationRules
    var table: List[Int32]        # the rules and the rows' sequences (transformer/generation_rules.mojo); empty: no rule
    var search: CausalSearch      # generate's beam search (a stream a caller holds has none)
    var lengths: List[Int]
    var finished: List[Bool]
    var busy: Bool
    var usable: Bool
    var tokenizer: Int            # the models.Tokenizer's store handle (0: an id stream)
    var tokenizer_fingerprint: String
    var pending: List[UInt8]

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
        self.rules = GenerationRules()
        self.table = List[Int32]()
        self.search = CausalSearch()
        self.lengths = List[Int]()
        self.finished = List[Bool]()
        self.busy = False
        self.usable = True
        self.tokenizer = 0
        self.tokenizer_fingerprint = String()
        self.pending = List[UInt8]()

    def batch(self) -> Int:
        return len(self.finished)

    def done(self) -> Bool:
        return causal_lm_decode_done(self.produced, self.max_new, self.finished)


struct CausalOptions(Copyable, Movable):
    """The seven generation options as the C call gives them (the door's `_options` tuple), the rules of the scores and the
    beam search (`beams` 1: none; `early` a BEAM_EARLY_* word)."""
    var greedy: Bool
    var seed_given: Bool
    var seed: UInt64
    var temperature: Float64
    var top_k: Int
    var top_p: Float64
    var eos: List[Int]
    var pad_given: Bool
    var pad: Int
    var rules: GenerationRules
    var beams: Int
    var early: Int
    var length_penalty: Float64
    var returned: Int

    def __init__(out self):
        self.rules = GenerationRules()
        self.beams = 1
        self.early = 0
        self.length_penalty = 1.0
        self.returned = 1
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
    causal_rules_admit(o.rules, o.greedy, vocab)
    s.rules = o.rules.copy()
    if s.rules.read_by(s.greedy):
        s.table = s.rules.table(s.prompt, s.batch(), s.prompt_length, s.max_new, s.eos)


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
    """A GPU column's reads, greedy, sampled, ruled or searched, are the decode program's, but those of a model whose Mamba
    layers sit on several devices (leftovers 2026-12-07): the program runs every layer on the process device, the typed
    loop each on its owner. fixed15_v1 layers and heads are served (the program adopts their planes)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        return len(m.owners) == 0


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
    causal_lm_row_flags_put(s.finished, s.lengths, i32_ptr(Int(fin.unsafe_ptr())), i32_ptr(Int(lens.unsafe_ptr())))
    # the rules' table, then the search's state: both empty for a read without them
    var tail = s.table.copy()
    tail.extend(Span(s.search.state))
    var tail_words = causal_program_tail(tail, len(s.table), b, s.search.beams, s.search.most, s.search.early,
                                         s.search.longest)
    # ONE BODY (lane causal-door): the descriptor's layout is transformer/causal_read_core.mojo's, the door's too;
    # this function passes the records' words
    var a = List[Int]()
    var f = List[Float64]()
    causal_program_head(a, f, Int(m.embed.unsafe_ptr()), Int(m.norm.unsafe_ptr()) if m.has_norm else 0,
                        m.head_address(), Int(s.current.unsafe_ptr()), Int(record.unsafe_ptr()),
                        Int(fin.unsafe_ptr()), Int(lens.unsafe_ptr()), s.eos, m.head_packed,
                        Int(m.head_hi.unsafe_ptr()), Int(m.head_lo.unsafe_ptr()), Int(m.head_ex.unsafe_ptr()),
                        m.norm_eps, s.temperature, s.top_p, Int(tail.unsafe_ptr()) if len(tail) > 0 else 0, s.rules)
    # one set of section lists for the whole read, cleared per layer (the door made five per layer)
    var ints = List[Int](capacity=32)
    var weights = List[Int](capacity=20)
    var planes = List[Int](capacity=22)
    var pieces = List[Int](capacity=4)
    var words = List[Int](capacity=1)
    for i in range(m.n_layers):  # driver-loop: over the model's layers (the read descriptor, once per read)
        var blk = _slot_ptr(m.layers, i)
        var ls = _slot_ptr(s.state.layers, i)
        ints.clear()
        weights.clear()
        planes.clear()
        pieces.clear()
        words.clear()
        if m.kind == NNB_TRANSFORMER:
            ints.append(b)
            ints.append(blk[].d_model)
            ints.append(blk[].n_heads)
            ints.append(blk[].n_kv_heads)
            ints.append(blk[].head_dim)
            ints.append(blk[].intermediate)
            ints.append(cap)
            ints.append(blk[].window)
            for j in range(len(blk[].tail)):  # small-loop(the block's option words)
                ints.append(blk[].tail[j])
            var fixed15 = blk[].parts != 0
            for j in range(9):  # small-loop(the block's base weights; a planed projection sends 0)
                weights.append(0 if (fixed15 and j >= 2 and _plane(blk, j - 2)) else _w(blk, j))
            for j in range(11):  # small-loop(the eleven optional weights; 0 absent)
                weights.append(_w(blk, 9 + j))
            if fixed15:
                planes.append(blk[].parts)
                for j in range(7):  # small-loop(the seven projections' plane triples)
                    if _plane(blk, j):
                        planes.append(Int(blk[].planes_hi[j].unsafe_ptr()))
                        planes.append(Int(blk[].planes_lo[j].unsafe_ptr()))
                        planes.append(Int(blk[].planes_ex[j].unsafe_ptr()))
                    else:
                        planes.append(0)
                        planes.append(0)
                        planes.append(0)
            pieces.append(Int(ls[].pieces[0].unsafe_ptr()))
            pieces.append(Int(ls[].pieces[1].unsafe_ptr()))
            words.append(ls[].cached)
            causal_program_layer(a, OPS_ATTN_STEP, ints, weights, planes, pieces, words, 0)
        else:
            var mamba1 = m.kind == NNB_MAMBA1
            if mamba1:
                causal_program_mamba1_admit(ls[].profile_id, ls[].usable)
            ints.append(b)
            ints.append(m.d)
            for j in range(_base_count(m.kind)):  # small-loop(the block's weights)
                weights.append(_w(blk, j))
            for k in range(len(ls[].pieces)):  # small-loop(the state's pieces)
                pieces.append(Int(ls[].pieces[k].unsafe_ptr()))
            var report = 0
            if not mamba1:
                f.append(blk[].dt_lo)
                f.append(blk[].dt_hi)
                words.append(ls[].buffered)
                report = _report(blk, 0, b * blk[].nheads * 64 * 128)
            causal_program_layer(a, OPS_M1_STEP if mamba1 else OPS_M2_STEP, ints, weights, planes, pieces, words,
                                 report)
    var family = 0 if m.kind == NNB_TRANSFORMER else 1
    var entry = m.sessions
    var reply_words = causal_program_reply_words(m.n_layers)
    var reply = List[Int](length=reply_words, fill=0)
    var lease = CausalLeaseWord(unsafe_from_address=Int(m.program_lease.unsafe_ptr()))
    var persist = causal_lease_take(lease) == CAUSAL_LEASE_TAKEN
    var held = m.program if (persist and m.program_family == family) else 0
    var read_words = causal_program_read_words(held, Int(reply.unsafe_ptr()), reply_words, b, m.v, m.d, m.n_layers,
                                               len(s.eos), s.pad, s.greedy, s.top_k, s.seed, length, n, s.produced,
                                               tail_words)
    try:
        var served = entry_ref_call(entry, CAUSAL_SESSION_PROGRAM_READ, a, read_words, f)
        if served != held:
            if persist:
                # a new program serves these weights: the held one (another model build's, or none) is released
                _program_release(entry, m.program)
                m.program = served
                m.program_family = family
            else:
                _program_release(entry, served)
    except error:
        s.usable = False
        s.state.usable = False
        if persist:
            _program_release(entry, m.program)
            m.program = 0
            _ = causal_lease_release(lease)
        raise error^
    if persist:
        _ = causal_lease_release(lease)
    var ret = CausalProgramReply(reply)
    var wrote = ret.wrote
    var forwards = ret.forwards
    var bad = ret.bad
    var alive = ret.alive
    for i in range(m.n_layers):  # driver-loop: over the model's layers (the counters back into the state)
        if m.kind == NNB_TRANSFORMER:
            s.state.layers[i].cached = ret.counter(reply)
        elif m.kind == NNB_MAMBA2:
            s.state.layers[i].buffered = ret.counter(reply)
        else:
            s.state.layers[i].position = s.state.layers[i].position + length + forwards - 1
    if forwards > 0:
        s.state.positions = positions + length + forwards - 1
    causal_lm_row_flags_take(i32_ptr(Int(fin.unsafe_ptr())), i32_ptr(Int(lens.unsafe_ptr())), s.finished, s.lengths)
    if s.search.beams > 0:
        for k in range(len(s.search.state)):  # small-loop(the search's words, once per search)
            s.search.state[k] = tail[len(s.table) + k]
        if not alive:
            for r in range(b):  # small-loop(the search ended: its rows' flags)
                s.finished[r] = True
    elif len(s.table) > 0:
        for k in range(wrote):  # small-loop(the read's steps: b ids each)
            causal_lm_sequences_append(s.table, i32_ptr(Int(record.unsafe_ptr()) + 4 * k * b), b, s.produced + k)
    _ = len(tail)  # read and written through its address above
    s.produced += wrote
    if wrote > 0:
        for k in range(wrote * b):  # small-loop(the committed token record, token-major: the read's output)
            tokens.append(record[k])
        var current = List[Int32](length=b, fill=Int32(0))
        causal_lm_last_ids(i32_ptr(Int(record.unsafe_ptr())), i32_ptr(Int(current.unsafe_ptr())), b, wrote)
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
        if s.search.beams > 0:
            for i in range(m.n_layers):  # driver-loop: over the model's layers, once per search
                for k in range(len(s.state.layers[i].pieces)):  # small-loop(a layer state's arrays)
                    s.search.add_array(Int(s.state.layers[i].pieces[k].unsafe_ptr()), len(s.state.layers[i].pieces[k]))
            s.search.open_loop(s.eos, s.table, m.sessions, m.v)
        plan.kind = m.layer_kind
        plan.b = b
        plan.d = m.d
        plan.v = m.v
        plan.l = l0
        var device_mamba = False
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_mamba = m.kind != NNB_TRANSFORMER
        # the read's scratch: ONE BODY with the door's `_read_typed` (`CausalHostDecodePlan.scratch`)
        plan.packed = m.head_packed
        plan.scratch()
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
                    entry.entry = blk[].entries.layer15 if fixed15 else blk[].entries.transformer
                    # lane w80-xfmr: the layer's weights refused once per load (`_host_admit`, here once per read
                    # when the layer has not run since its load), never per token
                    var admitted = _host_admit(blk)
                    entry.operation = (CAUSAL_BLOCK_HOST_FORWARD_INT15 if fixed15 else CAUSAL_BLOCK_HOST_FORWARD) | admitted
                    entry.words = words^
                else:
                    # the block session's words without the handle slot NN3 keeps in front (the loop's length word is
                    # words[1]); the handle goes in front at each call (`_CoreDecodeCalls.session_call`)
                    var bare = List[Int](capacity=len(words))
                    for k in range(1, len(words)):  # small-loop(one layer's words, once per read)
                        bare.append(words[k])
                    entry.session = True
                    entry.entry = blk[].entries.transformer
                    entry.handle = _transformer_session(blk)
                    entry.operation = NEURAL_BLOCK_SESSION_FORWARD_INT15 if fixed15 else NEURAL_BLOCK_SESSION_FORWARD
                    entry.words = bare^
                plan.reports.append(0)
                plan.reports.append(0)
            elif m.kind == NNB_MAMBA1:
                entry.entry = blk[].entries.mamba_state
                entry.operation = CAUSAL_MAMBA1_FORWARD
                entry.y_index = 1 + _base_count(NNB_MAMBA1) + 2
                entry.words = words^
                plan.reports.append(0)
                plan.reports.append(0)
            else:
                entry.entry = blk[].entries.mamba_state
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
                entry.owner = m.owners[i]  # a placed model's layer owner (once per read)
            plan.layers.append(entry^)
            plan.report_used.append(-1)
            plan.counters.append(_counter_of(m.kind, ls[]))
        plan.prim = m.prim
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
        try:
            causal_host_decode_run[_CoreDecodeCalls](plan, capacity, s.max_new, s.produced, s.finished,
                s.lengths, s.eos, s.pad, s.greedy, s.temperature, s.top_k, s.top_p, s.seed, s.rules, s.table, s.search,
                tokens, sampling)
        except error:
            failed = True
            _read_pack(m, s, plan)
            raise error^
        _read_pack(m, s, plan)
        if s.search.beams > 0:
            s.search.close_loop()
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
    if o.beams > 1:
        var found = causal_core_search(m, prompt, b, l, maximum, o)
        wrote = found.answer.wrote
        var ids = List[Int32]()
        swap(ids, found.answer.ids)
        return ids^
    var s = causal_stream_new(m, prompt.copy(), b, l, maximum, o)
    var tail = causal_core_read_ids(m, s, max(1, s.max_new))
    wrote = len(tail) // b if b > 0 else 0
    var out = List[Int32](length=b * (l + wrote), fill=Int32(0))
    causal_lm_join_continuation(i32_ptr(Int(out.unsafe_ptr())), i32_ptr(Int(prompt.unsafe_ptr())),
                                i32_ptr(Int(tail.unsafe_ptr())), b, l, wrote)
    _ = len(tail)
    _ = len(prompt)
    return out^


struct CausalSearchResult(Movable):
    """A search's answer, and what its scores, logits and attentions are made from: the batch's prompt rows, the search's
    words and the steps it ran."""
    var answer: BeamAnswer
    var prompt: List[Int32]
    var state: List[Int32]
    var steps: Int

    def __init__(out self):
        self.answer = BeamAnswer()
        self.prompt = List[Int32]()
        self.state = List[Int32]()
        self.steps = 0


def causal_core_search(mut m: CausalCoreModel, prompt: List[Int32], b: Int, l: Int, maximum: Int,
                       o: CausalOptions) raises -> CausalSearchResult:
    """generate(ids, num_beams=k, ..): each of the b prompts as k rows of one batch, the search a step a forward
    (transformer/generation_beams.mojo), the best `returned` sequences of each prompt, best first."""
    var k = o.beams
    if k > m.v:
        raise Error("ValueError: generation: num_beams (" + String(k) + ") is above the vocabulary (" + String(m.v) + ")")
    var rows = List[Int32](capacity=b * k * l)
    for r in range(b):  # driver-loop: over the prompts (id words)
        for _ in range(k):  # small-loop(the beams)
            for i in range(l):  # small-loop(one prompt's ids)
                rows.append(prompt[r * l + i])
    var s = causal_stream_new(m, rows^, b * k, l, maximum, o)
    var found = CausalSearchResult()
    if maximum == 0:
        for r in range(b):  # driver-loop: over the prompts (id words)
            for _ in range(o.returned):  # small-loop(the returned beams)
                found.answer.scores.append(Float32(0))
                for i in range(l):  # small-loop(one prompt's ids)
                    found.answer.ids.append(prompt[r * l + i])
        return found^
    s.search.open(b, k, maximum, o.early, o.length_penalty, o.early == BEAM_EARLY_NEVER and o.length_penalty > 0,
                  _beam_draw(s))
    var tokens = List[Int32]()
    _ = causal_core_read(m, s, maximum, tokens)
    found.answer = beam_sequences(s.search.state, s.prompt, b, k, l, maximum, o.returned, s.pad)
    found.steps = s.produced
    found.prompt = s.prompt.copy()
    found.state = s.search.state.copy()
    return found^


def _beam_draw(s: CausalCoreStream) -> BeamDraw:
    """How the search of a stream's options takes its candidates."""
    var draw = BeamDraw()
    draw.sample = not s.greedy
    draw.top_k = s.top_k
    draw.seed = s.seed
    draw.cuts = s.rules.floats(s.temperature, Float32(s.top_p))
    return draw^


def causal_core_search_logits(mut m: CausalCoreModel, paths: BeamPaths, rows: Int, l: Int, steps: Int) raises -> List[Float32]:
    """generate's output_logits of a beam search: the logits each step chose from, (steps, B k, V), a row the sequence it held
    at that step. The search moves its rows, so they are read from forwards of the sequences that hold them all
    (transformer/generation_beams.mojo `BeamPaths`), a batch of the search's size at a time, the longest together: the
    model's own body, as `lm_causal_step_logits`. Only when asked, once a call."""
    var v = m.v
    var logits = List[Float32](length=steps * rows * v, fill=Float32(0))
    var first = 0
    while first < paths.count:  # driver-loop: over the batches of paths, one forward each
        var count = min(rows, paths.count - first)
        var n = paths.lengths[first]
        var ids = paths.batch(first, count, n)
        var whole = List[Float32](length=count * n * v, fill=Float32(0))
        var fresh = causal_core_allocate(m, count, n)
        causal_core_forward(m, fresh, ids, count, n, Int(whole.unsafe_ptr()))
        for t in range(steps):  # driver-loop: over the search's steps (one V block a row)
            for r in range(rows):  # small-loop(the rows of one step)
                var p = paths.path_of[t * rows + r] - first
                if p >= 0 and p < count:
                    unsafe_memcpy(dest=logits.unsafe_ptr().unsafe_offset((t * rows + r) * v),
                                  src=whole.unsafe_ptr().unsafe_offset((p * n + l - 1 + t) * v), count=v)
        first += count
    return logits^


def causal_core_search_scores(m: CausalCoreModel, logits: List[Float32], paths: BeamPaths, rows: Int, l: Int, steps: Int,
                              maximum: Int, o: CausalOptions) raises -> List[Float32]:
    """generate's output_scores of a beam search, from its logits: the log-probabilities after the generation's rules, and of
    a sampled search after its temperature and cuts, as the search itself made them. On the device of a GPU column through
    the model's session entry, on the host's cores of the CPU column: one body a score. Only when asked; a call a step,
    whose sequences are its own."""
    var v = m.v
    var scores = List[Float32](unsafe_uninit_length=len(logits))  # every word written by the steps
    var draw = BeamDraw()
    draw.sample = not o.greedy
    draw.top_k = min(o.top_k, v)
    draw.cuts = o.rules.floats(Float32(o.temperature), Float32(o.top_p))
    var floats = List[Float64](capacity=len(draw.cuts))
    for i in range(len(draw.cuts)):  # small-loop(the CUT_* words)
        floats.append(Float64(draw.cuts[i]))
    var scratch = BeamScratch()  # the CPU column's, one for every step
    for t in range(steps):  # driver-loop: over the search's steps
        var table = o.rules.table(paths.sequences(rows, t, l), rows, l + t, 0, o.eos)
        table[RULE_LAST] = Int32(l + maximum - 1) if len(o.rules.last) > 0 else Int32(-1)
        var at = 4 * t * rows * v
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            beam_step_scores_host(FP(unsafe_from_address=Int(logits.unsafe_ptr()) + at), rows, v, ids_of(table),
                                  rules_ban_units(ids_of(table), rows), draw, len(o.eos), scratch,
                                  FP(unsafe_from_address=Int(scores.unsafe_ptr()) + at))
        else:
            var a: List[Int] = [Int(logits.unsafe_ptr()) + at, Int(scores.unsafe_ptr()) + at, Int(table.unsafe_ptr())]
            var words: List[Int] = [rows, v, draw.top_k, len(table), len(o.eos), 1 if o.greedy else 0]
            _ = entry_ref_call(m.sessions, CAUSAL_SESSION_SEARCH_SCORES, a, words, floats)
        _ = len(table)  # read through its address above
    _ = len(logits)
    return scores^


def causal_core_search_maps(m: CausalCoreModel, paths: BeamPaths, rows: Int, l: Int, steps: Int, maps: Int) raises:
    """generate's output_attentions of a beam search: (layers, B k, heads, T, T) float32 at `maps`, zeros on entry, with
    T = l + steps - 1: row q of a batch row is the attention of the token it fed at the step that fed position q, so the
    rows of one square are of the sequences that row held from step to step. From the maps of the same sequences as
    `causal_core_search_logits`."""
    var side = l + steps - 1
    var heads = m.layers[0].n_heads
    var dst = FP(unsafe_from_address=maps)
    var first = 0
    while first < paths.count:  # driver-loop: over the batches of paths, one pass of the layers each
        var count = min(rows, paths.count - first)
        var n = paths.lengths[first]
        var ids = paths.batch(first, count, n)
        var made = List[Float32](unsafe_uninit_length=m.n_layers * count * heads * n * n)
        causal_core_attention_maps(m, ids, count, n, n, Int(made.unsafe_ptr()))
        for t in range(steps):  # driver-loop: over the search's steps
            for r in range(rows):  # small-loop(the rows of one step)
                var p = paths.path_of[t * rows + r] - first
                if p < 0 or p >= count:
                    continue
                for layer in range(m.n_layers):  # driver-loop: over the model's layers
                    for h in range(heads):  # small-loop(one layer's heads)
                        var src = ((layer * count + p) * heads + h) * n * n
                        var to = ((layer * rows + r) * heads + h) * side * side
                        for q in range(0 if t == 0 else l - 1 + t, l + t):  # small-loop(the positions the step fed)
                            unsafe_memcpy(dest=dst.unsafe_offset(to + q * side), src=made.unsafe_ptr().unsafe_offset(src + q * n),
                                          count=l + t)
        first += count


def causal_core_warped_scores(m: CausalCoreModel, steps: List[Float32], ids: List[Int32], wrote: Int, b: Int, l: Int,
                              maximum: Int, o: CausalOptions) raises -> List[Float32]:
    """generate's output_scores of a sampled or ruled call (lane w1047; Hugging Face's processed scores): `steps`, the
    logits of each generated token (wrote x b rows of V), after the generation's rules, then temperature, top_k, top_p and
    the cuts as the pick applied them (a top_k above the vocabulary is the vocabulary:
    transformer/causal_options_core.mojo). `ids`: the b sequences of l + wrote ids. On the device of a GPU column through the
    model's session entry, on the host's cores of the CPU column: one body a score. Only when asked, once a call."""
    var top_k = min(o.top_k, m.v)
    if o.rules.read_by(o.greedy):
        var table = o.rules.table(ids, b, l + wrote, 0, o.eos)
        table[RULE_LENGTH] = Int32(l)  # the sequences are whole: a step reads what stood before it
        # the last ids are forced at the call's last step, which every row ending early may have left unreached
        table[RULE_LAST] = Int32(l + maximum - 1) if len(o.rules.last) > 0 else Int32(-1)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var workspace = GenerationSamplingScratch()
            return generation_ruled_scores(steps, wrote, b, m.v, o.greedy, Float32(o.temperature), top_k, o.top_p, o.rules,
                                           table, workspace)
        else:
            var scores = List[Float32](unsafe_uninit_length=len(steps))  # every word written by the run
            var a: List[Int] = [Int(steps.unsafe_ptr()), Int(scores.unsafe_ptr()), Int(table.unsafe_ptr())]
            var words: List[Int] = [wrote * b, m.v, top_k, len(table), b, 1 if o.greedy else 0]
            var floats: List[Float64] = [o.temperature, o.top_p, o.rules.penalty, o.rules.typical, o.rules.epsilon,
                                         o.rules.eta, o.rules.min_p, o.rules.top_h]
            _ = entry_ref_call(m.sessions, CAUSAL_SESSION_WARP, a, words, floats)
            _ = len(steps)  # read through their addresses above
            _ = len(table)
            return scores^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var workspace = GenerationSamplingScratch()
        return generation_warp_rows(steps, wrote, b, m.v, Float32(o.temperature), top_k, o.top_p, workspace)
    else:
        var scores = List[Float32](unsafe_uninit_length=len(steps))  # every word written by the run
        var a: List[Int] = [Int(steps.unsafe_ptr()), Int(scores.unsafe_ptr())]
        var words: List[Int] = [wrote * b, m.v, top_k]
        var floats: List[Float64] = [o.temperature, o.top_p]
        _ = entry_ref_call(m.sessions, CAUSAL_SESSION_WARP, a, words, floats)
        _ = len(steps)  # read through its address above
        return scores^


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
                        unsafe_memcpy(dest=joined.unsafe_ptr().unsafe_offset(begin * cols), src=blk.weights[j].unsafe_ptr(),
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


def _ck_ids(ids: List[Int32]) -> List[UInt8]:
    """The bytes of a list of ids; the caller's list is held for the call, so no address of it is kept."""
    return _ck_bytes(Int(ids.unsafe_ptr()), 4 * len(ids))


def _ck_text(var name: String, text: String) -> CausalCkField:
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(one short text's bytes)
        raw.append(view[i])
    var n = len(raw)
    return CausalCkField(name^, MEMBER_U8, [n], raw^)


def _ck_int(var name: String, value: Int) -> CausalCkField:
    var raw = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))[unsafe_offset=0] = Int64(value)
    return CausalCkField(name^, MEMBER_I64, List[Int](), raw^)


def _ids_json(ids: List[Int]) -> String:
    var out = String("[")
    for k in range(len(ids)):  # small-loop(the ids of one setting)
        if k > 0:
            out += ", "
        out += String(ids[k])
    out += "]"
    return out^


def _rules_json(rules: GenerationRules) -> String:
    """A ruled stream's eighth option: [penalty, n-gram size, shortest length, bad words, first id, last ids, typical, epsilon,
    eta, min_p, top_h]. Its text is in the checksum too."""
    var words = String("[")
    for k in range(len(rules.words)):  # small-loop(the bad words)
        if k > 0:
            words += ", "
        words += _ids_json(rules.words[k])
    return ("[" + schema_float_repr(rules.penalty) + ", " + String(rules.ngram) + ", " + String(rules.shortest) + ", " + words
            + "], " + String(rules.first) + ", " + _ids_json(rules.last) + ", " + schema_float_repr(rules.typical) + ", "
            + schema_float_repr(rules.epsilon) + ", " + schema_float_repr(rules.eta) + ", " + schema_float_repr(rules.min_p)
            + ", " + schema_float_repr(rules.top_h) + "]")


def _generated_ids(s: CausalCoreStream) -> List[Int32]:
    """The ids a ruled stream has made, row-major (rows, produced): the rules read them, so its checkpoint holds them."""
    var out = List[Int32](capacity=s.batch() * s.produced)
    var at = Int(s.table[RULE_SEQUENCES])
    for r in range(s.batch()):  # driver-loop: over the batch rows (id words)
        for i in range(s.produced):  # small-loop(one row's new ids)
            out.append(s.table[at + r * Int(s.table[RULE_COLUMNS]) + s.prompt_length + i])
    return out^


def _rules_hash(mut w: CausalCheckpointHashInput, rules: GenerationRules, generated: List[Int]):
    """A ruled stream's part of the checksum: its rules' text and its new ids'."""
    w.scalars.append(_rules_json(rules))
    w.scalars.append(causal_py_ints(generated))


def _options_json(s: CausalCoreStream) -> String:
    """The options list as JSON (the C form of the door's list; the seed an exact unsigned integer), with the rules of a
    ruled stream eighth."""
    return ("[" + (String("true") if s.greedy else String("false")) + ", " + String(s.seed) + ", "
            + schema_float_repr(Float64(s.temperature)) + ", " + String(s.top_k) + ", " + schema_float_repr(s.top_p)
            + ", " + _ids_json(s.eos) + ", " + String(s.pad)
            + (", " + _rules_json(s.rules) if len(s.table) > 0 else String("")) + "]")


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
    if len(s.table) > 0:
        var made = _generated_ids(s)
        var generated = List[Int](capacity=len(made))
        for k in range(len(made)):  # small-loop(the new ids, once per checkpoint)
            generated.append(Int(made[k]))
        _rules_hash(w, s.rules, generated)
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


def causal_stream_snapshot(m: CausalCoreModel, s: CausalCoreStream) raises -> List[CausalCkField]:
    """GenerationStream.state_dict() (`causal_lm_snapshot_binding` :4446-4541) IN THE PYTHON FORM (lane lm3c): one
    field per key of the door's dict, the same names, values and checksum, so a checkpoint made through C is resumed
    by Python and the reverse (module note THE CHECKPOINT). Independent bytes: nothing is shared with the stream."""
    if s.busy or not s.usable:
        raise Error("generation: cannot checkpoint a busy or failed stream")
    if s.owner != m.model_id:
        raise Error("generation: the stream's model was released")
    var schema = String(CAUSAL_CHECKPOINT_SCHEMA_V2)
    var policy = String(CAUSAL_SAMPLING_POLICY_V2)
    var model = causal_core_digest(m)
    var tokenizer_text = s.tokenizer_fingerprint.copy() if s.tokenizer != 0 else String("None")
    var fields = List[CausalCkField]()
    fields.append(_ck_text(String("schema"), schema))
    fields.append(_ck_text(String("sampling_policy"), policy))
    fields.append(_ck_text(String("model"), model))
    fields.append(_ck_int(String("maximum"), s.max_new))
    fields.append(_ck_int(String("produced"), s.produced))
    fields.append(_ck_int(String("positions"), s.state.positions))
    var b = s.batch()
    var prompt_shape: List[Int] = [b, s.prompt_length]
    fields.append(CausalCkField(String("prompt"), MEMBER_I32, prompt_shape^, _ck_ids(s.prompt)))
    var current_shape: List[Int] = [b, s.current_length]
    fields.append(CausalCkField(String("current"), MEMBER_I32, current_shape^, _ck_ids(s.current)))
    var lens = List[UInt8](length=max(8 * b, 1), fill=UInt8(0))
    var fins = List[UInt8](length=max(b, 1), fill=UInt8(0))
    var lp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(lens.unsafe_ptr()))
    for r in range(b):  # small-loop(the batch rows)
        lp[unsafe_offset=r] = Int64(s.lengths[r])
        fins[r] = UInt8(1 if s.finished[r] else 0)
    lens.resize(8 * b, UInt8(0))
    fins.resize(b, UInt8(0))
    fields.append(CausalCkField(String("lengths"), MEMBER_I64, [b], lens^))
    fields.append(CausalCkField(String("finished"), MEMBER_U8, [b], fins^))
    var text_flag = List[UInt8](length=1, fill=UInt8(1 if s.tokenizer != 0 else 0))
    fields.append(CausalCkField(String("text"), MEMBER_U8, List[Int](), text_flag^))
    if s.tokenizer != 0:
        fields.append(_ck_text(String("tokenizer"), s.tokenizer_fingerprint))
    fields.append(CausalCkField(String("pending_bytes"), MEMBER_U8, [len(s.pending)],
                                _ck_bytes(Int(s.pending.unsafe_ptr()), len(s.pending))))
    fields.append(_ck_text(String("options"), _options_json(s)))
    if len(s.table) > 0 and s.produced > 0:
        var made_shape: List[Int] = [b, s.produced]
        fields.append(CausalCkField(String("generated"), MEMBER_I32, made_shape^, _ck_ids(_generated_ids(s))))
    var names = causal_state_array_names(m.kind)
    var counters = causal_state_counter_names(m.kind)
    for i in range(len(s.state.layers)):  # driver-loop: over the state's layers
        ref ls = s.state.layers[i]
        var shapes = causal_state_piece_shapes(m, i, b, s.state.capacity)
        var at = String("layers.") + String(i) + "."
        for k in range(len(names)):  # small-loop(a layer state's arrays)
            fields.append(CausalCkField(at + names[k], MEMBER_F32, shapes[k].copy(),
                                        _ck_bytes(Int(ls.pieces[k].unsafe_ptr()), 4 * len(ls.pieces[k]))))
        for k in range(len(counters)):  # small-loop(a layer state's counters)
            fields.append(_ck_int(at + counters[k], _counter_value(m.kind, ls, k)))
    var w = _hash_input(m, s, schema, policy, model, tokenizer_text)
    fields.append(_ck_text(String("checksum"), causal_checkpoint_checksum(w)))
    return fields^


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
        # THE TEXT RULE (core/text_utf8.mojo): a checkpoint's text (schema, model, options, tokenizer) is checked as
        # UTF-8 once, here, where the checkpoint enters: once per text of one restore
        if text_utf8_first_invalid(a.address, n) >= 0:
            raise Error("ValueError: generation: checkpoint " + name + " is not valid UTF-8 text")
        return String(StringSlice(unsafe_from_utf8=Span(raw)))

    def integer(self, name: String) raises -> Int:
        """An int value: one int64 (or int32) element."""
        ref a = self.arrays[self.at(name)]
        var code = a.dtype & MEMBER_DTYPE_MASK
        if _count(a.shape) != 1 or (code != MEMBER_I64 and code != MEMBER_I32):
            raise Error("TypeError: generation: checkpoint " + name + " must be an integer")
        if code == MEMBER_I64:
            return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[unsafe_offset=0])
        return Int(_I32P(unsafe_from_address=a.address)[unsafe_offset=0])

    def flag(self, name: String) raises -> Bool:
        ref a = self.arrays[self.at(name)]
        if _count(a.shape) != 1:
            raise Error("TypeError: generation: checkpoint " + name + " must be a bool")
        return _U8P(unsafe_from_address=a.address)[unsafe_offset=0] != 0

    def ints(self, name: String) raises -> List[Int]:
        ref a = self.arrays[self.at(name)]
        var code = a.dtype & MEMBER_DTYPE_MASK
        if code != MEMBER_I64 and code != MEMBER_I32:
            raise Error("TypeError: generation: checkpoint " + name + " must hold integers")
        var n = _count(a.shape)
        var out = List[Int](capacity=n)
        for r in range(n):  # small-loop(the batch rows)
            if code == MEMBER_I64:
                out.append(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[unsafe_offset=r]))
            else:
                out.append(Int(_I32P(unsafe_from_address=a.address)[unsafe_offset=r]))
        return out^

    def flags(self, name: String) raises -> List[Bool]:
        ref a = self.arrays[self.at(name)]
        var n = _count(a.shape)
        var out = List[Bool](capacity=n)
        for r in range(n):  # small-loop(the batch rows)
            out.append(_U8P(unsafe_from_address=a.address)[unsafe_offset=r] != 0)
        return out^


def _parse_options(text: String, mut oo: CausalOptions) raises:
    """The options list (JSON: [greedy, seed, temperature, top_k, top_p, [eos...], pad])."""
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):  # small-loop(the options' bytes)
        raw.append(view[i])
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if doc.kind[root] != JSON_ARRAY or (json_count(doc, root) != 7 and json_count(doc, root) != 8):
        raise Error("generation: checkpoint options must be [greedy, seed, temperature, top_k, top_p, eos, pad], and a "
                    + "stream's rules eighth")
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
    oo.temperature = json_number_value(doc.text[json_item(doc, root, 2)])
    oo.top_k = json_number_int(doc, json_item(doc, root, 3))
    oo.top_p = json_number_value(doc.text[json_item(doc, root, 4)])
    var eos = json_item(doc, root, 5)
    if doc.kind[eos] == JSON_ARRAY:
        for k in range(json_count(doc, eos)):  # small-loop(the eos ids)
            oo.eos.append(json_number_int(doc, json_item(doc, eos, k)))
    oo.pad_given = True
    oo.pad = json_number_int(doc, json_item(doc, root, 6))
    if json_count(doc, root) == 8:
        var at = json_item(doc, root, 7)
        if doc.kind[at] != JSON_ARRAY or json_count(doc, at) != 11:
            raise Error("generation: a checkpoint's rules must be [penalty, n-gram size, shortest length, bad words, first id, "
                        + "last ids, typical, epsilon, eta, min_p, top_h]")
        oo.rules.penalty = json_number_value(doc.text[json_item(doc, at, 0)])
        oo.rules.ngram = json_number_int(doc, json_item(doc, at, 1))
        oo.rules.shortest = json_number_int(doc, json_item(doc, at, 2))
        var words = json_item(doc, at, 3)
        for k in range(json_count(doc, words)):  # small-loop(the bad words)
            oo.rules.words.append(_json_ids(doc, json_item(doc, words, k)))
        oo.rules.first = json_number_int(doc, json_item(doc, at, 4))
        oo.rules.last = _json_ids(doc, json_item(doc, at, 5))
        oo.rules.typical = json_number_value(doc.text[json_item(doc, at, 6)])
        oo.rules.epsilon = json_number_value(doc.text[json_item(doc, at, 7)])
        oo.rules.eta = json_number_value(doc.text[json_item(doc, at, 8)])
        oo.rules.min_p = json_number_value(doc.text[json_item(doc, at, 9)])
        oo.rules.top_h = json_number_value(doc.text[json_item(doc, at, 10)])


def _json_ids(doc: JsonDoc, node: Int) raises -> List[Int]:
    if doc.kind[node] != JSON_ARRAY:
        raise Error("generation: a checkpoint's ids must be a list")
    var out = List[Int](capacity=json_count(doc, node))
    for k in range(json_count(doc, node)):  # small-loop(one list of ids)
        out.append(json_number_int(doc, json_item(doc, node, k)))
    return out^


def causal_stream_resume(m: CausalCoreModel, var fields: List[CausalNamedArray], tokenizer: Int,
                         tokenizer_fingerprint: String) raises -> CausalCoreStream:
    """resume_generation(checkpoint, *, tokenizer=None) (`causal_lm_resume_binding` :4550-4675) from the PYTHON FORM
    (lane lm3c; module note THE CHECKPOINT): the schema, the sampling policy, the model fingerprint, the checksum (the
    one body, transformer/causal_checkpoint_hash.mojo), the tokenizer, then the stream rebuilt and every key checked,
    in the door's order and words."""
    var f = _CkFields(fields^)
    var schema = f.text(String("schema"))
    if schema != CAUSAL_CHECKPOINT_SCHEMA_V2:
        raise Error("generation: unsupported checkpoint schema '" + schema + "': this version resumes only '"
                    + CAUSAL_CHECKPOINT_SCHEMA_V2 + "' checkpoints (an earlier version's checkpoint was sampled by a"
                    + " sampler this version no longer has; generate again from its prompt)")
    if not f.has(String("sampling_policy")) or f.text(String("sampling_policy")) != CAUSAL_SAMPLING_POLICY_V2:
        var given = f.text(String("sampling_policy")) if f.has(String("sampling_policy")) else String("none")
        raise Error("generation: unsupported checkpoint sampling policy '" + given + "': this version samples with '"
                    + CAUSAL_SAMPLING_POLICY_V2 + "' only (generate again from the checkpoint's prompt)")
    var policy = String(CAUSAL_SAMPLING_POLICY_V2)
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
    s.produced = f.integer(String("produced"))
    if s.produced < 0 or s.produced > s.max_new:
        raise Error("generation: invalid checkpoint output position")
    if len(s.table) > 0 and s.produced > 0:
        # the ids the rules read: the new ones after the prompt's in the table
        var made = f.ints(String("generated"))
        if len(made) != b * s.produced:
            raise Error("generation: a checkpoint with generation rules must hold every new id")
        var at = Int(s.table[RULE_SEQUENCES])
        for r in range(b):  # driver-loop: over the batch rows (id words)
            for i in range(s.produced):  # small-loop(one row's new ids)
                var id = made[r * s.produced + i]
                if id < 0 or id >= m.v:
                    raise Error("generation: ids must be in [0, " + String(m.v) + "); invalid id in the checkpoint")
                s.table[at + r * Int(s.table[RULE_COLUMNS]) + l + i] = Int32(id)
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
            if (given.dtype & MEMBER_DTYPE_MASK) != MEMBER_F32 or not same_ints(given.shape, shapes[k]):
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
    """The Array typestr of a MEMBER dtype code (str(Array.dtype); its uint8 is "<u1", which the checkpoint's hash holds)."""
    return String("<u1") if (dtype & MEMBER_DTYPE_MASK) == MEMBER_U8 else member_dtype_npy(dtype)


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
    if oo.rules.read_by(oo.greedy):
        _rules_hash(w, oo.rules, f.ints(String("generated")) if f.has(String("generated")) else List[Int]())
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
                var v = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a.address)[unsafe_offset=0]) if code == MEMBER_I64 else Int(_I32P(unsafe_from_address=a.address)[unsafe_offset=0])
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


def causal_unloaded_repr(plan_text: String, weight_format: String) -> String:
    """`causal_core_repr` of a CausalLM made without its weights yet: what its plan (JSON text) states and its weight
    format; a field the plan does not hold is left out. Never raises."""
    var said = String("CausalLM(")
    try:
        var p = causal_plan_view(plan_text)
        var present = False
        var model_type = p.text_or_none("model_type", present)
        if present:
            said += "model_type='" + model_type + "', "
        var fields: List[String] = [String("n_layers"), String("d_model"), String("vocab_size")]
        var shown: List[String] = [String("layers="), String("d_model="), String("vocab=")]
        for i in range(3):  # small-loop(the plan's three sizes)
            if p.node(fields[i]) >= 0:
                said += shown[i] + String(p.int(fields[i])) + ", "
    except:
        pass  # (a plan that is no readable plan: the line says what was read)
    return said + "weight_format='" + weight_format + "', weights not loaded)"


def causal_state_unloaded_repr(batch: Int, capacity: Int) -> String:
    """`causal_state_repr` of a CausalLMState made by name whose layers have not come yet."""
    return ("CausalLMState(batch_size=" + String(batch) + ", max_tokens=" + String(capacity)
            + ", layers not loaded)")

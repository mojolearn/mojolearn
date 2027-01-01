# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HUGGING FACE MODEL FAMILY (72, LM_CAUSAL) AS A MEMBER (lane LM3, 2026-12-07; completed by lane lm3b the same
day; docs/plans/C_LIBRARY_NN_SURFACE.md 2.7, 3, 8, 10, 14 row LM3): every class of `mojolearn.models` as states of
the C library made by name (core/schema/lm_causal.json), with no Python object and no table a Python image publishes.

THE KINDS (NEW word 0, the schema's "fixed"; NEW word 1 tells a named constructor from the class):
  0 CausalLM            `CausalLM(plan, weights, *, weight_format, max_positions, device, numeric_profile, devices)`
                        (word 1 = 0: the plan a ModelPlan state; the weights arrive by `load_state_dict`, which the C
                        construction runs right after NEW ("construct_with"), as NN3's blocks take theirs) and
                        `CausalLM.load(path, ...)` (word 1 = 1: config.json planned, the checkpoint read):
                        transformer/causal_lm_core.mojo. `devices` (one device index per layer, lane w540-p4,
                        NO_DUPLICATES P4) places the model's layers on those devices (`_parallel_place`); it replaced
                        the class the retired layer-placed causal LM class (kind 9, lane P1c2, whose `layer_devices` it is)
  1 CausalLMState       made by CausalLM.allocate_state; its direct constructor holds Python block state objects and is
                        refused in words naming allocate_state
  2 GenerationStream    made by CausalLM.stream / stream_text / resume_generation
  3 Checkpoint          `Checkpoint.open(path)` (C56; its path a C58 "read" path) (transformer/safetensors_core.mojo)
  4 SafetensorsFile     `SafetensorsFile(path)`
  5 models.Tokenizer    `Tokenizer.from_pretrained(path, *, device)` (word 1 = 1) (transformer/hf_tokenizer_core.mojo);
                        the direct constructor over byte strings is refused in words (a list of byte strings holding the
                        NUL byte has no C value: lane LM1's rule for TrainedBpeVocabulary)
  6 HFConfig            `HFConfig(data, path=None)` and `HFConfig.from_json(path)` (word 1 = 1)
  7 ModelPlan           `ModelPlan(**fields)`: a spec value built from its named fields (docs/plans/C_LIBRARY_NN_SURFACE.md
                        4.3), the nested ones (block_options, block_kwargs, layer_map, config, family) as JSON text
  8 TensorInfo          `TensorInfo(name, dtype, shape, begin, end, file)`, or minted by a reader's `info(name)`

THE METHODS (grammar C59: op PREDICT with `admit`, `call.block` the query, `call.values` the finals in the Python
signature's order; the array block of C54 for ids, weights and checkpoints; "data" outputs appended to the caller's
result sink, an "int" output written to dst 0, a "state" output minted in this store and handed back as
`call.out_state` / `call.out_state_kind`):
  Checkpoint / SafetensorsFile   0 names  1 info(name)  2 contains(name)  3 read(name, *, bf16)  4 close
  HFConfig                       0 get(key, default)  1 getitem(key)  2 contains(key)  3 keys  4 to_dict
  CausalLM                       0 forward(ids, state=None)  1 step(ids, state)  2 allocate_state(batch_size, max_tokens)
                                 3 reset_state(state)  4 generate(ids, max_new_tokens, ...)  5 stream(ids, ...)
                                 6 generate_text(text, max_new_tokens, *, tokenizer, ...)  7 stream_text(...)
                                 8 resume_generation(checkpoint, *, tokenizer=None)  9 state_dict  10 parameters
                                 11 named_parameters  12 load_state_dict(state_dict)  13 vendor_used
                                 14 numeric_mode_used  15 check(ids, *, method=None)  16 blocks(index)  17 to_text
  CausalLMState                  0 load_layers  1 layer_state(index)  2 set_layer_state(index, ...)  3 to_text
  GenerationStream               0 read(max_tokens=1)  1 info  2 state_dict
  Tokenizer                      0 encode(text, *, add_special_tokens, split_special_tokens)  1 encode_bytes(data, *,
                                 split_special_tokens)  2 decode(ids, skip_special_tokens, errors)  3 decode_bytes(ids)
                                 4 pretokenize(data)  5 encode_batch(texts, *, add_special_tokens,
                                 split_special_tokens)  6 decode_batch(batch, skip_special_tokens, errors)  7 to_text
  ModelPlan                      0 layer_weights(i)  1 checkpoint_names
THE ATTRIBUTES (EXPORT blocks MEMBER_BLOCK_FAMILY + k, per kind: the module's `_export`).

ONE BODY: every decision is the core's (transformer/causal_lm_core.mojo, hf_tokenizer_core.mojo, safetensors_core.mojo,
checkpoint_plan.mojo, hf_config_plan.mojo, core/native_json_value.mojo); this file is the member's store and dispatch.

SECOND BINARY: compiled into the C library only. Its store is a process slot by name, `MojolearnLmCausalMemberStoreV9`
(a handle of another library's store is refused by its generation check). Its heap records (a model, a state, a
stream, a tokenizer) belong to the library that made them: a model's GPU block sessions and a tokenizer's device tables
are its column's, freed with the state. A stream or a state names its model by its store handle and HOLDS it (lane
lm3c; the schema's `"holds": "self"` on allocate_state / stream / stream_text / resume_generation, and a constructed
CausalLMState's `owner` "keep"): the C state table defers the model's free until its last state or stream is freed
(C_LIBRARY_NN_SURFACE.md 3.3), so this member's FREE of a model never runs under a live stream; the owner check stays
as the guard of a handle from another store (never a stale read).

Cost (AGENTS.md "Care"): every call locks the store once to find its slot (once per call); a decode read pays nothing
per token here (transformer/causal_lm_core.mojo `causal_core_read`); a reader call is one tensor read; a config call
one JSON parse. Nothing per element but the copies of a result into its RESULT field (once per call). Serial by nature:
one call, one state.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import unsafe_memcpy
from std.sys.info import size_of
from core.abi.abi_core import MEMBER_GIL_FREE
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_OP_OUTPUTS, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
    MEMBER_OP_IMPORT,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_DTYPE_MASK, member_dtype_bytes,
)
from core.abi.abi_archive import MEMBER_IMPORT_SET
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ESTIMATOR, SCHEMA_DTYPE_TEXT, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_DICT,
    SCHEMA_VALUE_ARRAY,
)
from core.member_schema_text import schema_float_repr, schema_parse_float
from core.member_state_entry import member_state_at
from tokenizer.tokenizer_text import utf8_decode_into, utf8_policy_code
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_rule import MEMBER_ROUTE_CPU_FORWARD_TEXT  # lane dev-cpu-audit: CausalLM(device='cpu') forwarded
from parallel.parallel_causal_native_run import causal_route_plan, causal_layer_map_admit
from mamba.nn_block_member import NNB_TRANSFORMER
from core.member_used import member_used_mode_name, member_used_vendor_name
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_TRUE, JSON_STRING, JSON_NUMBER, JSON_OBJECT, JSON_ARRAY, json_parse, json_member,
    json_count, json_item, json_write, json_escape_into, json_add_object, json_add_array, json_add_string,
    json_add_int, json_add_bool, json_add_null, json_add_number, json_push, json_put, json_number_int,
)
from core.result_store import ResultArray
from core.shared_slot import shared_slot_lock, shared_slot_unlock
from core.member_store import MemberStore
from std.os.path import isdir, isfile, getsize
from transformer.hf_config_plan import hf_plan_for, causal_layer_weights
from transformer.causal_generation_core import (
    CausalGeneration, causal_generation_of, generation_top_h, generation_word_lists,
)
from transformer.generation_beams import BEAM_EARLY_NEVER, BEAM_EARLY_NO, BEAM_EARLY_YES, BeamPaths
from core.member_param_tree import tree_json_text
from std.math import isfinite
from core.py_str_repr import py_str_repr
from core.text_utf8 import text_of_file  # the text rule: config.json is checked once where it enters
from transformer.safetensors_core import (
    StInfo, StFile, StTensor, StCheckpoint, st_file_open, st_file_read, st_read_info, st_checkpoint_open,
    st_checkpoint_direct, st_checkpoint_index, st_checkpoint_info, st_checkpoint_read, st_checkpoint_close,
)
from transformer.causal_route_core import CAUSAL_CORE_ROUTE_PLACED, CAUSAL_CORE_ROUTE_RESIDENT
from transformer.causal_lm_core import (
    CausalCoreModel, CausalCoreState, CausalCoreStream, CausalOptions, CausalTensor, CausalNamed, CausalPlanView,
    CausalNamedArray, causal_core_state_from_named,
    causal_plan_view, causal_plan_layer_map, causal_plan_checkpoint_names, causal_core_build, causal_core_load,
    causal_core_close, causal_core_allocate, causal_core_reset, causal_core_ids, causal_core_forward,
    causal_core_read, causal_core_read_ids, causal_core_generate, causal_stream_new, causal_stream_info_json,
    causal_core_digest, causal_core_state_dict, causal_stream_snapshot, causal_stream_resume, causal_text_chunk,
    causal_text_ids, causal_core_place, causal_core_repr, causal_state_repr,
    causal_unloaded_repr, causal_state_unloaded_repr,
)
# lane nn-gaps2 (checks-c row 449): a decode state's layer counters and arithmetic profile, read and set
from transformer.causal_lm_core import causal_state_layer_counters, causal_state_layer_profile, causal_state_layer_set
from transformer.causal_lm_core import causal_core_attention_maps, causal_core_warped_scores
from transformer.causal_lm_core import (
    causal_core_search, causal_core_search_logits, causal_core_search_maps, causal_core_search_scores,
)
from transformer.hf_tokenizer_core import (
    HfTokenizer, hf_tok_release, hf_tok_from_pretrained, hf_tok_encode, hf_tok_decode, hf_tok_decode_bytes,
    hf_tok_pretokenize, hf_tok_fingerprint, HfTokSettings, hf_tok_from_tokens, hf_tok_merge_pairs,
    hf_tok_encode_batch, hf_tok_decode_batch, hf_tok_without_special, hf_tok_repr,
)
from tokenizer.encoding import string_bytes
from transformer.numeric_profile_spec import np_spec_from_value, np_spec_is_dict, NP_FAMILY_TRANSFORMER
# lane old-python-core r2 F9: the construction's NumericProfileSpeedWarning (the old _numeric_profile.py:258)
from core.numeric_profile_table import np_speed_notices
from core.numeric_profile_table import np_canonical  # lane gaps-core: load refuses the profile before the path
from core.abi.abi_core import MEMBER_BLOCK_NOTICES
from core.member_notices import MEMBER_NOTICE_NUMERIC_SPEED, MEMBER_NOTICE_WORDS
from mamba.nn_block_member import _mint as nn_block_mint
# lane w776: a model and a decode state handed whole to a save and taken back from it
from core.abi.abi_core import MEMBER_IMPORT_DONE
from core.member_walk import walk_row_f32, walk_take_f32, walk_take_i64
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, MEMBER_NEW_BLANK, saved_part, saved_row_i64, saved_row_u8,
    saved_texts, saved_take_texts, saved_damaged, saved_part_refused,
)
from mamba.nn_block_member import (
    nn_state_words, nn_state_from_words, nn_state_pieces_whole, NNB_STATE, NNB_STATE_WORDS,
)
from transformer.causal_lm_core import causal_state_array_names, causal_state_piece_shapes
from tokenizer.impl.unicode_class import UNICODE_VERSION_PINNED
from core.sha256 import Sha256, sha256_hex_text  # rt4r2-rest: `_content_sha256`
from core.host_parallel import host_parallelize  # audit2-neural: a Checkpoint's shards hashed across the cores

comptime LM_CAUSAL_KIND_CAUSAL_LM = 0
comptime LM_CAUSAL_KIND_STATE = 1
comptime LM_CAUSAL_KIND_STREAM = 2
comptime LM_CAUSAL_KIND_CHECKPOINT = 3
comptime LM_CAUSAL_KIND_SAFETENSORS = 4
comptime LM_CAUSAL_KIND_TOKENIZER = 5
comptime LM_CAUSAL_KIND_HFCONFIG = 6
comptime LM_CAUSAL_KIND_PLAN = 7
comptime LM_CAUSAL_KIND_TENSOR_INFO = 8
# 9 is retired (lane w540-p4, NO_DUPLICATES P4): it was the retired layer-placed causal LM class, now CausalLM's `devices` (kind 0)
# TOMBSTONE: ParallelCausalLM (NO_DUPLICATES P4: merged into CausalLM(devices=)) deleted 2026-12-20 by lane/w540-p4@2e19b39666; code recoverable at d0395fab68.
# Restore: git apply ~/mojolearn-evidence/w540-p4/PARALLEL_HOLDERS_AND_BYTE_TRAINER.patch onto lane/w540-p4@2e19b39666 (the orchestrator moves it to the patch store); record in docs/TOMBSTONES.md.

#: the reader methods (Checkpoint and SafetensorsFile: the same queries)
comptime LM_Q_NAMES = 0
comptime LM_Q_INFO = 1
comptime LM_Q_CONTAINS = 2
comptime LM_Q_READ = 3
comptime LM_Q_CLOSE = 4
#: HFConfig's methods
comptime LM_Q_GET = 0
comptime LM_Q_GETITEM = 1
comptime LM_Q_HAS = 2
comptime LM_Q_KEYS = 3
comptime LM_Q_TO_DICT = 4
#: CausalLM's methods
comptime LM_M_FORWARD = 0
comptime LM_M_STEP = 1
comptime LM_M_ALLOCATE = 2
comptime LM_M_RESET = 3
comptime LM_M_GENERATE = 4
comptime LM_M_STREAM = 5
comptime LM_M_GENERATE_TEXT = 6
comptime LM_M_STREAM_TEXT = 7
comptime LM_M_RESUME = 8
comptime LM_M_STATE_DICT = 9
comptime LM_M_PARAMETERS = 10
comptime LM_M_NAMED_PARAMETERS = 11
comptime LM_M_LOAD_STATE_DICT = 12
comptime LM_M_VENDOR = 13
comptime LM_M_MODE = 14
comptime LM_M_CHECK = 15
#: CausalLMState's construction method (construct_with; lane lm3c)
comptime LM_ST_LOAD_LAYERS = 0
#: CausalLMState's layer reader and setter (lane nn-gaps2, checks-c row 449: the old layer objects' attributes)
comptime LM_ST_LAYER_STATE = 1
comptime LM_ST_SET_LAYER_STATE = 2
comptime LM_ST_TO_TEXT = 3
#: CausalLM's added C forms (lane lm3c): `blocks` (one layer's block as an NN_BLOCK state)
comptime LM_M_BLOCKS = 16
comptime LM_M_TO_TEXT = 17
#: GenerationStream's methods
comptime LM_S_READ = 0
comptime LM_S_INFO = 1
comptime LM_S_STATE_DICT = 2
#: models.Tokenizer's methods
comptime LM_T_ENCODE = 0
comptime LM_T_ENCODE_BYTES = 1
comptime LM_T_DECODE = 2
comptime LM_T_DECODE_BYTES = 3
comptime LM_T_PRETOKENIZE = 4
comptime LM_T_ENCODE_BATCH = 5
comptime LM_T_DECODE_BATCH = 6
comptime LM_T_TO_TEXT = 7
#: ModelPlan's methods
comptime LM_P_LAYER_WEIGHTS = 0
comptime LM_P_CHECKPOINT_NAMES = 1

#: the EXPORT blocks of the readers and records (MEMBER_BLOCK_FAMILY + k; see `_export` for the others)
comptime LM_B_NAME = 0       # TensorInfo name / HFConfig model_type / SafetensorsFile path / Checkpoint root (TEXT)
comptime LM_B_DTYPE = 1      # TensorInfo dtype / HFConfig path (TEXT)
comptime LM_B_FILE = 2       # TensorInfo file (TEXT)
comptime LM_B_SHAPE = 3      # TensorInfo shape (I64 vector)
comptime LM_B_BEGIN = 4      # TensorInfo begin (I64 scalar)
comptime LM_B_END = 5        # TensorInfo end
comptime LM_B_NBYTES = 6     # TensorInfo nbytes
comptime LM_B_SIZE = 7       # TensorInfo size
comptime LM_BLOCK_COUNT = 24

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT
comptime _CHUNK = 64
comptime _INDEX_SPAN = 4294967296
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _ModelPtr = MutPointer[CausalCoreModel, MutUntrackedOrigin]
comptime _StatePtr = MutPointer[CausalCoreState, MutUntrackedOrigin]
comptime _StreamPtr = MutPointer[CausalCoreStream, MutUntrackedOrigin]
comptime _TokPtr = MutPointer[HfTokenizer, MutUntrackedOrigin]
#: an HFConfig's / a ModelPlan's document, parsed once at NEW and kept (audit-lm: every get / has / keys / attribute
#: read parsed the whole JSON text again; the Python object held its dict)
comptime _DocPtr = MutPointer[CausalPlanView, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
#: The C ABI's family number of LM_CAUSAL (core/member_families.mojo MEMBER_FAMILY_LM_CAUSAL, WIRING).
comptime _FAMILY = 72


def lm_causal_kind_name(kind: Int) -> String:
    """The Python class name of a kind (the refusal words' class)."""
    if kind == LM_CAUSAL_KIND_CAUSAL_LM:
        return String("CausalLM")
    if kind == LM_CAUSAL_KIND_STATE:
        return String("CausalLMState")
    if kind == LM_CAUSAL_KIND_STREAM:
        return String("GenerationStream")
    if kind == LM_CAUSAL_KIND_CHECKPOINT:
        return String("Checkpoint")
    if kind == LM_CAUSAL_KIND_SAFETENSORS:
        return String("SafetensorsFile")
    if kind == LM_CAUSAL_KIND_TOKENIZER:
        return String("Tokenizer")
    if kind == LM_CAUSAL_KIND_HFCONFIG:
        return String("HFConfig")
    if kind == LM_CAUSAL_KIND_PLAN:
        return String("ModelPlan")
    if kind == LM_CAUSAL_KIND_TENSOR_INFO:
        return String("TensorInfo")
    return String("models kind ") + String(kind)


# ---------------------------------------------------------------- the state store


struct LmCausalSlot(Copyable, Movable, Defaultable):
    """One state: its kind and whichever of the records it holds (empty for the others: an empty List or String
    allocates nothing). `heap` addresses a kind's heap record (a model, a decode state, a stream, a tokenizer: 0 for
    the others); `owner` the model's store handle a state or a stream belongs to (0: none). `view_*` hold an EXPORT
    view's words (kept until the next call). The store's words (generation, live) are the cell's
    (core/member_store.mojo, lane dedup-core 2026-12-10)."""
    var kind: Int
    var path: String
    var file: StFile
    var checkpoint: StCheckpoint
    var info: StInfo
    var has_info: Bool
    var config_text: String
    var config_path: String
    var has_config_path: Bool
    var heap: Int
    # a CausalLM made by name waits for its weights (`construct_with` load_state_dict): its options, kept until then
    var pending_format: String
    var pending_positions: Int
    var pending_positions_given: Bool
    var pending_device: String
    var pending_profile: String
    var pending_profile_given: Bool
    var pending_mask: Int                 # a per-part dict's parts mask (-1: a preset name; lane lm3c)
    # CausalLMState made by name (lane lm3c): its batch and capacity until `load_layers` (construct_with) fills it
    var pending_batch: Int
    var pending_capacity: Int
    var owner_handle: Int                 # the model's store handle a constructed state names (0: none)
    var view_bytes: List[UInt8]
    var view_ints: List[Int64]
    var view_floats: List[Float64]
    # a CausalLM with `devices` (lane w540-p4; was lane P1c2's the retired layer-placed causal LM class, NEW kind 9): one owner device per layer
    var layer_devices: List[Int]
    var parallel: Bool
    # lane old-python-core r2 F9: the speed warnings this model's construction raised (core/numeric_profile_table.mojo
    # `np_speed_notices` words), handed out once by the MEMBER_BLOCK_NOTICES export after the construction and cleared
    var speed_notices: List[Int]
    # rt4r2-rest (2026-12-08): a Checkpoint's / SafetensorsFile's `_content_sha256` (the 64 hex digits), made at its
    # first export and kept (`_content_sha256`); "" until then
    var content_sha: String
    # lane w776 (the saved parts): a model's tensors gathered for one save, or taken from one until the last has come; with
    # them the texts and the words of the parts before them
    var saved: List[CausalNamed]
    var saved_texts: List[String]
    var saved_words: List[Int64]
    var generation: CausalGeneration  # a loaded CausalLM's own defaults (lane w1054); load_state_dict keeps them

    def __init__(out self):
        self.kind = -1
        self.path = String()
        self.file = StFile()
        self.checkpoint = StCheckpoint()
        self.info = StInfo()
        self.has_info = False
        self.config_text = String()
        self.config_path = String()
        self.has_config_path = False
        self.heap = 0
        self.pending_format = String("float32")
        self.pending_positions = 0
        self.pending_positions_given = False
        self.pending_device = String()
        self.pending_profile = String()
        self.pending_profile_given = False
        self.pending_mask = -1
        self.pending_batch = 0
        self.pending_capacity = 0
        self.owner_handle = 0
        self.view_bytes = List[UInt8]()
        self.view_ints = List[Int64]()
        self.view_floats = List[Float64]()
        self.layer_devices = List[Int]()
        self.parallel = False
        self.speed_notices = List[Int]()
        self.content_sha = String()
        self.saved = List[CausalNamed]()
        self.saved_texts = List[String]()
        self.saved_words = List[Int64]()
        self.generation = CausalGeneration()


# THE STORE (lane dedup-core, 2026-12-10, the neural pilot of the one member state store): core/member_store.mojo, the
# process this file carried as LmCausalStore / _slot_address / _mint / _lookup / _release_slot (same lock, same handle
# words with this store's 64-cell chunks and 2^32 span, same refusals; the release already swapped the state out and
# freed its heap record after the unlock, which is now the store's rule). name and version change together (lane
# concurrency, THE RULE); V4 rt4r2-rest: content_sha; V5 (lane dedup-core): the store became
# MemberStoreTable[LmCausalSlot] (generation / live moved from the slot to the store's cell).
# V6 / 6 (lane w776): LmCausalSlot.saved, saved_texts, saved_words. V7 / 7 (audit w981a): the model record a slot points at
# holds its tables (CausalCoreModel.prim, sessions; NNBlockSlot.entries). V8 / 8 (lane w1054): LmCausalSlot.generation.
comptime _STORE = MemberStore[LmCausalSlot, "MojolearnLmCausalMemberStoreV9", 9, "LM_CAUSAL", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[LmCausalSlot, MutUntrackedOrigin]


def _mint(var slot_in: LmCausalSlot) raises -> Int:
    return _STORE.mint(slot_in^)


def _free_heap(mut slot: LmCausalSlot):
    """A slot's heap record released (its free; best effort: nothing can be reported from a free)."""
    if slot.heap == 0:
        return
    if slot.kind == LM_CAUSAL_KIND_CAUSAL_LM:
        var p = _ModelPtr(unsafe_from_address=slot.heap)
        causal_core_close(p[])
        p.unsafe_deinit_pointee()
        p.unsafe_free()
    elif slot.kind == LM_CAUSAL_KIND_STATE:
        var p = _StatePtr(unsafe_from_address=slot.heap)
        p.unsafe_deinit_pointee()
        p.unsafe_free()
    elif slot.kind == LM_CAUSAL_KIND_STREAM:
        var p = _StreamPtr(unsafe_from_address=slot.heap)
        p.unsafe_deinit_pointee()
        p.unsafe_free()
    elif slot.kind == LM_CAUSAL_KIND_TOKENIZER:
        var p = _TokPtr(unsafe_from_address=slot.heap)
        hf_tok_release(p[])
        p.unsafe_deinit_pointee()
        p.unsafe_free()
    elif slot.kind == LM_CAUSAL_KIND_HFCONFIG or slot.kind == LM_CAUSAL_KIND_PLAN:
        var p = _DocPtr(unsafe_from_address=slot.heap)
        p.unsafe_deinit_pointee()
        p.unsafe_free()
    slot.heap = 0


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The state address of a live handle; a released, foreign or made-up handle is refused (never a stale read).
    `release`: the state is swapped out under the store's lock (core/member_store.mojo `release`) and its heap record
    (GPU sessions, the decode program, a tokenizer's handles) freed AFTER the unlock (lane concurrency; was: `_free_heap`
    inside the store's spin lock, so every other LM state's call spun through a device free); answers 0."""
    if release:
        var old = _STORE.release(handle)
        _free_heap(old)
        return 0
    return _STORE.lookup(handle)


def _kind_slot(handle: Int, kind: Int, what: String) raises -> _SlotPtr:
    """A live slot of `kind` (a model a state names, a tokenizer a call names)."""
    var slot = _SlotPtr(unsafe_from_address=_lookup(handle, False))
    if slot[].kind != kind:
        raise Error("TypeError: " + what + " must be a " + lm_causal_kind_name(kind) + " (got a "
                    + lm_causal_kind_name(slot[].kind) + ")")
    return slot


# ---------------------------------------------------------------- the call's values (grammar C59) and arrays (C54)


struct LmCall(Movable):
    """The C59 delivery of one call, read once (the only place this member reads the appended MemberCall words
    `values` / `value_count` / `result_sink` / `dsts` / `dst_count` and the C54 array block `arrays` / `array_count` /
    `array_ranks` / `array_shapes` / `array_dtypes`: NN1's wiring names them; one edit here if a name differs).
    `finals[i]` is the i-th param's given-or-default value, in the schema's (Python's) order."""
    var values: Int
    var count: Int
    var sink: Int
    var dsts: Int
    var dst_count: Int
    var arrays: Int
    var array_count: Int
    var array_ranks: Int
    var array_shapes: Int
    var array_dtypes: Int
    var array_keys: Int        # lane lm3c: the caller's names of a `"named": true` block (A2; 0 none)

    def __init__(out self, call: _CallPtr):
        self.values = call[].values
        self.count = call[].value_count
        self.sink = call[].result_sink
        self.dsts = call[].dsts
        self.dst_count = call[].dst_count
        self.arrays = call[].arrays
        self.array_count = call[].array_count
        self.array_ranks = call[].array_ranks
        self.array_shapes = call[].array_shapes
        self.array_dtypes = call[].array_dtypes
        self.array_keys = call[].array_keys

    def array_key(self, i: Int) raises -> String:
        """Array i's caller name (a NUL-ended UTF-8 C string; once per array, once per construction)."""
        if self.array_keys == 0 or i >= self.array_count:
            raise Error("TypeError: this method takes named arrays (its dict's keys): the call gave no names")
        var at = _IntP(unsafe_from_address=self.array_keys)[unsafe_offset=i]
        if at == 0:
            raise Error("TypeError: this method takes named arrays (its dict's keys): an array has no name")
        var p = _U8P(unsafe_from_address=at)
        var raw = List[UInt8]()
        var k = 0
        while p[unsafe_offset=k] != 0:  # small-loop(one name's bytes)
            raw.append(p[unsafe_offset=k])
            k += 1
        return String(StringSlice(unsafe_from_utf8=Span(raw)))

    def at(self, i: Int) raises -> SchemaValue:
        if i < 0 or i >= self.count or self.values == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an LM_CAUSAL method reads value " + String(i) + " of " + String(self.count))
        var p = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=self.values + i * size_of[SchemaValue]())
        return p[].copy()

    def borrow(self, i: Int) raises -> MutPointer[SchemaValue, MutUntrackedOrigin]:
        """The i-th final in place (no copy): for the large values (a vocabulary's tokens, its merges) that `at`
        would duplicate whole (audit-lm). Valid for the call."""
        if i < 0 or i >= self.count or self.values == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an LM_CAUSAL method reads value " + String(i) + " of " + String(self.count))
        return MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=self.values + i * size_of[SchemaValue]())

    def given(self, i: Int) -> Bool:
        """The i-th final is not None (and exists)."""
        if i < 0 or i >= self.count or self.values == 0:
            return False
        var p = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=self.values + i * size_of[SchemaValue]())
        return p[].kind != SCHEMA_VALUE_NONE

    def text(self, i: Int, what: String) raises -> String:
        var p = self.borrow(i)  # read in place: one copy of the text, not of the whole value and then a field move
        if p[].kind != SCHEMA_VALUE_TEXT:
            if p[].kind == _VALUE_TREE and len(p[].exact) == 2 and (Int(p[].exact[0]) & 255) == SCHEMA_VALUE_TEXT:
                raise Error("ValueError: " + what + " holds a NUL character")
            raise Error("TypeError: model metadata requires an exact string (" + what + ")")
        return p[].text.copy()

    def text_or_none(self, i: Int, what: String) raises -> String:
        """A TEXT value, or "" for None (or a final the schema did not deliver)."""
        if not self.given(i):
            return String()
        return self.text(i, what)

    def int(self, i: Int, message: String) raises -> Int:
        var v = self.at(i)
        if v.kind == SCHEMA_VALUE_INT:
            return Int(v.integer)
        if v.kind == SCHEMA_VALUE_FLOAT and v.number == Float64(Int(v.number)):
            return Int(v.number)
        raise Error("TypeError: " + message)

    def number(self, i: Int, message: String) raises -> Float64:
        var v = self.at(i)
        if v.kind == SCHEMA_VALUE_INT or v.kind == SCHEMA_VALUE_FLOAT:
            return v.number
        raise Error("TypeError: " + message)

    def boolean(self, i: Int, message: String) raises -> Bool:
        var v = self.at(i)
        if v.kind != SCHEMA_VALUE_BOOL:
            raise Error(message)
        return v.integer != 0

    def state_of(self, i: Int, kind: Int, what: String) raises -> _SlotPtr:
        """An ESTIMATOR value (a state of this family) as its slot here: the C handle resolved once through the state
        table to this store's handle (core/member_state_table.mojo), then this store's generation check."""
        var v = self.at(i)
        if v.kind != SCHEMA_VALUE_ESTIMATOR or len(v.handles) == 0:
            raise Error("TypeError: " + what + " must be a " + lm_causal_kind_name(kind))
        var entry = member_state_at(_FAMILY, Int(v.handles[0]))
        return _kind_slot(entry[].state, kind, what)

    def put(self, var field: ResultArray) raises:
        """A C55 "data" output appended to the caller's result sink."""
        if self.sink == 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an LM_CAUSAL method answers in a RESULT; the call kept none")
        var sink = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=self.sink)
        sink[].append(field^)

    def put_int(self, k: Int, value: Int) raises:
        """A C55 "int" output: one int64 into dst `k` (NULL: not written)."""
        if k < 0 or k >= self.dst_count or self.dsts == 0:  # (k < 0 would read the word before the dst block)
            return
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=self.dsts + k * size_of[Int]())[]
        if at != 0:
            MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[] = Int64(value)

    # ---- the C54 array block: the caller's words, borrowed for the call

    def array_given(self, i: Int) -> Bool:
        return i < self.array_count and self.arrays != 0 and _IntP(unsafe_from_address=self.arrays)[unsafe_offset=i] != 0

    def array_view(self, i: Int, what: String) raises -> MemberMatrix:
        """Array i as a host view: rows the first extent, cols the product of the others (a rank-0 array 1 x 1, a
        rank-1 array 1 x n), its dtype word."""
        if not self.array_given(i):
            raise Error("TypeError: " + what + " is required")
        var rank = Int(_I64P(unsafe_from_address=self.array_ranks)[unsafe_offset=i]) if self.array_ranks != 0 else 0
        var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=self.array_shapes)[unsafe_offset=i] if rank > 0 else 0)
        var rows = 1
        var cols = 1
        if rank == 1:
            cols = Int(extents[unsafe_offset=0])
        elif rank >= 2:
            rows = Int(extents[unsafe_offset=0])
            for a in range(1, rank):  # small-loop(the array's axes: at most eight)
                cols *= Int(extents[unsafe_offset=a])
        var dtype = Int(_I64P(unsafe_from_address=self.array_dtypes)[unsafe_offset=i]) if self.array_dtypes != 0 else MEMBER_F32
        var m = MemberMatrix(_IntP(unsafe_from_address=self.arrays)[unsafe_offset=i], rows, cols, dtype)
        return m

    def array_shape(self, i: Int) -> List[Int]:
        var out = List[Int]()
        if not self.array_given(i) or self.array_ranks == 0:
            return out^
        var rank = Int(_I64P(unsafe_from_address=self.array_ranks)[unsafe_offset=i])
        if rank <= 0 or self.array_shapes == 0:
            return out^
        var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=self.array_shapes)[unsafe_offset=i])
        for a in range(rank):  # small-loop(the array's axes: at most eight)
            out.append(Int(extents[unsafe_offset=a]))
        return out^


def _bytes(s: String) -> List[UInt8]:
    var view = s.as_bytes()
    var n = len(view)
    var out = List[UInt8](unsafe_uninit_length=max(n, 1))
    if n > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=view.unsafe_ptr(), count=n)
    out.resize(n, UInt8(0))
    return out^


def _json_field(var name: String, var bytes: List[UInt8]) -> ResultArray:
    """A JSON document (or UTF-8 text) as a U8 RESULT field (the schema's "text": "json" / "utf8")."""
    var n = len(bytes)
    return ResultArray(name^, MEMBER_U8, 1, n, 0, bytes^)


def _text_list_field(var name: String, names: List[String]) -> ResultArray:
    """A list of str as one TEXT RESULT field: the values NUL-ended, back to back (core/result_store.mojo)."""
    var data = List[UInt8]()
    for ref s in names:  # small-loop(the names of one file or document)
        var view = s.as_bytes()
        for i in range(len(view)):  # small-loop(the bytes of one name)
            data.append(view[i])
        data.append(UInt8(0))
    return ResultArray(name^, SCHEMA_DTYPE_TEXT, 1, len(names), 0, data^)


def _words_field(var name: String, dtype: Int, var shape: List[Int], address: Int, nbytes: Int) -> ResultArray:
    """A typed array as a RESULT field of its shape (one copy of its bytes, once per call)."""
    var data = List[UInt8](unsafe_uninit_length=max(nbytes, 1))
    if nbytes > 0:
        unsafe_memcpy(dest=data.unsafe_ptr(), src=_U8P(unsafe_from_address=address), count=nbytes)
    data.resize(nbytes, UInt8(0))
    return _owned_field(name^, dtype, shape^, data^)


def _i64_field(var name: String, values: List[Int]) -> ResultArray:
    """A 1-D list of ints as an int64 RESULT field, written once straight into the field's bytes (the old code built
    an Int64 list and copied it into the field: two passes and two allocations per call)."""
    var n = len(values)
    var data = List[UInt8](unsafe_uninit_length=max(8 * n, 8))
    var p = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(n):  # small-loop(the ids of one call: PACK)
        p[unsafe_offset=k] = Int64(values[k])
    data.resize(8 * n, UInt8(0))
    var shape: List[Int] = [n]
    return _owned_field(name^, MEMBER_I64, shape^, data^)


def _owned_field(var name: String, dtype: Int, var shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """A typed array whose bytes the caller already wrote into `data`: the bytes MOVE into the RESULT field (no copy).
    CARE (audit-lm): forward / step write their logits straight into these bytes; the old code wrote a Float32 list
    and copied all b*l*V words into the field once more per call (per token for a C caller's step loop)."""
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank > 1:
        cols = 1
        for k in range(1, rank):  # small-loop(the field's dimensions)
            cols *= shape[k]
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape^
    return field^


def _tensor_field(var t: StTensor) -> ResultArray:
    """A read tensor as the RESULT field `tensor`: its dtype, rank and extents (rows the first, cols the product of the
    others: the store's flat view; every extent kept for rank above 2)."""
    var rank = len(t.shape)
    var rows = t.shape[0] if rank > 0 else 1
    var cols = 0
    if rank > 1:
        cols = 1
        for k in range(1, rank):  # small-loop(the tensor's dimensions)
            cols *= t.shape[k]
    # the bytes leave the tensor by swap (AGENTS.md part 6: an owned field leaves its aggregate by swap, never `^`)
    var data = List[UInt8]()
    swap(data, t.data)
    var field = ResultArray(String("tensor"), t.dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = t.shape.copy()
    return field^


# ---------------------------------------------------------------- JSON of a value (HFConfig.get's default)


def _value_json(v: SchemaValue) raises -> List[UInt8]:
    """json.dumps of the default a C caller gave (a scalar, a text, None or a list of numbers)."""
    var out = List[UInt8]()
    if v.kind == SCHEMA_VALUE_NONE:
        return _bytes(String("null"))
    if v.kind == SCHEMA_VALUE_BOOL:
        return _bytes(String("true") if v.integer != 0 else String("false"))
    if v.kind == SCHEMA_VALUE_INT:
        return _bytes(String(Int(v.integer)))
    if v.kind == SCHEMA_VALUE_FLOAT:
        return _bytes(schema_float_repr(v.number))
    if v.kind == SCHEMA_VALUE_TEXT:
        json_escape_into(out, v.text)  # the quotes are its own
        return out^
    if v.kind == SCHEMA_VALUE_NUMBERS:
        var s = String("[")
        for k in range(len(v.numbers)):  # small-loop(the elements of one default)
            if k > 0:
                s += ", "
            s += schema_float_repr(v.numbers[k])
        s += "]"
        return _bytes(s)
    raise Error("TypeError: HFConfig.get: a default of this kind has no JSON form through the C API")


# ---------------------------------------------------------------- NEW


def _strip(path: String) -> String:
    # the end past the trailing slashes found first, then ONE slice (no string rebuilt per slash)
    var end = path.byte_length()
    var bytes = path.as_bytes()
    while end > 1 and bytes[end - 1] == UInt8(ord("/")):  # small-loop(the trailing slashes of one path)
        end -= 1
    return String(path[byte=0:end])


def _read_text(path: String) raises -> String:
    var data = List[UInt8]()
    with open(path, "r") as fh:
        data = fh.read_bytes()
    # checked as text once, here (core/text_utf8.mojo `text_of_file`): the model keeps config.json's text and answers it
    return text_of_file(data, path, "the configuration file")


def _config_doc(text: String, mut doc: JsonDoc) raises -> Int:
    """The configuration's document (the door's `model_dict` admission: an object)."""
    var raw = _bytes(text)
    var root = -1
    try:
        root = json_parse(doc, raw)
    except error:
        raise Error("ValueError: HFConfig: the config is not JSON text (" + String(error) + ")")
    if doc.kind[root] != JSON_OBJECT:
        raise Error("TypeError: model metadata requires an exact dictionary")
    return root


def _heap_doc(var p: CausalPlanView) -> Int:
    var at = unsafe_alloc[CausalPlanView](1)
    at.unsafe_write(p^)
    return Int(at)


def _doc_of(slot: _SlotPtr) raises -> _DocPtr:
    """The document an HFConfig / ModelPlan slot parsed at NEW (never re-parsed per call)."""
    if slot[].heap == 0:
        raise Error("RuntimeError: " + lm_causal_kind_name(slot[].kind) + ": its document is not loaded")
    return _DocPtr(unsafe_from_address=slot[].heap)


def _words(call: _CallPtr) -> Int:
    """NEW word 1 (0 when the schema packs one word)."""
    if call[].param_count < 2 or not call[].params:
        return 0
    return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=1])


def _model_options(v: LmCall, first: Int, mut slot: LmCausalSlot) raises:
    """The four options of CausalLM's constructors (`_model_options_snapshot` :448-459): weight_format (str),
    max_positions (int or None), device (str or None), numeric_profile (str or None; a per-part dict has no C value:
    the canonical names only)."""
    var v0 = v.at(first)
    if v0.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: CausalLM weight format and device require ordinary strings")
    slot.pending_format = v0.text
    slot.pending_positions_given = v.given(first + 1)
    if slot.pending_positions_given:
        slot.pending_positions = v.int(first + 1, "CausalLM maximum positions require a native scalar")
    var dev = v.at(first + 2)
    if dev.kind != SCHEMA_VALUE_NONE and dev.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: CausalLM weight format and device require ordinary strings")
    slot.pending_device = dev.text if dev.kind == SCHEMA_VALUE_TEXT else String()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if slot.pending_device == "cpu":
            # lane dev-cpu-audit (2026-12-09; decided item 8, brief item C): CausalLM(device='cpu') asked of a GPU
            # library is SERVED: refused here, at its construction, in the shared device='cpu' words (they carry
            # MEMBER_ROUTE_CPU_FORWARD_MARK), so the C root forwards the construction (by name, or the one-call
            # construction with its weights) to the CPU column's library beside it. Was refused only at the model build
            # (transformer/causal_lm_core.mojo `causal_core_build`), after a GPU state was already made. One compare
            raise Error(String(MEMBER_ROUTE_CPU_FORWARD_TEXT))
    var prof = v.at(first + 3)
    slot.pending_profile_given = prof.kind != SCHEMA_VALUE_NONE
    slot.pending_mask = -1
    if slot.pending_profile_given:
        if np_spec_is_dict(prof):
            # lane lm3c: a per-part dict (core/numeric_profile_spec.mojo, the one reader): its canonical text and mask;
            # a dict whose overrides all equal the preset's own formats is the preset name
            var spec = np_spec_from_value(prof, String("numeric_profile"), NP_FAMILY_TRANSFORMER)
            slot.pending_profile = spec.canonical.copy()
            if spec.is_dict:
                slot.pending_mask = spec.mask
            return
        if prof.kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: numeric_profile must be a profile name")
        slot.pending_profile = prof.text


def _load_profile_admit(mut slot: LmCausalSlot) raises:
    """A loader's named numeric_profile, refused BEFORE the checkpoint path is read (lane gaps-core): the deleted door
    resolved the profile first (e8b04101e1^ bindings/causal_lm_construct_door.mojo:238-251, the profile door's
    `resolve` -> `_canonical`, bindings/numeric_profile_native_door.mojo:171-182), so an unregistered or rejected
    name ('nonsense_v9', 'int8_v1') is a ValueError in `_canonical`'s words even for a path that does not exist; None
    and a registered name go on to the path. A per-part dict was already read by `_model_options` (its own words).
    The name kept is the stripped one, as `_canonical` returned it. Once per load."""
    if slot.pending_profile_given and slot.pending_mask < 0:
        slot.pending_profile = np_canonical(slot.pending_profile, String("numeric_profile"))


def _devices_of(v: SchemaValue, mut slot: LmCausalSlot) raises:
    """CausalLM's `devices` (lane w540-p4, NO_DUPLICATES P4; was the retired layer-placed causal LM class's `layer_devices`): None places
    nothing (one device, the ordinary model: nothing kept, `slot.parallel` False); a list is one exact device index per
    layer (the count is admitted against the model's layers once it is built, `_parallel_place`), checked against this
    library's vendor (`causal_route_plan`: Apple every index 0) and kept for the placement. Once per construction.
    ONE DEVICE (audit w540-p4a, item 5): a list of every index 0 still places (the placed route: layer by layer, no
    resident decode), unlike the estimators' `devices`, where [0] is the ordinary path (core/member_devices.mojo
    `_one_device`): a layer list is the placement itself, which verify judges on one GPU against the plain model
    because the multi-driver check cannot give it ranks (core/verify_devices.mojo row 5); None is the ordinary model."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    var out = List[Int]()
    if v.kind != SCHEMA_VALUE_NUMBERS:
        # (audit w540-p4a: a value of another kind is the schema's kind_texts TypeError, core/schema/lm_causal.json;
        # the lane raised ValueError here while the schema rows said TypeError)
        raise Error("TypeError: devices requires one nonnegative device index per layer")
    var n = len(v.exact) if len(v.exact) > 0 else len(v.numbers)
    for i in range(n):  # small-loop(one index per layer, once per construction)
        var value = Float64(v.exact[i]) if len(v.exact) > 0 else v.numbers[i]
        if Float64(Int(value)) != value or value < 0:
            raise Error("ValueError: devices requires one nonnegative device index per layer")
        out.append(Int(value))
    causal_layer_map_admit(out, -1)
    _ = causal_route_plan(_vendor_text(), out)
    slot.layer_devices = out^
    slot.parallel = True


def _vendor_text() -> String:
    """This library's vendor word (core/parallel_causal_native_run.mojo `causal_route_plan` reads it)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return String("cpu")
    else:
        comptime v = MEMBER_ROUTE_VENDOR
        if v == 1:
            return String("metal")
        if v == 2:
            return String("cuda")
        return String("hip")


def _parallel_place(mut m: CausalCoreModel, devices: List[Int]) raises:
    """CausalLM's `devices`, the layer owners (lane P1c2's the retired layer-placed causal LM class; its `devices` since lane w540-p4): the map
    admitted against the built model, then each layer's block
    session opens on its owner device (a GPU library: mamba/nn_block_member.mojo `NNBlockSlot.device`, read once at
    the session's open; every session keeps its device's context for its life). The embedding runs on the first
    owner's process context and the norm and head with it, as the door's primitives on the first / last owner; the
    hidden activations cross owners through the host buffers the core forward already uses between layers. On the
    CPU library the indices partition the layers only (the door's CPU route: agreement with the plain path, one
    process)."""
    causal_layer_map_admit(devices, m.n_layers)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if m.kind != NNB_TRANSFORMER:
            # leftovers (2026-12-07, FOLLOWUPS p1c2): a Mamba layer is placed on its owner as Python's class places it.
            # The owners are kept once here; a forward or a decode run holds one plan and points it at each layer's
            # owner with a word compare (leftovers2: causal_lm_core.mojo, core/device_plan.mojo `device_plan_hold`),
            # so every context its Mamba entries take is the owner's (core/neural_context.mojo `process_ctx`). All
            # owners 0: nothing kept, nothing held (the process device).
            var off_root = False
            for i in range(len(devices)):  # small-loop(one owner per layer, once per construction)
                off_root = off_root or devices[i] != 0
            m.owners = List[Int]()
            if off_root:
                m.owners = devices.copy()
        else:
            for i in range(len(devices)):  # driver-loop: over the model's layers (structure), once per construction
                m.layers[i].device = devices[i]
    # lane causal-routes: a model with devices is placed; its route resolved again (the door's parallel route comes first:
    # never the resident program, which opens every layer on the process device)
    causal_core_place(m)


def _heap_model(var m: CausalCoreModel) -> Int:
    var p = unsafe_alloc[CausalCoreModel](1)
    p.unsafe_write(m^)
    return Int(p)


def _speed_notices(mut slot: LmCausalSlot, profile: String) raises:
    """lane old-python-core r2 F9: a CONSTRUCTED model's NumericProfileSpeedWarning (the old door's `_resolve`
    bindings/numeric_profile_native_door.mojo:545-559 -> `_warn_if_slow`, once per (profile, vendor) per process):
    decided by core/numeric_profile_table.mojo `np_speed_notices` over the model's canonical profile and this
    library's vendor (the CPU library: none), kept on the slot until the construction's MEMBER_BLOCK_NOTICES export
    takes it. load_state_dict on a model already made is not a construction (the door resolved the profile only in the
    constructors). Once per construction; a model under fp32_v1 pays one compare per registered profile."""
    slot.speed_notices = np_speed_notices(profile, _vendor_text())


def _plan_text_of_config(config_text: String) raises -> String:
    var plan = hf_plan_for(config_text)
    return String(StringSlice(unsafe_from_utf8=Span(plan)))


def _type_word(v: SchemaValue) -> String:
    """Python's type name of a value of each C kind (the door's `_type_name` in `_bool`'s words)."""
    if v.kind == SCHEMA_VALUE_INT:
        return String("int")
    if v.kind == SCHEMA_VALUE_FLOAT:
        return String("float")
    if v.kind == SCHEMA_VALUE_TEXT:
        return String("str")
    if v.kind == SCHEMA_VALUE_NONE:
        return String("NoneType")
    if v.kind == SCHEMA_VALUE_DICT:
        return String("dict")
    return String("tuple")


def _ids_of_value(v: SchemaValue, what: String) raises -> List[Int]:
    """A tuple of template ids (bos_ids / eos_ids: the door's `_ids`): exact ints of a NUMBERS / INTEGERS value."""
    var out = List[Int]()
    if v.kind == SCHEMA_VALUE_NONE:
        return out^
    if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: tokenizer " + what + " requires a list or tuple; materialize Python iterators before "
            + "the call")
    var n = len(v.exact) if len(v.exact) > 0 else len(v.numbers)
    for k in range(n):  # small-loop(the template's ids)
        if len(v.exact) > 0:
            out.append(Int(v.exact[k]))
        else:
            var x = v.numbers[k]
            if x != x or Float64(Int(x)) != x:
                raise Error("TypeError: tokenizer " + what + " requires an exact int; Python scalar callbacks are "
                    + "unsupported")
            out.append(Int(x))
    return out^


def _tokenizer_from_tokens(v: LmCall) raises -> HfTokenizer:
    """`Tokenizer(tokens, merges, *, pattern, added, normalizer, bos_ids, eos_ids, ignore_merges, source, device)`
    (lane lm1b; the door's `_vocab_init` :1486-1507 and `_vocab_settle` :1398-1435, in their order: the options
    first, then the tokens, the merge pairs, the loose-token rule). `tokens` is a BYTES value (rank order); `merges` a
    BYTES value of 2m items, each pair's left then right (Python's list of (bytes, bytes) pairs flattened: an odd count
    is a pair that is not one). `added` a DICT {content: id}. Once per construction."""
    var s = HfTokSettings()
    s.device = v.text_or_none(9, "device")
    var pattern = v.at(2)
    if pattern.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: tokenizer pattern requires an exact str")
    s.pattern = pattern.text.copy()
    var normalizer = v.at(4)
    if normalizer.kind == SCHEMA_VALUE_TEXT:
        s.normalizer = normalizer.text.copy()
    elif normalizer.kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: tokenizer normalizer requires an exact str")
    var source = v.at(8)
    if source.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: tokenizer source requires an exact str")
    s.source = source.text.copy()
    var ignore = v.at(7)
    if ignore.kind != SCHEMA_VALUE_BOOL:
        raise Error("TypeError: tokenizer ignore_merges must be a bool, got " + _type_word(ignore))
    s.ignore_merges = ignore.integer != 0
    var added = v.at(3)
    if added.kind == SCHEMA_VALUE_DICT:
        if len(added.keys) == 0 and len(added.numbers) > 0:
            raise Error("TypeError: tokenizer dictionary key requires an exact str")
        for k in range(len(added.keys)):  # small-loop(the added tokens: configuration entries)
            var x = added.numbers[k] if k < len(added.numbers) else -1.0
            if x != x or Float64(Int(x)) != x:
                raise Error("TypeError: tokenizer added token id requires an exact int; Python scalar callbacks are "
                    + "unsupported")
            s.added_names.append(added.keys[k].copy())
            s.added_ids.append(Int(x))
    elif added.kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: tokenizer metadata requires an exact dictionary")
    s.bos_ids = _ids_of_value(v.at(5), "bos_ids")
    s.eos_ids = _ids_of_value(v.at(6), "eos_ids")
    # the vocabulary and its merges read in place (audit-lm: `at` copied both lists whole once more)
    var tokens = v.borrow(0)
    if tokens[].kind != SCHEMA_VALUE_BYTES or len(tokens[].exact) != len(tokens[].texts):
        raise Error("TypeError: tokens must be a sequence of bytes; use native containers")
    var arena = List[UInt8]()
    var lengths = List[Int](capacity=len(tokens[].texts))
    for k in range(len(tokens[].texts)):  # driver-loop: over vocabulary entries (the model definition, read once)
        var view = tokens[].texts[k].as_bytes()
        var size = Int(tokens[].exact[k])
        for i in range(size):  # small-loop(the bytes of one token)
            arena.append(view[i])
        lengths.append(size)
    var merges = v.borrow(1)
    if merges[].kind != SCHEMA_VALUE_BYTES or len(merges[].exact) != len(merges[].texts):
        raise Error("TypeError: tokenizer merges requires a list or tuple; materialize Python iterators before the call")
    var lefts = List[List[UInt8]]()
    var rights = List[List[UInt8]]()
    hf_tok_merge_pairs(merges[].texts, merges[].exact, lefts, rights)
    return hf_tok_from_tokens(arena, lengths, lefts, rights, s)


def _new(call: _CallPtr) raises:
    """NEW (module note): the kind from NEW word 0; the constructor's finals from the C59 delivery."""
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an LM_CAUSAL member takes its NEW words")
    var kind = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call[].params)[unsafe_offset=0])
    if (call[].flags & MEMBER_NEW_BLANK) != 0:
        # lane w776: an empty model its saved parts fill (any other kind is made from its settings)
        if kind != LM_CAUSAL_KIND_CAUSAL_LM:
            raise Error("TypeError: " + lm_causal_kind_name(kind) + ": the saved state lacks what it is made from")
        var blank = LmCausalSlot()
        blank.kind = kind
        call[].state = _mint(blank^)
        return
    var named = _words(call)
    var v = LmCall(call)
    var slot = LmCausalSlot()
    slot.kind = kind
    if kind == LM_CAUSAL_KIND_SAFETENSORS:
        slot.path = v.text(0, "path")
        slot.file = st_file_open(slot.path)
    elif kind == LM_CAUSAL_KIND_CHECKPOINT:
        if named == 2:
            # lane parity-nn: the direct Checkpoint(files, weight_map, root): finals [files JSON, weight_map JSON,
            # root] (NEW word 1 = 2)
            slot.path = v.text(2, "root")
            slot.checkpoint = st_checkpoint_direct(_bytes(v.text(0, "files")), _bytes(v.text(1, "weight_map")),
                                                   slot.path)
        else:
            # Checkpoint.open(path) (C56)
            slot.path = v.text(0, "path")
            slot.checkpoint = st_checkpoint_open(slot.path)
    elif kind == LM_CAUSAL_KIND_HFCONFIG:
        # HFConfig(data, path=None): finals [data, path]; HFConfig.from_json(path): finals [path] with NEW word 1 = 1
        if named == 1:
            var path = v.text(0, "path")
            if isdir(path):
                path = _strip(path) + "/config.json"
            if not isfile(path):
                raise Error("FileNotFoundError: config.json does not exist")
            slot.config_text = _read_text(path)
            slot.config_path = path
            slot.has_config_path = True
        else:
            slot.config_text = v.text(0, "data")
            var p = v.at(1)
            if p.kind == SCHEMA_VALUE_TEXT:
                slot.config_path = p.text
                slot.has_config_path = True
            elif p.kind != SCHEMA_VALUE_NONE:
                raise Error("TypeError: expected str, bytes or os.PathLike object, not int")
        var parsed = CausalPlanView()
        parsed.root = _config_doc(slot.config_text, parsed.doc)
        slot.heap = _heap_doc(parsed^)
    elif kind == LM_CAUSAL_KIND_TENSOR_INFO:
        var shape_value = v.at(2)
        var shape = List[Int](capacity=len(shape_value.numbers))
        if len(shape_value.exact) > 0:
            for k in range(len(shape_value.exact)):  # small-loop(one tensor's dimensions)
                shape.append(Int(shape_value.exact[k]))
        else:
            for k in range(len(shape_value.numbers)):  # small-loop(one tensor's dimensions)
                shape.append(Int(shape_value.numbers[k]))
        var begin = v.at(3)
        var end = v.at(4)
        if begin.kind != SCHEMA_VALUE_INT or end.kind != SCHEMA_VALUE_INT:
            raise Error("TypeError: model metadata requires an exact integer")
        var file = v.at(5)
        var file_text = file.text if file.kind == SCHEMA_VALUE_TEXT else String("")
        slot.info = StInfo(v.text(0, "name"), v.text(1, "dtype"), shape^, Int(begin.integer), Int(end.integer),
                           file_text)
        slot.has_info = True
        slot.has_config_path = file.kind == SCHEMA_VALUE_TEXT  # the file's presence (None: no file)
    elif kind == LM_CAUSAL_KIND_CAUSAL_LM:
        if named == 1:
            # CausalLM.load(path, *, weight_format, max_positions, device, numeric_profile) (:1161-1205): the format
            # and the device refused before any path is read; config.json planned; the checkpoint read; the model built
            var path = v.text(0, "path")
            _model_options(v, 1, slot)
            if v.count > 5:
                _devices_of(v.at(5), slot)  # lane w540-p4: CausalLM.load(path, ..., devices) (was the retired layer-placed causal LM class.load)
            _load_profile_admit(slot)
            if path.byte_length() == 0 or not isdir(path):
                raise Error("FileNotFoundError: CausalLM.load requires a checkpoint directory")
            var config_path = _strip(path) + "/config.json"
            if not isfile(config_path):
                raise Error("FileNotFoundError: config.json does not exist")
            var config_text = _read_text(config_path)
            var plan_text = _plan_text_of_config(config_text)
            slot.generation = causal_generation_of(_generation_source(_strip(path), config_text))
            var m = causal_core_load(path, slot.pending_format, slot.pending_positions_given, slot.pending_positions,
                                     slot.pending_device, slot.pending_profile, slot.pending_profile_given, plan_text,
                                     slot.pending_mask)
            if slot.parallel:
                # the layers placed on their devices once, before the model is kept (one process, one context per
                # device: lane P1c2's form of the retired layer-placed causal LM class.load, spec Q5's recommendation)
                _parallel_place(m, slot.layer_devices)
            slot.config_text = plan_text
            _speed_notices(slot, m.profile)
            slot.heap = _heap_model(m^)
        else:
            # CausalLM(plan, weights, ...): the plan's JSON kept; the model is built by load_state_dict (construct_with),
            # which places its layers on `devices` when they are given (`load_state_dict`'s `_parallel_place`)
            var plan_slot = v.state_of(0, LM_CAUSAL_KIND_PLAN, String("plan"))
            slot.config_text = plan_slot[].config_text
            # the finals are in schema order: plan 0, weights 1 (None: the named arrays of load_state_dict), weight_format
            # 2, max_positions 3, device 4, numeric_profile 5, devices 6 (lane w790: weight_format was read at weights'
            # place, so every CausalLM(plan) was refused)
            _model_options(v, 2, slot)
            if v.count > 6:
                _devices_of(v.at(6), slot)  # lane w540-p4: CausalLM(plan, weights, ..., devices)
    elif kind == LM_CAUSAL_KIND_TOKENIZER:
        if named == 1:
            # Tokenizer.from_pretrained(path, *, device)
            var path = v.text(0, "path")
            var device = v.text_or_none(1, "device")
            var t = hf_tok_from_pretrained(path, device)
            var p = unsafe_alloc[HfTokenizer](1)
            p.unsafe_write(t^)
            slot.heap = Int(p)
        else:
            # Tokenizer(tokens, merges, *, pattern, added, normalizer, bos_ids, eos_ids, ignore_merges, source, device)
            # (lane lm1b: served through the BYTES value; the door's `_vocab_init` :1486-1507)
            var t = _tokenizer_from_tokens(v)
            var p = unsafe_alloc[HfTokenizer](1)
            p.unsafe_write(t^)
            slot.heap = Int(p)
    elif kind == LM_CAUSAL_KIND_PLAN:
        slot.config_text = _plan_from_fields(v)
        slot.heap = _heap_doc(causal_plan_view(slot.config_text))
    elif kind == LM_CAUSAL_KIND_STATE:
        # CausalLMState(batch_size, max_tokens, layers, *, owner) (lane lm3c): finals [batch_size, max_tokens, layers
        # (None: named arrays), owner] in schema order (lane leftovers-a: owner was read at 2, the layers' place);
        # the layers arrive as named arrays by `load_layers` (construct_with), which builds the state
        slot.pending_batch = v.int(0, "CausalLMState dimensions require native scalar values")
        slot.pending_capacity = v.int(1, "CausalLMState dimensions require native scalar values")
        if not v.given(3):
            raise Error("TypeError: mojolearn core C API: CausalLMState(..., owner=None) has no model to shape its "
                        + "layers through the C library: pass owner=<the CausalLM> (or use "
                        + "CausalLM.allocate_state(batch_size, max_tokens))")
        var owner_value = v.at(3)
        if owner_value.kind != SCHEMA_VALUE_ESTIMATOR or len(owner_value.handles) == 0:
            raise Error("TypeError: owner must be a CausalLM")
        var entry = member_state_at(_FAMILY, Int(owner_value.handles[0]))
        _ = _kind_slot(entry[].state, LM_CAUSAL_KIND_CAUSAL_LM, String("owner"))
        slot.owner_handle = entry[].state
    elif kind == LM_CAUSAL_KIND_STREAM:
        raise Error("TypeError: GenerationStream is made by CausalLM.stream, stream_text or resume_generation")
    else:
        raise Error("NotImplementedError: mojolearn core C API: models." + lm_causal_kind_name(kind)
                    + " is not available through the C functions yet")
    call[].state = _mint(slot^)
    if kind == LM_CAUSAL_KIND_CAUSAL_LM:
        var made = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
        if made[].heap != 0:
            _ModelPtr(unsafe_from_address=made[].heap)[].model_id = call[].state


# ---------------------------------------------------------------- ModelPlan(**fields)


#: ModelPlan's documented fields (bindings/mojolearn/models/config.py :111 and `_config_plan_fields`'s order), the
#: constructor's finals in this order; the last five are JSON text (nested values)
comptime _PLAN_FIELDS = 20


def _plan_field(i: Int) -> String:
    var names: List[String] = [
        String("kind"), String("n_layers"), String("d_model"), String("n_heads"), String("n_kv_heads"),
        String("head_dim"), String("intermediate"), String("vocab_size"), String("tie_embeddings"),
        String("norm_eps"), String("max_position_embeddings"), String("embed_name"), String("norm_name"),
        String("head_name"), String("model_type"), String("block_options"), String("block_kwargs"),
        String("layer_map"), String("config"), String("family"),
    ]
    return names[i]


def _plan_from_fields(v: LmCall) raises -> String:
    """`ModelPlan(**kw)` (`model_plan_init_binding` :320: the fields kept as given): every given field into one JSON
    object, the nested ones parsed from their JSON text (refused in words when the text is not JSON) and copied in
    whole. Once per construction."""
    var doc = JsonDoc()
    var o = json_add_object(doc)
    for i in range(_PLAN_FIELDS):  # small-loop(the plan's twenty fields, once per construction)
        if not v.given(i):
            continue
        var name = _plan_field(i)
        var value = v.at(i)
        if i >= 15:
            if value.kind != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: ModelPlan." + name + " takes its value as JSON text through the C API")
            var raw = _bytes(value.text)
            var sub = JsonDoc()
            var root = -1
            try:
                root = json_parse(sub, raw)
            except error:
                raise Error("ValueError: ModelPlan." + name + " is not JSON text (" + String(error) + ")")
            json_put(doc, o, name, _copy_node(sub, root, doc))
        elif value.kind == SCHEMA_VALUE_TEXT:
            json_put(doc, o, name, json_add_string(doc, value.text))
        elif value.kind == SCHEMA_VALUE_BOOL:
            json_put(doc, o, name, json_add_bool(doc, value.integer != 0))
        elif value.kind == SCHEMA_VALUE_INT:
            json_put(doc, o, name, json_add_int(doc, Int(value.integer)))
        elif value.kind == SCHEMA_VALUE_FLOAT:
            json_put(doc, o, name, json_add_number(doc, schema_float_repr(value.number)))
        else:
            raise Error("TypeError: ModelPlan." + name + ": a value of this kind has no C form")
    var out = List[UInt8]()
    json_write(doc, o, out)
    return String(StringSlice(unsafe_from_utf8=Span(out)))


def _copy_node(src: JsonDoc, node: Int, mut dst: JsonDoc) raises -> Int:
    """A node of one document rebuilt in another (once per plan field)."""
    var kind = src.kind[node]
    if kind == JSON_OBJECT:
        var o = json_add_object(dst)
        for k in range(json_count(src, node)):  # small-loop(one object's members)
            json_put(dst, o, src.names[node][k], _copy_node(src, json_item(src, node, k), dst))
        return o
    if kind == JSON_ARRAY:
        var a = json_add_array(dst)
        for k in range(json_count(src, node)):  # small-loop(one array's items)
            json_push(dst, a, _copy_node(src, json_item(src, node, k), dst))
        return a
    if kind == JSON_STRING:
        return json_add_string(dst, src.text[node])
    if kind == JSON_NUMBER:
        return json_add_number(dst, src.text[node])
    if kind == JSON_NULL:
        return json_add_null(dst)
    return json_add_bool(dst, kind == JSON_TRUE)



def _plan_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """layer_weights(i) / checkpoint_names() (`model_layer_weights_binding` :372, `model_checkpoint_names_binding`)."""
    var v = LmCall(call)
    var p = _doc_of(slot)
    if query == LM_P_CHECKPOINT_NAMES:
        v.put(_text_list_field(String("names"), causal_plan_checkpoint_names(p[])))
        return
    if query == LM_P_LAYER_WEIGHTS:
        var layer = v.int(0, "model metadata requires an exact integer")
        var entries = causal_layer_weights(causal_plan_layer_map(p[]), layer)
        var doc = JsonDoc()
        var out = json_add_array(doc)
        for ref e in entries:  # small-loop(one layer's map entries)
            var item = json_add_array(doc)
            json_push(doc, item, json_add_string(doc, e.key))
            json_push(doc, item, json_add_string(doc, e.name))
            if e.has_rows:
                var rows = json_add_array(doc)
                json_push(doc, rows, json_add_int(doc, e.begin))
                json_push(doc, rows, json_add_int(doc, e.end))
                json_push(doc, item, rows)
            else:
                json_push(doc, item, json_add_null(doc))
            json_push(doc, out, item)
        var bytes = List[UInt8]()
        json_write(doc, out, bytes)
        v.put(_json_field(String("value"), bytes^))
        return
    member_unsupported("ModelPlan", MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- the reader methods


def _reader_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var checkpoint = slot[].kind == LM_CAUSAL_KIND_CHECKPOINT
    if query == LM_Q_NAMES:
        if checkpoint:
            st_checkpoint_index(slot[].checkpoint)
            v.put(_text_list_field(String("names"), slot[].checkpoint.names))
        else:
            var names = List[String](capacity=len(slot[].file.infos))
            for ref info in slot[].file.infos:  # small-loop(the file's records, once per call)
                names.append(info.name)
            v.put(_text_list_field(String("names"), names))
        return
    if query == LM_Q_CLOSE:
        if checkpoint:
            st_checkpoint_close(slot[].checkpoint)
        return  # a SafetensorsFile keeps no open handle between reads (each read opens, seeks, reads, closes)
    var name = v.text(0, "name")
    if query == LM_Q_CONTAINS:
        var has: Bool
        if checkpoint:
            st_checkpoint_index(slot[].checkpoint)
            has = name in slot[].checkpoint.by_name
        else:
            has = slot[].file.find(name) >= 0
        v.put_int(0, 1 if has else 0)
        return
    if query == LM_Q_INFO:
        var info: StInfo
        if checkpoint:
            info = st_checkpoint_info(slot[].checkpoint, name)
        else:
            var at = slot[].file.find(name)
            if at < 0:
                raise Error("KeyError: safetensors holds no tensor " + name)
            info = slot[].file.infos[at].copy()
        var made = LmCausalSlot()
        made.kind = LM_CAUSAL_KIND_TENSOR_INFO
        made.info = info^
        made.has_info = True
        made.has_config_path = True
        call[].out_state = _mint(made^)
        call[].out_state_kind = LM_CAUSAL_KIND_TENSOR_INFO
        return
    if query == LM_Q_READ:
        var bf16 = v.text(1, "bf16")
        var t: StTensor
        if checkpoint:
            t = st_checkpoint_read(slot[].checkpoint, name, bf16)
        else:
            t = st_file_read(slot[].file, name, bf16)
        v.put(_tensor_field(t^))
        return
    member_unsupported(lm_causal_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- HFConfig's methods


def _config_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var parsed = _doc_of(slot)
    var root = parsed[].root
    if query == LM_Q_KEYS:
        v.put(_text_list_field(String("keys"), parsed[].doc.names[root]))
        return
    if query == LM_Q_TO_DICT:
        var out = List[UInt8]()
        json_write(parsed[].doc, root, out)
        v.put(_json_field(String("value"), out^))
        return
    var key = v.text(0, "key")
    var node = json_member(parsed[].doc, root, key)
    if query == LM_Q_HAS:
        v.put_int(0, 1 if node >= 0 else 0)
        return
    if query == LM_Q_GET or query == LM_Q_GETITEM:
        if node < 0:
            if query == LM_Q_GETITEM:
                # the door's words: "KeyError: " + repr(key) (bindings/causal_model_config_door.mojo:309)
                raise Error("KeyError: " + py_str_repr(key))
            v.put(_json_field(String("value"), _value_json(v.at(1))))
            return
        var out = List[UInt8]()
        json_write(parsed[].doc, node, out)
        v.put(_json_field(String("value"), out^))
        return
    member_unsupported("HFConfig", MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- CausalLM's methods


def _model_of(slot: _SlotPtr) raises -> _ModelPtr:
    if slot[].heap == 0:
        raise Error("RuntimeError: CausalLM: its weights are not loaded (construct it with weights, or call "
                    + "load_state_dict)")
    return _ModelPtr(unsafe_from_address=slot[].heap)


def _generation_source(root: String, config_text: String) raises -> String:
    """What `causal_generation_of` reads of a checkpoint directory: its generation_config.json, else its config.json. A
    file read, once per load."""
    var path = root + "/generation_config.json"
    if isfile(path):
        return "generation_config.json\n" + _read_text(path)
    return "config.json\n" + config_text


def _new_tokens_of(v: LmCall, i: Int, slot: _SlotPtr, prompt: Int) raises -> Int:
    """max_new_tokens at `i`, else the model's own length (`CausalGeneration.new_tokens`)."""
    if v.given(i):
        return v.int(i, "generation: max_new_tokens must be an integer")
    var m = _model_of(slot)
    return slot[].generation.new_tokens(prompt, m[].max_positions if m[].limited else 0)


def _options_of(v: LmCall, first: Int, vocab: Int, own: CausalGeneration) raises -> CausalOptions:
    """The seven generation options from the finals at `first` (do_sample, seed, temperature, top_k, top_p,
    eos_token_id, pad_token_id), admitted as the door's `_options` reads its tuple (:2935-2977). `own`: the model's
    defaults, for the words that are None (transformer/causal_generation_core.mojo THE ORDER)."""
    var o = CausalOptions()
    o.greedy = not own.do_sample
    var g = v.at(first)
    if g.kind == SCHEMA_VALUE_BOOL:
        o.greedy = g.integer == 0
    elif g.kind != SCHEMA_VALUE_NONE:
        raise Error("generation: do_sample must be bool")
    own.admit()
    var seed = v.at(first + 1)
    if seed.kind != SCHEMA_VALUE_NONE:
        o.seed_given = True
        if seed.kind == SCHEMA_VALUE_INT:
            if seed.integer < 0:
                raise Error("generation: seed must be an integer in [0, 2**64)")
            o.seed = UInt64(Int(seed.integer))
        elif seed.kind == SCHEMA_VALUE_TEXT:
            # the decimal form: a seed above 2**63 - 1 has no int64 C value
            var digits = seed.text.as_bytes()
            var acc = UInt64(0)
            if len(digits) == 0 or len(digits) > 20:
                raise Error("generation: seed must be an integer in [0, 2**64)")
            for k in range(len(digits)):  # small-loop(the seed's decimal digits)
                var c = Int(digits[k])
                if c < 48 or c > 57:
                    raise Error("generation: seed must be an integer in [0, 2**64)")
                var next = acc * 10 + UInt64(c - 48)
                if next // 10 != acc:
                    raise Error("generation: seed must be an integer in [0, 2**64)")
                acc = next
            o.seed = acc
        else:
            raise Error("generation: seed must be an integer in [0, 2**64)")
    if not o.greedy:  # (greedy decoding reads none of the three: a file's are left unread too)
        o.temperature = own.temperature
        o.top_k = own.top_k
        o.top_p = own.top_p
    if v.given(first + 2):
        o.temperature = v.number(first + 2, "generation: invalid temperature, top_k or top_p")
    if v.given(first + 3):
        o.top_k = v.int(first + 3, "generation: invalid temperature, top_k or top_p")
    if v.given(first + 4):
        o.top_p = v.number(first + 4, "generation: invalid temperature, top_k or top_p")
    var eos = v.at(first + 5)
    if eos.kind == SCHEMA_VALUE_INT:
        o.eos.append(Int(eos.integer))
    elif eos.kind == SCHEMA_VALUE_NUMBERS:
        if len(eos.exact) == len(eos.numbers) and len(eos.exact) > 0:
            for k in range(len(eos.exact)):  # small-loop(the eos ids)
                o.eos.append(Int(eos.exact[k]))
        else:
            for k in range(len(eos.numbers)):  # small-loop(the eos ids)
                if eos.numbers[k] != Float64(Int(eos.numbers[k])):
                    raise Error("generation: eos_token_id must be integer or sequence of integers")
                o.eos.append(Int(eos.numbers[k]))
    elif eos.kind != SCHEMA_VALUE_NONE:
        raise Error("generation: eos_token_id must be integer or sequence of integers")
    else:
        for k in range(len(own.eos)):  # small-loop(the model's end ids)
            if own.eos[k] >= 0 and own.eos[k] < vocab:  # an id past the vocabulary is never produced: it ends no row
                o.eos.append(own.eos[k])
    if v.given(first + 6):
        o.pad_given = True
        o.pad = v.int(first + 6, "generation: pad id is outside vocabulary")
    else:
        o.pad_given = own.pad_given
        o.pad = own.pad
    return o^


def _one_or_more_ids(v: LmCall, i: Int, name: String) raises -> List[Int]:
    """An id or a list of ids at `i`."""
    var given = v.at(i)
    var out = List[Int]()
    if given.kind == SCHEMA_VALUE_INT:
        out.append(Int(given.integer))
    elif given.kind == SCHEMA_VALUE_NUMBERS and len(given.exact) == len(given.numbers):
        for k in range(len(given.exact)):  # small-loop(the ids)
            out.append(Int(given.exact[k]))
    else:
        raise Error("generation: " + name + " must be integer or sequence of integers")
    return out^


def _settings_of(v: LmCall, first: Int, more: Int, searches: Bool, own: CausalGeneration, prompt: Int,
                 mut o: CausalOptions) raises:
    """The rules of the scores at `first` (ten finals, repetition_penalty to eta_cutoff) and num_beams after them; with
    `searches`, length_penalty and early_stopping; min_p and top_h at `more`. Each None takes the model's
    (transformer/causal_generation_core.mojo THE ORDER). `o` holds the call's end ids already; `prompt`: its length."""
    o.rules = own.rules.copy()
    var min_new = own.min_new
    if v.given(first):
        o.rules.penalty = v.number(first, "generation: repetition_penalty must be a number")
    if v.given(first + 1):
        o.rules.ngram = v.int(first + 1, "generation: no_repeat_ngram_size must be an integer")
    if v.given(first + 2):
        o.rules.shortest = v.int(first + 2, "generation: min_length must be an integer")
        min_new = -1  # the call's word, before the file's other one
    if v.given(first + 3):
        min_new = v.int(first + 3, "generation: min_new_tokens must be an integer")
        if min_new < 0:
            raise Error("ValueError: `min_new_tokens` has to be a positive integer, but is " + String(min_new))
    if min_new >= 0:
        o.rules.shortest = prompt + min_new if min_new > 0 else 0
    if len(o.eos) == 0 and o.rules.shortest > 0:
        o.rules.shortest = 0  # (no end id to ban)
    if v.given(first + 4):
        var words = v.at(first + 4)
        o.rules.words = generation_word_lists(
            words.text if words.kind == SCHEMA_VALUE_TEXT and len(words.texts) == 0 else tree_json_text(words))
    # a bad word that is an end id alone is left out, as Hugging Face's NoBadWordsLogitsProcessor leaves it
    var kept = List[List[Int]]()
    for k in range(len(o.rules.words)):  # small-loop(the bad words)
        var ends = False
        for j in range(len(o.eos)):  # small-loop(the end ids)
            ends = ends or (len(o.rules.words[k]) == 1 and o.rules.words[k][0] == o.eos[j])
        if not ends:
            kept.append(o.rules.words[k].copy())
    o.rules.words = kept^
    if v.given(first + 5):
        o.rules.first = v.int(first + 5, "generation: forced_bos_token_id must be an integer")
        if o.rules.first < 0:
            raise Error("generation: forced_bos_token_id is outside vocabulary")
    if v.given(first + 6):
        o.rules.last = _one_or_more_ids(v, first + 6, String("forced_eos_token_id"))
    if v.given(first + 7):
        o.rules.typical = v.number(first + 7, "generation: typical_p must be a number")
    if v.given(first + 8):
        o.rules.epsilon = v.number(first + 8, "generation: epsilon_cutoff must be a number")
    if v.given(first + 9):
        o.rules.eta = v.number(first + 9, "generation: eta_cutoff must be a number")
    if v.given(more):
        o.rules.min_p = v.number(more, "generation: min_p must be a number")
    if v.given(more + 1):
        o.rules.top_h = generation_top_h(v.number(more + 1, "generation: top_h must be a number"))
    o.beams = v.int(first + 10, "generation: num_beams must be an integer") if v.given(first + 10) else own.beams
    if o.beams < 1:
        raise Error("ValueError: `num_beams` has to be an integer strictly greater than 0, but is " + String(o.beams))
    if not searches:
        if o.beams > 1:
            raise Error("ValueError: `streamer` cannot be used with beam search (yet!). Make sure that `num_beams` is set to 1.")
        return
    o.length_penalty = own.length_penalty
    o.early = own.early
    if v.given(first + 11):
        o.length_penalty = v.number(first + 11, "generation: length_penalty must be a number")
    if not isfinite(o.length_penalty):
        raise Error("ValueError: `length_penalty` has to be a finite float")
    if v.given(first + 12):
        var early = v.at(first + 12)
        if early.kind == SCHEMA_VALUE_BOOL:
            o.early = BEAM_EARLY_YES if early.integer != 0 else BEAM_EARLY_NO
        elif early.kind == SCHEMA_VALUE_TEXT and early.text == "never":
            o.early = BEAM_EARLY_NEVER
        else:
            raise Error("ValueError: `early_stopping` must be a boolean or 'never', but is " + early.text + ".")


def _several(v: LmCall, i: Int, own: CausalGeneration, mut ids: List[Int32], mut b: Int, l: Int, mut o: CausalOptions) raises:
    """num_return_sequences at `i` (generate's): beam search returns that many of its beams; a sampled call takes each
    prompt as that many rows, one after another, each with its own draws."""
    o.returned = v.int(i, "generation: num_return_sequences must be an integer") if v.given(i) else own.returned
    if o.returned < 1:
        raise Error("ValueError: `num_return_sequences` has to be an integer strictly greater than 0, but is " + String(o.returned))
    if o.returned == 1:
        return
    if o.beams > 1:
        if o.returned > o.beams:
            raise Error("ValueError: `num_return_sequences` (" + String(o.returned) + ") has to be smaller or equal to `num_beams` ("
                        + String(o.beams) + ").")
        return
    if o.greedy:
        raise Error("ValueError: Greedy methods without beam search do not support `num_return_sequences` different than 1 (got "
                    + String(o.returned) + ").")
    var rows = List[Int32](capacity=b * o.returned * l)
    for r in range(b):  # driver-loop: over the prompts (id words)
        for _ in range(o.returned):  # small-loop(the continuations of one prompt)
            for k in range(l):  # small-loop(one prompt's ids)
                rows.append(ids[r * l + k])
    b *= o.returned
    ids = rows^


def _ids_of(v: LmCall, i: Int, vocab: Int, step: Bool, mut ids: List[Int32], mut b: Int, mut l: Int) raises:
    """The ids array (array i of the block): (B, L), or (B,) for a step (a rank-1 array of B ids is B rows of one)."""
    var x = v.array_view(i, "ids")
    var shape = v.array_shape(i)
    if (not step and len(shape) != 2) or (step and len(shape) != 1 and len(shape) != 2):
        raise Error("generation: ids must have shape (B, L), or (B,) for step")
    if len(shape) == 1:
        x.rows = shape[0]
        x.cols = 1
        x.stride = 1
    causal_core_ids(x, vocab, step, ids, b, l)


def _state_heap(slot: _SlotPtr) raises -> _StatePtr:
    """A CausalLMState's record; a state constructed by name before its layers arrived is refused."""
    if slot[].heap == 0:
        raise Error("RuntimeError: CausalLMState: its layers are not loaded (construct it with layers, or use "
                    + "CausalLM.allocate_state)")
    return _StatePtr(unsafe_from_address=slot[].heap)


def _load_layers(slot: _SlotPtr, v: LmCall) raises:
    """CausalLMState's `load_layers` (construct_with; lane lm3c): the named arrays of the constructor's `layers`
    ("<layer>.<attribute>", array keys of the C54 block) into a new decode state of the owner model
    (transformer/causal_lm_core.mojo `causal_core_state_from_named`). Once, at construction."""
    if slot[].heap != 0:
        raise Error("TypeError: CausalLMState: its layers are given once, at construction")
    var model_slot = _kind_slot(slot[].owner_handle, LM_CAUSAL_KIND_CAUSAL_LM, String("owner"))
    var m = _model_of(model_slot)
    var arrays = List[CausalNamedArray](capacity=v.array_count)
    for i in range(v.array_count):  # small-loop(the given layer arrays, once per construction)
        if not v.array_given(i):
            continue
        var view = v.array_view(i, String("layers"))
        arrays.append(CausalNamedArray(v.array_key(i), view.data, v.array_shape(i), view.dtype))
    slot[].heap = _new_heap_state(causal_core_state_from_named(m[], slot[].pending_batch, slot[].pending_capacity,
                                                                arrays))


def causal_layer_state_json(st: CausalCoreState, i: Int) raises -> List[UInt8]:
    """Layer i of a decode state as the old package's layer object read it (lane nn-gaps2, checks-c row 449): its
    counters by name (a transformer layer's cached_tokens; Mamba-1's absolute_position and profile_id; Mamba-2's
    buffered_tokens) and, for a transformer layer, its arithmetic_profile (null: None), one JSON object."""
    var names = List[String]()
    var values = List[Int]()
    causal_state_layer_counters(st, i, names, values)
    var out = List[UInt8]()
    out.append(UInt8(123))  # {
    for k in range(len(names)):  # small-loop(a layer state's counters: one or two)
        if k > 0:
            out.append(UInt8(44))  # ,
        json_escape_into(out, names[k])
        out.append(UInt8(58))  # :
        _ascii_into(out, String(values[k]))
    if len(names) > 0 and names[0] == "cached_tokens":
        var profile = causal_state_layer_profile(st, i)
        out.append(UInt8(44))  # ,
        json_escape_into(out, String("arithmetic_profile"))
        out.append(UInt8(58))  # :
        if profile.byte_length() == 0:
            _ascii_into(out, String("null"))
        else:
            json_escape_into(out, profile)
    out.append(UInt8(125))  # }
    return out^


def _ascii_into(mut out: List[UInt8], text: String):
    """An ASCII text's bytes (a number, `null`) appended. Once per field."""
    var view = text.as_bytes()
    for j in range(len(view)):  # small-loop(one short token's bytes)
        out.append(view[j])


def _layer_state(slot: _SlotPtr, v: LmCall) raises:
    """CausalLMState.layer_state(index): `causal_layer_state_json` as the "value" field. Once per call."""
    var st = _state_heap(slot)
    var i = v.int(0, "CausalLMState.layer_state: index must be an integer")
    v.put(_json_field(String("value"), causal_layer_state_json(st[], i)))


def _set_layer_state(slot: _SlotPtr, v: LmCall) raises:
    """CausalLMState.set_layer_state(index, *, cached_tokens=None, arithmetic_profile=None): the old package's
    `state.layers[index].cached_tokens = n` and `.arithmetic_profile = text` (transformer/causal_lm_core.mojo
    `causal_state_layer_set`). A None leaves that field as it is; arithmetic_profile='' sets it back to None. Once per
    call."""
    var st = _state_heap(slot)
    var i = v.int(0, "CausalLMState.set_layer_state: index must be an integer")
    var cached_given = v.given(1)
    var cached = 0
    if cached_given:
        cached = v.int(1, "CausalLMState: cached_tokens must be an integer")
    var profile_given = v.given(2)
    var profile = String("")
    if profile_given:
        profile = v.text(2, "arithmetic_profile")
    causal_state_layer_set(st[], i, cached_given, cached, profile_given, profile^)


def _new_heap_state(var st: CausalCoreState) -> Int:
    var p = unsafe_alloc[CausalCoreState](1)
    p.unsafe_write(st^)
    return Int(p)


def _new_heap_stream(var s: CausalCoreStream) -> Int:
    var p = unsafe_alloc[CausalCoreStream](1)
    p.unsafe_write(s^)
    return Int(p)


def _mint_state(call: _CallPtr, var st: CausalCoreState) raises:
    var made = LmCausalSlot()
    made.kind = LM_CAUSAL_KIND_STATE
    made.heap = _new_heap_state(st^)
    call[].out_state = _mint(made^)
    call[].out_state_kind = LM_CAUSAL_KIND_STATE


def _mint_stream(call: _CallPtr, var s: CausalCoreStream) raises:
    var made = LmCausalSlot()
    made.kind = LM_CAUSAL_KIND_STREAM
    made.heap = _new_heap_stream(s^)
    call[].out_state = _mint(made^)
    call[].out_state_kind = LM_CAUSAL_KIND_STREAM


def _tokenizer_of(v: LmCall, i: Int) raises -> _TokPtr:
    var t = v.state_of(i, LM_CAUSAL_KIND_TOKENIZER, String("tokenizer"))
    return _TokPtr(unsafe_from_address=t[].heap)


def _generating(model_id: Int) raises -> Bool:
    """A live GenerationStream of model `model_id` that has not finished (the deleted door's lease word, old
    bindings/causal_operation_owner_door.mojo:309 `causal_model_generating`): one walk of the store's slots under its
    lock, once per load_state_dict (never on a decode path)."""
    var lock = _STORE.lock_word()
    shared_slot_lock(lock)
    try:
        for index in range(_STORE.held_count()):  # driver-loop: over the store's states (once per load_state_dict)
            var address = _STORE.live_state_at(index)  # 0: a free cell (core/member_store.mojo, under this lock)
            if address == 0:
                continue
            var at = _SlotPtr(unsafe_from_address=address)
            if at[].kind == LM_CAUSAL_KIND_STREAM and at[].heap != 0:
                var s = _StreamPtr(unsafe_from_address=at[].heap)
                if s[].owner == model_id and not s[].done():
                    return True
        return False
    finally:
        shared_slot_unlock(lock)


def _load_state_dict(slot: _SlotPtr, v: LmCall, handle: Int) raises:
    """load_state_dict(state_dict) (`causal_model_load_state_dict_binding` :1265): the arrays in the plan's
    checkpoint_names() order (the C form of the dict, C54 positional), each copied once; the model built anew from
    them and swapped in whole (a refused load leaves the model unchanged); the first load of a CausalLM made by name
    builds it. A model with an unfinished GenerationStream is refused first, in the deleted door's words (old
    bindings/causal_lm_construct_door.mojo:1296-1297, lane deleted-doors-audit): the stream would decode the new
    weights over a state the old ones built."""
    if slot[].heap != 0 and _generating(_ModelPtr(unsafe_from_address=slot[].heap)[].model_id):
        raise Error("RuntimeError: CausalLM.load_state_dict: the model is generating; load after the generation ends")
    var p = causal_plan_view(slot[].config_text)
    var names = causal_plan_checkpoint_names(p)
    # lane parity29: the block NAMED by the caller (Python's dict of checkpoint name to array, the schema's
    # "named": true; C's keys): each checkpoint name found by its key, a missing one and then an unknown key refused
    # in the old door's words (bindings/causal_lm_construct_door.mojo `_causal_model_read_weights` :1091, :1097);
    # without keys the arrays are taken in checkpoint_names() order, as before. Once per load.
    var index = List[Int](capacity=len(names))
    if v.array_keys != 0:
        var at = Dict[String, Int]()
        for j in range(v.array_count):  # driver-loop: over the caller's named arrays (once per load)
            at[v.array_key(j)] = j
        for k in range(len(names)):  # driver-loop: over the plan's checkpoint names (once per load)
            if names[k] not in at:
                raise Error("ValueError: CausalLM.load_state_dict: missing key " + names[k])
            index.append(at[names[k]])
        if v.array_count != len(names):
            var known = Dict[String, Int]()
            for k in range(len(names)):  # driver-loop: over the plan's checkpoint names (once per refused load)
                known[names[k]] = k
            for j in range(v.array_count):  # driver-loop: over the caller's named arrays (once per refused load)
                var key = v.array_key(j)
                if key not in known:
                    raise Error("ValueError: CausalLM.load_state_dict: unexpected key " + key)
    else:
        if v.array_count != len(names):
            raise Error("ValueError: CausalLM.load_state_dict: expected " + String(len(names)) + " arrays (the plan's "
                        + "checkpoint_names(), in order), got " + String(v.array_count))
        for k in range(len(names)):  # driver-loop: over the plan's checkpoint names (once per load)
            index.append(k)
    var tensors = Dict[String, CausalTensor]()
    for k in range(len(names)):  # driver-loop: over the plan's checkpoint names (once per load)
        var j = index[k]
        if not v.array_given(j):
            raise Error("ValueError: CausalLM.load_state_dict: missing key " + names[k])
        var m = v.array_view(j, names[k])
        if (m.dtype & MEMBER_DTYPE_MASK) != MEMBER_F32:
            raise Error("TypeError: CausalLM: tensor " + names[k] + " must be float32")
        var shape = v.array_shape(j)
        var n = m.rows * m.cols
        var data = List[Float32](unsafe_uninit_length=max(n, 1))
        if n > 0:
            unsafe_memcpy(dest=data.unsafe_ptr(), src=_F32P(unsafe_from_address=m.data), count=n)
        data.resize(n, Float32(0))
        tensors[names[k]] = CausalTensor(shape^, data^)
    var unused = List[String]()
    var kept_id = 0
    var format = slot[].pending_format
    var positions_given = slot[].pending_positions_given
    var positions = slot[].pending_positions
    var device = slot[].pending_device
    var profile = slot[].pending_profile
    var profile_given = slot[].pending_profile_given
    var profile_mask = slot[].pending_mask
    if slot[].heap != 0:
        ref old = _ModelPtr(unsafe_from_address=slot[].heap)[]
        kept_id = old.model_id
        format = old.weight_format
        positions_given = old.limited and old.kind_name != "transformer"
        positions = old.max_positions
        if old.kind_name == "transformer":
            positions_given = True
        device = old.device
        profile = old.profile
        profile_given = True
        profile_mask = old.profile_mask
        unused = old.unused.copy()
    var m = causal_core_build(p, tensors^, format, positions_given, positions, device, profile, profile_given,
                              unused^, slot[].config_text, profile_mask)
    if slot[].heap != 0:
        m.model_id = kept_id
        if slot[].parallel:
            _parallel_place(m, slot[].layer_devices)
        var old = _ModelPtr(unsafe_from_address=slot[].heap)
        causal_core_close(old[])
        old.unsafe_deinit_pointee()
        old.unsafe_write(m^)
    else:
        # lane w776: its store handle, as `_new` gives a loaded model's. Every model built here had the owner word 0, so a
        # decode state of one was taken by another, and one model's stream kept every other from loading weights
        m.model_id = handle
        if slot[].parallel:
            _parallel_place(m, slot[].layer_devices)  # CausalLM(plan, weights, devices=...) (lane w540-p4)
        _speed_notices(slot[], m.profile)  # lane old-python-core r2 F9: CausalLM(plan, weights)'s construction
        slot[].heap = _heap_model(m^)


def _named_fields(v: LmCall, var named: List[CausalNamed]) raises:
    """state_dict() and its kin as RESULT fields: `names` (TEXT, the checkpoint names in order), then one F32 field per
    tensor named by its checkpoint name."""
    var names = List[String](capacity=len(named))
    for ref t in named:  # small-loop(the model's tensors)
        names.append(t.name.copy())
    v.put(_text_list_field(String("names"), names))
    for i in range(len(named)):  # driver-loop: over the model's tensors (one field each)
        ref t = named[i]
        v.put(_words_field(t.name.copy(), MEMBER_F32, t.shape.copy(), Int(t.data.unsafe_ptr()), 4 * len(t.data)))
    _ = len(named)  # lane rt-seq: the tensors are read by address in the loop: alive past the last copy


def lm_causal_generate_ids(mut m: CausalCoreModel, var ids: List[Int32], b: Int, l: Int, maximum: Int,
                           o: CausalOptions) raises -> ResultArray:
    """CausalLM.generate's RESULT field `ids` (b x (l + written), int32): the core decode, then one copy of its words.
    The member's generate calls it; checks/native_tests/c_smoke_fixes_check.mojo drives it on a tiny in-memory model
    (lane leftovers-b: the Mojo driver of arm transformer/sabotage/c_generate_ids_shift.patch). Once per call."""
    var wrote = 0
    var out = causal_core_generate(m, ids^, b, l, maximum, o, wrote)
    var rows = b * o.returned if o.beams > 1 else b
    var shape: List[Int] = [rows, l + wrote]
    var field = _words_field(String("ids"), MEMBER_I32, shape^, Int(out.unsafe_ptr()), 4 * len(out))
    # lane rt-seq: `out` named again AFTER the copy (AGENTS.md part 6: Mojo frees a local at its last named use; the
    # argument `len(out)` was that use, so the list could be freed before `_words_field` copied it: smoke
    # cfcc7709c5 p3lm3 "CausalLM.generate: the prompt changed", the first ids read from a freed block)
    _ = len(out)
    return field^


def lm_causal_step_logits(mut m: CausalCoreModel, ids: List[Int32], b: Int, l: Int, wrote: Int) raises -> List[Float32]:
    """CausalLM.generate's output_logits / output_scores (task T17, Hugging Face's generate(..., output_logits=True,
    output_scores=True, return_dict_in_generate=True)): the logits the model gives each generated token, step-major
    (wrote, b, V) as Hugging Face's tuple of one (b, V) array per step. ONE forward of the model's own body (the
    forward method's, `causal_core_forward`, on the model's route: every column) over the generated sequences (b x
    (l + wrote): the prompt, then the new ids, a finished row's pad ids included), step t of row r read at position
    l - 1 + t, the position the token at l + t is chosen from. Only when asked (one forward over the whole sequence,
    once per call); a generate that asks for neither runs nothing more."""
    var v = m.v
    var total = l + wrote
    var steps = List[Float32](length=max(wrote * b * v, 1), fill=Float32(0))
    if wrote == 0 or b == 0:
        return steps^
    var whole = List[Float32](length=b * total * v, fill=Float32(0))
    var fresh = causal_core_allocate(m, b, total)
    causal_core_forward(m, fresh, ids, b, total, Int(whole.unsafe_ptr()))
    var src = whole.unsafe_ptr()
    var dst = steps.unsafe_ptr()
    for t in range(wrote):  # driver-loop: over the generated steps (one (b, V) block each)
        for r in range(b):  # small-loop(the batch rows: one row's V words each)
            unsafe_memcpy(dest=dst.unsafe_offset((t * b + r) * v), src=src.unsafe_offset((r * total + l - 1 + t) * v), count=v)
    _ = len(whole)  # read through `src` above (AGENTS.md part 6)
    return steps^


def lm_causal_attentions(m: CausalCoreModel, ids: List[Int32], b: Int, l: Int, wrote: Int) raises -> ResultArray:
    """CausalLM.generate's output_attentions (lane w1065), the RESULT field `attentions`: (layers, b, heads, T, T)
    float32 with T = l + wrote - 1, the positions the decode fed (the last id is chosen and never fed). Hugging Face's
    tuple holds the same rows: its step 0 is rows and columns [0, l), its step t row l - 1 + t over the columns before
    l + t. The maps are written into the field's own bytes. Only when asked, once a call."""
    var t = l + wrote - 1 if wrote > 0 else 0
    var heads = m.layers[0].n_heads
    var nbytes = 4 * m.n_layers * b * heads * t * t
    var data = List[UInt8](unsafe_uninit_length=max(nbytes, 4))
    causal_core_attention_maps(m, ids, b, l + wrote, t, Int(data.unsafe_ptr()))
    data.resize(nbytes, UInt8(0))
    var shape: List[Int] = [m.n_layers, b, heads, t, t]
    return _owned_field(String("attentions"), MEMBER_F32, shape^, data^)


def _search_fields(v: LmCall, mut m: CausalCoreModel, prompt: List[Int32], b: Int, l: Int, maximum: Int, o: CausalOptions,
                   want_scores: Bool, want_logits: Bool, want_maps: Bool) raises:
    """generate's RESULT fields of a beam search asked for its scores, logits or attentions (Hugging Face's
    GenerateBeamDecoderOnlyOutput): the sequences; with output_scores each one's score, the row of the batch each of its
    new ids was chosen from, and the processed scores of every step, all of the B num_beams rows the search ran. Once a call."""
    var found = causal_core_search(m, prompt, b, l, maximum, o)
    var rows = b * o.beams
    var steps = found.steps
    var returned = b * o.returned
    ref answer = found.answer
    v.put(_words_field(String("ids"), MEMBER_I32, [returned, l + answer.wrote], Int(answer.ids.unsafe_ptr()), 4 * len(answer.ids)))
    if want_scores:
        v.put(_words_field(String("sequences_scores"), MEMBER_F32, [returned], Int(answer.scores.unsafe_ptr()),
                           4 * len(answer.scores)))
        v.put(_words_field(String("beam_indices"), MEMBER_I32, [returned, answer.wrote], Int(answer.origins.unsafe_ptr()),
                           4 * len(answer.origins)))
    var paths = BeamPaths(found.state, found.prompt, b, o.beams, l, maximum, steps)
    var nbytes = 4 * steps * rows * m.v
    if want_scores or want_logits:
        var logits = causal_core_search_logits(m, paths, rows, l, steps)
        if want_scores:
            var scores = causal_core_search_scores(m, logits, paths, rows, l, steps, maximum, o)
            v.put(_words_field(String("scores"), MEMBER_F32, [steps, rows, m.v], Int(scores.unsafe_ptr()), nbytes))
            _ = len(scores)  # read through its address by the copy above
        if want_logits:
            v.put(_words_field(String("logits"), MEMBER_F32, [steps, rows, m.v], Int(logits.unsafe_ptr()), nbytes))
        _ = len(logits)
    if want_maps:
        var t = l + steps - 1 if steps > 0 else 0
        var heads = m.layers[0].n_heads
        var data = List[UInt8](length=4 * m.n_layers * rows * heads * t * t, fill=UInt8(0))
        if steps > 0:
            causal_core_search_maps(m, paths, rows, l, steps, Int(data.unsafe_ptr()))
        v.put(_owned_field(String("attentions"), MEMBER_F32, [m.n_layers, rows, heads, t, t], data^))
    _ = len(found.state)  # the answer's lists are read by address by the copies above


def lm_causal_stream_ids(mut m: CausalCoreModel, mut s: CausalCoreStream, count: Int) raises -> ResultArray:
    """GenerationStream.read's answer of a token stream, the RESULT field `value` its schema row declares (b x written,
    int32; audit w1035a: it was named `ids`, and every language that reads an output by its declared name found none, so
    Python's read answered None): the stream's next ids, one copy of their words. The member's read calls it;
    checks/native_tests/c_smoke_fixes_check.mojo drives it (lane leftovers-b: arm transformer/sabotage/c_stream_ids_shift.patch). Once per read."""
    var b = s.batch()
    var ids = causal_core_read_ids(m, s, count)
    var wrote = len(ids) // b if b > 0 else 0
    var shape: List[Int] = [b, wrote]
    var field = _words_field(String("value"), MEMBER_I32, shape^, Int(ids.unsafe_ptr()), 4 * len(ids))
    _ = len(ids)  # lane rt-seq: alive past the copy (GenerationStream.read differed from generate)
    return field^


def _causal_lm_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    if query >= LM_M_LOAD_STATE_DICT:  # (one compare for the forward, step and generation methods below it)
        if query == LM_M_LOAD_STATE_DICT:
            _load_state_dict(slot, v, call[].state)
            return
        if query == LM_M_TO_TEXT:
            # never refused: a model whose weights have not come says so
            v.put(_json_field(String("value"), _bytes(causal_unloaded_repr(slot[].config_text, slot[].pending_format)
                if slot[].heap == 0 else causal_core_repr(_ModelPtr(unsafe_from_address=slot[].heap)[]))))
            return
    var m = _model_of(slot)
    if query == LM_M_FORWARD or query == LM_M_STEP:
        var step = query == LM_M_STEP
        var ids = List[Int32]()
        var b = 0
        var l = 0
        _ids_of(v, 0, m[].v, step, ids, b, l)
        # the logits are written into the RESULT field's own bytes (moved into it below: no second copy)
        var nbytes = 4 * b * l * m[].v
        var logits = List[UInt8](unsafe_uninit_length=max(nbytes, 4))
        if v.given(0):
            var st = v.state_of(0, LM_CAUSAL_KIND_STATE, String("state"))
            causal_core_forward(m[], _state_heap(st)[], ids, b, l, Int(logits.unsafe_ptr()))
        else:
            if step:
                raise Error("CausalLM.step: state is required")
            var fresh = causal_core_allocate(m[], b, l)
            causal_core_forward(m[], fresh, ids, b, l, Int(logits.unsafe_ptr()))
        logits.resize(nbytes, UInt8(0))
        var shape: List[Int] = [b, m[].v] if step else [b, l, m[].v]
        v.put(_owned_field(String("logits"), MEMBER_F32, shape^, logits^))
        return
    if query == LM_M_ALLOCATE:
        var b = v.int(0, "CausalLM: batch_size and max_tokens must be integers")
        var cap = v.int(1, "CausalLM: batch_size and max_tokens must be integers")
        _mint_state(call, causal_core_allocate(m[], b, cap))
        return
    if query == LM_M_RESET:
        var st = v.state_of(0, LM_CAUSAL_KIND_STATE, String("state"))
        causal_core_reset(m[], _state_heap(st)[])
        return
    if query == LM_M_GENERATE or query == LM_M_STREAM:
        var ids = List[Int32]()
        var b = 0
        var l = 0
        _ids_of(v, 0, m[].v, False, ids, b, l)
        var o = _options_of(v, 1, m[].v, slot[].generation)
        var maximum = _new_tokens_of(v, 0, slot, l)
        _settings_of(v, 8 if query == LM_M_STREAM else 13, 19 if query == LM_M_STREAM else 31, query == LM_M_GENERATE,
                     slot[].generation, l, o)
        if query == LM_M_GENERATE:
            _several(v, 26, slot[].generation, ids, b, l, o)
        elif slot[].generation.returned > 1:
            raise Error("ValueError: generation: the model's " + slot[].generation.file + " sets num_return_sequences "
                        + String(slot[].generation.returned) + "; a stream has one continuation of a row: call CausalLM.generate")
        if query == LM_M_STREAM:
            _mint_stream(call, causal_stream_new(m[], ids^, b, l, maximum, o))
            return
        # generate(..., resident): resident=True keeps the door's admission (:2849-2864) and returns the ids the
        # default decode returns (its docstring's promise)
        if v.given(8) and v.boolean(8, "TypeError: resident must be a bool"):
            # lane old-python-core r2 F15: the door's order (bindings/causal_lm_public_door.mojo:2857-2864), decided
            # from the model's route word (resolved once at its build/placement): a model placed by `devices` first;
            # then greedy / eos; then any route that is not the resident session program (the host column's every
            # model, a GPU model without the resident sessions). Once per generate call.
            if m[].route == CAUSAL_CORE_ROUTE_PLACED:
                raise Error("generation: resident=True decodes on one device; a CausalLM whose layers are placed on "
                            + "several devices (devices=...) decodes layer by layer on their devices: pass "
                            + "resident=False")
            if (not o.greedy and not v.given(1)) or (len(o.eos) > 0 and not v.given(6)):
                raise Error("generation: resident=True decodes greedily to max_new_tokens, and the model's "
                    + slot[].generation.file + " sets " + ("do_sample" if not o.greedy and not v.given(1) else "eos_token_id")
                    + ": pass do_sample=False and eos_token_id=[]")
            if not o.greedy or len(o.eos) > 0:
                raise Error("generation: resident=True decodes greedily to max_new_tokens; it takes do_sample=False and no eos_token_id")
            if o.beams > 1:
                raise Error("generation: resident=True decodes greedily to max_new_tokens; it takes num_beams=1")
            if m[].route != CAUSAL_CORE_ROUTE_RESIDENT:
                raise Error("generation: resident=True needs a GPU model whose numeric profile and norm have resident decode sessions")
        # task T17: Hugging Face's output_scores / output_logits / output_attentions / return_dict_in_generate (params
        # 9 .. 12), read once per call. The RESULT is always Hugging Face's GenerateDecoderOnlyOutput (ids its
        # sequences), so return_dict_in_generate is accepted as given and changes nothing
        var want_scores = v.given(9) and v.boolean(9, "TypeError: generation: output_scores must be a bool")
        var want_logits = v.given(10) and v.boolean(10, "TypeError: generation: output_logits must be a bool")
        var want_maps = v.given(11) and v.boolean(11, "TypeError: generation: output_attentions must be a bool")
        if want_maps and m[].kind != NNB_TRANSFORMER:
            raise Error("ValueError: generation: output_attentions=True needs attention layers; a " + m[].kind_name
                + " model has none")
        if v.given(12):
            _ = v.boolean(12, "TypeError: generation: return_dict_in_generate must be a bool")
        var warped = want_scores and (o.rules.read_by(o.greedy)
            or (not o.greedy and not (o.temperature == 1.0 and o.top_k == 0 and o.top_p == 1.0)))
        if o.beams > 1 and (want_scores or want_logits or want_maps):
            _search_fields(v, m[], ids, b, l, maximum, o, want_scores, want_logits, want_maps)
            return
        if want_scores:
            # (the two are a beam search's: empty, the core leaves them out)
            v.put(_owned_field(String("sequences_scores"), MEMBER_F32, [0], List[UInt8]()))
            v.put(_owned_field(String("beam_indices"), MEMBER_I32, [0, 0], List[UInt8]()))
        if want_scores or want_logits or want_maps:
            var wrote = 0
            var sequences = causal_core_generate(m[], ids^, b, l, maximum, o, wrote)
            var shape: List[Int] = [b, l + wrote]
            v.put(_words_field(String("ids"), MEMBER_I32, shape^, Int(sequences.unsafe_ptr()), 4 * len(sequences)))
            if not (want_scores or want_logits):
                v.put(lm_causal_attentions(m[], sequences, b, l, wrote))
                return
            var steps = lm_causal_step_logits(m[], sequences, b, l, wrote)
            var nbytes = 4 * wrote * b * m[].v
            if want_scores:
                # without a warper, Hugging Face's processed scores are the logits themselves; with one (lane w1047) the
                # scores the sampler drew from
                var s_shape: List[Int] = [wrote, b, m[].v]
                if warped and wrote > 0 and b > 0:
                    var scores = causal_core_warped_scores(m[], steps, sequences, wrote, b, l, maximum, o)
                    v.put(_words_field(String("scores"), MEMBER_F32, s_shape^, Int(scores.unsafe_ptr()), nbytes))
                    _ = len(scores)
                else:
                    v.put(_words_field(String("scores"), MEMBER_F32, s_shape^, Int(steps.unsafe_ptr()), nbytes))
            if want_logits:
                var l_shape: List[Int] = [wrote, b, m[].v]
                v.put(_words_field(String("logits"), MEMBER_F32, l_shape^, Int(steps.unsafe_ptr()), nbytes))
            _ = len(steps)  # read through their addresses by the copies above (AGENTS.md part 6)
            if want_maps:
                v.put(lm_causal_attentions(m[], sequences, b, l, wrote))
            _ = len(sequences)
            return
        v.put(lm_causal_generate_ids(m[], ids^, b, l, maximum, o))
        return
    if query == LM_M_GENERATE_TEXT or query == LM_M_STREAM_TEXT:
        # generate_text / stream_text(text, max_new_tokens, *, tokenizer, ...) (:4132-4186): the text encoded with
        # its template and its special tokens, as encode's defaults (Hugging Face's text-generation call), one row; a
        # stream holding the tokenizer
        var text = v.text(0, "text")
        var tok = _tokenizer_of(v, 2)
        var ids64 = hf_tok_encode(tok[], _bytes(text), True, True, True)
        var prompt = List[Int32](capacity=len(ids64))
        for k in range(len(ids64)):  # small-loop(the prompt's ids, once per call)
            if ids64[k] < 0 or ids64[k] >= m[].v:
                raise Error("generation: ids must be in [0, " + String(m[].v) + "); invalid id at flat index " + String(k))
            prompt.append(Int32(ids64[k]))
        var l = len(prompt)
        if l < 1:
            raise Error("generation: ids must be nonempty, with one token per row for step")
        var o = _options_of(v, 3, m[].v, slot[].generation)
        var maximum = _new_tokens_of(v, 1, slot, l)
        _settings_of(v, 10, 23 if query == LM_M_GENERATE_TEXT else 21, query == LM_M_GENERATE_TEXT, slot[].generation, l, o)
        if slot[].generation.returned > 1:
            raise Error("ValueError: generation: the model's " + slot[].generation.file + " sets num_return_sequences "
                        + String(slot[].generation.returned) + "; a text call answers one continuation: call CausalLM.generate")
        if o.beams > 1:
            var wrote = 0
            var best = causal_core_generate(m[], prompt^, 1, l, maximum, o, wrote)
            var tail = List[Int](capacity=wrote)
            for k in range(l, l + wrote):  # small-loop(the continuation's ids)
                var ends = False
                for j in range(len(o.eos)):  # small-loop(the end ids)
                    ends = ends or Int(best[k]) == o.eos[j]
                if not ends:
                    tail.append(Int(best[k]))
            v.put(_json_field(String("text"), _replace_decode(hf_tok_decode_bytes(tok[], tail))))
            return
        var s = causal_stream_new(m[], prompt^, 1, l, maximum, o)
        s.tokenizer = _handle_of(v, 2)
        # CARE (audit-lm): the tokenizer's fingerprint (a SHA-256 over its whole vocabulary) is taken only when a
        # checkpoint needs it (`state_dict`, `_stream_fingerprint`), as the door's snapshot does; the old code hashed
        # the vocabulary on every generate_text / stream_text call
        if query == LM_M_STREAM_TEXT:
            _mint_stream(call, s^)
            return
        var ids = causal_core_read_ids(m[], s, max(1, s.max_new))
        var decoded = hf_tok_decode_bytes(tok[], causal_text_ids(s, ids))
        var out = List[UInt8]()
        causal_text_chunk(s, ids, 1, len(ids), decoded, out)
        v.put(_json_field(String("text"), _replace_decode(out)))
        return
    if query == LM_M_RESUME:
        # lane lm3c: the checkpoint in the Python form, its keys a named array block (views: read in place)
        var fields = List[CausalNamedArray](capacity=v.array_count)
        for i in range(v.array_count):  # small-loop(the checkpoint's keys, once per call)
            if not v.array_given(i):
                continue
            var view = v.array_view(i, String("checkpoint"))
            fields.append(CausalNamedArray(v.array_key(i), view.data, v.array_shape(i), view.dtype))
        var tok_handle = 0
        var fingerprint = String()
        if v.given(0):
            var tok = _tokenizer_of(v, 0)
            tok_handle = _handle_of(v, 0)
            fingerprint = hf_tok_fingerprint(tok[])
        _mint_stream(call, causal_stream_resume(m[], fields^, tok_handle, fingerprint))
        return
    if query == LM_M_STATE_DICT or query == LM_M_PARAMETERS or query == LM_M_NAMED_PARAMETERS:
        _named_fields(v, causal_core_state_dict(m[]))
        return
    if query == LM_M_VENDOR:
        v.put(_json_field(String("value"), _bytes(member_used_vendor_name(MEMBER_ROUTE_VENDOR))))
        return
    if query == LM_M_MODE:
        v.put(_json_field(String("value"), _bytes(member_used_mode_name(MEMBER_ROUTE_MODE))))
        return
    if query == LM_M_BLOCKS:
        # CausalLM.blocks (lane lm3c): the property's tuple item `index` as an NN_BLOCK state (NN3's member: forward,
        # step, state_dict, digest_ ... of that block), made from the layer's record: its options, weights, parts and
        # planes as the model holds them, its device handles not shared (a block opens its own sessions). It holds
        # the model (schema "holds": "self").
        var count = m[].n_layers
        var i = v.int(0, "tuple indices must be integers or slices, not str")
        if i < 0:
            i += count
        if i < 0 or i >= count:
            raise Error("IndexError: tuple index out of range")
        var blk = m[].layers[i].copy()
        blk.device_session = 0
        blk.prefill = 0
        blk.prefill_caps = -2
        blk.resident = 0
        blk.resident_pin = 0
        blk.held_by = 0
        var kind = blk.kind
        call[].out_state = nn_block_mint(blk^)
        call[].out_state_kind = kind
        return
    # (lane core8: the query-15 refusal is deleted: CausalLM.check (query 15) never reaches the member, the C root
    # answers it with the core check, capi `_causal_check_call`)
    member_unsupported("CausalLM", MEMBER_OP_TRANSFORM)


def _handle_of(v: LmCall, i: Int) raises -> Int:
    """This store's handle of the ESTIMATOR value i (a stream keeps its tokenizer by it)."""
    var val = v.at(i)
    return member_state_at(_FAMILY, Int(val.handles[0]))[].state


def _replace_decode(raw: List[UInt8]) raises -> List[UInt8]:
    """`tokenizer_decode_utf8(prefix, 'replace')`: the complete prefix decoded with errors='replace'."""
    var out = List[UInt8](capacity=len(raw))
    utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), utf8_policy_code(String("replace")), out)
    _ = len(raw)
    return out^


# ---------------------------------------------------------------- GenerationStream's methods


def _stream_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var s = _StreamPtr(unsafe_from_address=slot[].heap)
    if query == LM_S_INFO:
        v.put(_json_field(String("value"), causal_stream_info_json(s[])))
        return
    var model_slot = _kind_slot(s[].owner, LM_CAUSAL_KIND_CAUSAL_LM, String("the stream's model"))
    var m = _model_of(model_slot)
    if query == LM_S_READ:
        var count = v.int(0, "generation: max_tokens must be an integer")
        if s[].tokenizer == 0:
            v.put(lm_causal_stream_ids(m[], s[], count))
            return
        var b = s[].batch()
        var ids = causal_core_read_ids(m[], s[], count)
        var wrote = len(ids) // b if b > 0 else 0
        var tok_slot = _kind_slot(s[].tokenizer, LM_CAUSAL_KIND_TOKENIZER, String("the stream's tokenizer"))
        var tok = _TokPtr(unsafe_from_address=tok_slot[].heap)
        var decoded = hf_tok_decode_bytes(tok[], causal_text_ids(s[], ids))
        var out = List[UInt8]()
        causal_text_chunk(s[], ids, b, wrote, decoded, out)
        # one TEXT value under the declared name, as decode answers its text: every language reads it as its string
        var text = _replace_decode(out)
        text.append(UInt8(0))
        v.put(ResultArray(String("value"), SCHEMA_DTYPE_TEXT, 0, 1, 0, text^))
        return
    if query == LM_S_STATE_DICT:
        # lane lm3c: the Python form, one RESULT field per key of the door's dict (the bytes move into the field)
        if s[].tokenizer != 0 and s[].tokenizer_fingerprint == "":
            # a text stream's tokenizer fingerprint, taken once per stream at its first checkpoint (a tokenizer is
            # immutable; a resumed stream carries the checked one)
            var fp_slot = _kind_slot(s[].tokenizer, LM_CAUSAL_KIND_TOKENIZER, String("the stream's tokenizer"))
            s[].tokenizer_fingerprint = hf_tok_fingerprint(_TokPtr(unsafe_from_address=fp_slot[].heap)[])
        var fields = causal_stream_snapshot(m[], s[])
        for i in range(len(fields)):  # small-loop(the checkpoint's keys, once per call)
            var data = List[UInt8]()
            swap(data, fields[i].data)
            var shape = fields[i].shape.copy()
            var rank = len(shape)
            var rows = shape[0] if rank > 0 else 1
            var cols = 0
            if rank > 1:
                cols = 1
                for k in range(1, rank):  # small-loop(the field's axes)
                    cols *= shape[k]
            var field = ResultArray(fields[i].name.copy(), fields[i].dtype, rank, rows, cols, data^)
            if rank > 2:
                field.shape = shape^
            v.put(field^)
        return
    member_unsupported("GenerationStream", MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- models.Tokenizer's methods


def _ids_array(v: LmCall, i: Int) raises -> List[Int]:
    """Integer ids from array i (any integer dtype)."""
    var x = v.array_view(i, "ids")
    var code = x.dtype & MEMBER_DTYPE_MASK
    var n = x.rows * x.cols
    var out = List[Int](capacity=n)
    if code == MEMBER_I64:
        var p = _I64P(unsafe_from_address=x.data)
        for k in range(n):  # small-loop(the ids of one call: the door's `_ids` reading)
            out.append(Int(p[unsafe_offset=k]))
    elif code == MEMBER_I32:
        var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=x.data)
        for k in range(n):  # small-loop(the ids of one call)
            out.append(Int(p[unsafe_offset=k]))
    else:
        raise Error("TypeError: tokenizer ids must be integers")
    return out^


def _bytes_input(v: LmCall, final_index: Int, array_index: Int) raises -> List[UInt8]:
    """A text-or-bytes input: the array (U8) when given, else the TEXT final's UTF-8 bytes."""
    if v.array_given(array_index):
        var x = v.array_view(array_index, "data")
        var n = x.rows * x.cols
        # one block copy (the door's `_bytes` copy), not a byte-by-byte append
        var out = List[UInt8](unsafe_uninit_length=max(n, 1))
        if n > 0:
            unsafe_memcpy(dest=out.unsafe_ptr(), src=_U8P(unsafe_from_address=x.data), count=n)
        out.resize(n, UInt8(0))
        return out^
    # a text holding a NUL byte comes as a TREE of one TEXT leaf with its length (capi/mojolearn_core.h "A TEXT LEAF
    # WITH ITS LENGTH"): a plain TEXT value ends at its NUL. Only the tokenizer's text takes it; a path never does
    var value = v.borrow(final_index)
    if (value[].kind == _VALUE_TREE and len(value[].exact) == 2 and len(value[].texts) == 1
            and (Int(value[].exact[0]) & 255) == SCHEMA_VALUE_TEXT):
        return _bytes(value[].texts[0])
    return _bytes(v.text(final_index, "text"))


#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE (restated as core/member_schema.mojo does:
#: that module imports the host door, which this member does not take)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_ARRAY = 23

# WHAT EACH LANGUAGE SENDS for the batch calls (read 2026-12-16 in the adapters; the reader below takes every form):
#   a list of str      Python list / tuple of str, Julia Vector{String}, R character vector of length != 1: TEXTS;
#                      R list("a", "b"): a TREE list of TEXT leaves; an empty list: Python [] an empty NUMBERS,
#                      Julia String[] and R list() an empty TREE list
#   a list of bytes    Python list of bytes, Julia Vector{Vector{UInt8}}, R list of raw vectors: BYTES
#   id sequences       Python list of lists / tuples of int, Julia Vector{Vector{Int}}, R list(1:3, 4:5): a TREE of
#                      lists of INT leaves; R doubles list(c(1, 2), 3): FLOAT leaves (untyped) and a length-1 vector as
#                      ONE leaf (R has no scalar apart from a vector of one): read as a one-id sequence; a 2-D integer
#                      array (NumPy, Julia Matrix{Int}, R integer matrix): INTEGERS / ARRAY with cols > 0, each row one
#                      sequence; a list of NumPy arrays carries ARRAY nodes with no array block (a method call has
#                      none): refused naming the sequence
#   one item           one str (TEXT), one sequence of ids (NUMBERS / 1-D array): refused naming it ("use encode" /
#                      "use decode")


def _batch_texts(v: LmCall, mut texts: List[List[UInt8]]) raises -> Bool:
    """encode_batch's `texts` (final 0): a list of str (a TEXTS value, or a TREE list of TEXT leaves: each text's
    UTF-8, normalized as encode normalizes a str) or a list of bytes (a BYTES value: each item as encode_bytes takes
    it); an empty list is an empty batch. Returns whether the items are texts. One copy of each item's bytes, once per
    call."""
    var value = v.borrow(0)
    var kind = value[].kind
    if kind == SCHEMA_VALUE_NUMBERS and len(value[].numbers) == 0:
        return True  # an empty list (Python's [] travels as an empty NUMBERS value)
    if kind == _VALUE_TREE and len(value[].exact) >= 2:
        # a TREE list whose children are TEXT leaves (R's list("a", "b"); an empty list from Julia or R)
        var nodes = len(value[].exact) // 2
        var root = Int(value[].exact[0])
        if (root & 255) != _TREE_LIST and (root & 255) != _TREE_TUPLE:
            raise Error("TypeError: encode_batch takes a list of str or a list of bytes (one kind for the whole list)")
        var count = root >> 8
        if count + 1 > nodes or len(value[].texts) < nodes:
            raise Error("ValueError: encode_batch: the texts' layout is cut short")
        for k in range(count):  # driver-loop: over the caller's texts (leaves: child k is node 1 + k)
            if (Int(value[].exact[2 * (1 + k)]) & 255) != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: encode_batch: text " + String(k) + " is not a str (one kind for the whole list)")
            texts.append(_bytes(value[].texts[1 + k]))
        return True
    if kind == SCHEMA_VALUE_BYTES and len(value[].exact) == len(value[].texts):
        for k in range(len(value[].texts)):  # driver-loop: over the caller's items (each one copy)
            var view = value[].texts[k].as_bytes()
            var size = Int(value[].exact[k])
            var item = List[UInt8](capacity=max(size, 1))
            for i in range(size):  # small-loop(one item's bytes)
                item.append(view[i])
            texts.append(item^)
        return False
    if kind == SCHEMA_VALUE_TEXT and len(value[].texts) > 0:
        for k in range(len(value[].texts)):  # driver-loop: over the caller's texts (each one copy of its UTF-8)
            texts.append(_bytes(value[].texts[k]))
        return True
    if kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: encode_batch takes a list of texts, got one str: use encode for one text")
    raise Error("TypeError: encode_batch takes a list of str or a list of bytes (one kind for the whole list)")


def _tree_id(value: MutPointer[SchemaValue, MutUntrackedOrigin], node: Int, s: Int, i: Int) raises -> Int:
    """The id at TREE node `node` (position i of sequence s): an INT leaf's exact value, or a FLOAT leaf (R's doubles)
    holding a whole number; anything else refused naming the sequence and the position."""
    var leaf = Int(value[].exact[2 * node]) & 255
    if leaf == SCHEMA_VALUE_INT:
        return Int(value[].exact[2 * node + 1])
    if leaf == SCHEMA_VALUE_FLOAT:
        var x = value[].numbers[node]
        if x == x and x > -9.2e18 and x < 9.2e18 and Float64(Int(x)) == x:
            return Int(x)
    raise Error("TypeError: decode_batch: sequence " + String(s) + " holds an id that is not an integer at position "
                + String(i))


def _batch_ids(v: LmCall, mut ids: List[Int], mut lengths: List[Int]) raises:
    """decode_batch's `batch` (final 0): a list of id sequences (a TREE value: a list of lists of ints, a whole-number
    leaf read as a one-id sequence) or a 2-D integer array (each row one sequence), into the ids back to back and each
    sequence's length; an empty list is an empty batch; one sequence given alone is refused naming it. Once per call,
    over the ids."""
    var value = v.borrow(0)
    var kind = value[].kind
    if kind == SCHEMA_VALUE_NUMBERS and len(value[].numbers) == 0:
        return
    if kind == SCHEMA_VALUE_NUMBERS or (kind == SCHEMA_VALUE_ARRAY and value[].cols == 0):
        raise Error("TypeError: decode_batch takes a list of id sequences, got one sequence of ids: use decode for one"
                    + " sequence, or give [ids]")
    if kind == SCHEMA_VALUE_ARRAY and value[].cols > 0:
        var exact = len(value[].exact) > 0
        var n = len(value[].exact) if exact else len(value[].numbers)
        var cols = value[].cols
        for _ in range(n // cols):  # driver-loop: over the caller's sequences (the array's rows)
            lengths.append(cols)
        for k in range(n):  # small-loop(the batch's ids: one conversion each)
            if exact:
                ids.append(Int(value[].exact[k]))
            else:
                var x = value[].numbers[k]
                if x != x or Float64(Int(x)) != x:
                    raise Error("TypeError: decode_batch: the ids must be integers")
                ids.append(Int(x))
        return
    if kind == _VALUE_TREE and len(value[].exact) >= 2:
        var nodes = len(value[].exact) // 2
        var root = Int(value[].exact[0])
        if (root & 255) != _TREE_LIST and (root & 255) != _TREE_TUPLE:
            raise Error("TypeError: decode_batch takes a list of id sequences")
        var count = root >> 8
        if len(value[].numbers) < nodes:
            raise Error("ValueError: decode_batch: the batch's layout is cut short")
        var j = 1
        for s in range(count):  # driver-loop: over the caller's sequences (the tree's children, pre-order)
            if j >= nodes:
                raise Error("ValueError: decode_batch: the batch's layout is cut short")
            var head = Int(value[].exact[2 * j])
            var hk = head & 255
            if hk == _TREE_LIST or hk == _TREE_TUPLE:
                var m = head >> 8
                if j + m >= nodes:
                    raise Error("ValueError: decode_batch: the batch's layout is cut short")
                for i in range(m):  # small-loop(one sequence's ids; a container leaf is refused before it is skipped)
                    ids.append(_tree_id(value, j + 1 + i, s, i))
                lengths.append(m)
                j += 1 + m
            elif hk == SCHEMA_VALUE_INT or hk == SCHEMA_VALUE_FLOAT:
                # one number where a sequence is: a one-id sequence (R's length-1 vector, which R cannot tell from
                # a number)
                ids.append(_tree_id(value, j, s, 0))
                lengths.append(1)
                j += 1
            elif hk == _TREE_ARRAY:
                raise Error("TypeError: decode_batch: sequence " + String(s) + " is an array inside a list: give the"
                            + " sequences as lists of ints, or all of them as one 2-D integer array")
            else:
                raise Error("TypeError: decode_batch: sequence " + String(s) + " is not a list of ids")
        return
    raise Error("TypeError: decode_batch takes a list of id sequences (lists of ints) or a 2-D integer array")


def _tokenizer_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var v = LmCall(call)
    var t = _TokPtr(unsafe_from_address=slot[].heap)
    if query == LM_T_ENCODE or query == LM_T_ENCODE_BYTES:
        var data: List[UInt8]
        var ids: List[Int]
        if query == LM_T_ENCODE:
            data = _bytes_input(v, 0, 0)
            var is_text = not v.array_given(0)
            var add = v.boolean(1, "TypeError: add_special_tokens requires an exact bool")
            var allow = not v.boolean(2, "TypeError: split_special_tokens requires an exact bool")
            ids = hf_tok_encode(t[], data, is_text, add, allow)
        else:
            data = _bytes_input(v, 0, 0)
            var allow = not v.boolean(1, "TypeError: split_special_tokens requires an exact bool")
            ids = hf_tok_encode(t[], data, False, False, allow)
        v.put(_i64_field(String("ids"), ids))
        return
    if query == LM_T_DECODE:
        var errors = v.text(1, "errors")
        var ids = _ids_array(v, 0)
        if v.boolean(0, "TypeError: skip_special_tokens requires an exact bool"):
            var whole: List[Int] = [len(ids)]
            ids = hf_tok_without_special(t[], ids, whole, False)
        var out = hf_tok_decode(t[], ids, errors)
        # (the one TEXT value itself: a U8 field's trailing NULs are padding, a decoded text's are text)
        out.append(UInt8(0))
        v.put(ResultArray(String("text"), SCHEMA_DTYPE_TEXT, 0, 1, 0, out^))
        return
    if query == LM_T_DECODE_BYTES:
        var out = hf_tok_decode_bytes(t[], _ids_array(v, 0))
        var shape: List[Int] = [len(out)]
        v.put(_words_field(String("data"), MEMBER_U8, shape^, Int(out.unsafe_ptr()), len(out)))
        _ = len(out)  # lane rt-seq: alive past the copy (the generate fix's rule)
        return
    if query == LM_T_ENCODE_BATCH:
        var texts = List[List[UInt8]]()
        var is_text = _batch_texts(v, texts)
        var add = v.boolean(1, "TypeError: add_special_tokens requires an exact bool")
        var allow = not v.boolean(2, "TypeError: split_special_tokens requires an exact bool")
        var counts = List[Int]()
        var ids = hf_tok_encode_batch(t[], texts, is_text, add, allow, counts)
        v.put(_i64_field(String("ids"), ids))
        v.put(_i64_field(String("counts"), counts))
        return
    if query == LM_T_DECODE_BATCH:
        var ids = List[Int]()
        var lengths = List[Int]()
        _batch_ids(v, ids, lengths)
        var errors = v.text(2, "errors")
        if v.boolean(1, "TypeError: skip_special_tokens requires an exact bool"):
            ids = hf_tok_without_special(t[], ids, lengths, True)
        var sizes = List[Int]()
        var joined = hf_tok_decode_batch(t[], ids, lengths, errors, sizes)
        var shape: List[Int] = [len(joined)]
        v.put(_owned_field(String("data"), MEMBER_U8, shape^, joined^))
        v.put(_i64_field(String("lengths"), sizes))
        return
    if query == LM_T_TO_TEXT:
        v.put(_json_field(String("value"), _bytes(hf_tok_repr(t[]))))
        return
    if query == LM_T_PRETOKENIZE:
        var data = _bytes_input(v, 0, 0)
        var offsets = hf_tok_pretokenize(t[], data)
        var bshape: List[Int] = [len(data)]
        # the input bytes move into their field (the old code copied them once more)
        v.put(_owned_field(String("bytes"), MEMBER_U8, bshape^, data^))
        v.put(_i64_field(String("offsets"), offsets))
        return
    member_unsupported("Tokenizer", MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- EXPORT (the attributes)


def _text_view(slot: _SlotPtr, call: _CallPtr, text: String, present: Bool):
    """A TEXT block: the UTF-8 value NUL-ended (1 x bytes), or 0 x 0 for None (core/member_schema_run.mojo's TEXT
    block reading)."""
    slot[].view_bytes = List[UInt8]()
    if not present:
        call[].dst = MemberMatrix(Int(slot[].view_bytes.unsafe_ptr()), 0, 0, MEMBER_U8)
        return
    var view = text.as_bytes()
    var n = len(view)
    # one block copy and the NUL (the old code appended byte by byte, reallocating as it grew)
    slot[].view_bytes = List[UInt8](unsafe_uninit_length=n + 1)
    if n > 0:
        unsafe_memcpy(dest=slot[].view_bytes.unsafe_ptr(), src=view.unsafe_ptr(), count=n)
    slot[].view_bytes[n] = UInt8(0)
    call[].dst = MemberMatrix(Int(slot[].view_bytes.unsafe_ptr()), 1, len(slot[].view_bytes), MEMBER_U8)


def _int_view(slot: _SlotPtr, call: _CallPtr, values: List[Int]):
    slot[].view_ints = List[Int64](capacity=len(values))
    for k in range(len(values)):  # small-loop(the words of one attribute)
        slot[].view_ints.append(Int64(values[k]))
    call[].dst = MemberMatrix(Int(slot[].view_ints.unsafe_ptr()), 1, len(values), MEMBER_I64)


def _none_view(slot: _SlotPtr, call: _CallPtr):
    """An attribute whose value is None: 0 x 0."""
    slot[].view_ints = List[Int64]()
    call[].dst = MemberMatrix(Int(slot[].view_ints.unsafe_ptr()), 0, 0, MEMBER_I64)


def _float_view(slot: _SlotPtr, call: _CallPtr, value: Float64):
    slot[].view_floats = [value]
    call[].dst = MemberMatrix(Int(slot[].view_floats.unsafe_ptr()), 1, 1, MEMBER_F64)


def _export_model(slot: _SlotPtr, call: _CallPtr, k: Int) raises:
    """CausalLM's attributes: 0 kind, 1 model_type, 2 numeric_profile, 3 device, 4 weight_format, 5 digest_, 6 plan
    (JSON), 7 d_model, 8 vocab_size, 9 n_layers, 10 max_positions (None: 0 x 0), 11 norm_eps, 12 unused_names (JSON),
    13 config (JSON)."""
    var m = _model_of(slot)
    if k == 0:
        _text_view(slot, call, m[].kind_name, True)
    elif k == 1:
        _text_view(slot, call, m[].model_type, True)
    elif k == 2:
        _text_view(slot, call, m[].profile, True)
    elif k == 3:
        _text_view(slot, call, m[].device, True)
    elif k == 4:
        _text_view(slot, call, m[].weight_format, True)
    elif k == 5:
        _text_view(slot, call, causal_core_digest(m[]), True)
    elif k == 6:
        _text_view(slot, call, m[].plan_text, True)
    elif k == 7:
        _int_view(slot, call, [m[].d])
    elif k == 8:
        _int_view(slot, call, [m[].v])
    elif k == 9:
        _int_view(slot, call, [m[].n_layers])
    elif k == 10:
        if m[].limited:
            _int_view(slot, call, [m[].max_positions])
        else:
            _none_view(slot, call)
    elif k == 11:
        _float_view(slot, call, m[].norm_eps)
    elif k == 12:
        var doc = JsonDoc()
        var a = json_add_array(doc)
        for ref n in m[].unused:  # small-loop(the checkpoint's unused names)
            json_push(doc, a, json_add_string(doc, n))
        var out = List[UInt8]()
        json_write(doc, a, out)
        _text_view(slot, call, String(StringSlice(unsafe_from_utf8=Span(out))), True)
    elif k == 13:
        var p = causal_plan_view(m[].plan_text)
        var node = p.node("config")
        var out = List[UInt8]()
        if node >= 0:
            json_write(p.doc, node, out)
        _text_view(slot, call, String(StringSlice(unsafe_from_utf8=Span(out))), node >= 0)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CausalLM has no block " + String(k))


def _export_tokenizer(slot: _SlotPtr, call: _CallPtr, k: Int) raises:
    """models.Tokenizer's attributes: 0 pattern, 1 normalizer (None), 2 source, 3 n_vocab, 4 n_ranks, 5 bos_token_id
    (None), 6 eos_token_id (None), 7 unicode_version, 8 bos_ids, 9 eos_ids, 10 added (JSON {content: id}), 11 device
    (None), 12 fingerprint (the generation checkpoint's tokenizer word)."""
    var t = _TokPtr(unsafe_from_address=slot[].heap)
    if k == 0:
        _text_view(slot, call, t[].pattern, True)
    elif k == 1:
        _text_view(slot, call, t[].normalizer, t[].normalizer.byte_length() > 0)
    elif k == 2:
        _text_view(slot, call, t[].source, True)
    elif k == 3:
        _int_view(slot, call, [t[].n_vocab])
    elif k == 4:
        _int_view(slot, call, [t[].n_ranks])
    elif k == 5:
        if t[].bos_token_id >= 0:
            _int_view(slot, call, [t[].bos_token_id])
        else:
            _none_view(slot, call)
    elif k == 6:
        if t[].eos_token_id >= 0:
            _int_view(slot, call, [t[].eos_token_id])
        else:
            _none_view(slot, call)
    elif k == 7:
        _text_view(slot, call, String(UNICODE_VERSION_PINNED), True)
    elif k == 8:
        _int_view(slot, call, t[].bos_ids)
    elif k == 9:
        _int_view(slot, call, t[].eos_ids)
    elif k == 10:
        var doc = JsonDoc()
        var o = json_add_object(doc)
        for i in range(len(t[].added_names)):  # small-loop(the added tokens)
            json_put(doc, o, t[].added_names[i], json_add_int(doc, t[].added_ids[i]))
        var out = List[UInt8]()
        json_write(doc, o, out)
        _text_view(slot, call, String(StringSlice(unsafe_from_utf8=Span(out))), True)
    elif k == 11:
        _text_view(slot, call, t[].device, t[].device.byte_length() > 0)
    elif k == 12:
        _text_view(slot, call, hf_tok_fingerprint(t[]), True)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a Tokenizer has no block " + String(k))


def _export_plan(slot: _SlotPtr, call: _CallPtr, k: Int) raises:
    """ModelPlan's attributes, one per field in `_plan_field`'s order (k 0 .. 19): a string field as TEXT (None 0 x 0),
    an integer as I64 (None 0 x 0), tie_embeddings as I64 0 / 1, norm_eps as F64, the nested ones as JSON text."""
    if k < 0 or k >= _PLAN_FIELDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a ModelPlan has no block " + String(k))
    var p = _doc_of(slot)
    var node = p[].node(_plan_field(k))
    if node < 0 or p[].doc.kind[node] == JSON_NULL:
        if k >= 15 or k == 0 or (k >= 11 and k <= 14):
            _text_view(slot, call, String(), False)
        else:
            _none_view(slot, call)
        return
    var kind = p[].doc.kind[node]
    if k >= 15 or kind == JSON_OBJECT or kind == JSON_ARRAY:
        var out = List[UInt8]()
        json_write(p[].doc, node, out)
        _text_view(slot, call, String(StringSlice(unsafe_from_utf8=Span(out))), True)
    elif kind == JSON_STRING:
        _text_view(slot, call, p[].doc.text[node].copy(), True)
    elif kind == JSON_NUMBER and k == 9:
        _float_view(slot, call, schema_parse_float(p[].doc.text[node]).number)
    elif kind == JSON_NUMBER:
        _int_view(slot, call, [json_number_int(p[].doc, node)])
    else:
        _int_view(slot, call, [1 if kind == 2 else 0])


#: rt4r2-rest: the content digest's block of a Checkpoint / SafetensorsFile (by name only: past the by-index span)
comptime LM_B_CONTENT_SHA = 24
#: the bytes one read of the content digest takes from a file (bounded memory for a multi-gigabyte shard)
comptime _SHA_CHUNK = 16777216


def _file_sha256_hex(path: String) raises -> String:
    """The SHA-256 (64 hex digits) of every byte of the file at `path` (its header and its data section: all a reader
    answers from), read in `_SHA_CHUNK` pieces. Serial by nature: SHA-256 is one chain over the bytes and the read is
    bound by the one file's storage; it runs once per state (`_content_sha256` keeps it)."""
    var hash = Sha256()
    var remaining = getsize(path)
    with open(path, "r") as fh:
        while remaining > 0:  # driver-loop: over the file's 16 MiB pieces
            var want = min(remaining, _SHA_CHUNK)
            var chunk = fh.read_bytes(want)
            if len(chunk) != want:
                raise Error("ValueError: safetensors file changed after header admission")
            hash.update(Int(chunk.unsafe_ptr()), want)
            _ = len(chunk)  # named after the hash read it
            remaining -= want
    return hash.hexdigest()


comptime _StrP = MutPointer[String, MutUntrackedOrigin]


def _shards_sha256_hex(paths: List[String]) raises -> List[String]:
    """audit2-neural (2026-12-09): each shard file's hex SHA-256 (`_file_sha256_hex`), the shards across the host's
    cores (core/host_parallel.mojo `host_parallelize`: workers from the cores, at most one per shard; memory per worker
    one `_SHA_CHUNK` piece). One task per shard writes its digest, or its error text, into its own pre-sized slot; the
    caller raises the FIRST failing shard's error in shard order (the error a serial run gives) and joins the digests
    in shard order, so the value is the serial loop's. Every shard is read whole even when an earlier one fails."""
    var n = len(paths)
    var digests = List[String](length=n, fill=String())
    var errors = List[String](length=n, fill=String())
    var failed = List[UInt8](length=max(n, 1), fill=UInt8(0))
    var pa = Int(paths.unsafe_ptr())
    var da = Int(digests.unsafe_ptr())
    var ea = Int(errors.unsafe_ptr())
    var fa = Int(failed.unsafe_ptr())

    def task(p: Int) {imm pa, imm da, imm ea, imm fa}:
        try:
            _StrP(unsafe_from_address=da)[unsafe_offset=p] = _file_sha256_hex(_StrP(unsafe_from_address=pa)[unsafe_offset=p])
        except error:
            _StrP(unsafe_from_address=ea)[unsafe_offset=p] = String(error)
            _U8P(unsafe_from_address=fa)[unsafe_offset=p] = UInt8(1)

    var total = 0
    for p in range(n):  # small-loop(the shard files: one size each; a missing one is refused by its task, in its words)
        try:
            total += getsize(paths[p])
        except:
            pass
    host_parallelize(task, n, 8 * total)  # SHA-256: about eight scalar operations a byte
    _ = len(paths)  # read by the tasks through `pa`
    _ = len(errors)  # written by the tasks through `ea`
    for p in range(n):  # small-loop(the shards in order: the first failure is the serial run's)
        if failed[p] != 0:
            raise Error(errors[p])
    _ = len(failed)
    return digests^


def _content_sha256(slot: _SlotPtr) raises -> String:
    """rt4r2-rest (2026-12-08): `_content_sha256` of a SafetensorsFile (the SHA-256 of its file, `sha256sum`'s value)
    or a Checkpoint (the SHA-256 of the ASCII concatenation of each shard file's hex SHA-256, in the shard order the
    reader merges them, `paths`: core/sha256.mojo `sha256_sliced8_hex`'s joined form), so the core's digest
    (core/member_digest.mojo) sees the bytes the reader answers from, not only their path (a run name). Made at the
    first export and kept in the slot: never at construction, never per tensor read."""
    if slot[].content_sha.byte_length() > 0:
        return slot[].content_sha.copy()
    var digest = String()
    if slot[].kind == LM_CAUSAL_KIND_SAFETENSORS:
        digest = _file_sha256_hex(slot[].file.path)
    else:
        # the shards hashed across the cores (`_shards_sha256_hex`), joined in shard order as before: the same value
        var shards = _shards_sha256_hex(slot[].checkpoint.paths)
        var joined = String()
        for p in range(len(shards)):  # small-loop(the shard digests in order, 64 hex digits each)
            joined += shards[p]
        digest = sha256_hex_text(joined)
    slot[].content_sha = digest.copy()
    return digest^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    if block == MEMBER_BLOCK_NOTICES and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane old-python-core r2 F9: the construction's speed warnings (`_speed_notices`) as notice triples
        # [MEMBER_NOTICE_NUMERIC_SPEED, word, 0], handed out ONCE (core/member_state_ops.mojo
        # `member_state_construction_notices` asks right after a construction); 0 x 3 when none, any kind
        var n = len(slot[].speed_notices)
        slot[].view_floats = List[Float64](capacity=n * MEMBER_NOTICE_WORDS)
        for i in range(n):  # small-loop(a construction's speed warnings: at most one per profile)
            slot[].view_floats.append(Float64(MEMBER_NOTICE_NUMERIC_SPEED))
            slot[].view_floats.append(Float64(slot[].speed_notices[i]))
            slot[].view_floats.append(0.0)
        slot[].speed_notices = List[Int]()
        call[].dst = MemberMatrix(Int(slot[].view_floats.unsafe_ptr()), n, MEMBER_NOTICE_WORDS, MEMBER_F64)
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= LM_BLOCK_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an LM_CAUSAL member has " + String(LM_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_FAMILY + block
    var k = block - MEMBER_BLOCK_FAMILY
    var kind = slot[].kind
    if kind == LM_CAUSAL_KIND_HFCONFIG:
        if k == LM_B_NAME:
            var parsed = _doc_of(slot)
            var mt = json_member(parsed[].doc, parsed[].root, "model_type")
            if mt < 0 or parsed[].doc.kind[mt] != JSON_STRING:
                raise Error("UnsupportedModel: model config has no string model_type")
            _text_view(slot, call, parsed[].doc.text[mt].copy(), True)
        elif k == LM_B_DTYPE:
            _text_view(slot, call, slot[].config_path, slot[].has_config_path)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an HFConfig has no block " + String(block))
    elif kind == LM_CAUSAL_KIND_TENSOR_INFO:
        ref info = slot[].info
        if k == LM_B_NAME:
            _text_view(slot, call, info.name, True)
        elif k == LM_B_DTYPE:
            _text_view(slot, call, info.dtype, True)
        elif k == LM_B_FILE:
            _text_view(slot, call, info.file, slot[].has_config_path)
        elif k == LM_B_SHAPE:
            _int_view(slot, call, info.shape)
        elif k == LM_B_BEGIN:
            _int_view(slot, call, [info.begin])
        elif k == LM_B_END:
            _int_view(slot, call, [info.end])
        elif k == LM_B_NBYTES:
            _int_view(slot, call, [info.nbytes()])
        elif k == LM_B_SIZE:
            _int_view(slot, call, [info.count])
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TensorInfo has no block " + String(block))
    elif kind == LM_CAUSAL_KIND_SAFETENSORS and k == LM_B_NAME:
        _text_view(slot, call, slot[].file.path, True)
    elif kind == LM_CAUSAL_KIND_CHECKPOINT and k == LM_B_NAME:
        _text_view(slot, call, slot[].checkpoint.root, True)
    elif (kind == LM_CAUSAL_KIND_SAFETENSORS or kind == LM_CAUSAL_KIND_CHECKPOINT) and k == LM_B_CONTENT_SHA:
        # rt4r2-rest (2026-12-08): the content digest (`_content_sha256`), a 64-hex text block
        var digest = _content_sha256(slot)
        _text_view(slot, call, digest, True)
    elif kind == LM_CAUSAL_KIND_CAUSAL_LM:
        # rt4r2-walk (2026-12-08): the model's attributes (a model with devices holds its model the same way)
        _export_model(slot, call, k)
    elif kind == LM_CAUSAL_KIND_STATE:
        # CausalLMState: 0 batch_size, 1 max_tokens, 2 positions, 3 the layer count
        var st = _state_heap(slot)
        if k == 0:
            _int_view(slot, call, [st[].batch])
        elif k == 1:
            _int_view(slot, call, [st[].capacity])
        elif k == 2:
            _int_view(slot, call, [st[].positions])
        elif k == 3:
            _int_view(slot, call, [len(st[].layers)])
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CausalLMState has no block " + String(block))
    elif kind == LM_CAUSAL_KIND_TOKENIZER:
        _export_tokenizer(slot, call, k)
    elif kind == LM_CAUSAL_KIND_PLAN:
        _export_plan(slot, call, k)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a " + lm_causal_kind_name(kind) + " has no block " + String(block))
    call[].block = block
    call[].out_cols = LM_BLOCK_COUNT


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a CausalLM       part 0 texts [the plan's JSON, weight_format, the profile, each tensor's checkpoint name, each
#                    unused checkpoint name, its own generation defaults' source]; part 1 int64 [positions limited,
#                    max_positions, the profile's parts mask, the tensor count, the unused count, placed on devices, the
#                    device count, the devices, then each tensor's rank and dims]; then state_dict's tensors. The weights are the words the model computes with
#                    (a packed format's already unpacked), so the load builds from them as float32: the same words
#   a CausalLMState  part 0 int64 [batch, capacity, positions, usable, profiles published, the layer count, each layer's
#                    words (mamba/nn_block_member.mojo `nn_state_words`)]; part 1 texts, each layer's profile; then each
#                    layer's arrays, layer by layer. Its model is the state its `owner` names, saved whole beside it
# The other kinds hold what their settings make (HFConfig, ModelPlan, a reader by its path) or say so at the load.

comptime _SAVED_MODEL_WORDS = 7
comptime _SAVED_STATE_WORDS = 6


def _export_saved(slot: _SlotPtr, call: _CallPtr) raises:
    """The saved parts of a CausalLM or a CausalLMState (section note)."""
    var kind = slot[].kind
    var holds = slot[].heap != 0 and (kind == LM_CAUSAL_KIND_CAUSAL_LM or kind == LM_CAUSAL_KIND_STATE)
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1 if holds else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved = List[CausalNamed]()
        slot[].view_bytes = List[UInt8]()
        return
    if not holds:
        raise Error("RuntimeError: " + lm_causal_kind_name(kind) + ": it holds nothing beside its settings to save")
    var part = saved_part(call[])
    if kind == LM_CAUSAL_KIND_STATE:
        _export_saved_state(slot, call, part)
        return
    if part == 0:
        var m = _model_of(slot)
        slot[].saved = causal_core_state_dict(m[])
        var texts: List[String] = [m[].plan_text.copy(), m[].weight_format.copy(), m[].profile.copy()]
        for i in range(len(slot[].saved)):  # small-loop(the model's tensors)
            texts.append(slot[].saved[i].name.copy())
        texts.extend(m[].unused.copy())
        texts.append(slot[].generation.source.copy())
        slot[].view_bytes = saved_texts(texts)
        call[].dst = saved_row_u8(slot[].view_bytes)
    elif part == 1:
        var m = _model_of(slot)
        var words: List[Int64] = [Int64(1 if m[].limited else 0), Int64(m[].max_positions), Int64(m[].profile_mask),
                                  Int64(len(slot[].saved)), Int64(len(m[].unused)), Int64(1 if slot[].parallel else 0),
                                  Int64(len(slot[].layer_devices))]
        for i in range(len(slot[].layer_devices)):  # small-loop(one device per layer)
            words.append(Int64(slot[].layer_devices[i]))
        for i in range(len(slot[].saved)):  # small-loop(the model's tensors)
            ref shape = slot[].saved[i].shape
            words.append(Int64(len(shape)))
            for k in range(len(shape)):  # small-loop(a tensor's rank)
                words.append(Int64(shape[k]))
        swap(slot[].view_ints, words)
        call[].dst = saved_row_i64(slot[].view_ints)
    elif part - 2 < len(slot[].saved):
        call[].dst = walk_row_f32(slot[].saved[part - 2].data)
    else:
        raise saved_part_refused(lm_causal_kind_name(kind), part, 2 + len(slot[].saved))
    call[].out_cols = 2 + len(slot[].saved)


def _export_saved_state(slot: _SlotPtr, call: _CallPtr, part: Int) raises:
    """A decode state's parts (section note): its arrays where they lie, nothing copied here."""
    var st = _state_heap(slot)
    var count = 2
    var left = part - 2
    for i in range(len(st[].layers)):  # small-loop(the state's layers)
        ref layer = st[].layers[i]
        if left >= 0 and left < len(layer.pieces):
            call[].dst = walk_row_f32(layer.pieces[left])
        left -= len(layer.pieces)
        count += len(layer.pieces)
    if part == 0:
        var words: List[Int64] = [Int64(st[].batch), Int64(st[].capacity), Int64(st[].positions),
                                  Int64(1 if st[].usable else 0), Int64(1 if st[].profiles_published else 0),
                                  Int64(len(st[].layers))]
        for i in range(len(st[].layers)):  # small-loop(the state's layers)
            nn_state_words(st[].layers[i], words)
        swap(slot[].view_ints, words)
        call[].dst = saved_row_i64(slot[].view_ints)
    elif part == 1:
        var profiles = st[].layer_profiles.copy()
        if len(profiles) != len(st[].layers):
            profiles = List[String](length=len(st[].layers), fill=String(""))  # none set (`causal_state_layer_set`)
        slot[].view_bytes = saved_texts(profiles)
        call[].dst = saved_row_u8(slot[].view_bytes)
    call[].out_cols = count


def _import_saved(slot: _SlotPtr, call: MemberCall, part: Int) raises:
    """The saved parts into the model or the decode state the load made (section note)."""
    var kind = slot[].kind
    var owner = lm_causal_kind_name(kind)
    var last = (call.flags & MEMBER_IMPORT_DONE) != 0
    if kind != LM_CAUSAL_KIND_CAUSAL_LM and kind != LM_CAUSAL_KIND_STATE:
        raise saved_damaged(owner, "it holds nothing beside its settings")
    if part < 2 and last:
        raise saved_damaged(owner, "it ends after its words")
    if kind == LM_CAUSAL_KIND_STATE:
        if part == 0:
            _take_state_words(slot, walk_take_i64(call.x, owner, "words"))
        elif part == 1:
            var profiles = saved_take_texts(call.x, owner, "profiles")
            var st = _state_heap(slot)
            if len(profiles) != len(st[].layers):
                raise saved_damaged(owner, "it has " + String(len(profiles)) + " layer profiles")
            swap(st[].layer_profiles, profiles)
        else:
            _take_state_piece(slot, walk_take_f32(call.x, owner, "arrays"))
        if last:
            _state_whole(slot)
        return
    if part == 0:
        slot[].saved_texts = saved_take_texts(call.x, owner, "texts")
    elif part == 1:
        _take_model_words(slot, walk_take_i64(call.x, owner, "words"))
    else:
        if part - 2 >= len(slot[].saved):
            raise saved_damaged(owner, "it has more tensors than names")
        var data = walk_take_f32(call.x, owner, "tensors")
        ref named = slot[].saved[part - 2]
        var n = 1
        for k in range(len(named.shape)):  # small-loop(a tensor's rank)
            var e = named.shape[k]
            if e < 1 or n > len(data) // e:
                raise saved_damaged(owner, "tensor " + named.name + " is not of its shape")
            n *= e
        if n != len(data):
            raise saved_damaged(owner, "tensor " + named.name + " is not of its shape")
        swap(named.data, data)
    if last:
        if part != 1 + len(slot[].saved):
            raise saved_damaged(owner, "it has fewer tensors than names")
        _model_from_saved(slot, call.state)


def _take_model_words(slot: _SlotPtr, words: List[Int64]) raises:
    """Part 1 of a saved CausalLM: each tensor's name and shape paired, its words to follow."""
    var owner = String("CausalLM")
    if len(words) < _SAVED_MODEL_WORDS or words[3] < 1 or words[4] < 0 or words[6] < 0 or (
            Int(words[3]) > len(words) or Int(words[6]) > len(words) - _SAVED_MODEL_WORDS
            or len(slot[].saved_texts) != 4 + Int(words[3]) + Int(words[4])):
        raise saved_damaged(owner, "its counts do not fit its texts and words")
    var at = _SAVED_MODEL_WORDS + Int(words[6])
    var named = List[CausalNamed](capacity=Int(words[3]))
    for i in range(Int(words[3])):  # small-loop(the model's tensors)
        var rank = Int(words[at]) if at < len(words) else -1
        if rank < 1 or rank > 8 or at + 1 + rank > len(words):
            raise saved_damaged(owner, "a tensor has no shape")
        var shape = List[Int](capacity=rank)
        for k in range(rank):  # small-loop(a tensor's rank)
            shape.append(Int(words[at + 1 + k]))
        named.append(CausalNamed(slot[].saved_texts[3 + i].copy(), shape^, List[Float32]()))
        at += 1 + rank
    if at != len(words):
        raise saved_damaged(owner, "it has words of no tensor")
    swap(slot[].saved, named)
    slot[].saved_words = words.copy()


def _model_from_saved(slot: _SlotPtr, handle: Int) raises:
    """The model of the saved parts, built as load_state_dict builds one (`causal_core_build`: every check on the plan, the
    names and the shapes is its own), on this library's column, its layers placed on the saved devices when it had them.
    `handle`: the model's store handle, the owner word of its states and streams. Once per load."""
    ref texts = slot[].saved_texts
    ref words = slot[].saved_words
    var plan_text = texts[0].copy()
    var format = texts[1].copy()
    if format != "float32" and format != "bfloat16" and format != "int8":
        raise saved_damaged("CausalLM", "its weight_format is '" + format + "'")
    var unused = List[String]()
    for i in range(3 + len(slot[].saved), len(texts) - 1):  # small-loop(the unused checkpoint names)
        unused.append(texts[i].copy())
    if texts[len(texts) - 1] != "" and texts[len(texts) - 1].find("\n") < 0:
        raise saved_damaged("CausalLM", "its generation defaults name no file")
    slot[].generation = causal_generation_of(texts[len(texts) - 1])
    var tensors = Dict[String, CausalTensor]()
    for i in range(len(slot[].saved)):  # driver-loop: over the model's tensors (moved into the build, once per load)
        var data = List[Float32]()
        swap(data, slot[].saved[i].data)
        tensors[slot[].saved[i].name.copy()] = CausalTensor(slot[].saved[i].shape.copy(), data^)
    var devices = List[Int]()
    for i in range(Int(words[6])):  # small-loop(one device per layer)
        devices.append(Int(words[_SAVED_MODEL_WORDS + i]))
    var m = causal_core_build(causal_plan_view(plan_text), tensors^, String("float32"), words[0] != 0, Int(words[1]),
                              String(""), texts[2].copy(), True, unused^, plan_text, Int(words[2]))
    m.weight_format = format^
    if words[5] != 0:
        causal_layer_map_admit(devices, m.n_layers)
        _ = causal_route_plan(_vendor_text(), devices)
        _parallel_place(m, devices)
    m.model_id = handle
    slot[].parallel = words[5] != 0
    slot[].layer_devices = devices^
    slot[].config_text = plan_text^
    slot[].saved = List[CausalNamed]()
    slot[].saved_texts = List[String]()
    slot[].saved_words = List[Int64]()
    _free_heap(slot[])  # (0 in every state a load makes)
    slot[].heap = _heap_model(m^)


def _take_state_words(slot: _SlotPtr, words: List[Int64]) raises:
    """Part 0 of a saved CausalLMState: its record, each layer's arrays to follow."""
    var owner = String("CausalLMState")
    if len(words) < _SAVED_STATE_WORDS or words[0] < 1 or words[1] < 1 or words[2] < 0 or words[2] > words[1] or (
            words[5] < 1 or (len(words) - _SAVED_STATE_WORDS) % NNB_STATE_WORDS != 0
            or (len(words) - _SAVED_STATE_WORDS) // NNB_STATE_WORDS != Int(words[5])):
        raise saved_damaged(owner, "its counts do not fit its words")
    var st = CausalCoreState()
    st.batch = Int(words[0])
    st.capacity = Int(words[1])
    st.positions = Int(words[2])
    st.usable = words[3] != 0
    st.profiles_published = words[4] != 0
    for i in range(Int(words[5])):  # small-loop(the state's layers)
        st.layers.append(nn_state_from_words(words, _SAVED_STATE_WORDS + i * NNB_STATE_WORDS))
    _free_heap(slot[])  # (0 in every state a load makes)
    slot[].heap = _new_heap_state(st^)


def _take_state_piece(slot: _SlotPtr, var piece: List[Float32]) raises:
    """The next array: of the first layer that lacks one of its kind's."""
    var st = _state_heap(slot)
    for i in range(len(st[].layers)):  # small-loop(the state's layers)
        ref layer = st[].layers[i]
        if len(layer.pieces) < len(causal_state_array_names(layer.kind - NNB_STATE)):
            layer.pieces.append(piece^)
            return
    raise saved_damaged("CausalLMState", "it has more arrays than its layers")


def _state_whole(slot: _SlotPtr) raises:
    """A loaded decode state fits the model its `owner` names, layer by layer (its arrays are of the size the model's
    `allocate_state` gives them: a forward indexes them by the model's words), and belongs to it."""
    var owner = String("CausalLMState")
    if slot[].owner_handle == 0:
        raise saved_damaged(owner, "it names no model")
    var m = _model_of(_kind_slot(slot[].owner_handle, LM_CAUSAL_KIND_CAUSAL_LM, String("owner")))
    var st = _state_heap(slot)
    if len(st[].layers) != m[].n_layers:
        raise saved_damaged(owner, "it has " + String(len(st[].layers)) + " layers, its model " + String(m[].n_layers))
    for i in range(m[].n_layers):  # small-loop(the model's layers)
        ref layer = st[].layers[i]
        ref blk = m[].layers[i]
        nn_state_pieces_whole(layer)
        var fits = (layer.kind == NNB_STATE + m[].kind and layer.batch == st[].batch
                    and layer.max_tokens == st[].capacity and layer.n_kv_heads == blk.n_kv_heads
                    and layer.head_dim == blk.head_dim and layer.window == blk.window)
        var shapes = causal_state_piece_shapes(m[], i, st[].batch, st[].capacity)
        for k in range(len(shapes) if fits else 0):  # small-loop(a layer state's arrays)
            var n = 1
            for a in range(len(shapes[k])):  # small-loop(an array's extents)
                n *= shapes[k][a]
            fits = fits and k < len(layer.pieces) and len(layer.pieces[k]) == n
        if not fits:
            raise saved_damaged(owner, "layer " + String(i) + " is not of its model's shape")
    st[].owner = m[].model_id


# ---------------------------------------------------------------- the entry


def _set_max_positions(slot: _SlotPtr, call: _CallPtr) raises:
    """THE SETTABLE ATTRIBUTE of a CausalLM (lane w4-core-owed; Python's `model.max_positions = 3`: core/
    member_host_params.mojo `_set_live` hands attribute block FAMILY + 10's words, one int64, or none for None): the
    model's position limit, checked as the construction checks it (transformer/causal_lm_core.mojo: positive; a
    transformer's within max_position_embeddings and 8192, None its ceiling; a Mamba model's None: no limit). Every read takes the model's words at the read
    (`_read_program` / the host decode plan read `m.limited` / `m.max_positions`), so an OPEN stream sees the new limit
    at its next read and refuses a read past it in the read's words. Once per set_params."""
    if call[].block != MEMBER_BLOCK_FAMILY + 10:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CausalLM sets max_positions only (attribute block FAMILY + 10)")
    # w7-audit: None and the ceiling follow the build's rule (causal_lm_core.mojo causal_core_build, the kept
    # position_cap / config_cap): a transformer given None takes its ceiling, as at construction (was refused), and a
    # value past max_position_embeddings is refused as the build refuses it (only 8192 was checked)
    var m = _model_of(slot)
    var transformer = m[].kind_name == "transformer"
    if not call[].x.given():
        m[].limited = transformer
        m[].max_positions = m[].position_cap if transformer else 0
        return
    if not call[].x.dense_host(MEMBER_I64) or call[].x.rows * call[].x.cols != 1:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: CausalLM.max_positions is one int64 word")
    var mp = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].x.data)[unsafe_offset=0])
    if mp < 1:
        raise Error("ValueError: CausalLM: max_positions must be positive")
    if transformer and (mp > m[].config_cap or mp > 8192):
        raise Error("UnsupportedModel: max_positions exceeds max_position_embeddings or transformer ceiling 8192")
    m[].limited = True
    m[].max_positions = mp


def _lm_causal_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        raise Error("NotImplementedError: mojolearn core: an LM_CAUSAL member's outputs are data-sized: call the "
                    + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_EXPORT:
        if call[].block >= MEMBER_BLOCK_SAVED:
            _export_saved(slot, call)
        else:
            _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT and call[].block >= MEMBER_BLOCK_SAVED:
        _import_saved(slot, call[], saved_part(call[]))
        return 0
    if (operation == MEMBER_OP_IMPORT and (call[].flags & MEMBER_IMPORT_SET) != 0
            and slot[].kind == LM_CAUSAL_KIND_CAUSAL_LM):
        _set_max_positions(slot, call)
        return 0
    if (operation != MEMBER_OP_TRANSFORM and operation != MEMBER_OP_PREDICT) or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(lm_causal_kind_name(slot[].kind), operation)
    var query = call[].block
    var kind = slot[].kind
    if kind == LM_CAUSAL_KIND_CHECKPOINT or kind == LM_CAUSAL_KIND_SAFETENSORS:
        _reader_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_HFCONFIG:
        _config_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_CAUSAL_LM:
        _causal_lm_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_STREAM:
        _stream_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_TOKENIZER:
        _tokenizer_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_PLAN:
        _plan_call(slot, call, query)
    elif kind == LM_CAUSAL_KIND_STATE and query == LM_ST_LOAD_LAYERS:
        _load_layers(slot, LmCall(call))
    elif kind == LM_CAUSAL_KIND_STATE and query == LM_ST_LAYER_STATE:
        _layer_state(slot, LmCall(call))
    elif kind == LM_CAUSAL_KIND_STATE and query == LM_ST_SET_LAYER_STATE:
        _set_layer_state(slot, LmCall(call))
    elif kind == LM_CAUSAL_KIND_STATE and query == LM_ST_TO_TEXT:
        var v = LmCall(call)
        # never refused: a state whose layers have not come says so
        v.put(_json_field(String("value"), _bytes(
            causal_state_unloaded_repr(slot[].pending_batch, slot[].pending_capacity) if slot[].heap == 0
            else causal_state_repr(_StatePtr(unsafe_from_address=slot[].heap)[]))))
    else:
        member_unsupported(lm_causal_kind_name(kind), operation)
    return 0


def lm_causal_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LM_CAUSAL family (72)."""
    try:
        var word = _lm_causal_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; the block sessions (core/state_registry.mojo: lock word + ArcPointer leases), the
            # generations (transformer/causal_owner.mojo) and weight epochs (transformer/weight_epoch.mojo) their locks;
            # the attention caches and Mamba workspaces are per context under their lock words (core/ctx_key.mojo); the
            # session settings are read-only after first creation; the layer-owner contexts are used under each
            # device's device-work lock. No other state is reached. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

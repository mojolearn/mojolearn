# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NN_BLOCK FAMILY (65) AS A MEMBER (lane NN3, pass 3 wave 2, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.4, 8,
12 row C10, 14 row NN3): Mamba1Block, Mamba2Block, Mamba3Block, TransformerBlock, their four decode sessions and their
four state records (bindings/mojolearn/_mamba_impl.py, _transformer_impl.py) as states of the C library, made by name
(core/schema/nn_blocks.json), with no Python object and no table a Python image publishes.

ONE BODY. Every forward, step, decode and backward is ONE descriptor call of the entries the Python doors reach for the
same RUN (bindings/neural_block_public_door.mojo `_neural_plain`, bindings/causal_lm_public_door.mojo
`_causal_layer_run_bound`, bindings/samba_inference_native_door.mojo `_m3_state_call`, `_neural_backward_prepared`),
named directly here for this library's column (never through a table a Python image publishes):

  column  Mamba carried state / step           Mamba backward, Mamba3 fresh       Transformer
  CPU     mamba/host/native_block_dispatch     mamba/host/native_block_dispatch   transformer/host/native_block_dispatch
          `mamba_host_state_v1` ops 0..5       `mamba_host_block_v1` ops 2..5     `transformer_host_block_v1` op 4 (fresh),
                                                                                  33 (carried), 5 (backward)
  GPU     mamba/native_state_dispatch          mamba/native_block_dispatch        transformer/native_block_dispatch
          `mamba_state_v1` ops 0..5            `mamba_block_v1` ops 2..5          `transformer_block_v1`: the block's
                                                                                  session (36 create, 0 / 1 reserve /
                                                                                  release, 2 fresh, 11 carried, 13
                                                                                  close), 5 backward

The descriptor words are the doors' (file:line beside each builder below), so a C call and a Python call of the same
block, weights and state on the same column run the same body with the same words (bits: nothing here changes a
kernel). Mamba-1/2 fresh forward: the host image from a zero state (as the Python host route allocates one), the GPU
image stateless (zero state addresses, `causal_layer_stateless_plan`); Mamba-3 fresh: op 5 on the CPU column, on a GPU
column the block's prefill session's op 6 (one held call when the image reserves itself) whenever the image keeps
prefill sessions, as the door (`_prefill_mamba3_reports`), else op 5; Transformer fresh: op 4 on the CPU column, the
block session's op 2 on a GPU column. Backward on a GPU column: the Transformer's block session op 3 and Mamba-3's
prefill session op 7, as the door's `_neural_backward_prepared` (lane nn3b; the ephemeral ops 5 / 4 elsewhere).

KINDS (NEW word 0; core/schema/nn_blocks.json "fixed" {"0": kind}):
   0 Mamba1Block   1 Mamba2Block   2 Mamba3Block   3 TransformerBlock
   4 Mamba1DecodeSession   5 Mamba2DecodeSession   6 Mamba3DecodeSession   7 TransformerDecodeSession
   8 Mamba1State   9 Mamba2State   10 Mamba3State   11 TransformerState
A block of kind k has sessions of kind k + 4 and states of kind k + 8.

NEW WORDS (after word 0):
  Mamba2Block       [1] dt_limit lo, [2] hi, [3] 1: dt_limit given (0: None, Python's (0.0, inf))
  TransformerBlock  [1] n_heads, [2] n_kv_heads, [3] given, [4] head_dim, [5] given, [6] window, [7] rope_theta,
                    [8] rope_dim, [9] given, [10] max_positions, [11] qkv_bias, [12] o_bias, [13] norm (0 rmsnorm,
                    1 layernorm, 2 rmsnorm_offset), [14] norm_eps, [15] norm_bias, [16] mlp (0 swiglu, 1 gelu,
                    2 gelu_tanh, 3 geglu, 4 geglu_tanh), [17] mlp_bias, [18] qk_norm, [19] attn_softcap, [20] given,
                    [21] numeric_profile (0 None, 1 'fixed15_v1', 2 'fp32_v1'), [22] rope_scaling (0 None, 1 'linear',
                    2 'llama3'), [23] factor, [24] low_freq_factor, [25] high_freq_factor,
                    [26] original_max_position_embeddings (core/nn_blocks_schema.mojo `nn_rope_scaling_hook`)
                    fixed15_v1 (lane nn3b): the parts mask once per load (the door's `_model_parts_mask`, on a GPU column
                    after the device sabotage arms); a GPU column also quantizes the projections' int15 planes once per
                    load (linalg op 6); every forward / step then takes the door's fixed15 entry (CPU: neural host op
                    34; GPU: the block session's op 35, the planes after the optional tensors), a fresh forward a zero
                    state of (B, L) as the door's `_neural_allocate`, a GPU decode session OPEN15, a CPU decode session
                    the host session below with op 34 for its step (the block's own host forward); backward refused
  <Kind>DecodeSession  [1 .. 5] the block, [6 .. 10] the state (each: given, member word split32, C handle split32)
  Mamba1State       [1] profile_id, [2] absolute_position, then matrix_words conv_window at [3], h at [6]
  Mamba2State       [1] buffered_tokens, matrix_words conv_window [2], h [5], buffer_xbc [8], buffer_dtraw [11]
  Mamba3State       [1] buffered_tokens, [2] pending, matrix_words theta [3], h [6], buffer_qrot [9], buffer_krot [12],
                    buffer_v [15], buffer_dt [18], buffer_sig [21], buffer_adt [24], pending_k [27], pending_v [30]
  TransformerState  [1] batch_size, [2] n_kv_heads, [3] head_dim, [4] max_tokens, [5] cached_tokens, [6] window,
                    matrix_words k_cache [7], v_cache [10]
  (matrix_words: given, rows, cols at k, k+1, k+2 and the float32 elements packed two per word after the estimator's
  words in param order: core/member_schema.mojo; read once here with core/cluster_member_words.mojo.)
A block's weights are NOT NEW words: they arrive by the block's `load_state_dict` (query 4) with its named array block,
which the C construction runs right after NEW (core/schema/nn_blocks.json `"construct_with"`; WIRING in the lane's
RESULT). A block whose weights were never loaded refuses every computation in words.

METHODS: op TRANSFORM with a query (the C call's flags = query + 1), keywords in the call's option words, the first
array in `call.x` (B rows x L * d_model, `steps` L), the second in `call.y`, named arrays in the call's array block
(`_array_at`), y written into `call.dst` (B x L * d_model float32), data outputs read from export blocks (a RESULT),
a new state (allocate_state, decode_session) answered in export block NNB_MADE as [kind, member state word] for the
reader to mint (D3). A state another state names (forward's `state`, decode_session's `state`) arrives in the option
words as its MEMBER STATE WORD (split32) and its C handle (split32) after a given flag (`_held`).
  blocks    0 forward(x, state=None, *, lengths=None)   1 step(x, state)   2 backward(x, grad_output)
            3 state_dict() / parameters() / named_parameters()   4 load_state_dict(state_dict, strict=True)
            5 allocate_state(batch_size[, max_tokens])   6 decode_session(state)   7 to(device=None, dtype=None)
            8 session_info() (Mamba3Block)
  sessions  0 step(x)   1 decode(x)   2 forward(x) (Transformer)   3 sync_state()   4 load_state()   5 close()
            6 discard() (Transformer)
  states    0 set_input_states(theta, h, k, v) (Mamba3State)   1 keys()   2 values() (TransformerState)
Option words: forward [0] state given, [1] [2] its member word, [3] [4] its C handle, [5] lengths given, [6] their
count, [7 ..] the lengths; step / decode_session [0 .. 4] the state as forward's; load_state_dict [0] strict;
allocate_state [0] batch_size, [1] max_tokens; to [0] device (-1 None, 0 'gpu', 1 'cpu').

EXPORT BLOCKS (FAMILY + k; MEMBER_BLOCK_SCALARS float64):
  blocks    0 .. 19 the weights in state_dict order (Transformer: nine base, then the eleven optional tensors of
            transformer/block_options.mojo, absent ones empty: the reader leaves them out, "absent_when_empty"),
            32 grad x, 33 .. the weight gradients, 64 h_last_, 65 k_last_, 66 v_last_, 67 theta_last_, 68 .. 73
            Mamba3Block.session_info's six counters (int64; empty: None), 80 NNB_MADE (int64 [kind, word]); SCALARS
            [d_model, d_inner,
            dt_rank, nheads, conv_dim, d_in_proj, n_heads, n_kv_heads, head_dim, intermediate, window]
  sessions  0 the state's C handle (int64), SCALARS [is_open, batch, d_model]
  states    0 .. 9 the pieces (Python's attribute order), 16 keys(), 17 values() (Transformer), SCALARS [batch,
            buffered_tokens, pending, profile_id, absolute_position, cached_tokens, max_tokens, n_kv_heads, head_dim,
            window, capacity]
IMPORT: a block's weight blocks 0 .. 19 (one copy each); MEMBER_IMPORT_DONE validates them as load_state_dict does.

SESSIONS (Python: "the session copies the weights and the state when it opens"): while a session is open the state is
marked held and every block forward / step refuses it in the door's words (`_neural_plain`); sync_state copies the
pieces back, load_state copies them in, close copies back and releases, discard and the finalizer (FREE) release
without the copy (the doors' "drop").
  CPU column (the doors' host arm): the session holds its own copy of the block's configuration and weights and of
  the state's pieces; decode(x) is N steps over them, token by token (`_run_decode_steps`' form), through one address
  list built at open: per token two row copies (the token's B rows into the step input, the B output rows back) and
  one entry call. A fixed15_v1 TransformerBlock's session is the same session: its step list carries both option
  tails and the parts mask (`_carried_lists`) and each call is the block's own fixed15 host entry (op 34,
  `_carried_run`), so a session step is byte for byte the block's step on the same state.
  GPU column (the doors' device arm, lane nn3b): THE SAME RESIDENT SESSION the door holds. Transformer: a registry
  decode session of the CausalLM session entry (transformer/causal_session_entry.mojo), CREATE + PIN + OPEN once, then
  ONE pinned call per step, per N-token decode and per L-token forward (no registry lookup, no lock, no List: the
  door's `_transformer_decode_native_run`), EXPORT / LOAD for sync / load, UNPIN + CLOSE at the release. Mamba: the
  image's Mamba{1,2,3}DecodeSession (mamba/impl/mamba_shell_impl.mojo), weights and state uploaded once at open, then
  one `_m*_session_step_run` per step and ONE `_m*_session_decode_run` per N-token decode (x uploaded once, y
  downloaded once), `_m*_session_export_run` / `_load_run` for sync / load, close at the release. The session keeps no
  host copy of the weights or the pieces.

SECOND BINARY: compiled into the C library only (it reads the C library's column constant); its state store is a
process slot by name, `MojolearnNNBlockMemberStoreV8`: a second C library in the process shares it by name with the
same source and layout, and each state remembers nothing of its library but the entries this file names at compile
time (a handle used through the other library runs that library's entries on the same words). The bodies it calls are
the Python images' too; their process slots (the block program caches of mamba/impl/mamba_block_program.mojo, the
Transformer session registry `MojolearnTransformerBlockSessions*V1`, named per tier) are shared by name as every core
slot is, with the same source and layout; a GPU session this file creates is closed by this file only.

Cost (AGENTS.md "Care"; the design's C10): a call reads its state with NO lock (fixed chunk addresses, one generation
compare); a block call builds its address and word lists once per call (as the doors do); a CPU column session builds
them ONCE at open and per step only rewrites the input and output words, so a step is two word writes, at most two
row copies and the entry call; a GPU column session is one call on the resident session per step and per N-token
decode, over inline envelopes (Transformer) or the addresses built at open (Mamba-3): no lookup, lock, allocation,
upload or string per token beyond the door's own call. The kernels are the families' own (parallel
inside; GPU only on a GPU column, the host loops here are driver loops over tokens of a decode call).
"""
from std.memory.alloc import unsafe_alloc
from std.math import isfinite, inf
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_STEPS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_IMPORT_SET,
    MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans, member_unsupported,
)
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStoreFixed
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, member_route_device_refusal
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from core.member_lent import MEMBER_LENT_GIVEN, MEMBER_LENT_TAIL_WORDS  # lane parity-large-b: lent state arrays
from core.member_lent import MEMBER_GIVEN_FLAT  # lane leftovers-b: a piece given as a vector
from core.member_schema_text import schema_float_repr
# lane w776: the block, state or session handed whole to a save and taken back from it
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, MEMBER_NEW_BLANK, saved_part, saved_row_i64, saved_damaged,
    saved_part_refused,
)
from core.member_walk import walk_row_f32, walk_row_f64, walk_take_f32, walk_take_f64, walk_take_i64
from transformer.neural_block_public_impl import neural_copy_row_prefixes
from transformer.neural_entry_table import (
    NEURAL_BLOCK_RESERVE, NEURAL_BLOCK_RELEASE, NEURAL_BLOCK_SESSION_FORWARD_FRESH, NEURAL_BLOCK_FORWARD_FRESH,
    NEURAL_BLOCK_BACKWARD, NEURAL_BLOCK_SESSION_FORWARD, NEURAL_BLOCK_SESSION_CLOSE, NEURAL_BLOCK_SESSION_CREATE,
    NEURAL_BLOCK_SESSION_BACKWARD, NEURAL_BLOCK_SESSION_FORWARD_INT15,
    NEURAL_MAMBA1_BACKWARD, NEURAL_MAMBA2_BACKWARD, NEURAL_MAMBA3_BACKWARD, NEURAL_MAMBA3_FRESH_FORWARD,
    NEURAL_MAMBA_RESERVE, NEURAL_MAMBA_RELEASE, NEURAL_MAMBA3_SESSION_FORWARD, NEURAL_MAMBA3_SESSION_BACKWARD,
    NEURAL_MAMBA3_SESSION_CLOSE, NEURAL_MAMBA3_SESSION_CREATE, NEURAL_MAMBA3_SESSION_INFO, NEURAL_MAMBA3_SESSION_CAPS,
    MAMBA3_CAP_SESSION_PREFILL, MAMBA3_CAP_HELD_FORWARD, HOST_WEIGHTS_ADMITTED_OP_BIT,
)
# lane w80-xfmr: the CPU column's once-per-load weight refusal (`_host_admit`) and the load's epoch bump (`_load_from`)
from transformer.checks.transformer_oracle import refuse_nonfinite
from transformer.weight_epoch import weight_epoch_bump
from transformer.causal_lm_entry_table import CAUSAL_LIN_QUANTIZE_INT15, CAUSAL_BLOCK_HOST_FORWARD_INT15
from transformer.causal_lm_entry_table_sessions import (
    CAUSAL_SESSION_DECODE_CREATE, CAUSAL_SESSION_DECODE_OPEN, CAUSAL_SESSION_DECODE_OPEN15,
    CAUSAL_SESSION_DECODE_EXPORT, CAUSAL_SESSION_DECODE_LOAD, CAUSAL_SESSION_DECODE_CLOSE, CAUSAL_SESSION_DECODE_PIN,
    CAUSAL_SESSION_DECODE_UNPIN, CAUSAL_SESSION_DECODE_PINNED, CAUSAL_DECODE_PINNED_STEP, CAUSAL_DECODE_PINNED_RUN,
    CAUSAL_DECODE_PINNED_FORWARD,
)
from transformer.numeric_profile_parts import NP_MASK_FIXED15_V1, np_part_on
from transformer.numeric_profile_parts_sabotage import np_block_parts, np_parts_sabotage_device
# the entries this file calls: the CPU column's host images and the GPU column's device images (each named only inside
# its column's `comptime if` branch below, as core/member_route_rows_p3seqss.mojo names its entries)
from mamba.host.native_block_dispatch import mamba_host_block_v1, mamba_host_state_v1
from transformer.host.native_block_dispatch import transformer_host_block_v1
from mamba.native_block_dispatch import mamba_block_v1
from mamba.native_state_dispatch import mamba_state_v1
from transformer.native_block_dispatch import transformer_block_v1
# the CPU column's fixed15_v1 Transformer layer entry (op 34; the CausalLM block family's host slot, the neural host
# image the door's `_causal_layer_run_bound` reaches for a fixed15 block) and the GPU column's quantizer (linalg op 6,
# the door's `_model_quantize15`)
from training.neural_host_dispatch import neural_host_dispatch
# the GPU column's linalg table: the linalg stack's coarse entry (x_decomp/seam_linalg.mojo `seam_linalg_native`,
# sub-lane split-stack-linalg; once per block load; a split build asks the linalg unit once per process)
from x_decomp.seam_linalg import seam_linalg_native
# the GPU column's RESIDENT decode sessions (item 1 of lane nn3b): the Transformer's registry decode session behind
# the CausalLM session entry the door's TransformerDecodeSession holds (bindings/transformer_decode_pyapi_door.mojo
# `transformer_decode_init`: CREATE, PIN, OPEN, then PINNED per call), and the Mamba resident sessions with the bodies
# the Mamba door's device arm runs (bindings/_mojolearn_mamba.mojo `mamba{1,2,3}_session_*_binding`, the block
# descriptor's decode ops 20..43: mamba/native_decode_dispatch.mojo)
from transformer.causal_session_entry import causal_sessions_transformer_v1
from mamba.impl.mamba_shell_impl import (
    Mamba1DecodeSession, Mamba2DecodeSession, Mamba3DecodeSession,
    _m1_require_session_open, _m1_session_open_run, _m1_session_step_run, _m1_session_decode_run,
    _m1_session_export_run, _m1_session_load_run,
    _m2_require_session_open, _m2_session_open_run, _m2_session_step_run, _m2_session_decode_run,
    _m2_session_export_run, _m2_session_load_run,
    _m3_require_session_open, _m3_session_open_run, _m3_session_step_run, _m3_session_decode_run,
    _m3_session_export_run, _m3_session_copy_in,
)

# ---- kinds (NEW word 0)
comptime NNB_MAMBA1 = 0
comptime NNB_MAMBA2 = 1
comptime NNB_MAMBA3 = 2
comptime NNB_TRANSFORMER = 3
comptime NNB_SESSION = 4     # + block kind
comptime NNB_STATE = 8       # + block kind
comptime NNB_KINDS = 12

# ---- block queries
comptime NNB_Q_FORWARD = 0
comptime NNB_Q_STEP = 1
comptime NNB_Q_BACKWARD = 2
comptime NNB_Q_STATE_DICT = 3
comptime NNB_Q_LOAD_STATE_DICT = 4
comptime NNB_Q_ALLOCATE_STATE = 5
comptime NNB_Q_DECODE_SESSION = 6
comptime NNB_Q_TO = 7
comptime NNB_Q_SESSION_INFO = 8
# ---- session queries
comptime NNB_S_STEP = 0
comptime NNB_S_DECODE = 1
comptime NNB_S_FORWARD = 2
comptime NNB_S_SYNC = 3
comptime NNB_S_LOAD = 4
comptime NNB_S_CLOSE = 5
comptime NNB_S_DISCARD = 6
# ---- state queries
comptime NNB_T_SET_INPUT_STATES = 0
comptime NNB_T_KEYS = 1
comptime NNB_T_VALUES = 2

# ---- export blocks (FAMILY + k)
comptime NNB_BLOCK_GRAD_X = 32
comptime NNB_BLOCK_GRADS = 33
comptime NNB_BLOCK_REPORTS = 64
comptime NNB_BLOCK_MADE = 80
comptime NNB_BLOCK_KEYS = 16
comptime NNB_BLOCK_VALUES = 17
comptime NNB_BLOCK_CACHE_SHAPE = 18  # keys() / values()' extents (a TransformerState's int64 block, its outputs' shape_block)
comptime NNB_BLOCK_STATE_HANDLE = 0

# ---- option words
comptime NNB_O_STATE = 0          # given, member word (split32), C handle (split32)
comptime NNB_O_LENGTHS = 5        # given, count, lengths
comptime NNB_O_STRICT = 0
comptime NNB_O_BATCH = 0
comptime NNB_O_MAX_TOKENS = 1
comptime NNB_O_DEVICE = 0

# ---- descriptor operations of the images (their dispatch files)
comptime _M_STATE_FORWARD = 0     # + 2 * family; + 1: the decode step
comptime _T_HOST_FORWARD = 33     # transformer/host/native_block_dispatch.mojo: carried state
#: A GPU column's Transformer words lead with the block session's handle word (`_transformer_reserved`).
comptime _TW = 0 if MEMBER_ROUTE_COLUMN_HOST else 1
#: The NEW words of a TransformerBlock (module note): 22 options, then rope_scaling's five (core/nn_blocks_schema.mojo).
comptime NNB_TRANSFORMER_WORDS = 29  # lane lm3c: word 27 the per-part dict mask + 1 (core/numeric_profile_spec.mojo); leftovers2: word 28 rope_scaling's key order
#: numeric_profile (NEW word 21): 0 None, 1 'fixed15_v1', 2 'fp32_v1' (core/schema/nn_blocks.json spellings).
comptime NNB_PROFILE_FIXED15 = 1
comptime NNB_PROFILE_FP32 = 2
#: session_info's six counters: export blocks FAMILY + 68 .. 73 (int64 1 x 1; absent: no prefill session).
comptime NNB_BLOCK_INFO = 68
#: The GPU Mamba resident sessions, held by address in a session's `resident` word.
comptime _M1P = Pointer[Mamba1DecodeSession, MutUntrackedOrigin]
comptime _M2P = Pointer[Mamba2DecodeSession, MutUntrackedOrigin]
comptime _M3P = Pointer[Mamba3DecodeSession, MutUntrackedOrigin]

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_STEPS
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _tail_default() -> List[Int]:
    """The default block options record (bindings/causal_lm_construct_run.mojo:218 `default_tail`)."""
    return [0x461c4000, 0, 0x3f800000, 0x3f800000, 0x40800000, 8192, 0, 8192, 0, 0, 0, 0x358637bd, 0, 0, 0, 0, 0]


def nn_block_kind_name(kind: Int) -> String:
    if kind == NNB_MAMBA1:
        return String("Mamba1Block")
    if kind == NNB_MAMBA2:
        return String("Mamba2Block")
    if kind == NNB_MAMBA3:
        return String("Mamba3Block")
    if kind == NNB_TRANSFORMER:
        return String("TransformerBlock")
    if kind == NNB_SESSION + NNB_TRANSFORMER:
        return String("TransformerDecodeSession")
    if kind >= NNB_SESSION and kind < NNB_STATE:
        return "Mamba" + String(kind - NNB_SESSION + 1) + "DecodeSession"
    if kind == NNB_STATE + NNB_TRANSFORMER:
        return String("TransformerState")
    return "Mamba" + String(kind - NNB_STATE + 1) + "State"


def nn_block_weight_names(kind: Int) -> List[String]:
    """state_dict order (the classes' `_W_NAMES`; Transformer: then the optional tensors of
    transformer/block_options.mojo's addrs tail)."""
    if kind == NNB_MAMBA1:
        return [String("norm.weight"), String("in_proj.weight"), String("conv1d.weight"), String("conv1d.bias"),
                String("x_proj.weight"), String("dt_proj.weight"), String("dt_proj.bias"), String("A_log"),
                String("D"), String("out_proj.weight")]
    if kind == NNB_MAMBA2:
        return [String("block_norm.weight"), String("in_proj.weight"), String("conv1d.weight"),
                String("conv1d.bias"), String("dt_bias"), String("A_log"), String("D"), String("norm.weight"),
                String("out_proj.weight")]
    if kind == NNB_MAMBA3:
        return [String("block_norm.weight"), String("in_proj.weight"), String("dt_bias"), String("B_norm.weight"),
                String("C_norm.weight"), String("B_bias"), String("C_bias"), String("D"), String("out_proj.weight")]
    return [String("input_layernorm.weight"), String("post_attention_layernorm.weight"), String("q_proj.weight"),
            String("k_proj.weight"), String("v_proj.weight"), String("o_proj.weight"), String("gate_proj.weight"),
            String("up_proj.weight"), String("down_proj.weight"), String("q_proj.bias"), String("k_proj.bias"),
            String("v_proj.bias"), String("o_proj.bias"), String("input_layernorm.bias"),
            String("post_attention_layernorm.bias"), String("up_proj.bias"), String("down_proj.bias"),
            String("gate_proj.bias"), String("q_norm.weight"), String("k_norm.weight")]


def _base_count(kind: Int) -> Int:
    return 10 if kind == NNB_MAMBA1 else 9


@always_inline
def _block_kind(kind: Int) -> Int:
    """The block kind of a block, a session (kind + 4) or a state (kind + 8)."""
    return kind if kind < NNB_SESSION else (kind - NNB_SESSION if kind < NNB_STATE else kind - NNB_STATE)


def _tuple_text(names: List[String], count: Int) -> String:
    """Python's repr of the tuple of the first `count` names (the door prints `String(names)` of a tuple)."""
    var text = String("(")
    for i in range(count):  # small-loop(the block's weight names, once per refusal)
        if i > 0:
            text += ", "
        text += "'" + names[i] + "'"
    return text + ")"


# ---------------------------------------------------------------- the state store


struct NNBlockSlot(Copyable, Movable, Defaultable):
    """One state of any kind (module note): the fields its kind reads; the rest stay empty."""
    var kind: Int
    # a block's configuration (copied into a session at open)
    var d_model: Int
    var d_inner: Int
    var dt_rank: Int
    var nheads: Int
    var conv_dim: Int
    var d_in_proj: Int
    var n_heads: Int
    var n_kv_heads: Int
    var head_dim: Int
    var intermediate: Int
    var window: Int
    var gated: Bool
    var extended: Bool
    var dt_lo: Float64
    var dt_hi: Float64
    var tail: List[Int]                  # the 17 block option words (Transformer)
    var config: List[Float64]            # the NEW words (Transformer: re-read at every load)
    var loaded: Bool
    var weights: List[List[Float32]]
    # lane w80-xfmr: CPU column, a Transformer block or session: `weights` passed the non-finite refusal since they
    # were last written (`_host_admit`; cleared by `_load_from`, copied by a session at its open)
    var host_admitted: Bool
    var grads: List[List[Float32]]
    var reports: List[List[Float32]]     # h_last_, k_last_, v_last_, theta_last_
    var device_session: Int              # a GPU column's Transformer block session word (0: none yet)
    # lane P1c2 (the retired layer-placed causal LM class): the physical device the block's session opens on (-1: the process's device), set
    # once before its first session; the session keeps its context for its life (per-device state placed once)
    var device: Int
    var parts: Int                      # TransformerBlock numeric_profile='fixed15_v1': the block's parts mask (0: fp32)
    var planes_hi: List[List[Int8]]      # GPU column, fixed15_v1: the seven projections' int15 planes (empty: none)
    var planes_lo: List[List[Int8]]
    var planes_ex: List[List[Int32]]
    var prefill: Int                     # GPU column Mamba3Block: its prefill session's handle word (0: none)
    var prefill_caps: Int                # that image's capability bits (-2: not read yet)
    var counters: List[Int64]            # Mamba3Block.session_info's six counters (empty: None)
    # state records and sessions
    var batch: Int
    var pieces: List[List[Float32]]
    # lane parity-large-b (parity-main G11 OPEN-LARGE, origin/main's in-place state): a state record made from LENT
    # arrays (matrix_words given MEMBER_LENT_GIVEN: the caller's float32 buffer's address) keeps no copy of that piece
    # (`pieces[i]` empty) and every call reads and writes the caller's buffer in place (`piece_ptr`, `piece_len`), as
    # the Python door's `_mutable` buffers were updated by forward / step / sync_state / close. Empty: none lent
    var lent: List[Int]
    var lent_counts: List[Int]
    # lane wiring-rows (parity-main G11 W7): a state record made from arrays: its first piece's leading extent as given
    # (the matrix words' rows: B of a (B, ...) buffer), the batch its pieces are shaped by before a block reads them
    var given_rows: Int
    # lane leftovers-b (wiring-rows doubt G11 W7): bit i set: piece i was given as a vector (rank 1), answered flat as
    # given (origin/main's state object held the caller's array in its own shape)
    var given_flat: Int
    var max_tokens: Int
    var cached: Int
    var buffered: Int
    var pending: Bool
    var position: Int
    var profile_id: Int
    var usable: Bool                     # Mamba1State `_nn34_usable`
    var held_by: Int                     # a state: the session word that holds it (0: none)
    # sessions
    var block_word: Int
    var state_word: Int
    var state_handle: Int
    var open: Bool
    var resident: Int                    # GPU column: the resident session (Mamba: its address; Transformer: handle word)
    var resident_pin: Int                # GPU column TransformerDecodeSession: its pin word (the door's lease)
    var step_addresses: List[Int]
    var step_words: List[Int]
    var step_floats: List[Float64]
    var scratch_x: List[Float32]
    var scratch_y: List[Float32]
    # export words
    var scalars: List[Float64]
    var ints: List[Int64]
    var view: List[Float32]
    var extents: List[Int64]  # a TransformerState's keys() / values() extents (NNB_BLOCK_CACHE_SHAPE)
    # lane w776 (THE SAVED PARTS): how many times a block's weights were loaded, and for a session how many of its block's
    # loads its own weights are of (`_open_session`); the pieces an open session gave its state for one save
    var loads: Int
    var saved_pieces: List[List[Float32]]

    def __init__(out self):
        self.kind = -1
        self.d_model = 0
        self.d_inner = 0
        self.dt_rank = 0
        self.nheads = 0
        self.conv_dim = 0
        self.d_in_proj = 0
        self.n_heads = 0
        self.n_kv_heads = 0
        self.head_dim = 0
        self.intermediate = 0
        self.window = 0
        self.gated = True
        self.extended = False
        self.dt_lo = 0.0
        self.dt_hi = 0.0
        self.tail = List[Int]()
        self.config = List[Float64]()
        self.loaded = False
        self.weights = List[List[Float32]]()
        self.host_admitted = False
        self.grads = List[List[Float32]]()
        self.reports = List[List[Float32]]()
        self.device_session = 0
        self.device = -1
        self.parts = 0
        self.planes_hi = List[List[Int8]]()
        self.planes_lo = List[List[Int8]]()
        self.planes_ex = List[List[Int32]]()
        self.prefill = 0
        self.prefill_caps = -2
        self.counters = List[Int64]()
        self.batch = 0
        self.pieces = List[List[Float32]]()
        self.lent = List[Int]()
        self.lent_counts = List[Int]()
        self.given_rows = 0
        self.given_flat = 0
        self.max_tokens = 0
        self.cached = 0
        self.buffered = 0
        self.pending = False
        self.position = 0
        self.profile_id = 1
        self.usable = True
        self.held_by = 0
        self.block_word = 0
        self.state_word = 0
        self.state_handle = 0
        self.open = False
        self.resident = 0
        self.resident_pin = 0
        self.step_addresses = List[Int]()
        self.step_words = List[Int]()
        self.step_floats = List[Float64]()
        self.scratch_x = List[Float32]()
        self.scratch_y = List[Float32]()
        self.scalars = List[Float64]()
        self.ints = List[Int64]()
        self.view = List[Float32]()
        self.extents = List[Int64]()
        self.loads = 0
        self.saved_pieces = List[List[Float32]]()

    def piece_ptr(self, i: Int) -> Int:
        """Piece i's float32 elements: the caller's buffer of a lent piece, else the state's own. One compare."""
        if i < len(self.lent) and self.lent[i] != 0:
            return self.lent[i]
        return Int(self.pieces[i].unsafe_ptr())

    def piece_len(self, i: Int) -> Int:
        """Piece i's element count (a lent piece's: its count at construction). One compare."""
        if i < len(self.lent) and self.lent[i] != 0:
            return self.lent_counts[i]
        return len(self.pieces[i])


comptime _CHUNK = 256
#: The chunk words of the store, fixed at creation: at most _CHUNKS * _CHUNK live states at once.
comptime _CHUNKS = 4096
#: The slot field of a handle (2^24): a handle stays below 2^52, exact as a float64 option word too.
comptime _INDEX_SPAN = 16777216
#: A cell's generation wraps to 1 here (2^28): the handle stays below 2^52, far beyond a stale handle's life.
comptime _GENERATIONS = 268435456


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo's lock-free form `MemberStoreFixed`, the process
# this file carried as NNBlockStore / the store half of _mint / _at / _release: the same chunk address table sized once
# (no lock per lookup), the same bound (_CHUNKS * _CHUNK live states), generation wrap, handle words and refusals. FREE
# is tested again under the lock and refused there when a concurrent FREE of the same handle won (was: the loser
# returned silently); the state is dropped after the unlock (as before). V5 / 5: the slot moved (generation / live from
# the slot to the store's cell; the store became MemberStoreFixedTable[NNBlockSlot, _CHUNKS]). V4:
# NNBlockSlot.given_flat (lane leftovers-b). V7 / 7: NNBlockSlot.host_admitted (lane w80-xfmr). V8 / 8: NNBlockSlot.loads
# and saved_pieces (lane w776).
comptime _STORE = MemberStoreFixed[NNBlockSlot, "MojolearnNNBlockMemberStoreV8", 8, "NN_BLOCK", _CHUNKS, _CHUNK, _INDEX_SPAN, _GENERATIONS]
comptime _SlotPtr = MutPointer[NNBlockSlot, MutUntrackedOrigin]


def _mint(var slot_in: NNBlockSlot) raises -> Int:
    """A free slot for `slot_in` (built by the caller, outside the lock); its member state word. Once per construction
    (locked). Named here for transformer/causal_member.mojo (`nn_block_mint`), which mints its layer states."""
    return _STORE.mint(slot_in^)


@always_inline
def _at(handle: Int) raises -> _SlotPtr:
    """The live state of `handle` (NO lock: the store's chunk words never move); a released, foreign or made-up handle
    is refused in words, never a stale read. Every call."""
    return _SlotPtr(unsafe_from_address=_STORE.lookup(handle))


# ---------------------------------------------------------------- option words, arrays


@fieldwise_init
struct _Options(ImplicitlyCopyable, Movable):
    """The call's option words (the method's keywords packed by its schema view); `count` 0: every keyword at its
    default."""
    var address: Int
    var count: Int

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[unsafe_offset=k]

    def whole(self, k: Int, default: Int) -> Int:
        return Int(self.word(k, Float64(default)))

    def bits(self, k: Int) -> Int:
        """A split32 pair (low 32 bits at k, high at k + 1) as its 64-bit word."""
        var lo = Int(self.word(k, 0.0)) & 0xFFFFFFFF
        var hi = Int(self.word(k + 1, 0.0)) & 0xFFFFFFFF
        return (hi << 32) | lo


def _options(call: _CallPtr) -> _Options:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Options(0, 0)
    return _Options(call[].params, call[].param_count)


@fieldwise_init
struct _Held(ImplicitlyCopyable, Movable):
    """A state another call names (`state=`): its member state word and its C handle (0: not given)."""
    var word: Int
    var handle: Int


def _held(o: _Options, k: Int) -> _Held:
    if o.word(k, 0.0) == 0.0:
        return _Held(0, 0)
    return _Held(o.bits(k + 1), o.bits(k + 3))


def _array_at(call: _CallPtr, i: Int) -> MemberMatrix:
    """Array `i` of the call's array block, in the method's declared order (an absent optional array: no data).
    THE ONE READ of the block (WIRING: the appended MemberCall words `arrays` / `array_count`, the member side of the
    design's D2): a rename there is one line here."""
    # lane wire-core (docs/plans/WIRE_WAVE1_CONTRACT.md A2): the block is lane NN1's ONE form, the C caller's words
    # (pointers, ranks, row-major shapes, dtype words) in the declared order; the core cast every array this method
    # declares float32 to float32 row-major before the call, so the view is rows = the product of the leading
    # extents, cols = the last extent (a rank-0 array 1 x 1)
    if i < 0 or i >= call[].array_count or call[].arrays == 0:
        return MemberMatrix()
    var data = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if data == 0:
        return MemberMatrix()
    var rank = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_ranks)[unsafe_offset=i]) if (
        call[].array_ranks != 0) else 0
    var dtype = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].array_dtypes)[unsafe_offset=i]) if (
        call[].array_dtypes != 0) else MEMBER_F32
    var rows = 1
    var cols = 1
    if rank > 0 and call[].array_shapes != 0:
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].array_shapes)[unsafe_offset=i]
        if at != 0:
            var shape = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)
            for k in range(rank - 1):  # small-loop(the leading extents of one array)
                rows *= Int(shape[unsafe_offset=k])
            cols = Int(shape[unsafe_offset=rank - 1])
    return MemberMatrix(data, rows, cols, dtype & 255)


def _missing(method: String, name: String) -> Error:
    return Error("TypeError: " + method + "() missing 1 required positional argument: '" + name + "'")


# ---------------------------------------------------------------- the entries of this library's column


@always_inline
def _mamba_state_entry() -> EntryRef:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(mamba_host_state_v1, 0)
    else:
        return EntryRef(mamba_state_v1, 0)


@always_inline
def _mamba_block_entry() -> EntryRef:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(mamba_host_block_v1, 0)
    else:
        return EntryRef(mamba_block_v1, 0)


@always_inline
def _transformer_entry() -> EntryRef:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return EntryRef(transformer_host_block_v1, 0)
    else:
        return EntryRef(transformer_block_v1, 0)


def _transformer_session(blk: _SlotPtr) raises -> Int:
    """A GPU column's block session word, opened on first use (once per block or decode session, as the door's
    `_native_session`), closed at its free."""
    if blk[].device_session == 0:
        var none: Array[Int, 0] = []
        var no_floats: Array[Float64, 0] = []
        if blk[].device >= 0:
            # lane P1c2: the retired layer-placed causal LM class layer's session on its owner device (native_block_dispatch's one word)
            var on: Array[Int, 1] = [blk[].device]
            blk[].device_session = entry_ref_call(_transformer_entry(), NEURAL_BLOCK_SESSION_CREATE, none, on,
                                                  no_floats)
        else:
            blk[].device_session = entry_ref_call(_transformer_entry(), NEURAL_BLOCK_SESSION_CREATE, none, none,
                                                  no_floats)
    return blk[].device_session


def _transformer_session_close(slot: _SlotPtr):
    if slot[].device_session == 0:
        return
    try:
        var none: Array[Int, 0] = []
        var words: Array[Int, 1] = [slot[].device_session]
        var no_floats: Array[Float64, 0] = []
        _ = entry_ref_call(_transformer_entry(), NEURAL_BLOCK_SESSION_CLOSE, none, words, no_floats)
    except:
        pass  # a busy session refuses its close; its registry entry goes with the process
    slot[].device_session = 0


def _transformer_reserved(entry: EntryRef, handle: Int, operation: Int, addresses: List[Int],
                          mut words: List[Int]) raises -> Int:
    """A session operation of the GPU image: reserve, run with the handle leading the words (`words[0]`, a place the
    word builders keep for it: no list is built per call), release (the door's `_neural_table_reserved`,
    bindings/neural_block_public_door.mojo:229)."""
    words[0] = handle
    var none: Array[Int, 0] = []
    var slot: Array[Int, 1] = [handle]
    var no_floats: Array[Float64, 0] = []
    _ = entry_ref_call(entry, NEURAL_BLOCK_RESERVE, none, slot, no_floats)
    var result = 0
    try:
        result = entry_ref_call(entry, operation, addresses, words, List[Float64]())
    except problem:
        _ = entry_ref_call(entry, NEURAL_BLOCK_RELEASE, none, slot, no_floats)
        raise problem^
    _ = entry_ref_call(entry, NEURAL_BLOCK_RELEASE, none, slot, no_floats)
    return result


@always_inline
def _decode_entry() -> EntryRef:
    """The GPU column's CausalLM session entry (the Transformer resident decode sessions' registry)."""
    return EntryRef(causal_sessions_transformer_v1, 0)


@always_inline
def _layer15_entry() -> EntryRef:
    """The CPU column's fixed15_v1 Transformer layer entry (neural host family 2, op 34)."""
    return EntryRef(neural_host_dispatch[2], 0)


# ---- the GPU column's Mamba-3 prefill session (core/mamba3_prefill_session.mojo's protocol over the Mamba entry the
# block already names: create, caps, info, close, and the session's forward / backward ops 6 / 7; the door's
# bindings/neural_prefill_native_door.mojo `_prefill_mamba3_reports` and bindings/neural_block_public_door.mojo
# `_neural_backward_prepared` choose it exactly when the image's caps carry MAMBA3_CAP_SESSION_PREFILL)


def _prefill_caps(blk: _SlotPtr) raises -> Int:
    """The image's capability bits, read once per block (fixed per build: Mamba3PrefillHandle reads them once at
    open; the door's forward reads them once before its first session)."""
    if blk[].prefill_caps == -2:
        var none: Array[Int, 0] = []
        var no_floats: Array[Float64, 0] = []
        blk[].prefill_caps = entry_ref_call(_mamba_block_entry(), NEURAL_MAMBA3_SESSION_CAPS, none, none, no_floats)
    return blk[].prefill_caps


def _prefill_open(blk: _SlotPtr) raises -> Bool:
    """The block's prefill session (created on first use, as `mamba3_prefill_session_ensure`); False when the
    image keeps none (its caps lack MAMBA3_CAP_SESSION_PREFILL: the session-free ops 5 / 4 run instead)."""
    if (_prefill_caps(blk) & MAMBA3_CAP_SESSION_PREFILL) == 0:
        return False
    if blk[].prefill == 0:
        var none: Array[Int, 0] = []
        var no_floats: Array[Float64, 0] = []
        var created = entry_ref_call(_mamba_block_entry(), NEURAL_MAMBA3_SESSION_CREATE, none, none, no_floats)
        if created <= 0:
            raise Error("native provider: state admission returned a null handle")
        blk[].prefill = created
    return True


def _prefill_close(slot: _SlotPtr):
    """Close the block's prefill session (Mamba3PrefillHandle.__deinit__: a refused close keeps nothing)."""
    if slot[].prefill == 0:
        return
    try:
        var none: Array[Int, 0] = []
        var words: Array[Int, 1] = [slot[].prefill]
        var no_floats: Array[Float64, 0] = []
        _ = entry_ref_call(_mamba_block_entry(), NEURAL_MAMBA3_SESSION_CLOSE, none, words, no_floats)
    except:
        pass
    slot[].prefill = 0


def _prefill_run(blk: _SlotPtr, operation: Int, addresses: List[Int], b: Int, l: Int, d: Int) raises:
    """One prefill-session operation: the forward (op 6) in ONE call when the image reserves it itself
    (MAMBA3_CAP_HELD_FORWARD, `mamba3_prefill_session_run_held`), else reserve, run, release
    (`mamba3_prefill_session_run`)."""
    var entry = _mamba_block_entry()
    var handle = blk[].prefill
    var no_floats = List[Float64]()
    if operation == NEURAL_MAMBA3_SESSION_FORWARD and (blk[].prefill_caps & MAMBA3_CAP_HELD_FORWARD) != 0:
        var held: List[Int] = [handle, b, l, d, 1]
        _ = entry_ref_call(entry, operation, addresses, held, no_floats)
        return
    var none: Array[Int, 0] = []
    var slot: Array[Int, 1] = [handle]
    var nf: Array[Float64, 0] = []
    var words: List[Int] = [handle, b, l, d]
    _ = entry_ref_call(entry, NEURAL_MAMBA_RESERVE, none, slot, nf)
    try:
        _ = entry_ref_call(entry, operation, addresses, words, no_floats)
    except problem:
        _ = entry_ref_call(entry, NEURAL_MAMBA_RELEASE, none, slot, nf)
        raise problem^
    _ = entry_ref_call(entry, NEURAL_MAMBA_RELEASE, none, slot, nf)


def _session_info(blk: _SlotPtr) raises:
    """Mamba3Block.session_info() (bindings/mamba_public_native_door.mojo:331 `mamba3_session_info`): the six
    counters of the block's prefill session [weight_uploads, weight_recopies, weight_reuses, backward_reuses,
    backward_recomputes, stages_held], one table call; None (no counters) when the block holds no session (every CPU
    column block, as the CPU images keep none)."""
    blk[].counters = List[Int64]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if blk[].prefill != 0:
            blk[].counters = List[Int64](length=6, fill=Int64(0))
            var a: Array[Int, 1] = [Int(blk[].counters.unsafe_ptr())]
            var words: Array[Int, 1] = [blk[].prefill]
            var no_floats: Array[Float64, 0] = []
            _ = entry_ref_call(_mamba_block_entry(), NEURAL_MAMBA3_SESSION_INFO, a, words, no_floats)


# ---------------------------------------------------------------- shapes and configuration


def _weight_shapes(blk: NNBlockSlot) -> List[List[Int]]:
    """The weight shapes of a configured block (bindings/causal_lm_construct_run.mojo `causal_recurrent_block` and
    `causal_transformer_block`; the optional tensors after the base ones). A session's kind is its block's + 4."""
    var kind = _block_kind(blk.kind)
    var dm = blk.d_model
    var di = blk.d_inner
    if kind == NNB_MAMBA1:
        var r = blk.dt_rank
        return [[dm], [2 * di, dm], [di, 4], [di], [r + 32, di], [di, r], [di], [di, 16], [di], [dm, di]]
    if kind == NNB_MAMBA2:
        var nh = blk.nheads
        var cd = blk.conv_dim
        return [[dm], [2 * di + 256 + nh, dm], [cd, 4], [cd], [nh], [nh], [nh], [di], [dm, di]]
    if kind == NNB_MAMBA3:
        var nh = blk.nheads
        return [[dm], [blk.d_in_proj, dm], [nh], [128], [128], [nh, 128], [nh, 128], [nh], [dm, di]]
    var nh = blk.n_heads
    var nkv = blk.n_kv_heads
    var hd = blk.head_dim
    var it = blk.intermediate
    return [[dm], [dm], [nh * hd, dm], [nkv * hd, dm], [nkv * hd, dm], [dm, nh * hd], [it, dm], [it, dm], [dm, it],
            [nh * hd], [nkv * hd], [nkv * hd], [dm], [dm], [dm], [it], [dm], [it], [hd], [hd]]


def _count(shape: List[Int]) -> Int:
    var n = 1
    for i in range(len(shape)):  # small-loop(a tensor's rank)
        n *= shape[i]
    return n


def _recurrent_dims(mut blk: NNBlockSlot, dm: Int) raises:
    """d_model's derived words of a Mamba block (`causal_recurrent_block`, its refusals)."""
    var di = 2 * dm
    blk.d_model = dm
    blk.d_inner = di
    if blk.kind == NNB_MAMBA1:
        blk.dt_rank = (dm + 15) // 16
    elif blk.kind == NNB_MAMBA2:
        if dm % 32 != 0:
            raise Error("CausalLM: Mamba2 d_model must be a multiple of 32")
        blk.nheads = di // 64
        blk.conv_dim = di + 256
    else:
        if dm % 32 != 0:
            raise Error("Mamba3Block: d_model must be a multiple of 32")
        blk.nheads = di // 64
        blk.d_in_proj = 2 * di + 256 + 3 * blk.nheads + 32


def _f32_bits(number: Float64, name: String) raises -> Int:
    """`causal_f32_bits` (bindings/causal_lm_construct_run.mojo:39): a finite positive option's float32 bits."""
    if not isfinite(number) or number <= 0:
        raise Error("CausalLM: " + name + " must be finite and positive")
    var rounded = Float32(number)
    if not isfinite(rounded):
        raise Error("CausalLM: " + name + " exceeds float32 range")
    return Int(bitcast[DType.uint32](rounded))


def _transformer_config(mut blk: NNBlockSlot, dm: Int, gate_rows: Int, up_rows: Int, has_gate: Bool,
                        present: List[Bool]) raises:
    """`causal_transformer_block` (bindings/causal_lm_construct_run.mojo:153), its refusals in its order, from the NEW
    words kept in `config` and the shapes of the given weights. Once per load."""
    var w = blk.config.copy()
    var nh = Int(w[1])
    if nh < 1:
        raise Error("CausalLM: n_heads must be positive")
    var nkv = Int(w[2]) if w[3] != 0.0 else nh
    var hd = Int(w[4]) if w[5] != 0.0 else dm // nh
    if nh < 1 or nkv < 1 or hd < 1 or dm != nh * hd:
        raise Error("CausalLM: d_model must equal n_heads * head_dim, all positive")
    # The rest of the old block-state check (bindings/transformer_public_native_door.mojo:402-405
    # `_transformer_configuration`), in its words: grouped-query heads divide n_heads, head_dim is even (also when
    # rope_dim is given apart from it), and n_heads * head_dim fits int32. Once per load.
    if nh % nkv != 0 or hd % 2 != 0 or nh > 2147483647 // hd:
        raise Error("Transformer configuration has invalid attention/MLP dimensions")
    var norm_code = Int(w[13])
    var mk = Int(w[16])
    var gated = mk == 0 or mk == 3 or mk == 4
    var mlp_names: List[String] = [String("'swiglu'"), String("'gelu'"), String("'gelu_tanh'"), String("'geglu'"),
                                   String("'geglu_tanh'")]
    if gated and not has_gate:
        raise Error("CausalLM: gate_proj.weight is missing; mlp=" + mlp_names[mk] + " is gated")
    if not gated and has_gate:
        raise Error("CausalLM: gate_proj.weight is present but mlp=" + mlp_names[mk] + " has no gate")
    var it = gate_rows if gated else up_rows
    if it < 1:
        raise Error("CausalLM: projection must have positive intermediate size")
    var defaults = _tail_default()
    var tail = defaults.copy()
    tail[0] = _f32_bits(w[7], "rope_theta")
    # rope_scaling (NEW words 22 .. 26: kind 0 None / 1 'linear' / 2 'llama3', factor, low_freq_factor,
    # high_freq_factor, original_max_position_embeddings; core/nn_blocks_schema.mojo packs them and refuses an
    # unknown type in the door's words), bindings/causal_lm_construct_run.mojo:189-201 in its order
    var scaling = Int(w[22]) if len(w) > 22 else 0
    if scaling == 1 or scaling == 2:
        tail[1] = scaling
        tail[2] = _f32_bits(w[23], "rope_scaling factor")
        if scaling == 2:
            tail[3] = _f32_bits(w[24], "low_freq_factor")
            tail[4] = _f32_bits(w[25], "high_freq_factor")
            tail[5] = Int(w[26])
            if w[25] <= w[24] or tail[5] < 1:
                raise Error("CausalLM: llama3 rope_scaling needs high_freq_factor > low_freq_factor "
                            + "and a positive original_max_position_embeddings")
    var rd = Int(w[8]) if w[9] != 0.0 else hd
    if rd < 1 or rd > hd or rd % 2 != 0:
        raise Error("CausalLM: rope_dim must be positive even and no larger than head_dim")
    tail[6] = 0 if rd == hd else rd
    tail[7] = Int(w[10])
    tail[8] = 1 if w[11] != 0.0 else 0
    tail[9] = 1 if w[12] != 0.0 else 0
    tail[10] = norm_code
    tail[11] = _f32_bits(w[14], "norm_eps")
    tail[12] = 1 if w[15] != 0.0 else 0
    tail[13] = mk
    tail[14] = 1 if w[17] != 0.0 else 0
    tail[15] = 1 if w[18] != 0.0 else 0
    tail[16] = _f32_bits(w[19], "attn_softcap") if w[20] != 0.0 else 0
    if tail[7] < 1:
        raise Error("CausalLM: max_positions must be positive")
    if tail[12] != 0 and norm_code != 1:
        raise Error("CausalLM: norm_bias=True needs norm='layernorm'")
    if tail[15] != 0 and norm_code == 1:
        raise Error("CausalLM: qk_norm=True with norm='layernorm' is not supported (qk_norm is an RMSNorm)")
    if Int(w[6]) < 0:
        raise Error("CausalLM: sliding window must be nonnegative")
    var extended = False
    for i in range(17):  # small-loop(the block options record)
        extended = extended or tail[i] != defaults[i]
    # the optional tensors' flags and presence (CAUSAL_BLOCK_OPTIONAL_PRESENT / _MISSING, the door's words)
    var flags: List[Int] = [tail[8], tail[8], tail[8], tail[9], tail[12], tail[12], tail[14], tail[14],
                            tail[14] if gated else 0, tail[15], tail[15]]
    var names = nn_block_weight_names(NNB_TRANSFORMER)
    for i in range(11):  # small-loop(the eleven optional tensors)
        if present[i] and flags[i] == 0:
            raise Error("CausalLM: " + names[9 + i] + " is present but its option is off")
        if not present[i] and flags[i] != 0:
            raise Error("CausalLM: " + names[9 + i] + " is required by its option but missing")
    blk.d_model = dm
    blk.n_heads = nh
    blk.n_kv_heads = nkv
    blk.head_dim = hd
    blk.intermediate = it
    blk.window = Int(w[6])
    blk.gated = gated
    blk.extended = extended
    blk.tail = tail^


# ---------------------------------------------------------------- weights


def _take_config(mut dst: NNBlockSlot, src: NNBlockSlot):
    """A block's configuration words (no weights, no buffers) from `src` into `dst`: a load's result into the block,
    a block's into its session at open."""
    dst.d_model = src.d_model
    dst.d_inner = src.d_inner
    dst.dt_rank = src.dt_rank
    dst.nheads = src.nheads
    dst.conv_dim = src.conv_dim
    dst.d_in_proj = src.d_in_proj
    dst.n_heads = src.n_heads
    dst.n_kv_heads = src.n_kv_heads
    dst.head_dim = src.head_dim
    dst.intermediate = src.intermediate
    dst.window = src.window
    dst.gated = src.gated
    dst.extended = src.extended
    dst.dt_lo = src.dt_lo
    dst.dt_hi = src.dt_hi
    dst.tail = src.tail.copy()
    dst.config = src.config.copy()
    dst.parts = src.parts


def _profile_parts(blk: _SlotPtr) raises:
    """numeric_profile='fixed15_v1' (bindings/causal_lm_construct_door.mojo:722-745, `_model_parts_mask` :761), once
    per load: the block's parts mask (on a GPU column after the device sabotage arms, as the door's gpu route), and on
    a GPU column the int15 planes of each projection whose part is on and whose weight is present, made by the
    column's quantizer (linalg op 6, the door's `_model_quantize15`: one call per projection, once per load). The CPU
    column's fixed15 entry (neural host op 34) quantizes inside its own body and takes no planes (the door sends it
    none either). None / 'fp32_v1': no parts, no planes."""
    blk[].parts = 0
    blk[].planes_hi = List[List[Int8]]()
    blk[].planes_lo = List[List[Int8]]()
    blk[].planes_ex = List[List[Int32]]()
    if blk[].kind != NNB_TRANSFORMER or Int(blk[].config[21]) != NNB_PROFILE_FIXED15:
        return
    # lane lm3c: a per-part dict (core/numeric_profile_spec.mojo `np_profile_block_hook`) puts its mask + 1 in word 27;
    # 0 (or a 27-word record): the preset's mask
    var mask = NP_MASK_FIXED15_V1
    if len(blk[].config) > 27 and blk[].config[27] > 0.0:
        mask = Int(blk[].config[27]) - 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        blk[].parts = np_block_parts(mask)
    else:
        blk[].parts = np_block_parts(np_parts_sabotage_device(mask))
        if blk[].parts == 0:
            return
        var shapes = _weight_shapes(blk[])
        var linalg = EntryRef(seam_linalg_native(), 0)
        for j in range(7):  # small-loop(the seven projections q, k, v, o, gate, up, down; once per load)
            var hi = List[Int8]()
            var lo = List[Int8]()
            var ex = List[Int32]()
            if np_part_on(blk[].parts, j) and _w(blk, 2 + j) != 0:
                var rows = shapes[2 + j][0]
                var cols = shapes[2 + j][1]
                hi = List[Int8](length=rows * cols, fill=Int8(0))
                lo = List[Int8](length=rows * cols, fill=Int8(0))
                ex = List[Int32](length=rows, fill=Int32(0))
                var a: List[Int] = [Int(hi.unsafe_ptr()), Int(lo.unsafe_ptr()), Int(ex.unsafe_ptr()), _w(blk, 2 + j)]
                var words: List[Int] = [rows, cols]
                _ = entry_ref_call(linalg, CAUSAL_LIN_QUANTIZE_INT15, a, words, List[Float64]())
            blk[].planes_hi.append(hi^)
            blk[].planes_lo.append(lo^)
            blk[].planes_ex.append(ex^)


@always_inline
def _plane(blk: _SlotPtr, j: Int) -> Bool:
    """Whether projection j (0 q .. 6 down) runs from its int15 planes."""
    return j < len(blk[].planes_hi) and len(blk[].planes_hi[j]) > 0


def _load_weights(blk: _SlotPtr, call: _CallPtr) raises:
    """load_state_dict(state_dict, strict=True), and the construction's weights (the C construction runs it right
    after NEW): the call's named array block in state_dict order."""
    var o = _options(call)
    if o.word(NNB_O_STRICT, 1.0) == 0.0:
        raise Error("ValueError: neural block: load_state_dict needs strict=True: the block is rebuilt from one "
                    + "complete set of weights (call state_dict(), update it, and load the whole dictionary)")
    var count = len(nn_block_weight_names(blk[].kind))
    var given = List[MemberMatrix](capacity=count)
    for i in range(count):  # small-loop(the block's named arrays, once per load)
        given.append(_array_at(call, i))
    _load_from(blk, given)


def _projection_rows(m: MemberMatrix, dm: Int, name: String) raises -> Int:
    """The row count of an (intermediate, d_model) projection: its rows, or, when it arrives as ONE row of its
    elements (`_import`: a model file or a set_params carry), its element count over d_model (a true one-row
    projection answers 1 either way). A flat count d_model does not divide is refused in words naming the tensor
    (wave3 audit; it read as a floor before, refused later only as 'the wrong shape'). Every other projection (q, k,
    v, o, down) is read flat or 2-D by the one shape check of `_load_from`. Once per load."""
    if m.rows > 1 or dm <= 0:
        return m.rows
    var count = m.rows * m.cols
    if count % dm != 0:
        raise Error("CausalLM: " + name + " holds " + String(count) + " values, not a multiple of d_model "
                    + String(dm) + " (an (intermediate, d_model) projection given flat)")
    return count // dm


def _load_from(blk: _SlotPtr, given: List[MemberMatrix]) raises:
    """The block's weights from `given` (its tensors in state_dict order; an absent one: no data), as the door's
    `neural_block_load_state_dict_binding` / `_model_block` (bindings/causal_lm_construct_door.mojo:690-721) admit
    them: every name present (the missing refusal names the exact key set), the configuration derived from the norm
    weight's length, each shape checked, then the weights copied once into the block's own float32 words. A refusal
    leaves the block as it was. Once per load."""
    var kind = blk[].kind
    var names = nn_block_weight_names(kind)
    var base = _base_count(kind)
    var config = NNBlockSlot()
    config.kind = kind
    config.dt_lo = blk[].dt_lo
    config.dt_hi = blk[].dt_hi
    config.config = blk[].config.copy()
    var mlp_code = Int(blk[].config[16]) if kind == NNB_TRANSFORMER else 0
    var gated = mlp_code == 0 or mlp_code == 3 or mlp_code == 4
    for i in range(base):  # small-loop(the base weights: the missing check before any shape, as the door)
        if kind == NNB_TRANSFORMER and i == 6 and not gated:
            continue
        if not given[i].supplied():
            raise Error("CausalLM: weight dict mismatch; missing block tensor " + names[i] + "; the exact key set is "
                        + _tuple_text(names, base))
    var dm = given[0].rows * given[0].cols
    if kind == NNB_TRANSFORMER:
        var present = List[Bool](capacity=11)
        for i in range(11):  # small-loop(the optional tensors)
            present.append(given[9 + i].supplied())
        var has_gate = given[6].supplied()
        # wave3 (smoke 5767d8c673 identity.nn-ep-transformer-block.model-file 'CausalLM: gate_proj.weight has the
        # wrong shape'): the intermediate size from the gate's / up's element count when it arrives as one row (a
        # model file's IMPORT hands every tensor flat, `_import`); it was their row count, 1, so no TransformerBlock
        # model file loaded. A (rows, d_model) matrix from load_state_dict answers its rows, as before
        var gate_rows = _projection_rows(given[6], dm, names[6]) if has_gate else 0
        _transformer_config(config, dm, gate_rows, _projection_rows(given[7], dm, names[7]), has_gate, present)
    else:
        _recurrent_dims(config, dm)
    var shapes = _weight_shapes(config)
    var weights = List[List[Float32]](capacity=len(names))
    for i in range(len(names)):  # small-loop(the block's tensors: one copy each, once per load)
        var m = given[i]
        if not m.supplied():
            weights.append(List[Float32]())
            continue
        if m.dtype != MEMBER_F32 or m.stride != m.cols:
            raise Error("TypeError: neural block: " + names[i] + " must be a C-contiguous float32 buffer")
        var shape = shapes[i].copy()
        var n = _count(shape)
        # a 3-D conv weight (d, 1, 4) arrives as (d, 4); a vector as one row or one column
        if m.rows * m.cols != n or (len(shape) == 2 and m.rows > 1 and m.cols != shape[1]):
            raise Error("CausalLM: " + names[i] + " has the wrong shape")
        var values = List[Float32](unsafe_uninit_length=n)
        unsafe_memcpy(dest=values.unsafe_ptr(), src=_F32P(unsafe_from_address=m.data), count=n)
        weights.append(values^)
    _take_config(blk[], config)
    swap(blk[].weights, weights)
    # lane w80-xfmr: new bytes. The CPU column refuses a non-finite weight at the first use after this load
    # (`_host_admit`), as a GPU block session does at its first run after its weight key changes. The GPU session's
    # key is (the weight addresses, the process weight epoch): bump the epoch, because the new lists may reuse the
    # addresses of lists freed by an EARLIER load the session was keyed by (load A, forward, load B, load C at A's
    # addresses, forward: equal addresses at an unchanged epoch kept A's device copy, unscanned). Once per load.
    blk[].host_admitted = False
    weight_epoch_bump()
    blk[].grads = List[List[Float32]]()
    blk[].loaded = True
    blk[].loads += 1
    _profile_parts(blk)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == NNB_MAMBA3:
            # the door builds the block anew (`_model_block`): a GPU identical block opens a fresh prefill session at
            # construction (bindings/causal_lm_construct_door.mojo:746-755); a fast one opens it at its first call
            _prefill_close(blk)
            comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
                _ = _prefill_open(blk)


def _require_loaded(blk: _SlotPtr) raises:
    if not blk[].loaded:
        raise Error("RuntimeError: " + nn_block_kind_name(blk[].kind) + ": its weights are not loaded (construct it "
                    + "with weights, or call load_state_dict)")


def _host_admit(blk: _SlotPtr) raises -> Int:
    """CPU column, a Transformer block or session (or a CausalLM layer): refuse a NaN or infinity in the weights
    this slot hands to the host entries, ONCE per load, and answer HOST_WEIGHTS_ADMITTED_OP_BIT for the caller to OR
    onto the entry's code (transformer/neural_entry_table.mojo), so the entry makes no pass over them per call.

    Lane w80-xfmr (FOLLOWUPS w62-xfmr-weight-nan): every host forward, step and backward scanned every weight twice
    (`transformer_host_weights_opts` -> `refuse_bad_weights`, then `transformer_block_oracle` again): 2 x (2 d_model
    + 2 q_width d_model + 2 kv_width d_model + 3 intermediate d_model + the optional tensors) elements per call, per
    token of a decode, per layer of a CausalLM read. The GPU column scans once, when its block session builds the
    device weights at the first run after the weights change. Now the host column does the same: the first use after
    `_load_from` (which clears the mark) runs the oracle's own `refuse_nonfinite` over every present tensor in the
    state_dict order, under the same names (`nn_block_weight_names` is `refuse_nonfinite_weights`' order), so the
    refusal a user sees is the same text at the same call; a refused block stays unmarked and refuses again at every
    later use, as the GPU session (cleared on the failure) does. The cost: one Bool test per call."""
    if not blk[].host_admitted:
        var names = nn_block_weight_names(_block_kind(blk[].kind))
        for i in range(len(blk[].weights)):  # small-loop(the block's tensors, once per load)
            if len(blk[].weights[i]) > 0:
                refuse_nonfinite(names[i], blk[].weights[i])
        blk[].host_admitted = True
    return HOST_WEIGHTS_ADMITTED_OP_BIT


@always_inline
def _w(blk: _SlotPtr, i: Int) -> Int:
    """A weight's address (0: an absent optional tensor or the ungated MLP's gate)."""
    if i >= len(blk[].weights) or len(blk[].weights[i]) == 0:
        return 0
    return Int(blk[].weights[i].unsafe_ptr())


def _report(owner: _SlotPtr, i: Int, n: Int) -> Int:
    """Report buffer `i` of `owner` sized `n` (kept: the block's h_last_ .. theta_last_ attributes; resized only when
    the shape changes)."""
    while len(owner[].reports) <= i:  # small-loop(at most four reports)
        owner[].reports.append(List[Float32]())
    if len(owner[].reports[i]) != n:
        owner[].reports[i] = List[Float32](length=n, fill=0.0)
    return Int(owner[].reports[i].unsafe_ptr())


# ---------------------------------------------------------------- state pieces


def _piece_counts(blk: NNBlockSlot, b: Int, cap: Int) -> List[Int]:
    """The element counts of a state's pieces for batch `b` (Transformer: `cap` positions or the window),
    Python's attribute order (allocate_state, bindings/causal_lm_public_door.mojo:808 and
    bindings/mamba_public_native_door.mojo `_m3_allocate`). A session's kind is its block's + 4."""
    var kind = _block_kind(blk.kind)
    if kind == NNB_MAMBA1:
        return [b * blk.d_inner * 4, b * blk.d_inner * 16]
    if kind == NNB_MAMBA2:
        var cd = blk.conv_dim
        var nh = blk.nheads
        return [b * cd * 4, b * nh * 64 * 128, b * 256 * cd, b * 256 * nh]
    if kind == NNB_MAMBA3:
        var h = blk.nheads
        return [b * h * 32, b * h * 64 * 128, b * 64 * h * 128, b * 64 * h * 128, b * 64 * h * 64, b * 64 * h,
                b * 64 * h, b * 64 * h, b * h * 128, b * h * 64]
    var slots = cap if blk.window == 0 else blk.window
    var n = b * blk.n_kv_heads * slots * blk.head_dim
    return [n, n]


def _piece_names(kind: Int) -> List[String]:
    if kind == NNB_MAMBA1:
        return [String("conv_window"), String("h")]
    if kind == NNB_MAMBA2:
        return [String("conv_window"), String("h"), String("buffer_xbc"), String("buffer_dtraw")]
    if kind == NNB_MAMBA3:
        return [String("theta"), String("h"), String("buffer_qrot"), String("buffer_krot"), String("buffer_v"),
                String("buffer_dt"), String("buffer_sig"), String("buffer_adt"), String("pending_k"),
                String("pending_v")]
    return [String("k_cache"), String("v_cache")]


def _check_state(blk: _SlotPtr, st: _SlotPtr) raises:
    """A state handed to a block call or a session: its kind, and its pieces sized for this block (the door's
    `_mutable` shape refusal, bindings/generation_buffers_door.mojo:446, by element count)."""
    var kind = blk[].kind
    if st[].kind != NNB_STATE + kind:
        raise Error("TypeError: " + nn_block_kind_name(kind) + ": state must be a " + nn_block_kind_name(NNB_STATE
                    + kind) + ", got a " + nn_block_kind_name(st[].kind))
    if kind == NNB_TRANSFORMER and (st[].n_kv_heads != blk[].n_kv_heads or st[].head_dim != blk[].head_dim
                                    or st[].window != blk[].window):
        raise Error("CausalLM: TransformerState does not match this block (n_kv_heads, head_dim or window differs)")
    # audit-nn: the pieces' names (up to ten Strings) are built only inside a refusal (was a List of Strings built on
    # every block call with a state: per token per layer in a caller's decode loop)
    if st[].batch == 0:
        # a Mamba state made from arrays: its batch is its first piece's length over this block's per-row count,
        # read once at its first use (the pieces arrive flat: the leading dimensions are not words of the C value)
        var per_row = _piece_counts(blk[], 1, 1)[0]
        var given = st[].piece_len(0)
        if per_row <= 0 or given < per_row or given % per_row != 0:
            raise Error("CausalLM: " + _piece_names(kind)[0] + " has " + String(given) + " elements, a multiple of "
                        + String(per_row) + " for this block")
        st[].batch = given // per_row
    var counts = _piece_counts(blk[], st[].batch, st[].max_tokens)
    for i in range(len(counts)):  # small-loop(a state's pieces)
        if st[].piece_len(i) != counts[i]:
            raise Error("CausalLM: " + _piece_names(kind)[i] + " has " + String(st[].piece_len(i)) + " elements, want "
                        + String(counts[i]) + " for this block and batch " + String(st[].batch))


def _new_state(blk: _SlotPtr, b: Int, cap: Int) -> NNBlockSlot:
    """A zero state of `blk` for `b` sequences (`cap` positions: Transformer only)."""
    var st = NNBlockSlot()
    st.kind = NNB_STATE + blk[].kind
    st.batch = b
    st.max_tokens = cap
    st.n_kv_heads = blk[].n_kv_heads
    st.head_dim = blk[].head_dim
    st.window = blk[].window
    var counts = _piece_counts(blk[], b, cap)
    for i in range(len(counts)):  # small-loop(a state's pieces)
        st.pieces.append(List[Float32](length=counts[i], fill=0.0))
    return st^


# ---------------------------------------------------------------- input shape


@fieldwise_init
struct _Seq(ImplicitlyCopyable, Movable):
    var data: Int
    var b: Int
    var l: Int


def _sequence(m: MemberMatrix, d: Int, step: Bool) raises -> _Seq:
    """x as (B, L, d_model): `rows` B, `cols` L * d_model, `steps` L (0: cols / d_model); a step's (B, d_model) is
    (B, 1, d_model). The door's refusals (`_neural_input`, bindings/neural_block_public_door.mojo:881-885)."""
    if not m.given() or m.dtype != MEMBER_F32 or m.stride != m.cols:
        raise Error("TypeError: neural block: x must be a C-contiguous float32 buffer")
    if not step and m.steps == 0:
        # a 2-D X (the C API's steps word is extents[1] of a rank-3 X, 0 for a matrix): only a step reads (B, d_model)
        # as one token per row. forward / decode / backward refuse it as the old door did (`_neural_input`, step False:
        # rank 3 only); torch would read a 2-D input as one unbatched sequence (L, d_model), never as (B, 1, d_model),
        # so taking it as B one-token rows answered a different question silently. One compare per call.
        raise Error("neural block: x must be (B, L, d_model) with positive B and L and the weights' d_model "
                    + String(d) + ", got a 2-D x of shape (" + String(m.rows) + ", " + String(m.cols) + ")")
    var l = m.steps if m.steps > 0 else (m.cols // d if d > 0 else 0)
    if m.rows < 1 or l < 1 or l * d != m.cols:
        raise Error("neural block: x must be (B, L, d_model)" + (String(" -- or (B, d_model) for a step --") if step
                    else String("")) + " with positive B and L and the weights' d_model " + String(d)
                    + ", got shape (" + String(m.rows) + ", " + String(l) + ", " + String(m.cols // l if l > 0 else 0)
                    + ")")
    if step and l != 1:
        raise Error("neural block: a decode step takes exactly one token per row, got L = " + String(l)
                    + "; use forward() for prefill")
    return _Seq(m.data, m.rows, l)


def _dst(call: _CallPtr, b: Int, l: Int, d: Int) raises -> Int:
    """The caller's output view for y (B x L * d_model float32): written whole by the entry."""
    var m = call[].dst
    if not m.given() or m.dtype != MEMBER_F32 or m.rows != b or m.cols != l * d or m.stride != m.cols:
        raise Error("ValueError: mojolearn core C API: the output of this call is " + String(b) + " x "
                    + String(l * d) + " float32 (B x L * d_model)")
    return m.data


# ---------------------------------------------------------------- one carried-state or fresh call


def _carried_lists(blk: _SlotPtr, owner: _SlotPtr, st: _SlotPtr, x: Int, y: Int, b: Int, l: Int, step: Bool,
                   mut addresses: List[Int], mut words: List[Int], mut floats: List[Float64]) raises:
    """The words of one carried-state call of `blk` on the pieces of `st` (a state record or a session), reports
    into `owner` (the bindings/causal_lm_public_door.mojo:1372-1430 and samba_inference_native_door.mojo:49-75
    layouts). Built once per block call, once per session open."""
    var kind = _block_kind(blk[].kind)
    var d = blk[].d_model
    addresses = List[Int](capacity=48)
    addresses.append(x)
    var base = _base_count(kind)
    # fixed15_v1 (blk.parts != 0): both option tails always, then the parts mask (CPU op 34, GPU op 35); on a GPU
    # column a projection with planes sends a zero float32 slot and its three planes follow the optional tensors
    # (bindings/causal_lm_public_door.mojo `_transformer_arg_words` :1000-1025, `_transformer_param_words` :1028)
    var fixed15 = kind == NNB_TRANSFORMER and blk[].parts != 0
    for i in range(base):  # small-loop(the base weights)
        if fixed15 and i >= 2 and _plane(blk, i - 2):
            addresses.append(0)
        else:
            addresses.append(_w(blk, i))
    if kind == NNB_TRANSFORMER:
        addresses.append(st[].piece_ptr(0))  # a lent state: the caller's buffers, updated in place
        addresses.append(st[].piece_ptr(1))
        addresses.append(y)
        if blk[].extended or fixed15:
            for i in range(11):  # small-loop(the optional tensors)
                addresses.append(_w(blk, 9 + i))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if fixed15:
                for j in range(7):  # small-loop(the seven projections' plane triples)
                    if _plane(blk, j):
                        addresses.append(Int(blk[].planes_hi[j].unsafe_ptr()))
                        addresses.append(Int(blk[].planes_lo[j].unsafe_ptr()))
                        addresses.append(Int(blk[].planes_ex[j].unsafe_ptr()))
                    else:
                        addresses.append(0)
                        addresses.append(0)
                        addresses.append(0)
        words = List[Int](capacity=28)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            words.append(0)  # the block session's handle word, written by `_transformer_reserved`
        words.append(b)
        words.append(l)
        words.append(d)
        words.append(blk[].n_heads)
        words.append(blk[].n_kv_heads)
        words.append(blk[].head_dim)
        words.append(blk[].intermediate)
        words.append(st[].max_tokens)   # capacity
        words.append(st[].cached)       # index 8 + _TW: rewritten by a session's step
        words.append(blk[].window)
        if blk[].extended or fixed15:
            for i in range(17):  # small-loop(the block options tail)
                words.append(blk[].tail[i])
        if fixed15:
            words.append(blk[].parts)
        floats = List[Float64]()
        return
    for i in range(len(st[].pieces)):  # small-loop(the state's pieces)
        addresses.append(st[].piece_ptr(i))  # a lent state: the caller's buffers, updated in place
    addresses.append(y)
    # the scalar words: B, then L (absent for a step), d_model, then the family's counters
    words = List[Int](capacity=5)
    words.append(b)
    if not step:
        words.append(l)
    words.append(d)
    floats = List[Float64]()
    if kind == NNB_MAMBA2:
        addresses.append(_report(owner, 0, b * blk[].nheads * 64 * 128))
        words.append(st[].buffered)
        floats.append(blk[].dt_lo)
        floats.append(blk[].dt_hi)
    elif kind == NNB_MAMBA3:
        var h = blk[].nheads
        addresses.append(_report(owner, 0, b * h * 64 * 128))
        addresses.append(_report(owner, 1, b * h * 128))
        addresses.append(_report(owner, 2, b * h * 64))
        addresses.append(_report(owner, 3, b * h * 32))
        words.append(st[].buffered)
        words.append(1 if st[].pending else 0)


def _carried_run(blk: _SlotPtr, session_owner: _SlotPtr, st: _SlotPtr, step: Bool, addresses: List[Int],
                 mut words: List[Int], floats: List[Float64], l: Int) raises:
    """RUN of the words above and PACK of the counters into `st` (the door's PACK: cached_tokens, buffered_tokens,
    pending, absolute_position)."""
    var kind = _block_kind(blk[].kind)
    var result = 0
    if kind == NNB_TRANSFORMER:
        var fixed15 = blk[].parts != 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # lane w80-xfmr: the weights refused once per load (`_host_admit`), not per call
            var admitted = _host_admit(blk)
            if fixed15:
                result = entry_ref_call(_layer15_entry(), CAUSAL_BLOCK_HOST_FORWARD_INT15 | admitted, addresses, words,
                                        floats)
            else:
                result = entry_ref_call(_transformer_entry(), _T_HOST_FORWARD | admitted, addresses, words, floats)
        else:
            result = _transformer_reserved(_transformer_entry(), _transformer_session(session_owner),
                                           NEURAL_BLOCK_SESSION_FORWARD_INT15 if fixed15
                                           else NEURAL_BLOCK_SESSION_FORWARD, addresses, words)
        st[].cached = result
        return
    var operation = _M_STATE_FORWARD + 2 * kind + (1 if step else 0)
    if kind == NNB_MAMBA1:
        if st[].profile_id != 1 or not st[].usable:
            raise Error("CausalLM: incompatible or failed Mamba1 state")
        try:
            result = entry_ref_call(_mamba_state_entry(), operation, addresses, words, floats)
        except problem:
            st[].usable = False
            raise problem^
        # audit-nn (FOLLOWUPS nn3b): a block call on a state record advances absolute_position by L (the door's PACK,
        # bindings/causal_lm_public_door.mojo:1445); a decode SESSION advances it only for profile 2
        # (mamba/mamba_decode_session_run.mojo:100, bindings/mamba_public_native_door.mojo:733), which a C state never
        # holds (profile 1 only), so a session's position is the state's as opened
        if st[].kind != NNB_SESSION + NNB_MAMBA1 or st[].profile_id == 2:
            st[].position += l
        return
    result = entry_ref_call(_mamba_state_entry(), operation, addresses, words, floats)
    st[].buffered = result
    if kind == NNB_MAMBA3:
        st[].pending = False


def _fresh(blk: _SlotPtr, x: Int, y: Int, b: Int, l: Int) raises:
    """A forward with no state (state=None): the door's fresh routes (module note)."""
    var kind = blk[].kind
    var d = blk[].d_model
    if kind == NNB_TRANSFORMER and blk[].parts != 0:
        # fixed15_v1 (bindings/neural_block_public_door.mojo `_neural_plain` :1110 takes no fresh route for a block
        # with planes): a zero state for this call's B and L (`_neural_allocate(b, l)`), then the carried call
        var zero = _new_state(blk, b, l)
        var zp = _SlotPtr(unsafe_from_address=Int(Pointer(to=zero)))
        var addresses = List[Int]()
        var words = List[Int]()
        var floats = List[Float64]()
        _carried_lists(blk, blk, zp, x, y, b, l, False, addresses, words, floats)
        _carried_run(blk, blk, zp, False, addresses, words, floats, l)
        _ = len(zero.pieces)  # the pieces are read by address above
        return
    if kind == NNB_TRANSFORMER:
        var addresses = List[Int](capacity=26)
        addresses.append(x)
        for i in range(9):  # small-loop(the base weights)
            addresses.append(_w(blk, i))
        var words = List[Int](capacity=28)
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            words.append(0)  # the block session's handle word, written by `_transformer_reserved`
        words.append(b)
        words.append(l)
        words.append(d)
        words.append(blk[].n_heads)
        words.append(blk[].n_kv_heads)
        words.append(blk[].head_dim)
        words.append(blk[].intermediate)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            addresses.append(y)
        else:
            # the block session's fresh prefill (op 2: two empty cache words, capacity L, cached 0), as the door
            addresses.append(0)
            addresses.append(0)
            addresses.append(y)
            words.append(l)
            words.append(0)
        words.append(blk[].window)
        if blk[].extended:
            for i in range(11):  # small-loop(the optional tensors)
                addresses.append(_w(blk, 9 + i))
            for i in range(17):  # small-loop(the block options tail)
                words.append(blk[].tail[i])
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            # lane w80-xfmr: the weights refused once per load (`_host_admit`), not per call
            _ = entry_ref_call(_transformer_entry(), NEURAL_BLOCK_FORWARD_FRESH | _host_admit(blk), addresses, words,
                               List[Float64]())
        else:
            _ = _transformer_reserved(_transformer_entry(), _transformer_session(blk),
                                      NEURAL_BLOCK_SESSION_FORWARD_FRESH, addresses, words)
        return
    if kind == NNB_MAMBA3:
        var h = blk[].nheads
        var addresses = List[Int](capacity=15)
        addresses.append(x)
        for i in range(9):  # small-loop(the base weights)
            addresses.append(_w(blk, i))
        addresses.append(y)
        addresses.append(_report(blk, 0, b * h * 64 * 128))
        addresses.append(_report(blk, 1, b * h * 128))
        addresses.append(_report(blk, 2, b * h * 64))
        addresses.append(_report(blk, 3, b * h * 32))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # the door's GPU route: the block's prefill session (op 6) whenever the image keeps one
            # (bindings/neural_prefill_native_door.mojo:136-206), else the session-free op 5
            if _prefill_open(blk):
                _prefill_run(blk, NEURAL_MAMBA3_SESSION_FORWARD, addresses, b, l, d)
                return
        var words: List[Int] = [b, l, d]
        _ = entry_ref_call(_mamba_block_entry(), NEURAL_MAMBA3_FRESH_FORWARD, addresses, words, List[Float64]())
        return
    # Mamba-1 / Mamba-2: the CPU column from a zero state (the Python host route allocates one per call), a GPU
    # column stateless (zero state addresses: `causal_layer_stateless_plan`)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var zero = _new_state(blk, b, l)
        var addresses = List[Int]()
        var words = List[Int]()
        var floats = List[Float64]()
        _carried_lists(blk, blk, _SlotPtr(unsafe_from_address=Int(Pointer(to=zero))), x, y, b, l, False,
                       addresses, words, floats)
        _ = entry_ref_call(_mamba_state_entry(), _M_STATE_FORWARD + 2 * kind, addresses, words, floats)
        _ = len(zero.pieces)  # the pieces are read by address above
    else:
        # bindings/causal_lm_public_door.mojo:1353-1362 (Mamba-1) and :1385-1401 (Mamba-2): no state allocated
        var addresses = List[Int](capacity=17)
        addresses.append(x)
        for i in range(_base_count(kind)):  # small-loop(the base weights)
            addresses.append(_w(blk, i))
        var pieces = 2 if kind == NNB_MAMBA1 else 4
        for _ in range(pieces):  # small-loop(the state words: zero, stateless)
            addresses.append(0)
        addresses.append(y)
        var words: List[Int] = [b, l, d]
        var floats = List[Float64]()
        if kind == NNB_MAMBA2:
            addresses.append(_report(blk, 0, b * blk[].nheads * 64 * 128))
            words.append(0)
            floats = [blk[].dt_lo, blk[].dt_hi]
        _ = entry_ref_call(_mamba_state_entry(), _M_STATE_FORWARD + 2 * kind, addresses, words, floats)


# ---------------------------------------------------------------- block methods


def _state_of(o: _Options, k: Int, blk: _SlotPtr) raises -> _SlotPtr:
    var held = _held(o, k)
    var st = _at(held.word)
    _check_state(blk, st)
    return st


def _refuse_held(blk: _SlotPtr, st: _SlotPtr) raises:
    if st[].held_by != 0:
        if blk[].kind == NNB_MAMBA3:
            raise Error("Mamba3: state belongs to an open resident decode session; synchronize or close it first")
        raise Error("neural block: state is owned by a resident decode session")


def _forward(blk: _SlotPtr, call: _CallPtr, step: Bool) raises:
    """forward(x, state=None, *, lengths=None) and step(x, state) (bindings/neural_block_public_door.mojo:1270-1312,
    the Mamba-3 door bindings/mamba_public_native_door.mojo:266-298): y into the caller's dst."""
    _require_loaded(blk)
    var d = blk[].d_model
    var o = _options(call)
    var given = o.word(NNB_O_STATE, 0.0) != 0.0
    if step and not given:
        if blk[].kind == NNB_MAMBA3:
            raise Error("Mamba3Block.step: state is required (a decode step continues a sequence; allocate_state(B) "
                        + "makes the fresh one)")
        raise Error("neural block: state is required for step (a decode step continues a sequence; allocate_state(B) "
                    + "makes the fresh one)")
    var x = _sequence(call[].x, d, step)
    var y = _dst(call, x.b, x.l, d)
    if not step and o.word(NNB_O_LENGTHS, 0.0) != 0.0:
        if given:
            if blk[].kind == NNB_MAMBA3:
                raise Error("Mamba3Block.forward: lengths= (a ragged, right-padded batch) cannot carry a state; run "
                            + "the ragged prefill with state=None, or continue each sequence as its own batch")
            raise Error("neural block: lengths= (a ragged, right-padded batch) cannot carry a state; run the ragged "
                        + "prefill with state=None, or continue each sequence as its own batch")
        var count = o.whole(NNB_O_LENGTHS + 1, 0)
        if count != x.b:
            raise Error("neural block: one length is required per batch row")
        var sizes = List[Int](capacity=count)
        for i in range(count):  # small-loop(one length per batch row, once per call)
            var v = o.word(NNB_O_LENGTHS + 2 + i, 0.0)
            if v != Float64(Int(v)):
                raise Error("TypeError: neural block lengths entries must be integers, not bool or float")
            if Int(v) < 1 or Int(v) > x.l:
                raise Error("neural block: lengths must be in [1, L]")
            sizes.append(Int(v))
        # the door's ragged form: the rows' prefixes into a zero padded input, the plain fresh forward, the prefixes
        # of its output into the zeroed y (padding positions exactly +0.0)
        var n = x.b * x.l * d
        var padded = List[Float32](length=n, fill=0.0)
        var output = List[Float32](length=n, fill=0.0)
        neural_copy_row_prefixes(Int(padded.unsafe_ptr()), x.data, sizes, x.b, x.l, d)
        _fresh(blk, Int(padded.unsafe_ptr()), Int(output.unsafe_ptr()), x.b, x.l)
        var target = _F32P(unsafe_from_address=y)
        for i in range(n):  # small-loop(zero the output once; the prefixes are copied below)
            target[unsafe_offset=i] = 0.0
        neural_copy_row_prefixes(y, Int(output.unsafe_ptr()), sizes, x.b, x.l, d)
        _ = len(padded)
        _ = len(output)
        return
    if not given:
        _fresh(blk, x.data, y, x.b, x.l)
        return
    var st = _state_of(o, NNB_O_STATE, blk)
    _refuse_held(blk, st)
    if st[].batch != x.b:
        # the old blocks' words (Mamba2Block.step: "state buffer conv_window has shape ..."; TransformerBlock.forward:
        # a state allocated for another batch_size), one text for every block kind (lane w16-rest)
        raise Error("CausalLM: state buffer " + _piece_names(blk[].kind)[0] + " has shape for batch_size "
                    + String(st[].batch) + ", not x's B = " + String(x.b) + " (allocate the state with batch_size "
                    + String(x.b) + ")")
    if blk[].kind == NNB_TRANSFORMER and (st[].cached + x.l > st[].max_tokens
                                          or st[].cached + x.l > Int(blk[].config[10])):
        # w49-native (job 0104 parity_c_transformer row "a step past capacity"): the old door's admission before any
        # state work (216b2387dc bindings/neural_block_public_door.mojo:1066, its words), here for both columns before
        # any kernel runs; the host oracle's later "KV slots" refusal named no capacity. Two compares per call
        var past = st[].cached
        raise Error("neural block: cached_tokens plus sequence exceeds state capacity or max_positions (cached_tokens "
                    + String(past) + " + " + String(x.l) + " tokens; capacity " + String(st[].max_tokens)
                    + ", max_positions " + String(Int(blk[].config[10])) + ")")
    if blk[].kind == NNB_TRANSFORMER and st[].max_tokens > Int(blk[].config[10]):
        # w51-native (job 0105 parity_c_transformer "max_tokens 9000"): a state whose capacity passes the model's
        # max_positions is refused at its first call on both columns in the device KV cache's words (transformer/impl/
        # llama/modeling_llama.mojo LlamaKVCache "s_max ... exceeds the absolute-position ceiling"); the host oracle
        # reached its rope table first and refused it in other words ("declared max_positions", DEVIATION 2933).
        # One compare per call
        raise Error("neural block: state max_tokens " + String(st[].max_tokens)
                    + " exceeds the absolute-position ceiling " + String(Int(blk[].config[10]))
                    + " (the model's max_positions; allocate the state with max_tokens <= max_positions)")
    var addresses = List[Int]()
    var words = List[Int]()
    var floats = List[Float64]()
    _carried_lists(blk, blk, st, x.data, y, x.b, x.l, step, addresses, words, floats)
    _carried_run(blk, blk, st, step, addresses, words, floats, x.l)


def _backward(blk: _SlotPtr, call: _CallPtr) raises:
    """backward(x, grad_output): grad x and one gradient per weight (bindings/neural_block_public_door.mojo:1610-1790;
    the Transformer only at the default float32 options)."""
    _require_loaded(blk)
    var kind = blk[].kind
    var d = blk[].d_model
    if kind == NNB_TRANSFORMER and (blk[].extended or Int(blk[].config[21]) == NNB_PROFILE_FIXED15):
        raise Error(_backward_refusal(blk))
    var x = _sequence(call[].x, d, False)
    var dy = call[].y
    if not dy.given() or dy.dtype != MEMBER_F32 or dy.rows != x.b or dy.cols != x.l * d or dy.stride != dy.cols:
        raise Error("neural backward: grad_output must be a float32 (B, L, d_model) buffer of x's shape")
    # lane smoke-rest (smoke 17b5d89640: identity.mamba-poison.mamba{1,2,3}.backward-*-grad "refused in other
    # words"): the Mamba-1/2/3 backward refuses a non-finite grad_output itself, once, on every column and in every
    # route (autograd/kernels/mamba_refusal.mojo `mamba_refuse_grad_output`), in the words that name the first flat
    # index. Audit deleted-doors-audit (table re-read G2b row 12): the deleted door scanned grad_output for the MAMBA
    # blocks only (old bindings/neural_block_public_door.mojo:1633-1657 `if not transformer:`); a Transformer backward
    # had no scan and answered. The host scan kept here for the Transformer was a serial walk over every element of
    # grad_output per backward call that the door never made, and a refusal it never gave: removed
    # (a check with no old counterpart, not an experiment). Nothing scans a Transformer's grad_output.
    var base = _base_count(kind)
    var shapes = _weight_shapes(blk[])
    blk[].grads = List[List[Float32]](capacity=base + 1)
    blk[].grads.append(List[Float32](length=x.b * x.l * d, fill=0.0))
    for i in range(base):  # small-loop(one gradient per base weight)
        blk[].grads.append(List[Float32](length=_count(shapes[i]), fill=0.0))
    var addresses = List[Int](capacity=2 * base + 3)
    addresses.append(x.data)
    for i in range(base):  # small-loop(the base weights)
        addresses.append(_w(blk, i))
    addresses.append(dy.data)
    for i in range(base + 1):  # small-loop(grad x, then the weight gradients)
        addresses.append(Int(blk[].grads[i].unsafe_ptr()))
    if kind == NNB_TRANSFORMER:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var words: List[Int] = [x.b, x.l, d, blk[].n_heads, blk[].n_kv_heads, blk[].head_dim,
                                    blk[].intermediate, blk[].window]
            # lane w80-xfmr: the weights refused once per load (`_host_admit`), not per call
            _ = entry_ref_call(_transformer_entry(), NEURAL_BLOCK_BACKWARD | _host_admit(blk), addresses, words,
                               List[Float64]())
        else:
            # the door's GPU route: the block's session backward (op 3; bindings/neural_block_public_door.mojo
            # :1750-1771, the image publishes one entry for forward and training, so the forward's session serves it)
            var words: List[Int] = [0, x.b, x.l, d, blk[].n_heads, blk[].n_kv_heads, blk[].head_dim,
                                    blk[].intermediate, blk[].window]
            _ = _transformer_reserved(_transformer_entry(), _transformer_session(blk), NEURAL_BLOCK_SESSION_BACKWARD,
                                      addresses, words)
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == NNB_MAMBA3 and _prefill_open(blk):
            # the door's GPU route: the block's prefill session backward (op 7; :1793-1806)
            _prefill_run(blk, NEURAL_MAMBA3_SESSION_BACKWARD, addresses, x.b, x.l, d)
            return
    var words: List[Int] = [x.b, x.l, d]
    var floats = List[Float64]()
    var operation = NEURAL_MAMBA1_BACKWARD
    if kind == NNB_MAMBA2:
        operation = NEURAL_MAMBA2_BACKWARD
        floats = [blk[].dt_lo, blk[].dt_hi]
    elif kind == NNB_MAMBA3:
        operation = NEURAL_MAMBA3_BACKWARD
    _ = entry_ref_call(_mamba_block_entry(), operation, addresses, words, floats)


def _py_bool(word: Float64) -> String:
    """Python's repr of a bool option word."""
    if word != 0.0:
        return String("True")
    return String("False")


def _backward_refusal(blk: _SlotPtr) -> String:
    """The door's refusal of a Transformer backward off the default float32 options, in its words
    (bindings/neural_block_public_door.mojo:1614-1620): numeric_profile, then each named block option's repr."""
    var w = blk[].config.copy()
    var profile = Int(w[21])
    var text = String("NotImplementedError: TransformerBlock.backward requires default float32 block options (the "
                      + "default block options only); numeric_profile=")
    var profiles: List[String] = [String("None"), String("fixed15_v1"), String("fp32_v1")]
    text += profiles[profile if profile >= 0 and profile <= 2 else 0]
    var norms: List[String] = [String("'rmsnorm'"), String("'layernorm'"), String("'rmsnorm_offset'")]
    var mlps: List[String] = [String("'swiglu'"), String("'gelu'"), String("'gelu_tanh'"), String("'geglu'"),
                              String("'geglu_tanh'")]
    text += ", norm=" + norms[Int(w[13])] + ", mlp=" + mlps[Int(w[16])]
    text += ", qkv_bias=" + _py_bool(w[11]) + ", o_bias=" + _py_bool(w[12])
    text += ", norm_bias=" + _py_bool(w[15]) + ", mlp_bias=" + _py_bool(w[17])
    text += ", qk_norm=" + _py_bool(w[18]) + ", rope_scaling="
    var scaling = Int(w[22]) if len(w) > 22 else 0
    var order = Int(w[28]) if len(w) > 28 else 0
    if scaling != 0 and order > 0:
        # leftovers2: the keys in the order the caller's dict gave them (core/nn_blocks_schema.mojo `_key_order`),
        # as Python's repr of that dict
        var ids = List[Int]()
        while order > 0:  # small-loop(at most six keys)
            ids.append(order % 8)
            order //= 8
        text += "{"
        for j in range(len(ids)):  # small-loop(at most six keys)
            var id = ids[len(ids) - 1 - j]
            if j > 0:
                text += ", "
            if id == 1:
                text += "'type': " + ("'linear'" if scaling == 1 else "'llama3'")
            elif id == 2:
                text += "'rope_type': " + ("'linear'" if scaling == 1 else "'llama3'")
            elif id == 3:
                text += "'factor': " + schema_float_repr(w[23])
            elif id == 4:
                text += "'low_freq_factor': " + schema_float_repr(w[24])
            elif id == 5:
                text += "'high_freq_factor': " + schema_float_repr(w[25])
            else:
                text += "'original_max_position_embeddings': " + String(Int(w[26]))
        text += "}"
    elif scaling == 0:
        text += "None"
    elif scaling == 1:
        text += "{'type': 'linear', 'factor': " + schema_float_repr(w[23]) + "}"
    else:
        text += ("{'type': 'llama3', 'factor': " + schema_float_repr(w[23]) + ", 'low_freq_factor': "
                 + schema_float_repr(w[24]) + ", 'high_freq_factor': " + schema_float_repr(w[25])
                 + ", 'original_max_position_embeddings': " + String(Int(w[26])) + "}")
    return text


def _made(slot: _SlotPtr, kind: Int, word: Int):
    """The new state of a D3 output: [kind, member state word] in export block NNB_MADE for the reader to mint."""
    slot[].ints = [Int64(kind), Int64(word)]


def _allocate_state(blk: _SlotPtr, call: _CallPtr) raises:
    """allocate_state(batch_size[, max_tokens]): a zero state (bindings/neural_block_public_door.mojo:836-848,
    bindings/mamba_public_native_door.mojo:234-249)."""
    _require_loaded(blk)
    var o = _options(call)
    var name = nn_block_kind_name(blk[].kind) + ".allocate_state"
    if o.count < 1:
        raise _missing(name, "batch_size")
    var b = o.whole(NNB_O_BATCH, 0)
    var cap = 1
    if blk[].kind == NNB_TRANSFORMER:
        if o.count < 2:
            raise _missing(name, "max_tokens")
        cap = o.whole(NNB_O_MAX_TOKENS, 0)
    if blk[].kind == NNB_MAMBA3:
        if b < 1:
            raise Error("Mamba3Block: batch_size must be positive, got " + String(b))
    elif b < 1 or cap < 1:
        raise Error("neural block: batch_size and max_tokens must be positive")
    var st = _new_state(blk, b, cap)
    var st_kind = st.kind  # read before the move: the arguments are evaluated after it
    _made(blk, st_kind, _mint(st^))


def _to(blk: _SlotPtr, call: _CallPtr) raises:
    """to(device=None, dtype=None) (bindings/neural_block_public_door.mojo:750-767): this library's device, or None,
    keeps the block; another column is refused in the route's words (a state belongs to the library that made it).
    The dtype is the schema's (float32 only)."""
    var o = _options(call)
    var device = o.whole(NNB_O_DEVICE, -1)
    if device < 0:
        return
    var refusal = member_route_device_refusal(device)
    if refusal.byte_length() > 0:
        raise Error(refusal)


def _decode_session(blk: _SlotPtr, call: _CallPtr) raises:
    """decode_session(state): the session's member word in NNB_MADE (D3)."""
    var word = _open_session(blk, call[].state, _held(_options(call), NNB_O_STATE))
    _made(blk, NNB_SESSION + blk[].kind, word)


def _open_session(blk: _SlotPtr, block_word: Int, held: _Held) raises -> Int:
    """A session of the block on the state (bindings/mamba_public_native_door.mojo:527-668,
    bindings/transformer_decode_pyapi_door.mojo:774-883): the state marked held. Its member word.
    `decode_session(state)` and `<Kind>DecodeSession(block, state)`.
    CPU column: the door's host arm, the session's own copy of the block's configuration and weights and of the
    state's pieces, the step words built once (a fixed15_v1 block: its parts mask and both option tails, the step the
    block's fixed15 host entry, op 34).
    GPU column: the door's device arm, THE SAME RESIDENT SESSION (`_resident_open`): the weights and the state uploaded
    once here, every step / decode / forward one call on it, nothing uploaded, downloaded, allocated or looked up per
    token beyond what the door's own per-token call does."""
    _require_loaded(blk)
    var kind = blk[].kind
    if kind >= NNB_SESSION:
        raise Error("TypeError: a decode session takes a Mamba1Block, Mamba2Block, Mamba3Block or TransformerBlock")
    var what = nn_block_kind_name(NNB_SESSION + kind)
    if held.word == 0:
        raise Error(what + ": state is required (allocate_state)")
    var st = _at(held.word)
    _check_state(blk, st)
    if st[].held_by != 0:
        if kind == NNB_TRANSFORMER:
            raise Error("TransformerDecodeSession: the state belongs to an open resident session")
        raise Error(what + ": the state is owned by an open resident decode session (its pieces live in the session, "
                    + "on the device or on the host, and the caller's buffers are stale); call sync_state() or close() "
                    + "on the session first")
    if kind == NNB_TRANSFORMER and st[].batch < 1:
        raise Error("TransformerDecodeSession: the state holds no rows")
    var session = NNBlockSlot()
    session.kind = NNB_SESSION + kind
    _take_config(session, blk[])
    session.loaded = True
    session.loads = blk[].loads
    session.batch = st[].batch
    session.max_tokens = st[].max_tokens
    session.cached = st[].cached
    session.buffered = st[].buffered
    session.pending = st[].pending
    session.position = st[].position
    session.profile_id = st[].profile_id
    session.usable = st[].usable
    session.block_word = block_word
    session.state_word = held.word
    session.state_handle = held.handle
    session.open = True
    var d = blk[].d_model
    var word = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        session.weights = blk[].weights.copy()  # Python: "the session copies the weights ... when it opens"
        session.host_admitted = blk[].host_admitted  # lane w80-xfmr: the same bytes; a session never rewrites them
        session.pieces = _pieces_owned(st)  # a lent state's pieces read from the caller's buffers
        session.scratch_x = List[Float32](length=st[].batch * d, fill=0.0)
        session.scratch_y = List[Float32](length=st[].batch * d, fill=0.0)
        word = _mint(session^)
        var s = _at(word)
        # the step words, once: x and y are the session's scratch rows (a step call points them at the caller's)
        _carried_lists(s, s, s, Int(s[].scratch_x.unsafe_ptr()), Int(s[].scratch_y.unsafe_ptr()), s[].batch, 1,
                       True, s[].step_addresses, s[].step_words, s[].step_floats)
    else:
        # the reports a Mamba-2 / Mamba-3 step writes (the door makes them per call; here once per session)
        var b = st[].batch
        if kind == NNB_MAMBA2:
            session.reports.append(List[Float32](length=b * blk[].nheads * 64 * 128, fill=0.0))
        elif kind == NNB_MAMBA3:
            var h = blk[].nheads
            session.reports.append(List[Float32](length=b * h * 64 * 128, fill=0.0))
            session.reports.append(List[Float32](length=b * h * 128, fill=0.0))
            session.reports.append(List[Float32](length=b * h * 64, fill=0.0))
            session.reports.append(List[Float32](length=b * h * 32, fill=0.0))
        _resident_open(session, blk, st)
        var resident = session.resident
        var pin = session.resident_pin
        try:
            word = _mint(session^)
        except problem:
            # a refused mint (too many live states) leaves the resident session to release here
            _resident_release_words(kind, resident, pin)
            raise problem^
        var s = _at(word)
        if kind == NNB_MAMBA3:
            # the step's six addresses, once: x and y rewritten per call, the four reports fixed
            s[].step_addresses = [0, 0, Int(s[].reports[0].unsafe_ptr()), Int(s[].reports[1].unsafe_ptr()),
                                  Int(s[].reports[2].unsafe_ptr()), Int(s[].reports[3].unsafe_ptr())]
    st[].held_by = word
    return word


# ---------------------------------------------------------------- the GPU column's resident sessions


def _resident_open(mut session: NNBlockSlot, blk: _SlotPtr, st: _SlotPtr) raises:
    """Open the door's device-arm session on `blk`'s weights and `st`'s pieces (each uploaded once, here), its handle
    into `session.resident` (and the Transformer's pin into `session.resident_pin`). GPU column only."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var kind = blk[].kind
        var b = st[].batch
        var d = blk[].d_model
        if kind == NNB_TRANSFORMER:
            # bindings/transformer_decode_pyapi_door.mojo:826-858: CREATE, PIN (the lease every per-call run takes,
            # resolved once), OPEN (OPEN15 with the int15 planes under fixed15_v1)
            var entry = _decode_entry()
            var none: Array[Int, 0] = []
            var no_floats: Array[Float64, 0] = []
            var handle = entry_ref_call(entry, CAUSAL_SESSION_DECODE_CREATE, none, none, no_floats)
            var pin = 0
            try:
                var pin_words: Array[Int, 1] = [handle]
                pin = entry_ref_call(entry, CAUSAL_SESSION_DECODE_PIN, none, pin_words, no_floats)
                var packed = blk[].parts != 0
                var a = List[Int](capacity=43)
                for i in range(9):  # small-loop(the nine base weights; a projection with planes sends zero)
                    if packed and i >= 2 and _plane(blk, i - 2):
                        a.append(0)
                    else:
                        a.append(_w(blk, i))
                a.append(st[].piece_ptr(0))  # a lent state: uploaded from the caller's buffers
                a.append(st[].piece_ptr(1))
                for i in range(11):  # small-loop(the optional tensors, zero when absent)
                    a.append(_w(blk, 9 + i))
                if packed:
                    for j in range(7):  # small-loop(the seven projections' plane triples)
                        if _plane(blk, j):
                            a.append(Int(blk[].planes_hi[j].unsafe_ptr()))
                            a.append(Int(blk[].planes_lo[j].unsafe_ptr()))
                            a.append(Int(blk[].planes_ex[j].unsafe_ptr()))
                        else:
                            a.append(0)
                            a.append(0)
                            a.append(0)
                # the door's resident shape words: [h, B, d_model, n_heads, n_kv_heads, head_dim, intermediate,
                # max_tokens, cached_tokens, window], the 17-word options tail always, the parts mask under fixed15
                var words = List[Int](capacity=29)
                words.append(handle)
                words.append(b)
                words.append(d)
                words.append(blk[].n_heads)
                words.append(blk[].n_kv_heads)
                words.append(blk[].head_dim)
                words.append(blk[].intermediate)
                words.append(st[].max_tokens)
                words.append(st[].cached)
                words.append(blk[].window)
                for i in range(17):  # small-loop(the block options tail)
                    words.append(blk[].tail[i])
                if packed:
                    words.append(blk[].parts)
                session.cached = entry_ref_call(entry, CAUSAL_SESSION_DECODE_OPEN15 if packed
                                                else CAUSAL_SESSION_DECODE_OPEN, a, words, List[Float64]())
            except problem:
                _resident_release_words(kind, handle, pin)
                raise problem^
            session.resident = handle
            session.resident_pin = pin
            return
        # Mamba: the weights then the state's pieces (mamba/native_decode_dispatch.mojo op 3 layouts)
        var a = List[Int](capacity=24)
        if kind == NNB_MAMBA1:
            a.append(0)
        for i in range(_base_count(kind)):  # small-loop(the block's weights)
            a.append(_w(blk, i))
        for i in range(len(st[].pieces)):  # small-loop(the state's pieces)
            a.append(st[].piece_ptr(i))  # a lent state: uploaded from the caller's buffers
        if kind == NNB_MAMBA1:
            if st[].profile_id != 1:
                raise Error("Mamba1 resident decode requires the binding's supported profile")
            var box = unsafe_alloc[Mamba1DecodeSession](1)
            box.unsafe_write(Mamba1DecodeSession())
            box[].usable = False
            try:
                _m1_session_open_run(box[], a, b, d, 0)
            except problem:
                box.unsafe_deinit_pointee()
                box.unsafe_free()
                raise problem^
            box[].usable = True
            session.resident = Int(box)
        elif kind == NNB_MAMBA2:
            var box = unsafe_alloc[Mamba2DecodeSession](1)
            box.unsafe_write(Mamba2DecodeSession())
            box[].usable = False
            try:
                _m2_session_open_run(box[], a, b, d, st[].buffered, Float32(blk[].dt_lo), Float32(blk[].dt_hi))
            except problem:
                box.unsafe_deinit_pointee()
                box.unsafe_free()
                raise problem^
            box[].usable = True
            session.resident = Int(box)
        else:
            var box = unsafe_alloc[Mamba3DecodeSession](1)
            box.unsafe_write(Mamba3DecodeSession())
            box[].usable = False
            try:
                _m3_session_open_run(box[], a, b, d, st[].buffered, 1 if st[].pending else 0)
            except problem:
                box.unsafe_deinit_pointee()
                box.unsafe_free()
                raise problem^
            box[].usable = True
            session.resident = Int(box)
    else:
        _ = session.resident
        _ = blk
        _ = st


def _resident_release_words(kind: Int, resident: Int, pin: Int):
    """Close and release a resident session (the door's `_session_release` / `transformer_decode_release`: a busy
    session refuses its close; its handle then goes with the process). GPU column only."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == NNB_TRANSFORMER:
            var entry = _decode_entry()
            var none: Array[Int, 0] = []
            var no_floats: Array[Float64, 0] = []
            if pin != 0:
                try:
                    var pin_words: Array[Int, 1] = [pin]
                    _ = entry_ref_call(entry, CAUSAL_SESSION_DECODE_UNPIN, none, pin_words, no_floats)
                except:
                    pass
            if resident != 0:
                try:
                    var words: Array[Int, 1] = [resident]
                    _ = entry_ref_call(entry, CAUSAL_SESSION_DECODE_CLOSE, none, words, no_floats)
                except:
                    pass
            return
        if resident == 0:
            return
        if kind == NNB_MAMBA1:
            var box = _M1P(unsafe_from_address=resident)
            try:
                box[].close()
            except:
                pass
            box.unsafe_deinit_pointee()
            box.unsafe_free()
        elif kind == NNB_MAMBA2:
            var box = _M2P(unsafe_from_address=resident)
            try:
                box[].close()
            except:
                pass
            box.unsafe_deinit_pointee()
            box.unsafe_free()
        else:
            var box = _M3P(unsafe_from_address=resident)
            try:
                box[].close()
            except:
                pass
            box.unsafe_deinit_pointee()
            box.unsafe_free()
    else:
        _ = kind
        _ = resident
        _ = pin


def _resident_run(s: _SlotPtr, x: Int, y: Int, count: Int, query: Int) raises:
    """One step (count 1), an N-token decode or (Transformer) an L-token forward on the resident session: ONE call,
    the door's own (`_transformer_decode_native_run` over the pinned session; the Mamba bindings'
    `mamba{1,2,3}_session_step` / `_decode`, busy-guarded, a failed run marking the session lost). x and y are the
    caller's (B, count, d_model) slabs: no row copy, no allocation. GPU column only."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var kind = s[].kind - NNB_SESSION
        if kind == NNB_TRANSFORMER:
            var which = CAUSAL_DECODE_PINNED_STEP
            if query == NNB_S_DECODE:
                which = CAUSAL_DECODE_PINNED_RUN
            elif query == NNB_S_FORWARD:
                which = CAUSAL_DECODE_PINNED_FORWARD
            var a: Array[Int, 2] = [x, y]
            var p: Array[Int, 4] = [s[].resident_pin, which, count, s[].cached]
            var f: Array[Float64, 0] = []
            s[].cached = entry_ref_call(_decode_entry(), CAUSAL_SESSION_DECODE_PINNED, a, p, f)
            return
        if kind == NNB_MAMBA1:
            var o = _M1P(unsafe_from_address=s[].resident)
            _m1_require_session_open(o[])
            o[].busy = True
            try:
                if query == NNB_S_STEP:
                    _m1_session_step_run(o[], x, y)
                else:
                    _m1_session_decode_run(o[], x, y, count)
            except problem:
                o[].busy = False
                o[].usable = False
                raise problem^
            o[].busy = False
            # the door's device arm advances the position only for profile 2 (bindings/mamba_public_native_door.mojo
            # :733, :889); a C state is profile 1 (audit-nn, FOLLOWUPS nn3b)
            if s[].profile_id == 2:
                s[].position += count
            return
        if kind == NNB_MAMBA2:
            var o = _M2P(unsafe_from_address=s[].resident)
            var h_last = Int(s[].reports[0].unsafe_ptr())
            _m2_require_session_open(o[])
            o[].busy = True
            var q = 0
            try:
                if query == NNB_S_STEP:
                    q = _m2_session_step_run(o[], x, y, h_last)
                else:
                    q = _m2_session_decode_run(o[], x, y, h_last, count)
            except problem:
                o[].busy = False
                o[].usable = False
                raise problem^
            o[].busy = False
            s[].buffered = q
            return
        var o = _M3P(unsafe_from_address=s[].resident)
        s[].step_addresses[0] = x
        s[].step_addresses[1] = y
        _m3_require_session_open(o[])
        o[].busy = True
        var q = 0
        try:
            if query == NNB_S_STEP:
                q = _m3_session_step_run(o[], s[].step_addresses)
            else:
                q = _m3_session_decode_run(o[], s[].step_addresses, count)
        except problem:
            o[].busy = False
            o[].usable = False
            raise problem^
        o[].busy = False
        s[].buffered = q
        s[].pending = o[].pending
    else:
        _ = s
        _ = x
        _ = y
        _ = count
        _ = query


def _resident_sync(s: _SlotPtr, st: _SlotPtr, load: Bool) raises:
    """sync_state() (`load` False: the resident session's pieces and counters into the state record) and load_state()
    (`load` True: the record's into the session), as the doors' export / load (one copy each way). GPU column only."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var kind = s[].kind - NNB_SESSION
        if kind == NNB_TRANSFORMER:
            var a: Array[Int, 2] = [st[].piece_ptr(0), st[].piece_ptr(1)]  # a lent state: the caller's buffers
            var f: Array[Float64, 0] = []
            if load:
                var words: Array[Int, 2] = [s[].resident, st[].cached]
                s[].cached = entry_ref_call(_decode_entry(), CAUSAL_SESSION_DECODE_LOAD, a, words, f)
            else:
                var words: Array[Int, 1] = [s[].resident]
                s[].cached = entry_ref_call(_decode_entry(), CAUSAL_SESSION_DECODE_EXPORT, a, words, f)
                st[].cached = s[].cached
            return
        var pieces = List[Int](capacity=len(st[].pieces))
        for i in range(len(st[].pieces)):  # small-loop(a state's pieces)
            pieces.append(st[].piece_ptr(i))  # a lent state: the caller's buffers, written by sync_state / close
        if kind == NNB_MAMBA1:
            var o = _M1P(unsafe_from_address=s[].resident)
            _m1_require_session_open(o[])
            o[].busy = True
            try:
                if load:
                    _m1_session_load_run(o[], pieces[0], pieces[1])
                else:
                    _m1_session_export_run(o[], pieces[0], pieces[1])
            except problem:
                o[].busy = False
                o[].usable = False
                raise problem^
            o[].busy = False
            if load:
                s[].position = st[].position
            else:
                st[].position = s[].position
        elif kind == NNB_MAMBA2:
            var o = _M2P(unsafe_from_address=s[].resident)
            _m2_require_session_open(o[])
            o[].busy = True
            try:
                if load:
                    _m2_session_load_run(o[], pieces, st[].buffered)
                    s[].buffered = st[].buffered
                else:
                    st[].buffered = _m2_session_export_run(o[], pieces)
            except problem:
                o[].busy = False
                o[].usable = False
                raise problem^
            o[].busy = False
        else:
            var o = _M3P(unsafe_from_address=s[].resident)
            _m3_require_session_open(o[])
            o[].busy = True
            try:
                if load:
                    _m3_session_copy_in(o[], pieces, st[].buffered, 1 if st[].pending else 0)
                    s[].buffered = st[].buffered
                    s[].pending = st[].pending
                else:
                    st[].buffered = _m3_session_export_run(o[], pieces)
                    st[].pending = o[].pending
            except problem:
                o[].busy = False
                o[].usable = False
                raise problem^
            o[].busy = False
        _ = len(pieces)
    else:
        _ = s
        _ = st
        _ = load


# ---------------------------------------------------------------- sessions


def _session_open(s: _SlotPtr, what: String) raises:
    if not s[].open:
        if s[].kind == NNB_SESSION + NNB_TRANSFORMER:
            # the Transformer door names no method (bindings/transformer_decode_pyapi_door.mojo:902, :1002)
            raise Error("TransformerDecodeSession: the session is closed")
        raise Error(nn_block_kind_name(s[].kind) + what + ": the session is closed")


def _session_rows(s: _SlotPtr, rows: Int, what: String) raises:
    """The batch refusal: the Transformer door's words (`_transformer_decode_run_rows`), the Mamba door's
    (`mamba_session_step` / `_decode`)."""
    if rows == s[].batch:
        return
    if s[].kind == NNB_SESSION + NNB_TRANSFORMER:
        raise Error("TransformerDecodeSession: input rows differ from the state")
    raise Error(nn_block_kind_name(s[].kind) + what + ": the session holds " + String(s[].batch) + " rows, x has B = "
                + String(rows))


def _session_counters(s: _SlotPtr, step: Bool) raises:
    """Refresh the counter words of the session's step list (buffered_tokens, pending, cached_tokens): the only
    words a step changes besides x and y. CPU column."""
    var kind = s[].kind - NNB_SESSION
    if kind == NNB_MAMBA2:
        s[].step_words[2] = s[].buffered
    elif kind == NNB_MAMBA3:
        s[].step_words[2] = s[].buffered
        s[].step_words[3] = 1 if s[].pending else 0
    elif kind == NNB_TRANSFORMER:
        s[].step_words[8 + _TW] = s[].cached
    _ = step


def _session_step_once(s: _SlotPtr, x: Int, y: Int) raises:
    """One token per row (no allocation). CPU column: the session's own step words, x and y words rewritten, the
    counters refreshed, one entry call. GPU column: one call on the resident session."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var kind = s[].kind - NNB_SESSION
        s[].step_addresses[0] = x
        var y_at = 1 + _base_count(kind) + (2 if kind == NNB_TRANSFORMER else len(s[].pieces))
        s[].step_addresses[y_at] = y
        _session_counters(s, True)
        _carried_run(s, s, s, True, s[].step_addresses, s[].step_words, s[].step_floats, 1)
    else:
        _resident_run(s, x, y, 1, NNB_S_STEP)


def _session_step(s: _SlotPtr, call: _CallPtr) raises:
    """step(x): one token per row, byte for byte the block's step on the same state."""
    _session_open(s, ".step")
    var x = _sequence(call[].x, s[].d_model, True)
    _session_rows(s, x.b, ".step")
    _session_step_once(s, x.data, _dst(call, x.b, 1, s[].d_model))


def _session_decode(s: _SlotPtr, call: _CallPtr) raises:
    """decode(x): N tokens per row, byte for byte N calls of step. CPU column (the door's host arm,
    `_run_decode_steps`): per token the token's B rows into the step input, the step, the B output rows back. GPU
    column: ONE call, the resident session's N-token decode (x uploaded once, y downloaded once)."""
    _session_open(s, ".decode")
    var d = s[].d_model
    var x = _sequence(call[].x, d, False)
    _session_rows(s, x.b, ".decode")
    var y = _dst(call, x.b, x.l, d)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var source = _F32P(unsafe_from_address=x.data)
        var target = _F32P(unsafe_from_address=y)
        var xs = s[].scratch_x.unsafe_ptr()
        var ys = s[].scratch_y.unsafe_ptr()
        for t in range(x.l):  # driver-loop: over the tokens of one decode call (each a step of the recurrence)
            if x.b == 1:
                _session_step_once(s, x.data + t * d * 4, y + t * d * 4)
                continue
            for r in range(x.b):  # small-loop(the batch rows of one token)
                unsafe_memcpy(dest=xs.unsafe_offset(r * d), src=source.unsafe_offset((r * x.l + t) * d), count=d)
            _session_step_once(s, Int(xs), Int(ys))
            for r in range(x.b):  # small-loop(the batch rows of one token)
                unsafe_memcpy(dest=target.unsafe_offset((r * x.l + t) * d), src=ys.unsafe_offset(r * d), count=d)
    else:
        _resident_run(s, x.data, y, x.l, NNB_S_DECODE)


def _session_forward(s: _SlotPtr, call: _CallPtr) raises:
    """TransformerDecodeSession.forward(x): L tokens per row on the session's cache (a prefill or a chunk)."""
    _session_open(s, ".forward")
    var d = s[].d_model
    var x = _sequence(call[].x, d, False)
    _session_rows(s, x.b, ".forward")
    var y = _dst(call, x.b, x.l, d)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var addresses = List[Int]()
        var words = List[Int]()
        var floats = List[Float64]()
        _carried_lists(s, s, s, x.data, y, x.b, x.l, False, addresses, words, floats)
        _carried_run(s, s, s, False, addresses, words, floats, x.l)
    else:
        _resident_run(s, x.data, y, x.l, NNB_S_FORWARD)


def _copy_pieces(src: _SlotPtr, dst: _SlotPtr):
    """The pieces and counters of `src` into `dst` (same counts: checked at open). CPU column."""
    for i in range(len(src[].pieces)):  # small-loop(a state's pieces)
        # a lent state record (either side): the caller's buffer (lane parity-large-b)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=dst[].piece_ptr(i)),
                      src=_F32P(unsafe_from_address=src[].piece_ptr(i)), count=src[].piece_len(i))
    dst[].cached = src[].cached
    dst[].buffered = src[].buffered
    dst[].pending = src[].pending
    dst[].position = src[].position
    dst[].usable = src[].usable


def _session_sync(s: _SlotPtr, load: Bool) raises:
    """sync_state() / load_state() on either column."""
    var st = _at(s[].state_word)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if load:
            _copy_pieces(st, s)
        else:
            _copy_pieces(s, st)
    else:
        _resident_sync(s, st, load)


def _session_close(s: _SlotPtr, copy_back: Bool) raises:
    """close() (copy back, then release: the door's try / finally) and discard() / the finalizer (release only); a
    closed session does nothing."""
    if not s[].open:
        return
    var st = _at(s[].state_word)
    if copy_back:
        try:
            _session_sync(s, False)
        except problem:
            _session_release(s, st)
            raise problem^
    _session_release(s, st)


def _session_release(s: _SlotPtr, st: _SlotPtr):
    """The session's release: the state no longer held, the session closed, its buffers and resident session
    freed."""
    st[].held_by = 0
    st[].saved_pieces = List[List[Float32]]()
    s[].open = False
    s[].pieces = List[List[Float32]]()
    s[].weights = List[List[Float32]]()
    _resident_release_words(s[].kind - NNB_SESSION, s[].resident, s[].resident_pin)
    s[].resident = 0
    s[].resident_pin = 0
    _transformer_session_close(s)


def _session_call(s: _SlotPtr, call: _CallPtr, query: Int) raises:
    var kind = s[].kind - NNB_SESSION
    if query == NNB_S_STEP:
        _session_step(s, call)
    elif query == NNB_S_DECODE:
        _session_decode(s, call)
    elif query == NNB_S_FORWARD and kind == NNB_TRANSFORMER:
        _session_forward(s, call)
    elif query == NNB_S_SYNC:
        _session_open(s, ".sync_state")
        _session_sync(s, False)
    elif query == NNB_S_LOAD:
        _session_open(s, ".load_state")
        _session_sync(s, True)
    elif query == NNB_S_CLOSE:
        _session_close(s, True)
    elif query == NNB_S_DISCARD and kind == NNB_TRANSFORMER:
        _session_close(s, False)
    else:
        member_unsupported(nn_block_kind_name(s[].kind), MEMBER_OP_TRANSFORM)


# ---------------------------------------------------------------- state records


def _set_input_states(st: _SlotPtr, call: _CallPtr) raises:
    """Mamba3State.set_input_states(theta, h, k, v) (bindings/mamba_public_native_door.mojo:403): the four values
    copied into theta, h, pending_k, pending_v, pending set; the fresh-state rule is checked at the next call."""
    var targets: List[Int] = [0, 1, 8, 9]
    var names: List[String] = [String("theta"), String("h"), String("k"), String("v")]
    for i in range(4):  # small-loop(the four input states)
        var m = _array_at(call, i)
        var n = st[].piece_len(targets[i])
        if not m.given() or m.dtype != MEMBER_F32 or m.rows * m.cols != n or m.stride != m.cols:
            raise Error("Mamba3State.set_input_states: " + names[i] + " must be float32 with " + String(n)
                        + " elements (the state's shape)")
    for i in range(4):  # small-loop(the four input states)
        var m = _array_at(call, i)
        unsafe_memcpy(dest=_F32P(unsafe_from_address=st[].piece_ptr(targets[i])), src=_F32P(unsafe_from_address=m.data),
                      count=st[].piece_len(targets[i]))
    st[].pending = True


def _cache_view(st: _SlotPtr, which: Int):
    """keys() / values() of a TransformerState (bindings/transformer_public_native_door.mojo:363-392): the used
    (B, n_kv_heads, held, head_dim) part, a window's ring copied in ascending position order."""
    var b = st[].batch
    var kv = st[].n_kv_heads
    var hd = st[].head_dim
    var window = st[].window
    var cached = st[].cached
    var held = min(cached, window) if window > 0 else cached
    st[].view = List[Float32](length=b * kv * held * hd, fill=0.0)
    var src = _F32P(unsafe_from_address=st[].piece_ptr(which))  # a lent state: the caller's buffer
    var dst = st[].view.unsafe_ptr()
    if window == 0:
        if held > 0:
            unsafe_memcpy(dest=dst, src=src, count=b * kv * held * hd)
        return
    var start = (cached - held) % window
    var first = min(held, window - start)
    for head in range(b * kv):  # small-loop(the cache's (batch, kv head) rings: byte-preserving copy)
        if first != 0:
            unsafe_memcpy(dest=dst.unsafe_offset(head * held * hd), src=src.unsafe_offset((head * window + start) * hd), count=first * hd)
        if held > first:
            unsafe_memcpy(dest=dst.unsafe_offset((head * held + first) * hd), src=src.unsafe_offset(head * window * hd),
                          count=(held - first) * hd)


# ---------------------------------------------------------------- NEW


def _pieces_owned(st: _SlotPtr) -> List[List[Float32]]:
    """A copy of `st`'s pieces (a session's own at open): a lent piece read from the caller's buffer. Once per open."""
    var out = List[List[Float32]](capacity=len(st[].pieces))
    for i in range(len(st[].pieces)):  # small-loop(a state's pieces)
        var n = st[].piece_len(i)
        var piece = List[Float32](unsafe_uninit_length=n)  # every element is copied below
        if n > 0:
            unsafe_memcpy(dest=piece.unsafe_ptr(), src=_F32P(unsafe_from_address=st[].piece_ptr(i)), count=n)
        out.append(piece^)
    return out^


def _lent_matrix(words: Int, count: Int, k: Int, mut tail: Int) raises -> Tuple[Int, Int]:
    """A LENT matrix_words array at word k (given MEMBER_LENT_GIVEN, rows, cols, then ONE tail word: the caller's
    buffer's address as Int64 bits; core/member_lent.mojo THE PACK): (address, element count); `tail` moves past the
    one word. For an NN_BLOCK state the lent buffer is the caller's FLOAT32 array (the state's own dtype), read and
    written in place by every call (lane parity-large-b; the C side's float32 lending is WIRING). Once per piece."""
    var w = _F64P(unsafe_from_address=words)
    var n = Int(w[unsafe_offset=k + 1]) * Int(w[unsafe_offset=k + 2])
    if tail + MEMBER_LENT_TAIL_WORDS > count:
        raise Error("member ABI: an NN_BLOCK state's array words are short")
    var address = Int(bitcast[DType.int64](w[unsafe_offset=tail]))
    tail += MEMBER_LENT_TAIL_WORDS
    if address == 0 or n < 1:
        raise Error("member ABI: an NN_BLOCK state's lent array has no buffer")
    return (address, n)


def _matrix(words: Int, count: Int, k: Int, mut tail: Int) raises -> List[Float32]:
    """A matrix_words array at word k (given, rows, cols) whose elements are packed from word `tail`; `tail` moves
    past them. Not given: empty. A LENT one is `_lent_matrix`'s (the caller tests the given word first)."""
    var w = _F64P(unsafe_from_address=words)
    if k + 2 >= count or w[unsafe_offset=k] == 0.0:
        return List[Float32]()
    if w[unsafe_offset=k] != 1.0 and w[unsafe_offset=k] != 1.0 + MEMBER_GIVEN_FLAT:
        raise Error("member ABI: an NN_BLOCK state's array word " + String(k) + " is neither given nor lent")
    var n = Int(w[unsafe_offset=k + 1]) * Int(w[unsafe_offset=k + 2])
    if tail + member_words_f32_slots(n) > count:
        raise Error("member ABI: an NN_BLOCK state's array words are short")
    var values = member_words_take_f32(words, tail, n)
    tail += member_words_f32_slots(n)
    return values^


def _new_state_record(kind: Int, words: Int, count: Int) raises -> NNBlockSlot:
    """Mamba1State / Mamba2State / Mamba3State / TransformerState(...) made from arrays (module note's words): the
    doors' state_init (bindings/mamba_public_native_door.mojo:150, bindings/transformer_public_native_door.mojo:295).
    The pieces are checked against a block when a call uses them."""
    var w = _F64P(unsafe_from_address=words)
    var st = NNBlockSlot()
    st.kind = kind
    var block = kind - NNB_STATE
    var first = 3        # Mamba1State, Mamba3State
    if block == NNB_MAMBA2:
        first = 2
    elif block == NNB_TRANSFORMER:
        first = 7
    var arrays = len(_piece_names(block))
    var tail = first + 3 * arrays
    if first + 1 < count:
        st.given_rows = Int(w[unsafe_offset=first + 1])  # (lane wiring-rows, G11 W7) the first piece's leading extent as given
    for i in range(arrays):  # small-loop(a state's pieces, once per construction)
        var k = first + 3 * i
        if k + 2 < count and w[unsafe_offset=k] > MEMBER_GIVEN_FLAT:
            st.given_flat |= 1 << i  # (lane leftovers-b) given as a vector: answered flat, as given
        if k + 2 < count and (w[unsafe_offset=k] == MEMBER_LENT_GIVEN or w[unsafe_offset=k] == MEMBER_LENT_GIVEN + MEMBER_GIVEN_FLAT):
            # the caller's float32 buffer, kept as the piece itself (origin/main's in-place state): no copy
            var lent = _lent_matrix(words, count, k, tail)
            if len(st.lent) == 0:
                st.lent = List[Int](length=arrays, fill=0)
                st.lent_counts = List[Int](length=arrays, fill=0)
            st.lent[i] = lent[0]
            st.lent_counts[i] = lent[1]
            st.pieces.append(List[Float32]())
            continue
        var piece = _matrix(words, count, k, tail)
        if len(piece) == 0:
            raise _missing(nn_block_kind_name(kind) + ".__init__", _piece_names(block)[i])
        st.pieces.append(piece^)
    if block == NNB_MAMBA1:
        st.profile_id = Int(w[unsafe_offset=1])
        st.position = Int(w[unsafe_offset=2])
        if st.profile_id != 1:
            raise Error("CausalLM: incompatible or failed Mamba1 state")
    elif block == NNB_MAMBA2:
        st.buffered = Int(w[unsafe_offset=1])
    elif block == NNB_MAMBA3:
        st.buffered = Int(w[unsafe_offset=1])
        st.pending = w[unsafe_offset=2] != 0.0
    else:
        st.batch = Int(w[unsafe_offset=1])
        st.n_kv_heads = Int(w[unsafe_offset=2])
        st.head_dim = Int(w[unsafe_offset=3])
        st.max_tokens = Int(w[unsafe_offset=4])
        st.cached = Int(w[unsafe_offset=5])
        st.window = Int(w[unsafe_offset=6])
        if (st.batch < 1 or st.n_kv_heads < 1 or st.head_dim < 1 or st.max_tokens < 1 or st.cached < 0
                or st.cached > st.max_tokens or st.window < 0):
            raise Error("TransformerState dimensions/cached_tokens/window are invalid")
        var capacity = st.window if st.window > 0 else st.max_tokens
        var n = st.batch * st.n_kv_heads * capacity * st.head_dim
        if n > 2147483647:
            raise Error("TransformerState cache exceeds signed 32-bit indexing")
        if st.piece_len(0) < n or st.piece_len(1) < n:
            raise Error("TransformerState cache buffers are smaller than their declared capacity")
        for i in range(2):  # small-loop(the two caches)
            if i < len(st.lent) and st.lent[i] != 0:
                st.lent_counts[i] = n  # the caller's buffer's first n elements are the cache, as the door's view
            else:
                st.pieces[i].resize(n, 0.0)
        return st^
    # a Mamba state's batch is read at its first use against the block (`_check_state`): the leading dimensions of
    # its pieces are not words of the C value
    st.batch = 0
    return st^


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: an NN_BLOCK member takes its NEW words")
    var words = call[].params
    var count = call[].param_count
    var w = _F64P(unsafe_from_address=words)
    var kind = Int(w[unsafe_offset=0])
    if kind < 0 or kind >= NNB_KINDS:
        raise Error("member ABI: unknown NN_BLOCK member kind " + String(kind))
    if (call[].flags & MEMBER_NEW_BLANK) != 0:
        # lane w776: an empty block or state its saved parts fill (a session is made from its block and its state)
        if kind >= NNB_SESSION and kind < NNB_STATE:
            raise _missing(nn_block_kind_name(kind) + ".__init__", "block")
        var blank = NNBlockSlot()
        blank.kind = kind
        call[].state = _mint(blank^)
        return
    if kind >= NNB_SESSION and kind < NNB_STATE:
        # <Kind>DecodeSession(block, state): the NEW words [1 .. 5] the block, [6 .. 10] the state (each: given, member
        # word split32, C handle split32), as decode_session(state) opens it
        var o = _Options(words, count)
        var block = _held(o, 1)
        if block.word == 0:
            raise _missing(nn_block_kind_name(kind) + ".__init__", "block")
        var blk = _at(block.word)
        if blk[].kind != kind - NNB_SESSION:
            raise Error("TypeError: a " + nn_block_kind_name(kind) + " takes a " + nn_block_kind_name(kind - NNB_SESSION))
        call[].state = _open_session(blk, block.word, _held(o, 6))
        return
    if kind >= NNB_STATE:
        var st = _new_state_record(kind, words, count)
        call[].state = _mint(st^)
        return
    var blk = NNBlockSlot()
    blk.kind = kind
    if kind == NNB_MAMBA2:
        var given = count > 3 and w[unsafe_offset=3] != 0.0
        blk.dt_lo = w[unsafe_offset=1] if given else 0.0
        blk.dt_hi = w[unsafe_offset=2] if given else inf[DType.float64]()
    if kind == NNB_TRANSFORMER:
        if count < 22:
            raise Error("member ABI: a TransformerBlock takes 22 NEW words")
        # words 22 .. 26 (rope_scaling) are packed by its hook; an older pack without them reads as None
        blk.config = List[Float64](length=NNB_TRANSFORMER_WORDS, fill=0.0)
        for i in range(min(count, NNB_TRANSFORMER_WORDS)):  # small-loop(the configuration words)
            blk.config[i] = w[unsafe_offset=i]
        if Int(w[unsafe_offset=1]) < 1:
            raise Error("CausalLM: n_heads must be positive")
    call[].state = _mint(blk^)


# ---------------------------------------------------------------- export / import


#: lane wiring-rows (parity-main G11 W7): the shape block of a state's piece k is FAMILY + NNB_BLOCK_STATE_SHAPE + k
#: (core/member_schema_run.mojo `_shape_of_block`: float64 extents), the schema's "shape_block" of the attribute
comptime NNB_BLOCK_STATE_SHAPE = 96


def _product(values: List[Int]) -> Int:
    var p = 1
    for i in range(len(values)):  # small-loop(at most three extents)
        p *= values[i]
    return p


def _state_piece_shape(slot: _SlotPtr, i: Int) -> List[Float64]:
    """Lane wiring-rows (parity-main G11 W7): piece i's shape as origin/main's state objects held it
    (bindings/mojolearn/_mamba_impl.py:135-189, _transformer_impl.py:195-262): (B, d_inner, 4) / (B, d_inner, 16) of
    Mamba1; (B, CD, 4), (B, H, 64, 128), (B, 256, CD), (B, 256, H) of Mamba2; (B, H, 32), (B, H, 64, 128),
    (B, 64, H, 128) x2, (B, 64, H, 64), (B, 64, H) x3, (B, H, 128), (B, H, 64) of Mamba3; (B, n_kv_heads, capacity,
    head_dim) of a TransformerState. B is the state's batch (its first piece's leading extent as given before a block
    read it); the one free extent is the elements over the rest. A piece the rule does not divide keeps its flat
    [n]. Once per shape read, a few integer words."""
    var n = slot[].piece_len(i)
    var block = slot[].kind - NNB_STATE
    var b = slot[].batch if slot[].batch > 0 else slot[].given_rows
    var answer = List[Float64]()
    if i < 63 and ((slot[].given_flat >> i) & 1) != 0:
        # lane leftovers-b (wiring-rows doubt G11 W7): a piece the caller gave as a vector stays that vector, before and
        # after a block reads it (origin/main's state object held the caller's array itself)
        answer = [Float64(n)]
        return answer^
    if block == NNB_TRANSFORMER:
        var capacity = slot[].window if slot[].window > 0 else slot[].max_tokens
        if b > 0 and slot[].n_kv_heads > 0 and capacity > 0 and slot[].head_dim > 0 and (
                b * slot[].n_kv_heads * capacity * slot[].head_dim == n):
            answer = [Float64(b), Float64(slot[].n_kv_heads), Float64(capacity), Float64(slot[].head_dim)]
            return answer^
        answer = [Float64(n)]
        return answer^
    var lead = List[Int]()
    var tail = List[Int]()
    if block == NNB_MAMBA1:
        if i == 0:
            tail = [4]
        else:
            tail = [16]
    elif block == NNB_MAMBA2:
        if i == 0:
            tail = [4]
        elif i == 1:
            tail = [64, 128]
        else:
            lead = [256]
    elif block == NNB_MAMBA3:
        if i == 0:
            tail = [32]
        elif i == 1:
            tail = [64, 128]
        elif i == 2 or i == 3:
            lead = [64]
            tail = [128]
        elif i == 4:
            lead = [64]
            tail = [64]
        elif i <= 7:
            lead = [64]
        elif i == 8:
            tail = [128]
        else:
            tail = [64]
    var fixed = b * _product(lead) * _product(tail)
    if b <= 0 or fixed <= 0 or n % fixed != 0 or n == 0:
        answer = [Float64(n)]
        return answer^
    answer.append(Float64(b))
    for k in range(len(lead)):  # small-loop(at most one leading extent)
        answer.append(Float64(lead[k]))
    answer.append(Float64(n // fixed))
    for k in range(len(tail)):  # small-loop(at most two trailing extents)
        answer.append(Float64(tail[k]))
    return answer^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until its next call or free."""
    var block = call[].block
    var kind = slot[].kind
    if block >= MEMBER_BLOCK_SAVED:
        _export_saved(slot, call)
        return
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        raise Error("member ABI: an NN_BLOCK state's blocks are read by name (its schema's outputs and attributes)")
    if block == MEMBER_BLOCK_SCALARS:
        if kind < NNB_SESSION:
            slot[].scalars = [Float64(slot[].d_model), Float64(slot[].d_inner), Float64(slot[].dt_rank),
                              Float64(slot[].nheads), Float64(slot[].conv_dim), Float64(slot[].d_in_proj),
                              Float64(slot[].n_heads), Float64(slot[].n_kv_heads), Float64(slot[].head_dim),
                              Float64(slot[].intermediate), Float64(slot[].window)]
        elif kind < NNB_STATE:
            slot[].scalars = [1.0 if slot[].open else 0.0, Float64(slot[].batch), Float64(slot[].d_model)]
        else:
            var capacity = slot[].window if slot[].window > 0 else slot[].max_tokens
            slot[].scalars = [Float64(slot[].batch), Float64(slot[].buffered), 1.0 if slot[].pending else 0.0,
                              Float64(slot[].profile_id), Float64(slot[].position), Float64(slot[].cached),
                              Float64(slot[].max_tokens), Float64(slot[].n_kv_heads), Float64(slot[].head_dim),
                              Float64(slot[].window), Float64(capacity)]
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
        call[].block = block
        return
    var k = block - MEMBER_BLOCK_FAMILY
    if k == NNB_BLOCK_MADE:
        call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, len(slot[].ints), MEMBER_I64)
    elif kind >= NNB_STATE:
        if k >= 0 and k < len(slot[].pieces):
            call[].dst = MemberMatrix(slot[].piece_ptr(k), 1, slot[].piece_len(k), MEMBER_F32)
        elif k >= NNB_BLOCK_STATE_SHAPE and k < NNB_BLOCK_STATE_SHAPE + len(slot[].pieces):
            # lane wiring-rows (parity-main G11 W7): the piece's shape, made at the read into the export words
            slot[].scalars = _state_piece_shape(slot, k - NNB_BLOCK_STATE_SHAPE)
            call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
        elif kind == NNB_STATE + NNB_TRANSFORMER and (k == NNB_BLOCK_KEYS or k == NNB_BLOCK_VALUES):
            _cache_view(slot, k - NNB_BLOCK_KEYS)
            var hd = slot[].head_dim
            call[].dst = MemberMatrix(Int(slot[].view.unsafe_ptr()), len(slot[].view) // hd if hd > 0 else 0, hd,
                                      MEMBER_F32)
        elif kind == NNB_STATE + NNB_TRANSFORMER and k == NNB_BLOCK_CACHE_SHAPE:
            # keys() / values()' extents (B, n_kv_heads, held, head_dim), the schema's "shape_block" of both outputs
            # (core/member_host_door.mojo lays the copied field out at them; the old door answered that 4-D array).
            # Four words, once per keys() / values() call
            var held = min(slot[].cached, slot[].window) if slot[].window > 0 else slot[].cached
            slot[].extents = [Int64(slot[].batch), Int64(slot[].n_kv_heads), Int64(held), Int64(slot[].head_dim)]
            call[].dst = MemberMatrix(Int(slot[].extents.unsafe_ptr()), 1, len(slot[].extents), MEMBER_I64)
        else:
            raise Error("member ABI: an NN_BLOCK state has no block " + String(block))
    elif kind >= NNB_SESSION:
        if k != NNB_BLOCK_STATE_HANDLE:
            raise Error("member ABI: an NN_BLOCK session has no block " + String(block))
        slot[].ints = [Int64(slot[].state_handle)]
        call[].dst = MemberMatrix(Int(slot[].ints.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif k >= 0 and k < 20:
        var shapes = _weight_shapes(slot[])
        var n = len(slot[].weights[k]) if k < len(slot[].weights) else 0
        var cols = shapes[k][len(shapes[k]) - 1] if n > 0 and k < len(shapes) else 0
        call[].dst = MemberMatrix(_w(slot, k), n // cols if cols > 0 else 0, cols, MEMBER_F32)
    elif k >= NNB_BLOCK_GRAD_X and k < NNB_BLOCK_GRAD_X + len(slot[].grads):
        var g = k - NNB_BLOCK_GRAD_X
        call[].dst = MemberMatrix(Int(slot[].grads[g].unsafe_ptr()), 1, len(slot[].grads[g]), MEMBER_F32)
    elif k >= NNB_BLOCK_REPORTS and k < NNB_BLOCK_REPORTS + len(slot[].reports):
        var r = k - NNB_BLOCK_REPORTS
        call[].dst = MemberMatrix(Int(slot[].reports[r].unsafe_ptr()), 1, len(slot[].reports[r]), MEMBER_F32)
    elif k >= NNB_BLOCK_INFO and k < NNB_BLOCK_INFO + 6 and slot[].kind == NNB_MAMBA3:
        # session_info's counters (`_session_info`); none held: an empty block, Python's None (the reader leaves the
        # field out: "absent_when_empty", WIRING)
        if len(slot[].counters) == 6:
            call[].dst = MemberMatrix(Int(slot[].counters.unsafe_ptr()) + (k - NNB_BLOCK_INFO) * 8, 1, 1, MEMBER_I64)
        else:
            call[].dst = MemberMatrix()
    else:
        raise Error("member ABI: an NN_BLOCK block has no block " + String(block))
    call[].block = block


# ---------------------------------------------------------------- the saved parts (lane w776; core/saved_parts.mojo)
#
#   a block    part 0 float64 [dt_lo, dt_hi, the configuration words (a TransformerBlock's)], then its weights in
#              state_dict order (an absent optional tensor empty): the load is load_state_dict's own (`_load_from`)
#   a state    part 0 int64 its words (`nn_state_words`), then its pieces. A state an OPEN SESSION holds is saved as the
#              session has it now (one download on a GPU column): its own buffers are stale until sync_state or close
#   a session  part 0 int64 [open]: its block and its state are the states its "keep" params name, saved whole beside it, so
#              the loaded session opens on that block at that state: the next token is the one the saved session decodes next

#: the words of a state record (`nn_state_words`)
comptime NNB_STATE_WORDS = 14


def nn_state_words(st: NNBlockSlot, mut words: List[Int64]):
    """A state record's fields but its pieces, appended (also a CausalLM's layer states: transformer/causal_member.mojo)."""
    words.append(Int64(st.kind))
    words.append(Int64(st.batch))
    words.append(Int64(st.max_tokens))
    words.append(Int64(st.n_kv_heads))
    words.append(Int64(st.head_dim))
    words.append(Int64(st.window))
    words.append(Int64(st.cached))
    words.append(Int64(st.buffered))
    words.append(Int64(1 if st.pending else 0))
    words.append(Int64(st.position))
    words.append(Int64(st.profile_id))
    words.append(Int64(1 if st.usable else 0))
    words.append(Int64(st.given_rows))
    words.append(Int64(st.given_flat))


def nn_state_from_words(words: List[Int64], at: Int) raises -> NNBlockSlot:
    """The record of `nn_state_words` at `at`, its pieces to come; a count outside what a state holds is refused (a decode
    indexes the caches by them)."""
    if at < 0 or at + NNB_STATE_WORDS > len(words):
        raise saved_damaged("decode state", "its words are short")
    var st = NNBlockSlot()
    st.kind = Int(words[at])
    if st.kind < NNB_STATE or st.kind >= NNB_KINDS:
        raise saved_damaged("decode state", "its kind is " + String(st.kind))
    for k in range(1, NNB_STATE_WORDS):  # small-loop(the state's words)
        if words[at + k] < 0:
            raise saved_damaged(nn_block_kind_name(st.kind), "word " + String(k) + " is " + String(Int(words[at + k])))
    st.batch = Int(words[at + 1])
    st.max_tokens = Int(words[at + 2])
    st.n_kv_heads = Int(words[at + 3])
    st.head_dim = Int(words[at + 4])
    st.window = Int(words[at + 5])
    st.cached = Int(words[at + 6])
    st.buffered = Int(words[at + 7])
    st.pending = words[at + 8] != 0
    st.position = Int(words[at + 9])
    st.profile_id = Int(words[at + 10])
    st.usable = words[at + 11] != 0
    st.given_rows = Int(words[at + 12])
    st.given_flat = Int(words[at + 13])
    # (a Mamba-2 / Mamba-3 state buffers fewer than the 64 tokens of a chunk; a cache holds at most its positions)
    if st.buffered >= 64 or (st.kind == NNB_STATE + NNB_TRANSFORMER and st.cached > st.max_tokens):
        raise saved_damaged(nn_block_kind_name(st.kind), "it counts more tokens than it holds")
    return st^


def nn_state_pieces_whole(st: NNBlockSlot) raises:
    """A loaded state has every piece of its kind, a TransformerState's caches of the size its words say (a Mamba state's are
    checked against its block at every use: `_check_state`)."""
    var block = st.kind - NNB_STATE
    if len(st.pieces) != len(_piece_names(block)):
        raise saved_damaged(nn_block_kind_name(st.kind), "it has " + String(len(st.pieces)) + " arrays")
    if block != NNB_TRANSFORMER:
        return
    var factors: List[Int] = [st.batch, st.n_kv_heads, st.max_tokens if st.window == 0 else st.window, st.head_dim]
    var n = 1
    for k in range(4):  # small-loop(the cache's four extents)
        if factors[k] < 1 or n > 2147483647 // factors[k]:
            raise saved_damaged(nn_block_kind_name(st.kind), "its cache has no size")
        n *= factors[k]
    if len(st.pieces[0]) != n or len(st.pieces[1]) != n:
        raise saved_damaged(nn_block_kind_name(st.kind), "its caches are not of the size it says")


def _session_state(st: _SlotPtr) raises -> NNBlockSlot:
    """The record and pieces of `st` as the open session that holds it has them now, in a record of their own: neither the
    session nor `st` changes. Once per save of a held state: one copy of the pieces (a GPU column: one download)."""
    var s = _at(st[].held_by)
    var copy = NNBlockSlot()
    copy.kind = st[].kind
    copy.batch = st[].batch
    copy.max_tokens = st[].max_tokens
    copy.n_kv_heads = st[].n_kv_heads
    copy.head_dim = st[].head_dim
    copy.window = st[].window
    copy.profile_id = st[].profile_id
    copy.given_rows = st[].given_rows
    copy.given_flat = st[].given_flat
    for i in range(len(st[].pieces)):  # small-loop(a state's pieces)
        copy.pieces.append(List[Float32](length=st[].piece_len(i), fill=0.0))
    var word = _mint(copy^)
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _copy_pieces(s, _at(word))
        else:
            _resident_sync(s, _at(word), False)
            _at(word)[].usable = s[].usable
    except error:
        _ = _STORE.release(word)
        raise error^
    return _STORE.release(word)


def _export_saved(slot: _SlotPtr, call: _CallPtr) raises:
    """The saved parts of a block, a state or a session (section note)."""
    var kind = slot[].kind
    if (call[].flags & MEMBER_SAVED_ASK) != 0:
        call[].out_cols = 1 if kind >= NNB_SESSION or slot[].loaded else 0
        return
    if (call[].flags & MEMBER_SAVED_RELEASE) != 0:
        slot[].saved_pieces = List[List[Float32]]()
        slot[].ints = List[Int64]()
        return
    var part = saved_part(call[])
    if kind < NNB_SESSION:
        _require_loaded(slot)
        call[].out_cols = 1 + len(nn_block_weight_names(kind))
        if part >= call[].out_cols:
            raise saved_part_refused(nn_block_kind_name(kind), part, call[].out_cols)
        if part == 0:
            slot[].scalars = [slot[].dt_lo, slot[].dt_hi]
            slot[].scalars.extend(slot[].config.copy())
            call[].dst = walk_row_f64(slot[].scalars)
        elif part - 1 < len(slot[].weights):
            call[].dst = walk_row_f32(slot[].weights[part - 1])
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_F32)  # an optional tensor the block does not hold
        return
    if kind < NNB_STATE:
        if slot[].open:
            # the session decodes with the weights its block had when it opened; they live in the session (on a GPU column
            # on the device alone), and the block saved beside it has the ones it holds now
            var blk = _at(slot[].block_word)
            if blk[].loads != slot[].loads:
                raise Error("ValueError: " + nn_block_kind_name(kind) + ": the block's weights were loaded again after "
                            + "this session opened, so the saved block would not be the one it decodes with: close the "
                            + "session, and open one on the block as it is now")
        slot[].ints = [Int64(1 if slot[].open else 0)]
        call[].out_cols = 1
        call[].dst = saved_row_i64(slot[].ints)
        return
    call[].out_cols = 1 + len(slot[].pieces)
    if part >= call[].out_cols:
        raise saved_part_refused(nn_block_kind_name(kind), part, call[].out_cols)
    if part == 0:
        var words = List[Int64](capacity=NNB_STATE_WORDS)
        slot[].saved_pieces = List[List[Float32]]()
        if slot[].held_by != 0:
            var now = _session_state(slot)
            nn_state_words(now, words)
            swap(slot[].saved_pieces, now.pieces)
        else:
            nn_state_words(slot[], words)
        swap(slot[].ints, words)
        call[].dst = saved_row_i64(slot[].ints)
    elif len(slot[].saved_pieces) > 0:
        call[].dst = walk_row_f32(slot[].saved_pieces[part - 1])
    else:
        call[].dst = MemberMatrix(slot[].piece_ptr(part - 1), 1, slot[].piece_len(part - 1), MEMBER_F32)


def _import_saved(slot: _SlotPtr, call: MemberCall, part: Int) raises:
    """A block's configuration (part 0; its weights follow through `_import`), a state's words and pieces, or a session's
    word, into the state the load made (section note)."""
    var kind = slot[].kind
    var owner = nn_block_kind_name(kind)
    if kind < NNB_SESSION:
        var words = walk_take_f64(call.x, owner, "configuration")
        var configured = kind == NNB_TRANSFORMER
        if len(words) != 2 + (NNB_TRANSFORMER_WORDS if configured else 0):
            raise saved_damaged(owner, "its configuration is " + String(len(words)) + " words")
        slot[].dt_lo = words[0]
        slot[].dt_hi = words[1]
        if configured:
            var config = List[Float64](capacity=NNB_TRANSFORMER_WORDS)
            for i in range(NNB_TRANSFORMER_WORDS):  # small-loop(the configuration words)
                if not isfinite(words[2 + i]):
                    raise saved_damaged(owner, "a configuration word is not finite")
                config.append(words[2 + i])
            # the three codes the load reads as indexes (the rest it checks itself: `_transformer_config`)
            if (config[13] < 0.0 or config[13] > 2.0 or config[16] < 0.0 or config[16] > 4.0 or config[21] < 0.0
                    or config[21] > 2.0):
                raise saved_damaged(owner, "its norm, mlp or numeric_profile is no code of this library")
            swap(slot[].config, config)
        return
    if kind < NNB_STATE:
        var words = walk_take_i64(call.x, owner, "open", 1)
        if part != 0 or len(words) != 1 or (call.flags & MEMBER_IMPORT_DONE) == 0:
            raise saved_damaged(owner, "it has more than its one word")
        if words[0] == 0:
            _session_close(slot, False)  # saved closed: its state is as the close left it
        return
    if slot[].held_by != 0:
        raise saved_damaged(owner, "an open session holds it")
    if part == 0:
        var words = walk_take_i64(call.x, owner, "words", NNB_STATE_WORDS)
        var st = nn_state_from_words(words, 0)
        if st.kind != kind:
            raise saved_damaged(owner, "it holds a " + nn_block_kind_name(st.kind))
        swap(slot[], st)
    else:
        slot[].pieces.append(walk_take_f32(call.x, owner, "arrays"))
    if (call.flags & MEMBER_IMPORT_DONE) != 0:
        nn_state_pieces_whole(slot[])


def _set_state_fields(slot: _SlotPtr, call: _CallPtr) raises:
    """THE SETTABLE ATTRIBUTE of a TransformerState (lane w4-core-owed; Python's `state.batch_size = 2`,
    `state.window = 1`, `state.cached_tokens = -1`: core/member_host_params.mojo `_set_live` hands the SCALARS words of
    the export, [batch, buffered, pending, profile_id, position, cached_tokens, max_tokens, n_kv_heads, head_dim,
    window, capacity], with the new values written): each field checked against the caches the state holds, in the
    order batch_size, cached_tokens, window, all before any field changes, and refused naming the field (the old
    package's state refused such a value at its next use, naming it); the caches are never touched. A window the block
    does not have is refused by the block's next call (`_check_state`, naming window). A state an open decode session
    holds is refused. Once per set_params."""
    if (slot[].kind != NNB_STATE + NNB_TRANSFORMER or call[].block != MEMBER_BLOCK_SCALARS
            or not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols < 10):
        raise Error("member ABI: only a TransformerState sets its fields (batch_size, cached_tokens, window) from its "
                    + "scalars block")
    if slot[].held_by != 0:
        raise Error("RuntimeError: mojolearn core: TransformerState is held by an open decode session; close the "
                    + "session first")
    var w = _F64P(unsafe_from_address=call[].x.data)
    var batch = Int(w[unsafe_offset=0])
    var cached = Int(w[unsafe_offset=5])
    var window = Int(w[unsafe_offset=9])
    var held = min(slot[].piece_len(0), slot[].piece_len(1))
    var per_row = slot[].n_kv_heads * slot[].head_dim
    var capacity = window if window > 0 else slot[].max_tokens
    if batch < 1 or batch * per_row * (slot[].window if slot[].window > 0 else slot[].max_tokens) > held:
        raise Error("ValueError: TransformerState.batch_size " + String(batch) + " does not fit its caches (allocated "
                    + "for batch_size " + String(slot[].batch) + "); allocate a new state for another batch size")
    if cached < 0 or cached > slot[].max_tokens:
        raise Error("ValueError: TransformerState.cached_tokens must be in 0 .. max_tokens (" + String(slot[].max_tokens)
                    + "), got " + String(cached))
    if window < 0 or batch * per_row * capacity > held:
        raise Error("ValueError: TransformerState.window " + String(window) + " needs caches of " + String(capacity)
                    + " positions, more than the state holds")
    slot[].batch = batch
    slot[].cached = cached
    slot[].window = window


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """IMPORT of a block's weight blocks (a model file, a set_params carry): one copy each; MEMBER_IMPORT_DONE
    validates the whole set as load_state_dict does. MEMBER_IMPORT_SET: a TransformerState's settable fields
    (`_set_state_fields`)."""
    if (call[].flags & MEMBER_IMPORT_SET) != 0:
        _set_state_fields(slot, call)
        return
    var part = saved_part(call[])
    if part >= 0 and (slot[].kind >= NNB_SESSION or part == 0):
        _import_saved(slot, call[], part)
        return
    if slot[].kind >= NNB_SESSION:
        raise Error("member ABI: only an NN_BLOCK block imports its weights")
    # (a saved block's weight parts follow its configuration, part 0, in the order of the weight blocks)
    var k = part - 1 if part > 0 else call[].block - MEMBER_BLOCK_FAMILY
    var count = len(nn_block_weight_names(slot[].kind))
    if k >= 0 and k < count and call[].x.given():
        # held aside (`view` words per tensor would alias): the tensors arrive one block per call
        while len(slot[].grads) < count:  # small-loop(at most twenty tensors)
            slot[].grads.append(List[Float32]())
        # lane w784: read as the element type it says it has, dense on the host (a file's block of bytes was read as four
        # times as many: past its end)
        slot[].grads[k] = walk_take_f32(call[].x, nn_block_kind_name(slot[].kind), "weights")
    if (call[].flags & MEMBER_IMPORT_DONE) != 0:
        # the imported tensors validated and taken as load_state_dict takes them (one more copy, once per import)
        var given = List[MemberMatrix](capacity=count)
        for i in range(count):  # small-loop(the block's tensors)
            if i < len(slot[].grads) and len(slot[].grads[i]) > 0:
                given.append(MemberMatrix(Int(slot[].grads[i].unsafe_ptr()), 1, len(slot[].grads[i]), MEMBER_F32))
            else:
                given.append(MemberMatrix())
        _load_from(slot, given)  # clears the held tensors (the block's `grads`) on success


# ---------------------------------------------------------------- the entry


def _free(handle: Int) raises:
    var slot = _at(handle)
    var kind = slot[].kind
    if kind >= NNB_SESSION and kind < NNB_STATE:
        # a session freed open is RELEASED WITHOUT the copy back, as Python's finalizer (`__del__` -> "drop":
        # bindings/mamba_public_native_door.mojo:1070 `mamba_session_drop`, bindings/transformer_decode_pyapi_door.mojo
        # :1102 "drop"): the state is no longer held and keeps what it held before the session (sync_state or close
        # first to keep the session's tokens)
        try:
            _session_close(slot, False)
        except:
            slot[].open = False
    elif kind >= NNB_STATE and slot[].held_by != 0:
        raise Error("RuntimeError: mojolearn core: " + nn_block_kind_name(kind) + " is held by an open decode "
                    + "session; close the session first")
    _transformer_session_close(slot)
    _prefill_close(slot)
    _ = _STORE.release(handle)  # the state's buffers are dropped here, after the store's unlock


def _nn_block_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # forward / step / decode write B x L * d_model: the x view's own width
        call[].out_cols = call[].x.cols
        call[].out_dtype = MEMBER_F32
        # lane rt4-neural (smoke 3347bc5613: "forward's output is not sized by the core"): a query is sized by the core
        # only when its member answers the rows (core/member_host_door.mojo `member_host_call_result`, asks_query);
        # every data query of this family writes x's shape, so its rows are x's B rows. One store per OUTPUTS call
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].x.rows > 0:
            call[].dst.rows = call[].x.rows
        return 0
    var slot = _at(call[].state)
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT:
        _import(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(nn_block_kind_name(kind), operation)
    var query = call[].block
    if kind >= NNB_STATE:
        if query == NNB_T_SET_INPUT_STATES and kind == NNB_STATE + NNB_MAMBA3:
            _set_input_states(slot, call)
        elif (query == NNB_T_KEYS or query == NNB_T_VALUES) and kind == NNB_STATE + NNB_TRANSFORMER:
            pass  # the output is export block 16 / 17, built when it is read (`_cache_view`)
        else:
            member_unsupported(nn_block_kind_name(kind), operation)
        return 0
    if kind >= NNB_SESSION:
        _session_call(slot, call, query)
        return 0
    if query == NNB_Q_FORWARD:
        _forward(slot, call, False)
    elif query == NNB_Q_STEP:
        _forward(slot, call, True)
    elif query == NNB_Q_BACKWARD:
        _backward(slot, call)
    elif query == NNB_Q_STATE_DICT:
        _require_loaded(slot)  # the outputs are the weight blocks, read by export
    elif query == NNB_Q_LOAD_STATE_DICT:
        _load_weights(slot, call)
    elif query == NNB_Q_ALLOCATE_STATE:
        _allocate_state(slot, call)
    elif query == NNB_Q_DECODE_SESSION:
        _decode_session(slot, call)
    elif query == NNB_Q_TO:
        _to(slot, call)
    elif query == NNB_Q_SESSION_INFO and kind == NNB_MAMBA3:
        _session_info(slot)  # the outputs are export blocks 68 .. 73, empty (None) with no prefill session
    else:
        member_unsupported(nn_block_kind_name(kind), operation)
    return 0


def nn_block_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_BLOCK family (schema `MEMBER_ABI`)."""
    try:
        var word = _nn_block_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; a block's session is its own lease of the block-session registry (core/state_registry.mojo:
            # lock word + ArcPointer leases; the busy word is the session's); the Mamba program cache, prefill word and
            # GEMM workspaces (mamba/impl/mamba_block_program.mojo, native_block_dispatch.mojo, idn_gemm_ws.mojo) and
            # the attention caches are under their lock words; the contexts are used under the device-work lock. No
            # other state is reached. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

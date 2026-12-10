# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LM_TOKENIZER FAMILY (70) AS A MEMBER (lane LM1, pass 3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.5,
8, 12 row C12): `BpeTokenizer`, `BpeVocabularyTrainer`, `TrainedBpeVocabulary` (bindings/mojolearn/tokenizer.py) and
`lm_corpus.TokenizedCorpus`, `lm_corpus.TokenBatches` (bindings/mojolearn/lm_corpus.py) as states of the C library
made by name (core/schema/lm_tokenizer.json), with no Python object and no table a Python image publishes. This is the
typed host entry the design asked for ("no typed host entry (R)"): the Python doors' sequences
(bindings/tokenizer_public_native_door.mojo, bindings/lm_corpus_public_native_door.mojo) moved into core over the
Python-free bodies they already call.

ONE BODY. The arithmetic is the doors': encode `bpe_encode_into` / `bpe_encode_batch_into`, decode
`bpe_check_ids` + `BpeTokenizer.decode_bytes` (`bpe_decode_seq_bytes` / `bpe_decode_batch_append`), training
`bpe_train_fill` (tokenizer/impl/tokenizer_host_shell_impl.mojo), the trained texts `render_ranks` /
`render_tokenizer_json` (tokenizer/train/emit.mojo), the canonical rank text `ranks_text`, the token batches
`lm_batch_run` (core/lm_batch_run.mojo), the manifests `tokens_manifest_*` (core/lm_corpus_prepare_run.mojo). On a
GPU column the encode, decode and training are the GPU tokenizer image's bodies (tokenizer/gpu/bpe_gpu_entry.mojo
`bpe_gpu_handle_*`, `bpe_gpu_trained_*`: what `device='gpu'` runs in Python), selected at compile time
(`comptime if MEMBER_ROUTE_COLUMN_HOST`): the same ids and the same vocabulary on every column. What Python asked
CPython for (the UTF-8 decode with its error policy, repr, the identity dict) is tokenizer/tokenizer_text.mojo.
Bits: unchanged (the same bodies on the same column; integer work only).

KINDS (NEW word 0) AND NEW WORDS (core/schema/lm_tokenizer.json gives the same table):
  0 BpeTokenizer            [1] form (0 a rank file, 1 token bytes, 2 encoder.json + vocab.bpe, -1 none given);
                            forms 0 / 2: [2] [3] the two paths' tails (count words -bytes; the UTF-8 bytes one a word
                            after the 4 words); form 1 (from_token_bytes, lane lm1b): [2] the token count n, [3] their
                            byte count, from word 4 the n lengths then the bytes eight a word
                            (tokenizer/tokenizer_bytes_schema.mojo)
  1 BpeVocabularyTrainer    [1] vocab_size, [2] min_frequency, [3] backend (0 'auto', 1 'mojo')
  2 TrainedBpeVocabulary    made by train, or by name (lane lm1b, the BYTES value): [1] n, [2] the tokens' byte
                            count, [3] the merge count m, [4] the stats' byte count; from word 5 the n lengths, the
                            token bytes, m x (left, right, new), the stats' JSON bytes
  3 TokenizedCorpus         [1] [2] tokens_dir, vocabulary_path (tails after the 3 words)
  4 TokenBatches            [1] tokens_dir (tail after the 4 words), [2] batch, [3] length

METHODS: op TRANSFORM with a query (`flags` = query + 1), keywords in the call's option words, the outputs a RESULT
(export blocks read right after the call). A byte or id input is X AS GIVEN (MEMBER_X_AS_GIVEN): one document or one id
sequence a 1 x n row (U8 bytes; I32 / I64 ids); a LIST of them (encode_batch, decode_batch, train) is X their elements
back to back and y (MEMBER_Y_AS_GIVEN, I64 / I32) each one's length: what the doors read out of the Python objects
(`_bytes_append`, `_ids`) once per call, in the same layout the bodies take.
  BpeTokenizer            0 encode_bytes  1 encode  -> ids (I32)          2 encode_batch -> ids, counts (I64)
                          3 decode_bytes  4 decode  -> bytes (U8)         5 decode_bytes_batch  6 decode_batch
                                                                            -> bytes, lengths (I64)
  BpeVocabularyTrainer    0 train -> state (I64 [kind, member handle] of a new TrainedBpeVocabulary)
  TrainedBpeVocabulary    0 render_ranks  1 render_tokenizer_json -> bytes (UTF-8 text)
                          2 write_ranks  3 write_tokenizer_json -> bytes (the path, as given)
                          4 tokenizer -> state (a new BpeTokenizer)
  TokenizedCorpus         0 tokenizer -> state (BpeTokenizer)  1 batches -> state (TokenBatches)
  TokenBatches            0 ids -> batch (I32 batch x (length + 1))
                          1 prefetch -> steps (I64), batch (I32 (steps * batch) x (length + 1)): the ONE-CALL form
                            of Python's lazy iterator (a refusal names its step; nothing earlier is returned)
                          2 describe  3 data_schedule -> json (U8, JSON text)
A STATE OUTPUT is two int64 words, the new state's kind and its MEMBER handle (this store's); the core mints it into
the C state table as a state of the estimator the schema output names (docs/plans/C_LIBRARY_NN_SURFACE.md 6.2 D3;
the lane RESULT's WIRING).

ATTRIBUTES (MEMBER_BLOCK_SCALARS, float64, per kind; TEXT blocks MEMBER_U8 with a NUL after each value):
  BpeTokenizer      SCALARS [n_vocab, eot_token]; vocabulary_source (TEXT), identity (TEXT, JSON)
  Trainer           SCALARS [vocab_size, min_frequency]
  Trained           SCALARS [n_tokens, n_ties_broken, n_merges]; identity (JSON), stats (JSON), tokens (U8, back to
                    back) with token_lengths (I64), merges (I64 n x 3: left, right, new id); lane lm1b:
                    n_ties_broken (I64 FAMILY+18) and tie_break (TEXT FAMILY+11) read from the stats a vocabulary made
                    by name was given (Python's stats['n_ties_broken'] / ['tie_break'], KeyError when absent)
  TokenizedCorpus   SCALARS [n_vocab, tokens]; tokens_dir, vocabulary_path (TEXT), vocabulary, manifest (JSON)
  TokenBatches      SCALARS [batch, length, lo, hi, modulus, n_vocab]; dir, manifest_sha256, sha256 (TEXT),
                    vocabulary, manifest (JSON), ids_all (I32, the mapped token file)

ADOPTION (a state output): a method or a function that makes a new object (train, tokenizer, batches, tokenizer_for,
prepare) makes its slot here PENDING and answers its member handle; `tok_state_mint` (tokenizer/corpus_entry.mojo)
makes it a C state as every family's member-made state is (core/member_host_door.mojo `member_host_adopt`: no NEW, the
record of the estimator), after `tok_member_adopt` takes the slot out of pending (once: a second adoption is refused),
and gives the record the state's REAL parameters (lane lm1b: get_params and a clone answer what Python's object holds,
never a placeholder).

SECOND BINARY: compiled into the C library only; its store is a process slot by name, `MojolearnLmTokenizerStoreV1`: a
second C library in the process has its own store and handles (a foreign handle is refused by the generation check).
The bodies keep no state (the GPU column's tables live on the state, freed with it; the GPU context is the image's
device context slot, `bpe_gpu_ctx`, which the device-work lock serializes per device).

Cost (AGENTS.md "Care", the RESULT's cost rows): per call one store lookup under the store's lock, the option words read
once, the output buffers of the state REUSED (their capacity kept: no allocation after a call of the same size), the
body. encode copies its bytes once into the body's list (the door does too); decode converts the ids once into the
body's list (the door's `_ids` does too). A TokenBatches maps its token file once (as Python's mmap) and a call of ids
is one gather. Nothing per id, byte or row here beyond the body's own loop.
"""
from std.ffi import c_int, external_call
from std.memory import alloc, unsafe_memcpy
from std.pathlib import cwd
from std.sys.info import CompilationTarget, size_of
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS, member_call_from_spans,
    member_unsupported,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_posix_transport_run import posix_errno
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_text import schema_float_repr
from core.sha256 import sha256_hex_addr, sha256_hex_text
from core.native_json_value import (
    JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JsonDoc, json_count, json_escape_into, json_item, json_kind, json_member,
    json_number_equals, json_number_int, json_parse, json_string, json_string_is, json_write,
)
from tokenizer.lm_corpus_files_run import (
    corpus_run_join, corpus_run_file_size, corpus_run_normalize, corpus_run_read, corpus_run_write_bytes,
)
from tokenizer.lm_corpus_prepare_run import (
    TOKENS_SCHEMA, SCHEDULE, TokensManifest, tokens_manifest_read, tokens_manifest_sha, tokens_manifest_digest,
    tokens_manifest_payload, tokens_manifest_range,
)
from tokenizer.lm_batch_run import LmBatchRequest, lm_batch_dims, lm_batch_run
from core.cluster_member_words import member_words_byte_slots
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_BYTES, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT,
)
from tokenizer.encoding import GPT2_ENDOFTEXT, GPT2_PAT_STR, BpeTokenizer, string_bytes
from tokenizer.impl.ranks import RankTable
from tokenizer.impl.byte_unicode import codepoint_to_byte
from tokenizer.impl.vocab_build import MergeCheck, check_loose, ranks_text, table_from_tokens, unspell_error
from tokenizer.impl.tokenizer_host_shell_impl import (
    BpeHandle, BpeTrainedHandle, SpelledVocab, SPELLED_OK, SPELLED_BAD_ID, SPELLED_NOT_STR, SPELLED_RAISED,
    _handle_from_table, bpe_check_ids, bpe_decode_batch_append, bpe_decode_seq_bytes, bpe_encode_batch_into,
    bpe_encode_into, bpe_handle_load, bpe_train_fill, spelled_merges_text, spelled_vocab_tokens, trained_vocab_settle,
)
from tokenizer.train.bpe_train import BPE_TRAINER_SABOTAGE, TrainedVocabulary
from tokenizer.train.emit import render_ranks, render_tokenizer_json
from tokenizer.gpu.bpe_gpu_entry import (
    bpe_gpu_handle_load, bpe_gpu_handle_free, bpe_gpu_handle_encode, bpe_gpu_handle_decode, bpe_gpu_trained_train,
    bpe_gpu_trained_sizes, bpe_gpu_trained_copy, bpe_gpu_trained_free,
)
from tokenizer.tokenizer_text import (
    UTF8_POLICY_TEXT, VOCABULARY_IDENTITY_SCHEMA, bpe_identity_json, utf8_decode_into, utf8_policy_code,
)
from core.py_str_repr import py_str_repr
# lane untangle-nn (2026-12-09): `_json_value_repr` moved UNCHANGED to tokenizer/tokenizer_json_repr.mojo (the HF
# tokenizer core reads it without this member); imported back here
from tokenizer.tokenizer_json_repr import _json_value_repr

# ---- kinds (NEW word 0; core/schema/lm_tokenizer.json "kind")
comptime TOK_KIND_TOKENIZER = 0
comptime TOK_KIND_TRAINER = 1
comptime TOK_KIND_TRAINED = 2
comptime TOK_KIND_CORPUS = 3
comptime TOK_KIND_BATCHES = 4

# ---- NEW words
comptime TOK_W_KIND = 0
comptime TOK_W_FORM = 1          # BpeTokenizer: 0 a rank file, 2 encoder.json + vocab.bpe, -1 none given
comptime TOK_W_PATH_A = 2        # BpeTokenizer: the first path's count word (-bytes)
comptime TOK_W_PATH_B = 3        # BpeTokenizer: the second path's count word
comptime TOK_TOKENIZER_WORDS = 4
comptime TOK_FORM_NONE = -1
comptime TOK_FORM_RANKS = 0
comptime TOK_FORM_TOKENS = 1    # lane lm1b: from_token_bytes (and a trained vocabulary's tokenizer): token bytes
comptime TOK_FORM_FILES = 2
comptime TOK_W_TOKEN_COUNT = 2   # BpeTokenizer form 1: the item count, their byte count; tails from word 4
comptime TOK_W_TOKEN_BYTES = 3
comptime TOK_W_TRAINED_COUNT = 1   # TrainedBpeVocabulary by name: n, token bytes, m merges, stats bytes; tails from 5
comptime TOK_W_TRAINED_BYTES = 2
comptime TOK_W_TRAINED_MERGES = 3
comptime TOK_W_TRAINED_STATS = 4
comptime TOK_TRAINED_WORDS = 5
comptime TOK_W_VOCAB_SIZE = 1    # BpeVocabularyTrainer
comptime TOK_W_MIN_FREQUENCY = 2
comptime TOK_W_BACKEND = 3
comptime TOK_TRAINER_WORDS = 4
comptime TOK_W_CORPUS_DIR = 1    # TokenizedCorpus: tokens_dir, vocabulary_path count words
comptime TOK_W_CORPUS_VOCAB = 2
comptime TOK_CORPUS_WORDS = 3
comptime TOK_W_BATCHES_DIR = 1   # TokenBatches: tokens_dir count word, batch, length
comptime TOK_W_BATCHES_BATCH = 2
comptime TOK_W_BATCHES_LENGTH = 3
comptime TOK_BATCHES_WORDS = 4

# ---- queries (the C call's flags = query + 1)
comptime TOK_Q_ENCODE_BYTES = 0
comptime TOK_Q_ENCODE = 1
comptime TOK_Q_ENCODE_BATCH = 2
comptime TOK_Q_DECODE_BYTES = 3
comptime TOK_Q_DECODE = 4
comptime TOK_Q_DECODE_BYTES_BATCH = 5
comptime TOK_Q_DECODE_BATCH = 6
comptime TOK_Q_TRAIN = 0
comptime TOK_Q_RENDER_RANKS = 0
comptime TOK_Q_RENDER_JSON = 1
comptime TOK_Q_WRITE_RANKS = 2
comptime TOK_Q_WRITE_JSON = 3
comptime TOK_Q_TRAINED_TOKENIZER = 4
comptime TOK_Q_CORPUS_TOKENIZER = 0
comptime TOK_Q_CORPUS_BATCHES = 1
comptime TOK_Q_IDS = 0
comptime TOK_Q_PREFETCH = 1
comptime TOK_Q_DESCRIBE = 2
comptime TOK_Q_SCHEDULE = 3

# ---- the option words of the methods (core/schema/lm_tokenizer.json packs them in these places)
comptime TOK_O_ALLOW = 0         # encode*: allow_endoftext (0 / 1)
comptime TOK_O_ERRORS = 0        # decode / decode_batch: the policy code (UTF8_*), -1 a str that is no builtin policy
comptime TOK_O_PATH = 0          # write_*: the path's count word, its bytes from word 1
comptime TOK_O_BATCH = 0         # batches: batch, length
comptime TOK_O_LENGTH = 1
comptime TOK_O_STEP = 0          # ids: [0] step_index, [1] 1 when it was a float
comptime TOK_O_STEP_FLOAT = 1
comptime TOK_O_START = 0         # prefetch: start_step, steps, depth
comptime TOK_O_STEPS = 1
comptime TOK_O_DEPTH = 2
comptime TOK_O_EXTRA = 0         # data_schedule: the extra hook's words (tokenizer/tokenizer_schema.mojo)

# ---- export blocks
comptime TOK_B_IDS = MEMBER_BLOCK_FAMILY            # I32 1 x n: encode ids
comptime TOK_B_COUNTS = MEMBER_BLOCK_FAMILY + 1     # I64 1 x d: encode_batch counts
comptime TOK_B_BYTES = MEMBER_BLOCK_FAMILY + 2      # U8 1 x m: decoded bytes / text, rendered text, a written path
comptime TOK_B_LENGTHS = MEMBER_BLOCK_FAMILY + 3    # I64 1 x d: each decoded sequence's byte count
comptime TOK_B_STATE = MEMBER_BLOCK_FAMILY + 4      # I64 1 x 2: a state output [kind, member handle]
comptime TOK_B_TEXT_A = MEMBER_BLOCK_FAMILY + 5     # TEXT: vocabulary_source / tokens_dir / dir
comptime TOK_B_JSON = MEMBER_BLOCK_FAMILY + 6       # TEXT: identity / vocabulary (JSON)
comptime TOK_B_TOKENS = MEMBER_BLOCK_FAMILY + 7     # U8: the trained tokens back to back
comptime TOK_B_TOKEN_LENGTHS = MEMBER_BLOCK_FAMILY + 8  # I64: their lengths
comptime TOK_B_MERGES = MEMBER_BLOCK_FAMILY + 9     # I64 n x 3
comptime TOK_B_STATS = MEMBER_BLOCK_FAMILY + 10     # TEXT: stats (JSON)
comptime TOK_B_TEXT_B = MEMBER_BLOCK_FAMILY + 11    # TEXT: vocabulary_path / manifest_sha256
comptime TOK_B_MANIFEST = MEMBER_BLOCK_FAMILY + 12  # TEXT: manifest (JSON, the file's bytes)
comptime TOK_B_SHA = MEMBER_BLOCK_FAMILY + 13       # TEXT: sha256 (the token file's)
comptime TOK_B_IDS_ALL = MEMBER_BLOCK_FAMILY + 14   # I32 1 x n: the mapped token file
comptime TOK_B_BATCH = MEMBER_BLOCK_FAMILY + 15     # I32 rows x (length + 1): ids / prefetch
comptime TOK_B_STEPS = MEMBER_BLOCK_FAMILY + 16     # I64 1 x k: prefetch's steps
comptime TOK_B_RESULT_JSON = MEMBER_BLOCK_FAMILY + 17  # U8 JSON: describe / data_schedule
comptime TOK_B_TIES = MEMBER_BLOCK_FAMILY + 18      # I64 1 x 1: TrainedBpeVocabulary.n_ties_broken (lane lm1b)
comptime TOK_BLOCK_COUNT = 20                       # 19 family blocks and MEMBER_BLOCK_SCALARS (index 19)

comptime _CAPABILITIES = MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _BpePtr = MutPointer[BpeHandle, MutUntrackedOrigin]
comptime _WORD_MAX = 9223372036854775807
comptime _TIE_BREAK = "highest count, then smallest (left_id, right_id)"
comptime _SCHEDULE_TEXT = "step k row b: ids[lo + (k*batch*length + b*length) % (hi - lo - length - 1) : +length+1] over the TRAIN range [lo, hi) in tokens; targets shifted one id"


def tok_kind_name(kind: Int) -> String:
    if kind == TOK_KIND_TRAINER:
        return String("BpeVocabularyTrainer")
    if kind == TOK_KIND_TRAINED:
        return String("TrainedBpeVocabulary")
    if kind == TOK_KIND_CORPUS:
        return String("TokenizedCorpus")
    if kind == TOK_KIND_BATCHES:
        return String("TokenBatches")
    return String("BpeTokenizer")


# ---------------------------------------------------------------- the state store


struct TokSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var kind: Int
    # a state a method or a function made (a state output): live in this store but not yet a C state; only its
    # adoption (`tok_state_mint`, tokenizer/corpus_entry.mojo) reaches it, once (module note "ADOPTION")
    var pending: Bool
    # BpeTokenizer: the host handle (alloc'd BpeHandle: its table and Unicode classes), the GPU column's device tables
    # (bpe_gpu_handle_load's word, 0 on the CPU column), the source text, the identity's digest and rank count
    var bpe: Int
    var gpu: Int
    var source: String
    var sha: String
    var n_ranks: Int
    # lane lm1b: how the BpeTokenizer was made (TOK_FORM_*: a rank file, token bytes, encoder.json + vocab.bpe), for
    # the real parameters an adopted state answers (tokenizer/corpus_entry.mojo `tok_state_mint`)
    var form: Int
    # BpeVocabularyTrainer / TrainedBpeVocabulary
    var vocab_size: Int
    var min_frequency: Int
    var backend: Int
    var trained: TrainedVocabulary
    # lane lm1b: a TrainedBpeVocabulary made by name keeps its merges' new ids and its stats (JSON) as given (Python
    # keeps the three lists / the dict it was given); a trained one has neither (`stats_given` False)
    var merge_new: List[Int64]
    var stats: List[UInt8]
    var stats_given: Bool
    # lane lm1b (prepare from a cache, Python's N174): the token file prepare mapped and hashed, its size and digest,
    # which batches() takes instead of hashing it again (`tok_batches_slot`); "" none
    var verified_file: String
    var verified_size: Int
    var verified_sha: String
    # TokenizedCorpus / TokenBatches
    var path_a: String
    var path_b: String
    var manifest: List[UInt8]
    var manifest_sha: String
    var map_address: Int
    var map_bytes: Int
    var batch: Int
    var length: Int
    var lo: Int
    var hi: Int
    var modulus: Int
    # the output buffers (reused: capacity kept)
    var ids: List[Int32]
    var counts: List[Int64]
    var bytes: List[UInt8]
    var lengths: List[Int64]
    var state_out: List[Int64]
    var text_a: List[UInt8]
    var text_b: List[UInt8]
    var json: List[UInt8]
    var steps: List[Int64]
    var ties: List[Int64]
    var merges: List[Int64]
    var tokens: List[UInt8]
    var token_lengths: List[Int64]
    var scalars: List[Float64]

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.kind = 0
        self.pending = False
        self.bpe = 0
        self.gpu = 0
        self.source = String("")
        self.sha = String("")
        self.n_ranks = 0
        self.form = TOK_FORM_NONE
        self.vocab_size = 0
        self.min_frequency = 0
        self.backend = 0
        self.trained = TrainedVocabulary()
        self.merge_new = List[Int64]()
        self.stats = List[UInt8]()
        self.stats_given = False
        self.verified_file = String("")
        self.verified_size = 0
        self.verified_sha = String("")
        self.path_a = String("")
        self.path_b = String("")
        self.manifest = List[UInt8]()
        self.manifest_sha = String("")
        self.map_address = 0
        self.map_bytes = 0
        self.batch = 0
        self.length = 0
        self.lo = 0
        self.hi = 0
        self.modulus = 0
        self.ids = List[Int32]()
        self.counts = List[Int64]()
        self.bytes = List[UInt8]()
        self.lengths = List[Int64]()
        self.state_out = List[Int64](length=2, fill=Int64(0))
        self.text_a = List[UInt8]()
        self.text_b = List[UInt8]()
        self.json = List[UInt8]()
        self.steps = List[Int64]()
        self.ties = List[Int64](length=1, fill=Int64(0))
        self.merges = List[Int64]()
        self.tokens = List[UInt8]()
        self.token_lengths = List[Int64]()
        self.scalars = List[Float64](length=6, fill=0.0)


struct TokStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[TokSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        # Side-effect-free even when the process slot's initializers race.
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[TokSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[TokStore, "MojolearnLmTokenizerStoreV1", 1]
comptime _SlotPtr = MutPointer[TokSlot, MutUntrackedOrigin]
comptime TokSlotPtr = MutPointer[TokSlot, MutUntrackedOrigin]
#: the family's number (docs/plans/C_LIBRARY_NN_SURFACE.md section 8; core/member_families.mojo
#: MEMBER_FAMILY_LM_TOKENIZER, which the wiring lane adds with this number: numbers are never reused)
comptime TOK_FAMILY = 70


def _slot_address(index: Int) raises -> Int:
    # Under the store's lock; a chunk's buffer never grows.
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[TokSlot]()


def _mint(var slot_in: TokSlot) raises -> Int:
    """A live slot for `slot_in`, its member handle (generation * span + index + 1). Once per construction."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live LM_TOKENIZER member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[TokSlot](length=_CHUNK, fill=TokSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        slot_in.generation = slot[].generation + 1
        slot_in.live = True
        slot[] = slot_in^
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _mint_pending(var slot_in: TokSlot) raises -> Int:
    """A state output's slot (module note "ADOPTION"): kept pending until `tok_state_mint` adopts it."""
    slot_in.pending = True
    return _mint(slot_in^)


# lane lm1b (2026-12-07): the ADOPTION TOKEN (a NUL byte, "lm1-adopt:" and the handle, given to a construction by
# name as the first text parameter, `tok_adopt_token` / `_adoption` and NEW's adoption branch) is gone: a pending slot
# is adopted as every family's member-made state is, by core/member_host_door.mojo `member_host_adopt` (no NEW), and
# its record is given the state's REAL parameters (tokenizer/corpus_entry.mojo `tok_state_mint`), so get_params and a
# clone never see a token. Code recoverable at d6a9a01ba5.


def tok_member_adopt(handle: Int, kind: Int) raises -> Int:
    """THE ADOPTION of a pending slot (module note "ADOPTION"): the pending slot of `handle`, of `kind`, made a state
    (no longer pending); its slot address, for the adopter to read the state's real parameters. A handle that names no
    pending slot of that kind is refused (never a second adoption of one slot). Once per state output."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("RuntimeError: mojolearn core: an LM_TOKENIZER adoption names no pending state")
        var slot = _SlotPtr(unsafe_from_address=_slot_address(index))
        if (not slot[].live or not slot[].pending or slot[].kind != kind
                or slot[].generation != handle // _INDEX_SPAN):
            raise Error("RuntimeError: mojolearn core: an LM_TOKENIZER adoption names no pending state")
        slot[].pending = False
        return Int(slot)
    finally:
        shared_slot_unlock(lock)


def _release_resources(mut slot: TokSlot):
    """What a slot holds outside its lists: the host tokenizer handle, the GPU column's device tables, the token file's
    mapping. Best effort (nothing can be reported from a free)."""
    if slot.bpe != 0:
        var handle = _BpePtr(unsafe_from_address=slot.bpe)
        handle.unsafe_deinit_pointee()
        handle.free()
        slot.bpe = 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if slot.gpu != 0:
            try:
                bpe_gpu_handle_free(slot.gpu)
            except:
                pass
            slot.gpu = 0
    if slot.map_address != 0:
        _ = external_call["munmap", c_int](slot.map_address, slot.map_bytes)
        slot.map_address = 0
        slot.map_bytes = 0


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused (never a stale read)."""
    if release:
        return _release_slot(handle)
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        return address
    finally:
        shared_slot_unlock(lock)


def _release_slot(handle: Int) raises -> Int:
    """`_lookup`'s release (once per free): the slot's contents are swapped out under the lock and its resources (the
    GPU column's device tables, the token file's mapping) released AFTER the unlock (lane concurrency; was: inside the
    store's spin lock). Kept apart from the per-call lookup, which builds no empty slot."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    var old = TokSlot()
    var address = 0
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        address = _slot_address(index)
        var slot = _SlotPtr(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        old.generation = slot[].generation
        swap(slot[], old)  # the slot keeps an empty value of its generation (live False)
        store[].free.append(index)
    finally:
        shared_slot_unlock(lock)
    _release_resources(old)
    return address


def tok_member_slot(handle: Int) raises -> Int:
    """The slot address of a live member handle of this store, for tokenizer/corpus_entry.mojo (the functions read a
    BpeTokenizer / TrainedBpeVocabulary state they are given). Once per function call."""
    return _lookup(handle, False)


# ---------------------------------------------------------------- words and texts


@fieldwise_init
struct _Words(ImplicitlyCopyable, Movable):
    """A call's float64 words (NEW words or the method's option words): `count` 0 when none were given."""
    var address: Int
    var count: Int

    def word(self, k: Int, default: Float64) -> Float64:
        if k < 0 or k >= self.count:
            return default
        return _F64P(unsafe_from_address=self.address)[k]

    def text_len(self, k: Int) -> Int:
        """The byte count of a count_tail TEXT value at word k (its count word holds minus the bytes; 0: none)."""
        var c = self.word(k, 0.0)
        return Int(-c) if c < 0.0 else 0

    def text_at(self, tail: Int, n: Int) raises -> String:
        """The `n` UTF-8 bytes of a TEXT tail starting at word `tail` (one byte a word)."""
        if n <= 0:
            return String("")
        if tail < 0 or tail + n > self.count:
            raise Error("member ABI: an LM_TOKENIZER call's text words are short")
        var raw = List[UInt8](capacity=n)
        var p = _F64P(unsafe_from_address=self.address)
        for k in range(n):  # small-loop(the bytes of one text value, once per call)
            raw.append(UInt8(Int(p[tail + k])))
        var text = String(StringSlice(unsafe_from_utf8=Span(raw)))
        _ = len(raw)
        return text^


def _options(call: _CallPtr) -> _Words:
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0 or call[].param_count <= 0:
        return _Words(0, 0)
    return _Words(call[].params, call[].param_count)


def _text_bytes(mut dst: List[UInt8], text: String, nul: Bool):
    """`text`'s UTF-8 bytes into `dst` (cleared first, capacity kept), with a NUL after it for a TEXT block."""
    dst.clear()
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one text value)
        dst.append(view[i])
    if nul:
        dst.append(UInt8(0))


def _absolute(path: String) raises -> String:
    """The door's `_path` (bindings/tokenizer_public_native_door.mojo:588-594): a relative path made absolute by the
    working directory (no normalisation, as the door)."""
    if path.startswith("/"):
        return path.copy()
    return cwd().path + "/" + path


def _io_error(path: String, number: Int) -> Error:
    """Python's words for a failed open of `path` (FileNotFoundError for ENOENT, else OSError), as `open()` raises."""
    if number == 2:
        return Error("FileNotFoundError: [Errno 2] No such file or directory: " + py_str_repr(path))
    if number == 13:
        return Error("PermissionError: [Errno 13] Permission denied: " + py_str_repr(path))
    return Error("OSError: [Errno " + String(number) + "] cannot open " + py_str_repr(path))


def _read_file(path: String) raises -> List[UInt8]:
    try:
        return corpus_run_read(path)
    except:
        raise _io_error(path, max(posix_errno(), 2))


def _write_file(path: String, data: List[UInt8]) raises:
    try:
        corpus_run_write_bytes(path, data)
    except:
        raise _io_error(path, max(posix_errno(), 2))


# ---------------------------------------------------------------- X / y as given


def _view_address(view: MemberMatrix, item: Int) -> Int:
    return view.data + view.offset * view.stride * item


def _x_bytes(call: _CallPtr, what: String) raises -> MemberMatrix:
    """X as given, one row of bytes (U8): what the door read out of a str (its UTF-8) or a bytes-like object."""
    var x = call[].x
    if not x.given():
        return MemberMatrix(0, 0, 0, MEMBER_U8)
    if (x.dtype & 255) != MEMBER_U8:
        raise Error("TypeError: " + what + " must be str or bytes-like: the C library takes its UTF-8 bytes as X "
            + "(MOJOLEARN_DTYPE_U8)")
    return x


def _ids_of(view: MemberMatrix, at: Int, count: Int, mut ids: List[Int]) raises:
    """`count` ids of X from element `at` into `ids` (cleared; capacity kept): the door's `_ids` conversion, once."""
    ids.clear()
    if count <= 0:
        return
    var dtype = view.dtype & 255
    if dtype == MEMBER_I32:
        var p = _I32P(unsafe_from_address=_view_address(view, 4))
        for k in range(count):  # the door's `_ids` conversion: one word per id (the body's input list)
            ids.append(Int(p[at + k]))
    elif dtype == MEMBER_I64:
        var p = _I64P(unsafe_from_address=_view_address(view, 8))
        for k in range(count):  # the door's `_ids` conversion: one word per id
            ids.append(Int(p[at + k]))
    else:
        raise Error("TypeError: tokenizer ids require a native integer buffer")


def _x_count(view: MemberMatrix) -> Int:
    return view.rows * view.cols if view.given() else 0


def _y_lengths(call: _CallPtr, total: Int, what: String, mut lengths: List[Int64]) raises:
    """y as given: each list item's length (I64 / I32), checked to sum to X's element count (the bodies' own refusal
    words), into `lengths` (cleared; capacity kept)."""
    var y = call[].y
    if not y.given():
        raise Error("ValueError: mojolearn core C API: " + what + " takes its list as X (the items back to back) and "
            + "y (each item's length)")
    var n = y.rows * y.cols
    lengths.clear()
    var dtype = y.dtype & 255
    var summed = 0
    if dtype == MEMBER_I64:
        var p = _I64P(unsafe_from_address=_view_address(y, 8))
        for k in range(n):  # admission: one word per list item
            lengths.append(p[k])
    elif dtype == MEMBER_I32:
        var p = _I32P(unsafe_from_address=_view_address(y, 4))
        for k in range(n):  # admission: one word per list item
            lengths.append(Int64(p[k]))
    else:
        raise Error("TypeError: mojolearn core C API: " + what + "'s y holds the item lengths as int64 or int32")
    for k in range(n):  # admission: the lengths' sum (the bodies check it too)
        if lengths[k] < 0:
            raise Error("ValueError: " + what + ": item " + String(k) + " has a negative length")
        summed += Int(lengths[k])
    if summed != total:
        raise Error("ValueError: " + what + ": item lengths must sum to X's " + String(total) + " elements, got "
            + String(summed))


# ---------------------------------------------------------------- BpeTokenizer


def _bpe(slot: _SlotPtr) raises -> _BpePtr:
    if slot[].bpe == 0:
        raise Error("ValueError: tokenizer handle is not loaded")
    return _BpePtr(unsafe_from_address=slot[].bpe)


def _adopt(var handle: BpeHandle, source: String) raises -> TokSlot:
    """The door's `_bpe_adopt` (bindings/tokenizer_public_native_door.mojo:786-838): the canonical rank text once (the
    identity's digest; on a GPU column the device tables uploaded ONCE from it), the source, n_vocab."""
    if not handle.tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var slot = TokSlot()
    slot.kind = TOK_KIND_TOKENIZER
    var text = ranks_text(handle.tok.value().ranks)
    slot.n_ranks = handle.tok.value().n_vocab() - 1
    slot.sha = sha256_hex_text(text)
    slot.source = source.copy()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        slot.gpu = bpe_gpu_handle_load(Int(text.unsafe_ptr()), text.byte_length())
        _ = text.byte_length()  # read by address above
    var owned = alloc[BpeHandle](1)
    owned.unsafe_write(handle^)
    slot.bpe = Int(owned)
    return slot^


def tok_tokenizer_from_ranks(path_given: String) raises -> TokSlot:
    """BpeTokenizer(ranks_file) / from_ranks_file(path) (`_bpe_init` :854-863): the absolute path, its existence (the
    door's FileNotFoundError words), the rank file parsed once."""
    var source = _absolute(path_given)
    var probe = 0
    try:
        probe = corpus_run_file_size(source)
    except:
        raise Error("FileNotFoundError: BpeTokenizer rank file does not exist: " + source)
    _ = probe
    var handle = BpeHandle()
    bpe_handle_load(handle, source)
    var slot = _adopt(handle^, source)
    slot.form = TOK_FORM_RANKS
    return slot^


def tok_tokenizer_from_tokens(arena: List[UInt8], lengths: List[Int]) raises -> TokSlot:
    """BpeTokenizer.from_token_bytes(tokens) (`_bpe_tokens` :841-851; lane lm1b: served through the BYTES value):
    the tokens in rank order, `table_from_tokens` (its refusals: an empty or repeated token, a missing single byte),
    source '<token bytes>'. Once per tokenizer made."""
    var table = table_from_tokens(arena, lengths)
    var slot = _adopt(_handle_from_table(table^), String("<token bytes>"))
    slot.form = TOK_FORM_TOKENS
    return slot^


def tok_tokenizer_from_trained(trained: TrainedVocabulary) raises -> TokSlot:
    """TrainedBpeVocabulary.tokenizer() (`_bpe_tokens` over the trained tokens): the tokens in rank order, as
    from_token_bytes takes them (the same copy as before lane lm1b: one pass over the vocabulary's bytes)."""
    var lengths = List[Int](capacity=trained.n_tokens())
    var arena = List[UInt8](capacity=len(trained.arena))
    for id in range(trained.n_tokens()):  # driver-loop: over vocabulary entries, once per tokenizer made
        var at = trained.offset[id]
        var m = trained.length[id]
        lengths.append(m)
        for i in range(m):  # small-loop(the bytes of one token)
            arena.append(trained.arena[at + i])
    return tok_tokenizer_from_tokens(arena, lengths)


def _integral_token(token: String) -> Bool:
    """A JSON number json.loads reads as an int (no fraction, no exponent)."""
    var view = token.as_bytes()
    for i in range(len(view)):  # small-loop(the characters of one number token)
        var c = Int(view[i])
        if c == 46 or c == 101 or c == 69:
            return False
    return True


def tok_tokenizer_from_files(encoder_given: String, merges_given: String) raises -> TokSlot:
    """BpeTokenizer.from_files(encoder_json, vocab_bpe) (`_bpe_files` :1366-1384 and `_table_from_spelled`
    :1256-1363): encoder.json read and parsed, `<|endoftext|>` popped and checked to follow the ranks, every spelling
    placed at its id (`spelled_vocab_tokens`), the merge text checked merge by merge (`spelled_merges_text`), the
    loose tokens checked (`check_loose`); refusals in the door's words."""
    var path = _absolute(encoder_given)
    var merge_file = _absolute(merges_given)
    var raw = _read_file(path)
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("TypeError: tokenizer metadata requires an exact dictionary")
    # Python's json.loads keeps the LAST value of a repeated key at the place of its FIRST occurrence (a dict's
    # update order); the core JSON keeps every occurrence, so the members are folded the same way here, once per load
    # (lane lm1b: a repeated spelling was read twice and refused as a duplicate id or a short vocabulary)
    var names = List[String](capacity=len(doc.names[root]))
    var kids = List[Int](capacity=len(doc.kids[root]))
    var place = Dict[String, Int]()
    for k in range(len(doc.names[root])):  # driver-loop: over encoder.json's members (read once at load)
        var name = doc.names[root][k].copy()
        var seen = place.get(name)
        if seen:
            kids[seen.value()] = doc.kids[root][k]
        else:
            place[name.copy()] = len(names)
            names.append(name^)
            kids.append(doc.kids[root][k])
    var eot = String(GPT2_ENDOFTEXT)
    var n = 0
    var eot_node = -1
    for k in range(len(names)):  # driver-loop: over vocabulary entries (read once at load)
        if names[k] == eot:
            eot_node = kids[k]
        else:
            n += 1
    if eot_node >= 0:
        if json_kind(doc, eot_node) != JSON_NUMBER or not _integral_token(doc.text[eot_node]):
            raise Error("TypeError: tokenizer endoftext id requires an exact int; Python scalar callbacks are unsupported")
        if json_number_int(doc, eot_node) != n:
            raise Error("ValueError: endoftext id must follow the vocabulary ranks")
    var sv = SpelledVocab(n)
    var shown_keys = List[String](capacity=n)
    var shown_ids = List[String](capacity=n)
    for k in range(len(names)):  # driver-loop: over vocabulary entries (read once at load)
        if names[k] == eot:
            continue
        var node = kids[k]
        var is_int = json_kind(doc, node) == JSON_NUMBER and _integral_token(doc.text[node])
        sv.id_is_int.append(is_int)
        sv.ids.append(json_number_int(doc, node) if is_int else -1)
        sv.key_kind.append(0)
        sv.keys.append(string_bytes(names[k]))
        shown_keys.append(names[k].copy())
        shown_ids.append(_json_value_repr(doc, node))
    var inv = codepoint_to_byte()
    var arena = List[UInt8]()
    var lengths = List[Int](capacity=n)
    var vf = spelled_vocab_tokens(sv, inv, arena, lengths)
    if vf.code != SPELLED_OK:
        var key = py_str_repr(shown_keys[vf.k])
        if vf.code == SPELLED_BAD_ID:
            raise Error("ValueError: id " + shown_ids[vf.k] + " of " + key + " is not a unique id in [0, " + String(n)
                + ")")
        raise Error(unspell_error("spelling " + key, vf.bad))
    var table = table_from_tokens(arena, lengths)
    var chk = MergeCheck(n)
    # the merge file's bytes as the door reads them (Mojo's `open(path, "r").read()`: no newline translation)
    spelled_merges_text(table, _read_file(merge_file), inv, True, chk)
    check_loose(table, chk, False)
    var slot = _adopt(_handle_from_table(table^), path + " + " + merge_file)
    slot.form = TOK_FORM_FILES
    return slot^


def _encode(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """encode_bytes / encode / encode_batch (`_bpe_encode` :866-926): every document encoded ALONE, the ids back to back
    (int32), each document's count (int64). On a GPU column every document on the device (`_bpe_gpu_encode`)."""
    var o = _options(call)
    var allow = o.word(TOK_O_ALLOW, 0.0) != 0.0
    var what = String("encode_batch") if query == TOK_Q_ENCODE_BATCH else (
        String("encode_bytes") if query == TOK_Q_ENCODE_BYTES else String("text"))
    var x = _x_bytes(call, what)
    var n = _x_count(x)
    var text_address = _view_address(x, 1)
    if query == TOK_Q_ENCODE_BATCH:
        _y_lengths(call, n, "encode_batch", slot[].counts)
    else:
        slot[].counts.clear()
        slot[].counts.append(Int64(n))
    var docs = len(slot[].counts)
    slot[].ids.resize(max(n, 1), Int32(0))
    var total = 0
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var handle = _bpe(slot)
        if query != TOK_Q_ENCODE_BATCH:
            if n > 0:
                total = bpe_encode_into(handle[], text_address, n, Int(slot[].ids.unsafe_ptr()), n, allow)
            slot[].counts[0] = Int64(total)
        elif docs > 0:
            var lengths = slot[].counts.copy()  # the body writes the counts over its lengths' buffer otherwise
            total = bpe_encode_batch_into(handle[], text_address, Int(lengths.unsafe_ptr()),
                                          Int(slot[].ids.unsafe_ptr()), Int(slot[].counts.unsafe_ptr()), docs, n, n,
                                          allow)
            _ = len(lengths)
    else:
        if docs > 0:
            var lengths = slot[].counts.copy()
            total = bpe_gpu_handle_encode(slot[].gpu, text_address, Int(lengths.unsafe_ptr()),
                                          Int(slot[].ids.unsafe_ptr()), Int(slot[].counts.unsafe_ptr()), docs, n,
                                          max(n, 1), allow)
            _ = len(lengths)
    if total < 0 or total > n:
        raise Error("RuntimeError: tokenizer returned an invalid encoded count")
    slot[].ids.resize(total, Int32(0))


def _decode(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    """decode_bytes / decode / decode_bytes_batch / decode_batch (`_bpe_decode` :929-968, `_bpe_decode_gpu`
    :971-1047): every sequence's ids checked in [0, n_vocab) (the refusal names the id and its position in its own
    sequence), decoded, its bytes appended; the text forms through the error policy (tokenizer/tokenizer_text.mojo),
    admitted only when a sequence is decoded (the door's lazy admission: an empty batch admits no policy)."""
    var batch = query == TOK_Q_DECODE_BYTES_BATCH or query == TOK_Q_DECODE_BATCH
    var text = query == TOK_Q_DECODE or query == TOK_Q_DECODE_BATCH
    var o = _options(call)
    var policy = Int(o.word(TOK_O_ERRORS, 1.0)) if text else 0
    var x = call[].x
    var n = _x_count(x)
    if batch:
        _y_lengths(call, n, "decode_bytes_batch", slot[].lengths)
    else:
        slot[].lengths.clear()
        slot[].lengths.append(Int64(n))
    var seqs = len(slot[].lengths)
    var nv = slot[].n_ranks + 1
    slot[].bytes.clear()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var ids = List[Int]()
        var handle = _bpe(slot)
        var at = 0
        var raw = List[UInt8]()
        var lens = List[Int]()
        for s in range(seqs):  # driver-loop: over the caller's sequences (each one body call, as the door's loop)
            var m = Int(slot[].lengths[s])
            _ids_of(x, at, m, ids)
            at += m
            if not text:
                bpe_check_ids(ids, nv)
                var out = bpe_decode_seq_bytes(handle[], ids, len(ids) * max(handle[].max_token_bytes, 1))
                slot[].lengths[s] = Int64(len(out))
                slot[].bytes += out^
            else:
                raw.clear()
                lens.clear()
                bpe_decode_batch_append(handle[], ids, nv, raw, lens)
                if policy < 0:
                    raise Error(UTF8_POLICY_TEXT)
                var before = len(slot[].bytes)
                utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), policy, slot[].bytes)
                slot[].lengths[s] = Int64(len(slot[].bytes) - before)
                _ = len(raw)
    else:
        # the GPU route (`_bpe_decode_gpu`): every sequence's ids in ONE int64 buffer, one device call (the gather, the
        # scan and the copy on the device), the bytes read back once; a bad id answered by its global position
        # CARE (audit-lm): X's ids widened ONCE straight into the one int64 buffer (the old code converted each
        # sequence into an Int list and then copied it again into this buffer)
        var all_ids = List[Int64](capacity=n)
        if n > 0:
            var dtype = x.dtype & 255
            if dtype == MEMBER_I64:
                var p = _I64P(unsafe_from_address=_view_address(x, 8))
                for k in range(n):  # the door's UNPACK copy into the one int64 buffer
                    all_ids.append(p[k])
            elif dtype == MEMBER_I32:
                var p = _I32P(unsafe_from_address=_view_address(x, 4))
                for k in range(n):  # the door's UNPACK copy into the one int64 buffer
                    all_ids.append(Int64(p[k]))
            else:
                raise Error("TypeError: tokenizer ids require a native integer buffer")
        var offs = List[Int64](length=seqs + 1, fill=Int64(0))
        var at = 0
        for s in range(seqs):  # driver-loop: over the caller's sequences (their offsets in the one buffer)
            at += Int(slot[].lengths[s])
            offs[s + 1] = Int64(at)
        var handle = _bpe(slot)
        var cap = n * max(handle[].max_token_bytes, String(GPT2_ENDOFTEXT).byte_length())
        var out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
        var lens = List[Int64](length=max(seqs, 1), fill=Int64(0))
        var total = bpe_gpu_handle_decode(slot[].gpu, Int(all_ids.unsafe_ptr()), Int(offs.unsafe_ptr()),
                                          Int(out.unsafe_ptr()), Int(lens.unsafe_ptr()), seqs, n, cap)
        if total < 0:
            var bad = -1 - total
            var s = 0
            while s + 1 < seqs and Int(offs[s + 1]) <= bad:  # driver-loop: over sequence offsets, refusal only
                s += 1
            raise Error("ValueError: id " + String(Int(all_ids[bad])) + " at position " + String(bad - Int(offs[s]))
                + " is outside [0, " + String(nv) + ")")
        var done = 0
        for s in range(seqs):  # driver-loop: over the caller's sequences (publication of the device's bytes)
            var m = Int(lens[s])
            if text:
                if policy < 0:
                    raise Error(UTF8_POLICY_TEXT)
                var before = len(slot[].bytes)
                utf8_decode_into(Int(out.unsafe_ptr()) + done, m, policy, slot[].bytes)
                slot[].lengths[s] = Int64(len(slot[].bytes) - before)
            else:
                # one block copy of the sequence's bytes (the old code appended byte by byte)
                var before = len(slot[].bytes)
                slot[].bytes.resize(before + m, UInt8(0))
                if m > 0:
                    unsafe_memcpy(dest=slot[].bytes.unsafe_ptr() + before, src=out.unsafe_ptr() + done, count=m)
                slot[].lengths[s] = Int64(m)
            done += m
        _ = len(all_ids)
        _ = len(offs)
        _ = len(out)
        _ = len(lens)


# ---------------------------------------------------------------- BpeVocabularyTrainer / TrainedBpeVocabulary


def _trained_slot(var vocab: TrainedVocabulary, size: Int, frequency: Int) raises -> TokSlot:
    """`_trained_finish` (:1105-1136): the trained vocabulary kept with its stats' settings."""
    var slot = TokSlot()
    slot.kind = TOK_KIND_TRAINED
    slot.vocab_size = size
    slot.min_frequency = frequency
    slot.trained = vocab^
    return slot^


def _train(slot: _SlotPtr, call: _CallPtr) raises:
    """train(documents) (`_trainer_train` :1183-1235): at least one document; each document pre-tokenized alone; the
    host trainer (`bpe_train_fill`, the build's tie-break sabotage arm honoured) or, on a GPU column, the device trainer
    (`bpe_gpu_trained_*`, which has no sabotage arm: refused in the door's words in such a build). The new
    TrainedBpeVocabulary is a state output."""
    var x = _x_bytes(call, "documents")
    var n = _x_count(x)
    var lengths = List[Int64]()
    _y_lengths(call, n, "train", lengths)
    if len(lengths) == 0:
        raise Error("ValueError: train needs at least one document")
    var size = slot[].vocab_size
    var frequency = slot[].min_frequency
    var text_address = _view_address(x, 1)
    var vocab = TrainedVocabulary()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var handle = BpeTrainedHandle()
        bpe_train_fill(handle, text_address, Int(lengths.unsafe_ptr()), len(lengths), n, size, frequency,
                       BPE_TRAINER_SABOTAGE)
        if not handle.vocab:
            raise Error("RuntimeError: tokenizer trainer returned no vocabulary")
        vocab = handle.vocab.take()
    else:
        if BPE_TRAINER_SABOTAGE:
            raise Error("RuntimeError: device='gpu' has no tie-break sabotage arm; this build's negative control is "
                + "the host trainer's")
        var trained = bpe_gpu_trained_train(text_address, Int(lengths.unsafe_ptr()), len(lengths), n, size, frequency)
        try:
            var sizes = List[Int64](length=5, fill=Int64(0))
            if bpe_gpu_trained_sizes(trained, Int(sizes.unsafe_ptr())) != 5:
                raise Error("RuntimeError: tokenizer trainer returned invalid sizes")
            var count = Int(sizes[0])
            var bytes_count = Int(sizes[1])
            var merges = Int(sizes[2])
            if count < 256 or bytes_count < 0 or merges < 0:
                raise Error("RuntimeError: tokenizer trainer returned negative sizes")
            vocab.arena = List[UInt8](length=bytes_count, fill=0)
            var lens64 = List[Int64](length=count, fill=Int64(0))
            var left = List[Int64](length=merges, fill=Int64(0))
            var right = List[Int64](length=merges, fill=Int64(0))
            _ = bpe_gpu_trained_copy(trained, Int(vocab.arena.unsafe_ptr()), Int(lens64.unsafe_ptr()),
                                     Int(left.unsafe_ptr()), Int(right.unsafe_ptr()))
            vocab.length = List[Int](capacity=count)
            for k in range(count):  # driver-loop: over vocabulary entries, once per training
                vocab.length.append(Int(lens64[k]))
            vocab.merge_left = List[Int](capacity=merges)
            vocab.merge_right = List[Int](capacity=merges)
            for k in range(merges):  # driver-loop: over the merges, once per training
                vocab.merge_left.append(Int(left[k]))
                vocab.merge_right.append(Int(right[k]))
            vocab.n_ties_broken = Int(sizes[3])
            vocab.n_groups = Int(sizes[4])
            trained_vocab_settle(vocab, count, merges)
        finally:
            bpe_gpu_trained_free(trained)
    _ = len(lengths)
    var made = _mint_pending(_trained_slot(vocab^, size, frequency))
    slot[].state_out[0] = Int64(TOK_KIND_TRAINED)
    slot[].state_out[1] = Int64(made)


def _trained_text(slot: _SlotPtr, which: Int) raises -> String:
    """render_ranks / render_tokenizer_json (`_trained_render` :1076-1081)."""
    if which == 0:
        return render_ranks(slot[].trained)
    return render_tokenizer_json(slot[].trained, String(GPT2_PAT_STR), String(GPT2_ENDOFTEXT))


def _trained_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    if query == TOK_Q_RENDER_RANKS or query == TOK_Q_RENDER_JSON:
        _text_bytes(slot[].bytes, _trained_text(slot, query - TOK_Q_RENDER_RANKS), False)
    elif query == TOK_Q_WRITE_RANKS or query == TOK_Q_WRITE_JSON:
        # write_ranks(path) / write_tokenizer_json(path): the text written, the path returned as given (:2098-2104)
        var o = _options(call)
        var n = o.text_len(TOK_O_PATH)
        if n <= 0:
            raise Error("TypeError: " + (String("write_ranks") if query == TOK_Q_WRITE_RANKS else
                String("write_tokenizer_json")) + "() missing 1 required positional argument: 'path'")
        var path = o.text_at(TOK_O_PATH + 1, n)
        var text = _trained_text(slot, query - TOK_Q_WRITE_RANKS)
        _write_file(path, string_bytes(text))
        _text_bytes(slot[].bytes, path, False)
    elif query == TOK_Q_TRAINED_TOKENIZER:
        var made = _mint_pending(tok_tokenizer_from_trained(slot[].trained))
        slot[].state_out[0] = Int64(TOK_KIND_TOKENIZER)
        slot[].state_out[1] = Int64(made)
    else:
        member_unsupported(tok_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


def _trained_identity(slot: _SlotPtr) raises:
    """identity of a trained vocabulary (`trained_fact` 'identity' :2117-2118): the digest of render_ranks, n_tokens
    ranks."""
    var text = render_ranks(slot[].trained)
    slot[].json = bpe_identity_json(sha256_hex_text(text), slot[].trained.n_tokens())
    slot[].json.append(UInt8(0))


def _trained_stats(slot: _SlotPtr) raises:
    """stats (`_trained_finish` :1121-1130): n_tokens, n_merges, n_groups, n_ties_broken, tie_break, vocab_size,
    min_frequency, backend 'mojo', in that key order (JSON); a vocabulary made by name answers the dict it was given
    (lane lm1b)."""
    if slot[].stats_given:
        slot[].text_b = slot[].stats.copy()
        slot[].text_b.append(UInt8(0))
        return
    var out = List[UInt8]()
    out.append(UInt8(123))
    _jint(out, True, "n_tokens", slot[].trained.n_tokens())
    _jint(out, False, "n_merges", slot[].trained.n_merges())
    _jint(out, False, "n_groups", slot[].trained.n_groups)
    _jint(out, False, "n_ties_broken", slot[].trained.n_ties_broken)
    _jtext(out, False, "tie_break", String(_TIE_BREAK))
    _jint(out, False, "vocab_size", slot[].vocab_size)
    _jint(out, False, "min_frequency", slot[].min_frequency)
    _jtext(out, False, "backend", String("mojo"))
    out.append(UInt8(125))
    out.append(UInt8(0))
    slot[].text_b = out^


def _given_stat(slot: _SlotPtr, key: String, mut doc: JsonDoc) raises -> Int:
    """The node of `key` in the stats a vocabulary made by name was given (Python's `stats[key]`: KeyError when the
    dict has none). Once per attribute read."""
    var raw = slot[].stats.copy()
    var root = json_parse(doc, raw)
    var node = json_member(doc, root, key)
    if node < 0:
        raise Error("KeyError: " + py_str_repr(key))
    return node


def _trained_ties(slot: _SlotPtr) raises -> Int:
    """n_ties_broken (`trained_fact` :2123): the trainer's count, or `_int(stats['n_ties_broken'])` of a vocabulary
    made by name (lane lm1b)."""
    if not slot[].stats_given:
        return slot[].trained.n_ties_broken
    var doc = JsonDoc()
    var node = _given_stat(slot, "n_ties_broken", doc)
    if json_kind(doc, node) != JSON_NUMBER or not _integral_token(doc.text[node]):
        raise Error("TypeError: tokenizer n_ties_broken requires an exact int; Python scalar callbacks are unsupported")
    return json_number_int(doc, node)


def _trained_tie_break(slot: _SlotPtr) raises -> String:
    """tie_break (`trained_fact` :2121-2122): the trainer's rule, or `_str(stats['tie_break'])` of a vocabulary made by
    name (lane lm1b)."""
    if not slot[].stats_given:
        return String(_TIE_BREAK)
    var doc = JsonDoc()
    var node = _given_stat(slot, "tie_break", doc)
    if json_kind(doc, node) != 4:  # JSON_STRING
        raise Error("TypeError: tokenizer tie_break requires an exact str")
    return json_string(doc, node)


def _trained_tables(slot: _SlotPtr):
    """tokens (rank order, back to back), their lengths, merges (left, right, 256 + i): `_trained_finish`'s lists."""
    ref v = slot[].trained
    slot[].tokens.clear()
    slot[].token_lengths.clear()
    for id in range(v.n_tokens()):  # driver-loop: over vocabulary entries, once per read
        var at = v.offset[id]
        for i in range(v.length[id]):  # small-loop(the bytes of one token)
            slot[].tokens.append(v.arena[at + i])
        slot[].token_lengths.append(Int64(v.length[id]))
    slot[].merges.clear()
    var given = len(slot[].merge_new) == v.n_merges()  # a vocabulary made by name: the new ids it was given
    for k in range(v.n_merges()):  # driver-loop: over the merges, once per read
        slot[].merges.append(Int64(v.merge_left[k]))
        slot[].merges.append(Int64(v.merge_right[k]))
        slot[].merges.append(slot[].merge_new[k] if given else Int64(256 + k))


# ---------------------------------------------------------------- JSON text helpers (the records Python returns as dicts)


def _put(mut dst: List[UInt8], text: String):
    """`text`'s bytes appended (a JSON token or literal)."""
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one token)
        dst.append(view[i])


def _jkey(mut dst: List[UInt8], first: Bool, key: String):
    if not first:
        dst.append(UInt8(44))
        dst.append(UInt8(32))
    json_escape_into(dst, key)
    dst.append(UInt8(58))
    dst.append(UInt8(32))


def _jint(mut dst: List[UInt8], first: Bool, key: String, value: Int):
    _jkey(dst, first, key)
    _put(dst, String(value))


def _jtext(mut dst: List[UInt8], first: Bool, key: String, value: String):
    _jkey(dst, first, key)
    json_escape_into(dst, value)


def _jnode(mut dst: List[UInt8], first: Bool, key: String, doc: JsonDoc, node: Int) raises:
    _jkey(dst, first, key)
    if node < 0:
        _put(dst, String("null"))
        return
    json_write(doc, node, dst)


# ---------------------------------------------------------------- TokenizedCorpus / TokenBatches


def _manifest(slot: _SlotPtr, label: String) raises -> TokensManifest:
    """The kept manifest bytes parsed again (a read of a corpus record: once per call, never per row)."""
    var doc = JsonDoc()
    var raw = slot[].manifest.copy()
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("TypeError: corpus metadata requires an ordinary dictionary")
    return TokensManifest(doc^, root, raw^)


def _vocabulary_node(m: TokensManifest) raises -> Int:
    var node = json_member(m.doc, m.root, "vocabulary")
    if node < 0 or json_kind(m.doc, node) != JSON_OBJECT:
        raise Error("TypeError: corpus metadata requires an ordinary dictionary")
    return node


def _n_vocab(m: TokensManifest) raises -> Int:
    var node = json_member(m.doc, _vocabulary_node(m), "n_vocab")
    if node < 0 or json_kind(m.doc, node) != JSON_NUMBER:
        raise Error("TypeError: corpus n_vocab requires a native integer; Python conversion hooks are unsupported")
    return json_number_int(m.doc, node)


def tok_corpus_slot(directory: String, vocabulary: String) raises -> TokSlot:
    """TokenizedCorpus(tokens_dir, vocabulary_path) (`_corpus_init` :134-143): the manifest read and admitted once."""
    var slot = TokSlot()
    slot.kind = TOK_KIND_CORPUS
    slot.path_a = corpus_run_normalize(directory)
    slot.path_b = corpus_run_normalize(vocabulary)
    var m = tokens_manifest_read(slot.path_a, "corpus")
    slot.manifest = m.raw.copy()
    return slot^


def _map_file(path: String, size: Int) raises -> Int:
    """The token file mapped read-only (Python's mmap of it): its address, 0 for an empty file."""
    if size <= 0:
        return 0
    var target = path.copy()
    var cwd_fd = -100  # AT_FDCWD
    var flags = 0x80000  # O_RDONLY | O_CLOEXEC
    comptime if CompilationTarget.is_macos():
        cwd_fd = -2
        flags = 0x1000000
    var fd = Int(external_call["openat", c_int, num_fixed_args=3](c_int(cwd_fd),
        target.as_c_string_slice().unsafe_ptr(), c_int(flags), c_int(0)))
    if fd < 0:
        raise _io_error(path, posix_errno())
    var address = external_call["mmap", Int](Int(0), size, c_int(1), c_int(2), c_int(fd), Int(0))  # PROT_READ, MAP_PRIVATE
    _ = external_call["close", c_int](c_int(fd))
    if address == -1 or address == 0:
        raise _io_error(path, posix_errno())
    return address


def tok_corpus_prepared(tokens_dir: String, ranks: String, manifest_raw: List[UInt8], cached: Bool) raises -> TokSlot:
    """The TokenizedCorpus lm_corpus.prepare answers (the door's `_prepare` PACK :198-213; lane lm1b): the paths and
    the manifest prepare already read (no second read), and for a corpus found in the CACHE its token file mapped and
    hashed ONCE here against the manifest (Python's N174 refusal words), the verdict kept on the corpus so batches()
    does not hash the file again (`tok_batches_slot`). A corpus prepare just wrote is not hashed (its manifest was
    written from the bytes it wrote), as in Python. Once per prepare."""
    var slot = TokSlot()
    slot.kind = TOK_KIND_CORPUS
    slot.path_a = tokens_dir.copy()
    slot.path_b = ranks.copy()
    slot.manifest = manifest_raw.copy()
    if not cached:
        return slot^
    var token_file = corpus_run_join(tokens_dir, "tokens.i32")
    var size = corpus_run_file_size(token_file)
    var address = _map_file(token_file, size)
    var sha = String("")
    try:
        sha = sha256_hex_addr(address, size)
    finally:
        if address != 0:
            _ = external_call["munmap", c_int](address, size)
    var doc = JsonDoc()
    var raw = manifest_raw.copy()
    var root = json_parse(doc, raw)
    var manifest = TokensManifest(doc^, root, raw^)
    if sha != tokens_manifest_sha(manifest):
        raise Error("ValueError: mojolearn: cached token hash differs from its manifest; remove the directory to rebuild")
    slot.verified_file = token_file^
    slot.verified_size = size
    slot.verified_sha = sha^
    return slot^


def tok_batches_slot(directory: String, batch: Int, length: Int, verified_file: String, verified_size: Int,
                     verified_sha: String) raises -> TokSlot:
    """TokenBatches(tokens_dir, batch, length) (`_batch_init` :252-290): the manifest once, the token file mapped and
    hashed once against it (its length and SHA-256), the train range in tokens and the check that it holds a row. A
    verdict a cached prepare carried (`_batch_verified` :238-249: the same token file, the same size, the digest the
    manifest just read pins) is taken instead of hashing the file again (lane lm1b: Python's N174; the C path hashed a
    cached corpus's token file twice, once more here); anything else is hashed afresh."""
    var slot = TokSlot()
    slot.kind = TOK_KIND_BATCHES
    slot.path_a = corpus_run_normalize(directory)
    var m = tokens_manifest_read(slot.path_a, "token")
    var token_file = corpus_run_join(slot.path_a, "tokens.i32")
    var size = corpus_run_file_size(token_file)
    if size % 4:
        raise Error("ValueError: mojolearn: token payload is not an int32 stream")
    var address = _map_file(token_file, size)
    try:
        var reuse = (verified_sha.byte_length() > 0 and verified_file == token_file and verified_size == size
                     and verified_sha == tokens_manifest_sha(m))
        var sha = verified_sha.copy() if reuse else sha256_hex_addr(address, size)
        tokens_manifest_payload(m, token_file, size, sha)
        var lo = 0
        var hi = 0
        tokens_manifest_range(m, size, length, lo, hi)
        slot.sha = sha^
        slot.lo = lo
        slot.hi = hi
    except error:
        if address != 0:
            _ = external_call["munmap", c_int](address, size)
        raise error^
    slot.map_address = address
    slot.map_bytes = size
    slot.manifest = m.raw.copy()
    slot.manifest_sha = tokens_manifest_digest(m)
    slot.batch = batch
    slot.length = length
    slot.modulus = slot.hi - slot.lo - length - 1
    return slot^


def tok_require_vocabulary(expected_doc: JsonDoc, expected: Int, sha: String, n_vocab: Int) raises:
    """`_require_vocabulary` (:526-534) after `_expected_vocabulary`: no identity is refused; a digest or size that
    differs from the tokenizer's is refused."""
    if expected < 0:
        raise Error("ValueError: mojolearn: this model carries no vocabulary identity (a byte model, or trained without "
            + "lm_corpus); there is nothing to check a tokenizer against")
    var sha_node = json_member(expected_doc, expected, "sha256")
    var size_node = json_member(expected_doc, expected, "n_vocab")
    if (not json_string_is(expected_doc, sha_node, sha)
            or not json_number_equals(expected_doc, size_node, n_vocab)):
        # lane rt4-graph (2026-12-08): both identities named in the refusal (built only when it fails), so a record
        # that names the wrong vocabulary says which one it named and which one the tokenizer is
        var named_size = expected_doc.text[size_node].copy() if size_node >= 0 else String("none")
        raise Error("ValueError: mojolearn: vocabulary mismatch: the model and tokenizer have different vocabulary hashes "
            + "or sizes; its ids would decode to the wrong text (the model names sha256 "
            + json_string(expected_doc, sha_node) + ", n_vocab " + named_size + "; the tokenizer has sha256 " + sha
            + ", n_vocab " + String(n_vocab) + ")")


def tok_expected_vocabulary(doc: JsonDoc, root: Int) -> Int:
    """`_expected_vocabulary` (:493-523) of a record (a checkpoint state, a data schedule or a tokens manifest, as JSON):
    its `data_schedule` when it holds one, then its `vocabulary` when that holds a sha256; -1 when it carries none."""
    if root < 0 or json_kind(doc, root) != JSON_OBJECT:
        return -1
    var model = root
    var nested = json_member(doc, model, "data_schedule")
    if nested >= 0 and json_kind(doc, nested) == JSON_OBJECT:
        model = nested
    var vocabulary = json_member(doc, model, "vocabulary")
    if vocabulary >= 0 and json_kind(doc, vocabulary) == JSON_OBJECT and json_member(doc, vocabulary, "sha256") >= 0:
        return vocabulary
    return -1


def _corpus_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    if query == TOK_Q_CORPUS_TOKENIZER:
        # tokenizer() (`corpus_tokenizer` :602-604): a BpeTokenizer of the vocabulary path, checked against the manifest
        var made = tok_tokenizer_from_ranks(slot[].path_b)
        var m = _manifest(slot, "corpus")
        try:
            tok_require_vocabulary(m.doc, tok_expected_vocabulary(m.doc, m.root), made.sha, made.n_ranks + 1)
        except error:
            _release_resources(made)
            raise error^
        var handle = _mint_pending(made^)
        slot[].state_out[0] = Int64(TOK_KIND_TOKENIZER)
        slot[].state_out[1] = Int64(handle)
    elif query == TOK_Q_CORPUS_BATCHES:
        # batches(batch, length) (`_batch_construct` :293-298): a TokenBatches over this corpus's token directory
        var o = _options(call)
        var made = tok_batches_slot(slot[].path_a, Int(o.word(TOK_O_BATCH, 0.0)), Int(o.word(TOK_O_LENGTH, 0.0)),
                                    slot[].verified_file, slot[].verified_size, slot[].verified_sha)
        var handle = _mint_pending(made^)
        slot[].state_out[0] = Int64(TOK_KIND_BATCHES)
        slot[].state_out[1] = Int64(handle)
    else:
        member_unsupported(tok_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


def _request(slot: _SlotPtr) -> LmBatchRequest:
    var request = LmBatchRequest(slot[].batch, slot[].length, slot[].lo, slot[].modulus)
    request.source = slot[].map_address
    request.source_count = slot[].map_bytes // 4
    return request^


def tok_step_base(step: Int, batch: Int, length: Int) raises -> Int:
    """int(step * batch * length) of an int step (`corpus_numeric_base` :55-61), refused where it leaves int64."""
    if batch == 0 or length == 0 or step == 0:
        return 0
    var row = batch * length
    if row != 0 and (step > _WORD_MAX // row or step < -(_WORD_MAX // row)):
        raise Error("ValueError: token row position exceeds native indexing")
    return step * row


def _batches_call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var o = _options(call)
    var request = _request(slot)
    if query == TOK_Q_IDS:
        # ids(step_index) (`_batch_ids` :321-332): the row base int(step * batch * length), one gather
        lm_batch_dims(request)
        var base = 0
        if o.word(TOK_O_STEP_FLOAT, 0.0) != 0.0:
            var product = o.word(TOK_O_STEP, 0.0) * Float64(request.batch) * Float64(request.length)
            if product != product or product >= 9.2233720368547758e18 or product <= -9.2233720368547758e18:
                if product != product:
                    raise Error("ValueError: cannot convert float NaN to integer")
                raise Error("OverflowError: cannot convert float infinity to integer")
            base = Int(product)
        else:
            base = tok_step_base(Int(o.word(TOK_O_STEP, 0.0)), request.batch, request.length)
        var width = request.length + 1
        slot[].ids.resize(request.batch * width, Int32(0))
        _ = lm_batch_run(request, base, Int(slot[].ids.unsafe_ptr()), request.batch * width)
        slot[].steps.clear()
    elif query == TOK_Q_PREFETCH:
        # prefetch(start_step, steps, depth) (`_prefetch` :415-437, `_iterator_next` :440-461): every step's batch
        # gathered in order into one block; a refusal names its step
        var start = Int(o.word(TOK_O_START, 0.0))
        var steps = Int(o.word(TOK_O_STEPS, 0.0))
        var depth = Int(o.word(TOK_O_DEPTH, 2.0))
        if start < 0 or steps < 0 or depth < 1 or steps > _WORD_MAX - start:
            raise Error("ValueError: prefetch start_step/steps require nonnegative ints and depth a positive int")
        if request.batch < 0 or request.length < 1:
            if steps > 0:
                raise Error("ValueError: tokens_gather_rows: bad dims")
        var width = request.length + 1
        var cells = request.batch * width
        slot[].ids.resize(steps * cells, Int32(0))
        slot[].steps.clear()
        for k in range(steps):  # driver-loop: over the asked steps (one gather each, the iterator's order)
            var step = start + k
            try:
                _ = lm_batch_run(request, tok_step_base(step, request.batch, request.length),
                                 Int(slot[].ids.unsafe_ptr()) + k * cells * 4, cells)
            except error:
                raise Error(String(error) + " (prefetch step " + String(step) + ")")
            slot[].steps.append(Int64(step))
    elif query == TOK_Q_DESCRIBE:
        _describe(slot)
    elif query == TOK_Q_SCHEDULE:
        _schedule(slot, o)
    else:
        member_unsupported(tok_kind_name(slot[].kind), MEMBER_OP_TRANSFORM)


def _describe(slot: _SlotPtr) raises:
    """describe() (`_batch_describe` :464-475): path, sha256, manifest_sha256, tokens, train_range, corpus_sha256,
    vocabulary_sha256, n_vocab, schedule (JSON, Python's key order)."""
    var m = _manifest(slot, "token")
    var vocabulary = _vocabulary_node(m)
    var source = json_member(m.doc, m.root, "source")
    var out = List[UInt8]()
    out.append(UInt8(123))
    _jtext(out, True, "path", corpus_run_join(slot[].path_a, "tokens.i32"))
    _jtext(out, False, "sha256", slot[].sha)
    _jtext(out, False, "manifest_sha256", slot[].manifest_sha)
    _jint(out, False, "tokens", slot[].map_bytes // 4)
    _jkey(out, False, "train_range")
    _put(out, "[" + String(slot[].lo) + ", " + String(slot[].hi) + "]")
    _jnode(out, False, "corpus_sha256", m.doc, json_member(m.doc, source, "sha256") if source >= 0 else -1)
    _jnode(out, False, "vocabulary_sha256", m.doc, json_member(m.doc, vocabulary, "sha256"))
    _jnode(out, False, "n_vocab", m.doc, json_member(m.doc, vocabulary, "n_vocab"))
    _jtext(out, False, "schedule", String(_SCHEDULE_TEXT))
    out.append(UInt8(125))
    slot[].bytes = out^


def _extra_value(mut dst: List[UInt8], value: Float64):
    """A data_schedule extra value as JSON (tokenizer/tokenizer_schema.mojo): whole below 2**53 an integer, else Python's
    float repr."""
    if value == value and value > -9007199254740992.0 and value < 9007199254740992.0 and Float64(Int(value)) == value:
        _put(dst, String(Int(value)))
    else:
        _put(dst, schema_float_repr(value))


def _schedule(slot: _SlotPtr, o: _Words) raises:
    """data_schedule(**extra) (`_batch_schedule` :478-490): schema, schedule, tokens_sha256, corpus_sha256, batch,
    length, train_range, vocabulary {schema, sha256, n_vocab}, then Python's dict.update with `extra` (a key already
    there keeps its place, a new one is appended)."""
    var m = _manifest(slot, "token")
    var vocabulary = _vocabulary_node(m)
    var source = json_member(m.doc, m.root, "source")
    # the extra entries: [0] count, then per entry its key's byte count, its bytes and its value
    var keys = List[String]()
    var values = List[Float64]()
    var count = Int(o.word(TOK_O_EXTRA, 0.0))
    var w = TOK_O_EXTRA + 1
    for _ in range(count):  # small-loop(the caller's extra entries)
        var n = Int(o.word(w, 0.0))
        keys.append(o.text_at(w + 1, n))
        w += 1 + n
        values.append(o.word(w, 0.0))
        w += 1
    var used = List[Bool](length=len(keys), fill=False)
    var base: List[String] = ["schema", "schedule", "tokens_sha256", "corpus_sha256", "batch", "length", "train_range",
                              "vocabulary"]
    var out = List[UInt8]()
    out.append(UInt8(123))
    for b in range(len(base)):  # small-loop(the record's eight keys)
        var given = -1
        for k in range(len(keys)):  # small-loop(the caller's extra entries)
            if keys[k] == base[b]:
                given = k
        _jkey(out, b == 0, base[b])
        if given >= 0:
            used[given] = True
            _extra_value(out, values[given])
            continue
        if b == 0:
            json_escape_into(out, String(TOKENS_SCHEMA))
        elif b == 1:
            json_escape_into(out, String(SCHEDULE))
        elif b == 2:
            json_escape_into(out, slot[].sha)
        elif b == 3:
            var node = json_member(m.doc, source, "sha256") if source >= 0 else -1
            if node < 0:
                _put(out, String("null"))
            else:
                json_write(m.doc, node, out)
        elif b == 4 or b == 5:
            _put(out, String(slot[].batch if b == 4 else slot[].length))
        elif b == 6:
            _put(out, "[" + String(slot[].lo) + ", " + String(slot[].hi) + "]")
        else:
            out.append(UInt8(123))
            _jnode(out, True, "schema", m.doc, json_member(m.doc, vocabulary, "schema"))
            _jnode(out, False, "sha256", m.doc, json_member(m.doc, vocabulary, "sha256"))
            _jnode(out, False, "n_vocab", m.doc, json_member(m.doc, vocabulary, "n_vocab"))
            out.append(UInt8(125))
    for k in range(len(keys)):  # small-loop(the caller's extra entries not already in the record, in their order)
        if not used[k]:
            _jkey(out, False, keys[k])
            _extra_value(out, values[k])
    out.append(UInt8(125))
    slot[].bytes = out^


# ---------------------------------------------------------------- NEW


def _new(call: _CallPtr) raises:
    """NEW from the schema's words (module note)."""
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: an LM_TOKENIZER member takes its NEW words")
    var w = _Words(call[].params, call[].param_count)
    var kind = Int(w.word(TOK_W_KIND, -1.0))
    if kind == TOK_KIND_TOKENIZER:
        var form = Int(w.word(TOK_W_FORM, -1.0))
        if form == TOK_FORM_TOKENS:
            # BpeTokenizer.from_token_bytes(tokens) (lane lm1b; tokenizer/tokenizer_bytes_schema.mojo packed them)
            call[].state = _mint(tok_tokenizer_from_words(call[].params, call[].param_count))
            return
        var na = w.text_len(TOK_W_PATH_A)
        var nb = w.text_len(TOK_W_PATH_B)
        if form == TOK_FORM_NONE or na == 0:
            raise Error("ValueError: BpeTokenizer needs a vocabulary; mojolearn ships none. Use from_ranks_file, "
                + "from_files or from_token_bytes")
        var a = w.text_at(TOK_TOKENIZER_WORDS, na)
        if form == TOK_FORM_FILES:
            var b = w.text_at(TOK_TOKENIZER_WORDS + na, nb)
            call[].state = _mint(tok_tokenizer_from_files(a, b))
        else:
            call[].state = _mint(tok_tokenizer_from_ranks(a))
        return
    if kind == TOK_KIND_TRAINER:
        # the constructor's checks are the schema's (core/schema/lm_tokenizer.json: the door's `_trainer_init` words)
        var slot = TokSlot()
        slot.kind = TOK_KIND_TRAINER
        slot.vocab_size = Int(w.word(TOK_W_VOCAB_SIZE, 32000.0))
        slot.min_frequency = Int(w.word(TOK_W_MIN_FREQUENCY, 2.0))
        slot.backend = Int(w.word(TOK_W_BACKEND, 0.0))
        call[].state = _mint(slot^)
        return
    if kind == TOK_KIND_CORPUS:
        var na = w.text_len(TOK_W_CORPUS_DIR)
        var nb = w.text_len(TOK_W_CORPUS_VOCAB)
        var a = w.text_at(TOK_CORPUS_WORDS, na)
        var b = w.text_at(TOK_CORPUS_WORDS + na, nb)
        call[].state = _mint(tok_corpus_slot(a, b))
        return
    if kind == TOK_KIND_BATCHES:
        var na = w.text_len(TOK_W_BATCHES_DIR)
        var a = w.text_at(TOK_BATCHES_WORDS, na)
        call[].state = _mint(tok_batches_slot(a, Int(w.word(TOK_W_BATCHES_BATCH, 0.0)),
                                              Int(w.word(TOK_W_BATCHES_LENGTH, 0.0)), String(""), 0, String("")))
        return
    if kind == TOK_KIND_TRAINED:
        call[].state = _mint(tok_trained_from_words(call[].params, call[].param_count))
        return
    raise Error("member ABI: unknown LM_TOKENIZER member kind " + String(kind))


def tok_tokenizer_from_words(address: Int, count: Int) raises -> TokSlot:
    """BpeTokenizer.from_token_bytes(tokens) from its NEW words (lane lm1b; tokenizer/tokenizer_bytes_schema.mojo
    `tok_token_bytes_hook` packed them: words 2 / 3, the tails from word 4). Once per construction."""
    var w = _Words(address, count)
    var arena = List[UInt8]()
    var lengths = List[Int]()
    _ = _token_tails(w, TOK_TOKENIZER_WORDS, Int(w.word(TOK_W_TOKEN_COUNT, -1.0)), Int(w.word(TOK_W_TOKEN_BYTES, -1.0)),
                     arena, lengths)
    return tok_tokenizer_from_tokens(arena, lengths)


def tok_trained_from_words(address: Int, count: Int) raises -> TokSlot:
    """TrainedBpeVocabulary(tokens, merges, stats) from its NEW words (lane lm1b: `_trained_init` :1065-1073 through
    the BYTES value; tokenizer/tokenizer_bytes_schema.mojo `tok_trained_hook` checked and packed the three in the door's
    order). Once per construction."""
    var w = _Words(address, count)
    var n = Int(w.word(TOK_W_TRAINED_COUNT, -1.0))
    var m = Int(w.word(TOK_W_TRAINED_MERGES, -1.0))
    var stats_count = Int(w.word(TOK_W_TRAINED_STATS, -1.0))
    var vocab = TrainedVocabulary()
    var arena = List[UInt8]()
    var lengths = List[Int]()
    var at = _token_tails(w, TOK_TRAINED_WORDS, n, Int(w.word(TOK_W_TRAINED_BYTES, -1.0)), arena, lengths)
    vocab.arena = arena^
    vocab.length = lengths^
    if m < 0 or stats_count < 0 or at + 3 * m + member_words_byte_slots(stats_count) > w.count:
        raise Error("member ABI: an LM_TOKENIZER TrainedBpeVocabulary's words are short")
    var p = _F64P(unsafe_from_address=w.address)
    var news = List[Int64](capacity=m)
    vocab.merge_left.reserve(m)
    vocab.merge_right.reserve(m)
    for k in range(m):  # driver-loop: over the merges, once per construction
        vocab.merge_left.append(Int(p[at + 3 * k]))
        vocab.merge_right.append(Int(p[at + 3 * k + 1]))
        news.append(Int64(Int(p[at + 3 * k + 2])))
    at += 3 * m
    trained_vocab_settle(vocab, n, m)
    var slot = _trained_slot(vocab^, 0, 0)
    slot.merge_new = news^
    slot.stats = List[UInt8](length=stats_count, fill=UInt8(0))
    if stats_count > 0:
        unsafe_memcpy(dest=slot.stats.unsafe_ptr(), src=_U8P(unsafe_from_address=w.address + 8 * at),
                      count=stats_count)
    slot.stats_given = True
    return slot^


def _token_tails(w: _Words, first: Int, n: Int, total: Int, mut arena: List[UInt8], mut lengths: List[Int]) raises -> Int:
    """A token list packed by tokenizer/tokenizer_bytes_schema.mojo from word `first`: its `n` lengths (one word each),
    then its `total` bytes eight a word, into `lengths` and `arena` (one copy of the bytes); the word after them. Once
    per construction."""
    if n < 0 or total < 0 or first + n + member_words_byte_slots(total) > w.count:
        raise Error("member ABI: an LM_TOKENIZER call's token words are short")
    var p = _F64P(unsafe_from_address=w.address)
    lengths.reserve(n)
    var summed = 0
    for k in range(n):  # driver-loop: over vocabulary entries (their lengths, once per construction)
        var size = Int(p[first + k])
        lengths.append(size)
        summed += size
    if summed != total:
        raise Error("member ABI: an LM_TOKENIZER call's token lengths do not sum to its bytes")
    arena.resize(total, UInt8(0))
    if total > 0:
        unsafe_memcpy(dest=arena.unsafe_ptr(), src=_U8P(unsafe_from_address=w.address + 8 * (first + n)), count=total)
    return first + n + member_words_byte_slots(total)


def tok_real_params(address: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """THE REAL PARAMETERS of an adopted state (lane lm1b; tokenizer/corpus_entry.mojo `tok_state_mint`), what its
    get_params answers and a clone is made from, read from the slot at `address`: a BpeTokenizer its rank file (None
    when it was made from token bytes or the GPT-2 pair, as `from_token_bytes` / `from_files` construct it), a
    TrainedBpeVocabulary its tokens (BYTES), merges (ARRAY m x 3, exact) and stats (JSON text), a TokenizedCorpus its
    two paths, a TokenBatches its directory, batch and length. Once per state output; a vocabulary's lists are copied
    once (Python's object holds the same lists)."""
    var slot = _SlotPtr(unsafe_from_address=address)
    var kind = slot[].kind
    if kind == TOK_KIND_TOKENIZER:
        keys.append(String("ranks_file"))
        if slot[].form == TOK_FORM_RANKS:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, slot[].source.copy()))
        else:
            values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
    elif kind == TOK_KIND_TRAINED:
        ref v = slot[].trained
        var n = v.n_tokens()
        var items = List[String](capacity=n)
        var sizes = List[Int64](capacity=n)
        var base = Int(v.arena.unsafe_ptr())
        for id in range(n):  # driver-loop: over vocabulary entries, once per adopted vocabulary
            items.append(String(StringSlice(unsafe_from_utf8=Span(unsafe_ptr=_U8P(unsafe_from_address=base + v.offset[id]),
                                                                  length=v.length[id]))))
            sizes.append(Int64(v.length[id]))
        var tokens = SchemaValue(SCHEMA_VALUE_BYTES, Float64(n), Int64(n), String(""))
        tokens.texts = items^
        tokens.exact = sizes^
        keys.append(String("tokens"))
        values.append(tokens^)
        _trained_tables(slot)  # the merges with their new ids (given or 256 + k)
        var numbers = List[Float64](capacity=len(slot[].merges))
        for k in range(len(slot[].merges)):  # driver-loop: over the merges' words, once per adopted vocabulary
            numbers.append(Float64(slot[].merges[k]))
        var merges = SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, 3, List[String]())
        merges.exact = slot[].merges.copy()
        keys.append(String("merges"))
        values.append(merges^)
        _trained_stats(slot)
        var stats = slot[].text_b.copy()
        if len(stats) > 0:
            _ = stats.pop()  # the TEXT block's NUL
        keys.append(String("stats"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(StringSlice(unsafe_from_utf8=Span(stats)))))
        _ = len(stats)
    elif kind == TOK_KIND_CORPUS:
        keys.append(String("tokens_dir"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, slot[].path_a.copy()))
        keys.append(String("vocabulary_path"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, slot[].path_b.copy()))
    elif kind == TOK_KIND_BATCHES:
        keys.append(String("tokens_dir"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, slot[].path_a.copy()))
        keys.append(String("batch"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(slot[].batch), Int64(slot[].batch), String("")))
        keys.append(String("length"))
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(slot[].length), Int64(slot[].length), String("")))


def tok_member_pending(var slot: TokSlot) raises -> Int:
    """A slot the functions made (tokenizer/corpus_entry.mojo: tokenizer_for's BpeTokenizer of a trained vocabulary)
    kept pending in this store until `tok_state_mint` adopts it: its member handle. Once per function call."""
    return _mint_pending(slot^)


def tok_member_drop(handle: Int):
    """A pending slot that was never adopted (its adoption refused): released. Refusal path only."""
    try:
        _ = _lookup(handle, True)
    except:
        pass


# ---------------------------------------------------------------- EXPORT


def _text_view(mut buffer: List[UInt8]) -> MemberMatrix:
    return MemberMatrix(Int(buffer.unsafe_ptr()), 1 if len(buffer) > 0 else 0, len(buffer), MEMBER_U8)


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block (module note); the slot owns the words until this state's next call or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= TOK_BLOCK_COUNT:
            raise Error("member ABI: an LM_TOKENIZER member has " + String(TOK_BLOCK_COUNT) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == TOK_BLOCK_COUNT - 1 else MEMBER_BLOCK_FAMILY + block
    var kind = slot[].kind
    if block == TOK_B_IDS:
        call[].dst = MemberMatrix(Int(slot[].ids.unsafe_ptr()), 1, len(slot[].ids), MEMBER_I32)
    elif block == TOK_B_COUNTS:
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I64)
    elif block == TOK_B_BYTES or block == TOK_B_RESULT_JSON:
        call[].dst = _text_view(slot[].bytes)
    elif block == TOK_B_LENGTHS:
        call[].dst = MemberMatrix(Int(slot[].lengths.unsafe_ptr()), 1, len(slot[].lengths), MEMBER_I64)
    elif block == TOK_B_STATE:
        call[].dst = MemberMatrix(Int(slot[].state_out.unsafe_ptr()), 1, 2, MEMBER_I64)
    elif block == TOK_B_TEXT_A:
        var text = slot[].source.copy() if kind == TOK_KIND_TOKENIZER else slot[].path_a.copy()
        _text_bytes(slot[].text_a, text, True)
        call[].dst = _text_view(slot[].text_a)
    elif block == TOK_B_TEXT_B:
        if kind == TOK_KIND_CORPUS:
            _text_bytes(slot[].text_b, slot[].path_b, True)
        elif kind == TOK_KIND_BATCHES:
            _text_bytes(slot[].text_b, slot[].manifest_sha, True)
        elif kind == TOK_KIND_TRAINED:
            _text_bytes(slot[].text_b, _trained_tie_break(slot), True)  # tie_break (lane lm1b)
        else:
            raise Error("member ABI: a " + tok_kind_name(kind) + " member has no block " + String(block))
        call[].dst = _text_view(slot[].text_b)
    elif block == TOK_B_JSON:
        if kind == TOK_KIND_TOKENIZER:
            slot[].json = bpe_identity_json(slot[].sha, slot[].n_ranks)
            slot[].json.append(UInt8(0))
        elif kind == TOK_KIND_TRAINED:
            _trained_identity(slot)
        elif kind == TOK_KIND_CORPUS or kind == TOK_KIND_BATCHES:
            var m = _manifest(slot, "corpus")
            slot[].json.clear()
            json_write(m.doc, _vocabulary_node(m), slot[].json)
            slot[].json.append(UInt8(0))
        else:
            raise Error("member ABI: a " + tok_kind_name(kind) + " member has no block " + String(block))
        call[].dst = _text_view(slot[].json)
    elif block == TOK_B_STATS:
        _trained_stats(slot)
        call[].dst = _text_view(slot[].text_b)
    elif block == TOK_B_TOKENS:
        _trained_tables(slot)
        call[].dst = MemberMatrix(Int(slot[].tokens.unsafe_ptr()), 1 if len(slot[].tokens) > 0 else 0,
                                  len(slot[].tokens), MEMBER_U8)
    elif block == TOK_B_TOKEN_LENGTHS:
        _trained_tables(slot)
        call[].dst = MemberMatrix(Int(slot[].token_lengths.unsafe_ptr()), 1, len(slot[].token_lengths), MEMBER_I64)
    elif block == TOK_B_MERGES:
        _trained_tables(slot)
        call[].dst = MemberMatrix(Int(slot[].merges.unsafe_ptr()), len(slot[].merges) // 3, 3, MEMBER_I64)
    elif block == TOK_B_MANIFEST:
        slot[].json = slot[].manifest.copy()
        slot[].json.append(UInt8(0))
        call[].dst = _text_view(slot[].json)
    elif block == TOK_B_SHA and kind == TOK_KIND_CORPUS:
        # rt4r2-rest (2026-12-08): TokenizedCorpus `_content_sha256`, the token file's SHA-256 its manifest pins (no
        # read of tokens.i32: every answer that reads the file, batches(), refuses a file whose bytes differ from this
        # digest, `tok_batches_slot` / tokens_manifest_payload, so the pinned digest decides the content answered from)
        var pinned = tokens_manifest_sha(_manifest(slot, "corpus"))
        if pinned.byte_length() == 0:
            raise Error("AttributeError: this TokenizedCorpus manifest pins no token digest")
        _text_bytes(slot[].text_a, pinned, True)
        call[].dst = _text_view(slot[].text_a)
    elif block == TOK_B_SHA:
        _text_bytes(slot[].text_a, slot[].sha, True)
        call[].dst = _text_view(slot[].text_a)
    elif block == TOK_B_IDS_ALL:
        call[].dst = MemberMatrix(slot[].map_address, 1 if slot[].map_bytes > 0 else 0, slot[].map_bytes // 4,
                                  MEMBER_I32)
    elif block == TOK_B_BATCH:
        var width = slot[].length + 1
        var rows = len(slot[].ids) // width if width > 0 else 0
        call[].dst = MemberMatrix(Int(slot[].ids.unsafe_ptr()), rows, width, MEMBER_I32)
    elif block == TOK_B_STEPS:
        call[].dst = MemberMatrix(Int(slot[].steps.unsafe_ptr()), 1, len(slot[].steps), MEMBER_I64)
    elif block == TOK_B_TIES:
        if kind != TOK_KIND_TRAINED:
            raise Error("member ABI: a " + tok_kind_name(kind) + " member has no block " + String(block))
        slot[].ties[0] = Int64(_trained_ties(slot))
        call[].dst = MemberMatrix(Int(slot[].ties.unsafe_ptr()), 1, 1, MEMBER_I64)
    elif block == MEMBER_BLOCK_SCALARS:
        _scalars(slot)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    else:
        raise Error("member ABI: an LM_TOKENIZER member has no block " + String(block))
    call[].block = block
    call[].out_cols = TOK_BLOCK_COUNT


def _scalars(slot: _SlotPtr) raises:
    """MEMBER_BLOCK_SCALARS per kind (module note)."""
    for k in range(len(slot[].scalars)):  # small-loop(six words)
        slot[].scalars[k] = 0.0
    var kind = slot[].kind
    if kind == TOK_KIND_TOKENIZER:
        slot[].scalars[0] = Float64(slot[].n_ranks + 1)
        slot[].scalars[1] = Float64(slot[].n_ranks)
    elif kind == TOK_KIND_TRAINER:
        slot[].scalars[0] = Float64(slot[].vocab_size)
        slot[].scalars[1] = Float64(slot[].min_frequency)
        slot[].scalars[2] = Float64(slot[].backend)
    elif kind == TOK_KIND_TRAINED:
        slot[].scalars[0] = Float64(slot[].trained.n_tokens())
        slot[].scalars[1] = Float64(slot[].trained.n_ties_broken)
        slot[].scalars[2] = Float64(slot[].trained.n_merges())
    elif kind == TOK_KIND_CORPUS:
        var m = _manifest(slot, "corpus")
        slot[].scalars[0] = Float64(_n_vocab(m))
        var tokens = json_member(m.doc, m.root, "tokens")
        slot[].scalars[1] = Float64(json_number_int(m.doc, tokens)) if tokens >= 0 else 0.0
    else:
        slot[].scalars[0] = Float64(slot[].batch)
        slot[].scalars[1] = Float64(slot[].length)
        slot[].scalars[2] = Float64(slot[].lo)
        slot[].scalars[3] = Float64(slot[].hi)
        slot[].scalars[4] = Float64(slot[].modulus)
        slot[].scalars[5] = Float64(_n_vocab(_manifest(slot, "token")))


# ---------------------------------------------------------------- the entry


def _tok_member(operation: Int, address: Int) raises -> Int:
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
        raise Error("NotImplementedError: mojolearn core: an LM_TOKENIZER member's outputs are data-sized: call the "
            + "method with mojolearn_member_call_named and read its RESULT")
    var slot = _SlotPtr(unsafe_from_address=_lookup(call[].state, False))
    var kind = slot[].kind
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(tok_kind_name(kind), operation)
    var query = call[].block
    if kind == TOK_KIND_TOKENIZER:
        if query >= TOK_Q_ENCODE_BYTES and query <= TOK_Q_ENCODE_BATCH:
            _encode(slot, call, query)
        elif query >= TOK_Q_DECODE_BYTES and query <= TOK_Q_DECODE_BATCH:
            _decode(slot, call, query)
        else:
            member_unsupported(tok_kind_name(kind), operation)
    elif kind == TOK_KIND_TRAINER:
        if query != TOK_Q_TRAIN:
            member_unsupported(tok_kind_name(kind), operation)
        _train(slot, call)
    elif kind == TOK_KIND_TRAINED:
        _trained_call(slot, call, query)
    elif kind == TOK_KIND_CORPUS:
        _corpus_call(slot, call, query)
    else:
        _batches_call(slot, call, query)
    return 0


def tok_classed(error: Error) -> Error:
    """A refusal named by its Python class (the C library's rule: a refusal of the core names its exception class
    first). The bodies' own words without one (`parse_rank_table`'s "<path>: line ..." refusals, which the Python
    door's ladder raised as ValueError) gain "ValueError: ". Refusal path only."""
    var text = String(error)
    var classes: List[String] = ["ValueError:", "TypeError:", "FileNotFoundError:", "PermissionError:", "OSError:",
        "RuntimeError:", "KeyError:", "UnicodeDecodeError:", "NotFittedError:", "OverflowError:",
        "NotImplementedError:", "AttributeError:", "member ABI:"]
    for k in range(len(classes)):  # small-loop(thirteen class words, refusal path only)
        if text.startswith(classes[k]):
            return Error(text)
    return Error("ValueError: " + text)


def tok_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LM_TOKENIZER family (schema `MEMBER_ABI`)."""
    try:
        var word = _tok_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock word, the corpus settings (tokenizer/lm_corpus_files_run.mojo) are read-only after their
            # first creation, a tokenizer's tables are its state's own; no other state is reached. So its C calls take
            # no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(tok_classed(error), context, sink)
        return 1

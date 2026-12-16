# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LM_TOKENIZER STATE AS A VALUE (lane w58-finish, 2026-12-13): the slot struct `TokSlot`, its kind and form
words, its store and family number, the slot lookup `tok_member_slot` and a TokenBatches slot's gather request
(`_request`), moved word for word out of tokenizer/tokenizer_member.mojo, which imports all of them back (every
importer of that module finds them where it did; the module note there describes the family, its kinds and its
ADOPTION).

Why a leaf. A module that READS a TokenBatches state another call made
(training/cross_vendor_trainer_member.mojo `train_step_from`: the slot's lookup and its request, once per step, then
the gather tokenizer/lm_batch_run.mojo) needs the state's layout and its store, and none of the member's methods:
not the encoders, the GPU tokenizer entries, the trainer's texts or the manifests. It imports the store
(core/member_store.mojo), the request type (tokenizer/lm_batch_run.mojo) and the trained table's type
(tokenizer/train/bpe_train.mojo, which the gather's own import chain already compiles).

DIRECT CALLS, as before: `tok_member_slot` is the same store lookup under the store's lock and `_request` the same
five statements; a caller that made them per step makes the same two calls per step. No seam, no table, no entry.

ONE STORE. The store is declared here once (`_STORE`); the member takes it from here, so there is one declaration of
the process slot `MojolearnLmTokenizerStoreV2` in the tree, with the same name, version and slot layout as before.
"""
from core.member_store import MemberStore
from tokenizer.lm_batch_run import LmBatchRequest
from tokenizer.train.bpe_train import TrainedVocabulary

# ---- kinds (NEW word 0; core/schema/lm_tokenizer.json "kind")
comptime TOK_KIND_TOKENIZER = 0
comptime TOK_KIND_TRAINER = 1
comptime TOK_KIND_TRAINED = 2
comptime TOK_KIND_CORPUS = 3
comptime TOK_KIND_BATCHES = 4

# ---- how a BpeTokenizer was made (NEW word TOK_W_FORM of tokenizer/tokenizer_member.mojo; the slot's `form`)
comptime TOK_FORM_NONE = -1
comptime TOK_FORM_RANKS = 0
comptime TOK_FORM_TOKENS = 1    # lane lm1b: from_token_bytes (and a trained vocabulary's tokenizer): token bytes
comptime TOK_FORM_FILES = 2

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


# ---------------------------------------------------------------- the state store


struct TokSlot(Copyable, Movable, Defaultable):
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


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as TokStore /
# _slot_address / _mint / _lookup and the store half of _release_slot (same lock, same handle words, same refusals,
# same family word).
# THE ADOPTION's pending / kind test and its write stay under the store's lock through `hold` (one slot fetch, one
# lock, as before). V2 / 2: the slot moved (generation / live from the slot to the store's cell; the store became
# MemberStoreTable[TokSlot]).
comptime _STORE = MemberStore[TokSlot, "MojolearnLmTokenizerStoreV2", 2, "LM_TOKENIZER", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[TokSlot, MutUntrackedOrigin]
comptime TokSlotPtr = MutPointer[TokSlot, MutUntrackedOrigin]
#: the family's number (docs/plans/C_LIBRARY_NN_SURFACE.md section 8; core/member_families.mojo
#: MEMBER_FAMILY_LM_TOKENIZER, which the wiring lane adds with this number: numbers are never reused)
comptime TOK_FAMILY = 70


def tok_member_slot(handle: Int) raises -> Int:
    """The slot address of a live member handle of this store, for tokenizer/corpus_entry.mojo (the functions read a
    BpeTokenizer / TrainedBpeVocabulary state they are given). Once per function call."""
    return _STORE.lookup(handle)


def _request(slot: _SlotPtr) -> LmBatchRequest:
    var request = LmBatchRequest(slot[].batch, slot[].length, slot[].lo, slot[].modulus)
    request.source = slot[].map_address
    request.source_count = slot[].map_bytes // 4
    return request^

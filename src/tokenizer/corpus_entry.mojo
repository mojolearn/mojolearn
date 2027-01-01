# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF `lm_corpus.prepare`, `lm_corpus.require_vocabulary` AND `lm_corpus.tokenizer_for` (lane LM1,
pass 3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.5), and THE ADOPTION of the LM_TOKENIZER family's state
outputs (`tok_state_mint`). The Python door's sequences (bindings/lm_corpus_public_native_door.mojo `_prepare`
:154-214, `_require_vocabulary` :526-534, `tokenizer_for` :650-653, `_expected_vocabulary` :493-523) and the tokenizer
door's vocabulary forms (bindings/tokenizer_public_native_door.mojo `tokenizer_bpe_for` :1948-1964,
`tokenizer_bpe_export` :1967-1986) moved into core over the bodies they already call: core/lm_corpus_prepare_run.mojo
`corpus_prepare_run` (files, hashing, BPE training and the whole-corpus encode, no Python), and
tokenizer/tokenizer_member.mojo's loaders. ONE BODY: nothing here computes on the corpus.

THE ENTRY (`lm_corpus_entry_v1`, table LM_CORPUS_ABI, layout "descriptor": 4 addresses, 12 ints, 0 floats; the schema
core/schema/functions/lm_corpus.json packs the same places):
  a: 0 corpus / model text (UTF-8), 1 cache_dir text (0: None), 2 the vocabulary text (a path, or the pair's first),
     3 the pair's second text (vocab.bpe; 0: not a pair)
  q: 0 a[0]'s byte count, 1 a[1]'s (-1 None), 2 the model's state handle (0: none), 3 a[2]'s, 4 a[3]'s (-1 not a pair), 5 the vocabulary / tokenizer
     state handle (0: none), 6 vocab_size, 7 min_frequency, 8 vocab_sample_bytes, 9 document_bytes, 10 batch_documents,
     11 1 when progress was given (refused)
  operation 0 prepare            -> the result word: a NEW TokenizedCorpus state handle (the caller frees it)
  operation 1 require_vocabulary -> the result word: the tokenizer's handle, as given (the caller's own)
  operation 2 tokenizer_for      -> the result word: the tokenizer's handle (a BpeTokenizer given: the same handle;
                                    any other vocabulary: a NEW state the caller frees)
`model` (require_vocabulary, tokenizer_for) is the record Python takes as a dict (a checkpoint state, a data schedule,
a tokens manifest), as its JSON text: what data_schedule / describe / the manifest attribute answer on the C path; or
(lane lm1b) a STATE, whose stored data_schedule Python reads: a byte-LM trainer's (`_stored_schedule`).

DEVICES: prepare runs on this library's column (the GPU column through the GPU tokenizer image's corpus bodies,
tokenizer/gpu/corpus_gpu.mojo, what `device='gpu'` runs in Python: the same vocabulary and ids); the other two read
records only.

MODULE STATE: none (the states are the member store's, tokenizer/tokenizer_member.mojo). Cost: once per call; the
corpus work is `corpus_prepare_run`'s (parallel inside the tokenizer bodies, as in Python). The TokenizedCorpus made
here keeps the manifest prepare read (no second read; lane lm1b) and, for a cached corpus, the token file's digest it
checked once, which batches() takes instead of hashing the file again (Python's N174).
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_word, entry_ref_unresolved
from core.abi.abi_core import MemberCall, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.member_host_make import member_host_adopt
from core.member_state_table import member_state_find, member_state_mint
from core.member_families import MEMBER_FAMILY_LM_BYTE
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, MEMBER_ROUTE_MODE_DEFAULT,
)
from core.member_route_resolve import member_route
from core.device_route import DEVICE_INSTALL
from core.native_json_value import JsonDoc, json_parse
from tokenizer.lm_corpus_files_run import corpus_env_lm_cache, corpus_run_expand, corpus_run_normalize, corpus_run_resolve
from tokenizer.lm_corpus_prepare_run import CorpusPrepareRequest, corpus_prepare_run
from tokenizer.tokenizer_gpu_entry_table import TOK_GPU_OP_COUNT
from tokenizer.gpu.corpus_gpu import corpus_gpu_entry_dispatch
from tokenizer.impl.vocab_build import ranks_text
from tokenizer.impl.tokenizer_host_shell_impl import BpeHandle
from tokenizer.train.emit import render_ranks
from tokenizer.tokenizer_member import (
    TOK_FAMILY, TOK_KIND_TOKENIZER, TOK_KIND_TRAINED, TOK_KIND_CORPUS, TOK_KIND_BATCHES, TokSlot, TokSlotPtr,
    tok_member_slot, tok_member_pending, tok_member_drop, tok_member_adopt, tok_real_params, tok_tokenizer_from_ranks,
    tok_tokenizer_from_files, tok_tokenizer_from_trained, tok_expected_vocabulary, tok_require_vocabulary,
    tok_kind_name, tok_classed, tok_corpus_prepared,
)

comptime LM_CORPUS_ABI = "mojolearn.lm_corpus.functions.v1"
comptime LM_CORPUS_OPERATIONS = "0 prepare -;1 require_vocabulary -;2 tokenizer_for -"
comptime LM_CORPUS_OPERATION_COUNT = 3
comptime LM_CORPUS_ADDRESSES = 4
comptime LM_CORPUS_INTS = 12
comptime LM_CORPUS_FLOATS = 0
comptime LM_CORPUS_PREPARE = 0
comptime LM_CORPUS_REQUIRE = 1
comptime LM_CORPUS_TOKENIZER_FOR = 2

comptime _VOCAB_TEXT = ("TypeError: vocabulary must be a rank file path, an (encoder_json, vocab_bpe) pair, a "
    + "BpeTokenizer or a TrainedBpeVocabulary")


# ---------------------------------------------------------------- ADOPTION (tokenizer/tokenizer_member.mojo module note)


# lane lm1b: `_mint_named` (prepare's corpus made by name, re-reading the manifest prepare had just read, and the
# adoption by name) is gone: both are `tok_state_mint` now. Code recoverable at d6a9a01ba5.


def tok_state_mint(kind: Int, member_handle: Int) raises -> Int:
    """THE ADOPTION of a pending slot of this family (a state output: a method's [kind, member handle] block, a
    function's new state; core/member_state_ops.mojo `member_state_output_mint` calls this for family 70): the slot
    taken out of pending (`tok_member_adopt`, once), adopted as every family's member-made state is
    (core/member_host_door.mojo `member_host_adopt`: no NEW, the estimator's record, this library's route for the kind
    resolved once here), its record given the state's REAL parameters (`tok_real_params`; lane lm1b: the adoption
    token a construction by name carried here before is gone, so get_params and a clone never see it), then minted into
    the C state table: its handle. A refused adoption releases the pending slot. Once per state output."""
    if kind < TOK_KIND_TOKENIZER or kind > TOK_KIND_BATCHES:
        tok_member_drop(member_handle)
        raise Error("RuntimeError: mojolearn core: an LM_TOKENIZER state output of kind " + String(kind))
    # a handle that names no pending slot of this kind is refused here and left alone (it is not this output's)
    var address = tok_member_adopt(member_handle, kind)
    try:
        var index = schema_find(tok_kind_name(kind))
        if index < 0:
            raise Error("RuntimeError: mojolearn core: no estimator named '" + tok_kind_name(kind)
                + "' in this library's schema")
        var keys = List[String]()
        var values = List[SchemaValue]()
        tok_real_params(address, keys, values)
        var plan = member_route(TOK_FAMILY, kind, DEVICE_INSTALL, MEMBER_ROUTE_MODE_DEFAULT, -1)
        var made = member_host_adopt(index, plan^, member_handle)
        swap(made.record.keys, keys)  # swapped in, never a nested field moved out (AGENTS.md part 6)
        swap(made.record.values, values)
        var record = MemberSchemaRecord()
        swap(record, made.record)
        return member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        tok_member_drop(member_handle)  # a state member_host_adopt already freed is refused there and left alone
        raise error^


# ---------------------------------------------------------------- the descriptor's words


def _text(address: Int, count: Int) raises -> String:
    """`count` UTF-8 bytes at `address` (a lent text), copied once."""
    if count <= 0 or address == 0:
        return String("")
    var raw = List[UInt8](capacity=count)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(count):  # small-loop(the bytes of one text argument, once per call)
        raw.append(src[unsafe_offset=i])
    var text = String(StringSlice(unsafe_from_utf8=Span(raw)))
    _ = len(raw)
    return text^


def _slot_of(handle: Int) raises -> TokSlotPtr:
    """The member slot of a C state handle of this family; any other state is refused in the vocabulary's words."""
    var entry = member_state_find(handle)
    if entry[].family != TOK_FAMILY:
        raise Error(_VOCAB_TEXT)
    return TokSlotPtr(unsafe_from_address=tok_member_slot(entry[].state))


@fieldwise_init
struct _Vocabulary(Movable):
    """A vocabulary argument (prepare's `vocab`, tokenizer_for's `vocabulary`): its form (0 none, 1 a path, 2 a pair,
    3 a state handle) and its words."""
    var form: Int
    var first: String
    var second: String
    var handle: Int


def _vocabulary(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int64, MutUntrackedOrigin]) raises -> _Vocabulary:
    if Int(p[unsafe_offset=5]) != 0:
        return _Vocabulary(3, String(""), String(""), Int(p[unsafe_offset=5]))
    if a[unsafe_offset=2] == 0:
        return _Vocabulary(0, String(""), String(""), 0)
    var first = _text(a[unsafe_offset=2], Int(p[unsafe_offset=3]))
    if Int(p[unsafe_offset=4]) >= 0 and a[unsafe_offset=3] != 0:
        return _Vocabulary(2, first^, _text(a[unsafe_offset=3], Int(p[unsafe_offset=4])), 0)
    return _Vocabulary(1, first^, String(""), 0)


def _tokenizer_for(v: _Vocabulary, mut made: Bool) raises -> Int:
    """`tokenizer_bpe_for` (bindings/tokenizer_public_native_door.mojo:1948-1964): a BpeTokenizer state as it is
    (`made` False); a TrainedBpeVocabulary's tokens, a pair of files or a rank file as a NEW pending BpeTokenizer
    (`made` True), its MEMBER handle; refused otherwise. Python loads these on the host (DEVICE_INSTALL); here on this
    library's column (the same ids)."""
    made = False
    if v.form == 3:
        var slot = _slot_of(v.handle)
        if slot[].kind == TOK_KIND_TOKENIZER:
            return v.handle
        if slot[].kind == TOK_KIND_TRAINED:
            made = True
            return tok_member_pending(tok_tokenizer_from_trained(slot[].trained))
        raise Error(_VOCAB_TEXT)
    if v.form == 2:
        made = True
        return tok_member_pending(tok_tokenizer_from_files(v.first, v.second))
    if v.form == 1:
        made = True
        return tok_member_pending(tok_tokenizer_from_ranks(v.first))
    raise Error("TypeError: expected str, bytes or os.PathLike object, not NoneType")


def _identity(handle: Int, made: Bool, mut sha: String) raises -> Int:
    """The tokenizer's identity (`tokenizer_bpe_identity` :1925-1933): its digest into `sha`, its n_vocab. `made`: the
    handle is this store's member handle of a pending tokenizer, else a C state handle."""
    var slot: TokSlotPtr
    if made:
        slot = TokSlotPtr(unsafe_from_address=tok_member_slot(handle))
    else:
        var entry = member_state_find(handle)
        if entry[].family != TOK_FAMILY:
            raise Error("TypeError: tokenizer requires its connected class; Python subclass protocols are unsupported")
        slot = TokSlotPtr(unsafe_from_address=tok_member_slot(entry[].state))
    if slot[].kind != TOK_KIND_TOKENIZER:
        raise Error("TypeError: tokenizer requires its connected class; Python subclass protocols are unsupported")
    sha = slot[].sha.copy()
    return slot[].n_ranks + 1


def _stored_schedule(handle: Int) raises -> String:
    """A `model` given as a STATE (lane lm1b, after lane LM2): Python's `_expected_vocabulary` reads a trainer's STORED
    data_schedule (never a getter: bindings/lm_corpus_public_native_door.mojo :493-511). A byte-LM trainer's state
    (family LM_BYTE, kind 0: LanguageModelTrainer) answers it through its own export
    block, the data_schedule attribute (training/byte_lm_member.mojo LM_B_SCHEDULE, FAMILY+16: its canonical JSON,
    NUL-ended), read once; any other state stores none, which Python reads as None ("" here: no identity). Once per
    call."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_LM_BYTE or entry[].record.kind != 0:
        return String("")
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = MEMBER_BLOCK_FAMILY + 16
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    var view = call.dst
    var n = view.rows * view.cols if view.given() else 0
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data)
    var end = 0
    while end < n and Int(src[unsafe_offset=end]) != 0:  # small-loop(the schedule's JSON bytes, up to its NUL)
        end += 1
    return _text(view.data, end)


def _require(model: String, have_model: Bool, handle: Int, made: Bool) raises:
    """`_require_vocabulary` (:526-534): the record's expected identity first (a record without one is refused before
    the tokenizer is read, as Python's order is; lane lm1b: the tokenizer was read first), then the tokenizer's."""
    if not have_model:
        raise Error("TypeError: vocabulary checks require a stored data_schedule or an explicit checkpoint/schedule "
            + "dictionary")
    var doc = JsonDoc()
    var expected = -1
    if model.byte_length() > 0:
        var raw = List[UInt8](capacity=model.byte_length())
        var view = model.as_bytes()
        for i in range(len(view)):  # small-loop(the record's JSON bytes, once per call)
            raw.append(view[i])
        var root = json_parse(doc, raw)
        expected = tok_expected_vocabulary(doc, root)
    if expected < 0:
        tok_require_vocabulary(doc, expected, String(""), 0)  # refuses: the model carries no vocabulary identity
    var sha = String("")
    var n_vocab = _identity(handle, made, sha)
    tok_require_vocabulary(doc, expected, sha, n_vocab)


# ---------------------------------------------------------------- prepare


def _corpus_gpu_entry(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The GPU column's corpus entry (tokenizer/gpu/corpus_gpu.mojo `corpus_gpu_entry_dispatch`, the body of the GPU
    tokenizer image's entry), compiled into this library: what `prepare(device='gpu')` reaches in Python."""
    return corpus_gpu_entry_dispatch(operation, aa, na, pp, np, ff, nf, result, context, sink)


def _export(v: _Vocabulary, mut request: CorpusPrepareRequest) raises:
    """`tokenizer_bpe_export` (:1967-1986): the caller's vocabulary as its canonical rank text, rank count and source."""
    if v.form == 3:
        var slot = _slot_of(v.handle)
        if slot[].kind == TOK_KIND_TRAINED:
            var text = render_ranks(slot[].trained)
            request.user = True
            request.user_ranks = text^
            request.user_count = slot[].trained.n_tokens()
            request.user_source = String("TrainedBpeVocabulary")
            return
    var made = False
    var handle = _tokenizer_for(v, made)
    try:
        var slot = TokSlotPtr(unsafe_from_address=tok_member_slot(handle)) if made else _slot_of(handle)
        if slot[].bpe == 0:
            raise Error("ValueError: tokenizer handle is not loaded")
        request.user = True
        request.user_ranks = _ranks_of(slot)
        request.user_count = slot[].n_ranks
        request.user_source = slot[].source.copy()
    finally:
        if made:
            tok_member_drop(handle)


def _ranks_of(slot: TokSlotPtr) raises -> String:
    """The canonical rank text of a loaded tokenizer slot (`ranks_text` of its table)."""
    var handle = MutPointer[BpeHandle, MutUntrackedOrigin](unsafe_from_address=slot[].bpe)
    if not handle[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    return ranks_text(handle[].tok.value().ranks)


def _prepare(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int64, MutUntrackedOrigin]) raises -> Int:
    """`_prepare` (:154-214), in its order after the schema's checks (device, the five sizes, progress): vocab
    'bytes' refused, the cache directory, the corpus path (expanded, normalised, resolved), the caller's vocabulary
    exported, the preparation run, a TokenizedCorpus of what it found or made."""
    if Int(p[unsafe_offset=11]) != 0:
        raise Error("NotImplementedError: corpus preparation cannot invoke Python progress callbacks; inspect the "
            + "returned manifest's native timing and document counters")
    var v = _vocabulary(a, p)
    if v.form == 1 and v.first == "bytes":
        raise Error("ValueError: mojolearn: byte training has no vocabulary to prepare; use the byte schedule instead "
            + "of lm_corpus.prepare")
    var cache = String("")
    if Int(p[unsafe_offset=1]) < 0 or a[unsafe_offset=1] == 0:
        var configured = corpus_env_lm_cache()
        cache = corpus_run_normalize(corpus_run_expand(configured if configured != "" else String("~/.cache/mojolearn/lm")))
    else:
        cache = corpus_run_normalize(corpus_run_expand(_text(a[unsafe_offset=1], Int(p[unsafe_offset=1]))))
    var corpus = corpus_run_resolve(corpus_run_normalize(corpus_run_expand(_text(a[unsafe_offset=0], Int(p[unsafe_offset=0])))))
    var request = CorpusPrepareRequest(corpus, cache, Int(p[unsafe_offset=6]), Int(p[unsafe_offset=7]), Int(p[unsafe_offset=8]), Int(p[unsafe_offset=9]))
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        request.gpu = True
        request.gpu_entry = EntryRef(_corpus_gpu_entry, entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR,
                                                                       TOK_GPU_OP_COUNT))
    if v.form != 0:
        _export(v, request)
    var prepared = corpus_prepare_run(request)
    # lane lm1b: the corpus from what prepare read (no second manifest read), a CACHED one's token file hashed once
    # here and the verdict carried to batches() (Python's N174: the C path hashed it again at batches()); adopted as
    # every state output is, with its real parameters
    var made = tok_corpus_prepared(prepared.tokens_dir, prepared.ranks, prepared.manifest.raw, prepared.cached)
    return tok_state_mint(TOK_KIND_CORPUS, tok_member_pending(made^))


# ---------------------------------------------------------------- the entry


def _run(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int) raises -> Int:
    if na != LM_CORPUS_ADDRESSES or np != LM_CORPUS_INTS or nf != LM_CORPUS_FLOATS or aa == 0 or pp == 0:
        raise Error("RuntimeError: lm_corpus entry ABI: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pp)
    if operation == LM_CORPUS_PREPARE:
        return _prepare(a, p)
    var model = _text(a[unsafe_offset=0], Int(p[unsafe_offset=0]))
    var have_model = a[unsafe_offset=0] != 0 and Int(p[unsafe_offset=0]) > 0
    if not have_model and Int(p[unsafe_offset=2]) != 0:
        # a model given as a STATE (lane lm1b): a byte-LM trainer's stored data_schedule (`_stored_schedule`); a state
        # that stores none has no identity, as Python's None
        model = _stored_schedule(Int(p[unsafe_offset=2]))
        have_model = True
    if operation == LM_CORPUS_REQUIRE:
        var handle = Int(p[unsafe_offset=5])
        if handle == 0:
            raise Error("TypeError: tokenizer requires its connected class; Python subclass protocols are unsupported")
        _require(model, have_model, handle, False)
        return handle
    if operation == LM_CORPUS_TOKENIZER_FOR:
        var v = _vocabulary(a, p)
        var made = False
        var handle = _tokenizer_for(v, made)
        try:
            _require(model, have_model, handle, made)
        except error:
            if made:
                tok_member_drop(handle)
            raise error^
        if not made:
            return handle
        return tok_state_mint(TOK_KIND_TOKENIZER, handle)
    raise Error("RuntimeError: lm_corpus entry: unknown operation " + String(operation))


def lm_corpus_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The lm_corpus entry (LM_CORPUS_ABI; module note). The result word: a state handle."""
    try:
        var handle = _run(operation, aa, na, pp, np, nf)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(tok_classed(error), context, sink)
        return 1

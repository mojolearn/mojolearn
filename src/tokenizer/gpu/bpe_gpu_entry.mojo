# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `BpeTokenizer(device="gpu")` and `BpeVocabularyTrainer(device="gpu")` operations of the GPU
tokenizer image's native entry (core/tokenizer_gpu_entry_table.mojo, TOK_GPU_OP_BPE_* and
TOK_GPU_OP_BPE_TRAINED_*), dispatched by tokenizer/gpu/corpus_gpu.mojo `corpus_gpu_entry_dispatch`.

Moved unchanged (lane FW-LM2, wave 6) from the image's by-name Python functions
(bindings/_mojolearn_x_tokenizer.mojo `bpe_gpu_load`, `bpe_gpu_encode_batch`, `bpe_gpu_decode_batch`,
`bpe_gpu_train`, `bpe_gpu_trained_sizes`, `bpe_gpu_trained_copy`), which the host door
(bindings/tokenizer_public_native_door.mojo) called with boxed Python ints: the same admission
checks and words, the same typed calls of tokenizer/gpu/bpe_gpu.mojo, in the same order. The host
door now calls the entry with plain words and the GIL released (as the bindings released it around
the same work); no Python object crosses.

The two handles live in this image's heap (`alloc`), addressed by the handle word the entry
returns, as `vocab_gpu_load` does: `BpeGpuState` (the parsed tokenizer and its device tables,
uploaded once) is held by the host's `BpeHandle.gpu_table` and released through
TOK_GPU_OP_BPE_FREE when that handle goes; `BpeGpuTrained` (one training's vocabulary) lives from
TOK_GPU_OP_BPE_TRAIN to TOK_GPU_OP_BPE_TRAINED_FREE inside one host `train` call.

No Python. One call is one tokenizer operation on the device; the loops here are admission over
document lengths and offsets (driver loops before the upload) and the longest-token scan over the
vocabulary once per tokenizer.
"""
from std.memory.alloc import unsafe_alloc
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_workers
from tokenizer.encoding import BpeTokenizer
from tokenizer.impl.ranks import parse_rank_table
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.gpu.bpe_gpu import (
    BpeGpuClasses, BpeGpuTable, bpe_gpu_ctx, bpe_gpu_encode_batch_into, bpe_gpu_decode_batch_into,
)
from tokenizer.gpu.bpe_train_gpu import bpe_gpu_train_into
from tokenizer.fast.bpe_fast_impl import fast_bpe_trained_copy_into
from tokenizer.train.bpe_train import TrainedVocabulary


struct BpeGpuState(Movable):
    """The parsed tokenizer (its eot id, its maximum token length) and its device tables, uploaded
    once (the former Python-owned `_GpuBpeHandle`)."""

    var tok: Optional[BpeTokenizer]
    var table: Optional[BpeGpuTable]
    var max_token_bytes: Int
    var ranks_rise: Bool
    """tokenizer/impl/ranks.mojo `ranks_rise`, read once at load: False, encode runs on the host's cores (the GPU's
    rounds over a long word are bounded only for a table with it); decode stays on the device."""

    def __init__(out self):
        self.tok = Optional[BpeTokenizer]()
        self.table = Optional[BpeGpuTable]()
        self.max_token_bytes = 0
        self.ranks_rise = True


struct BpeGpuTrained(Movable):
    """One `bpe_gpu_train` result, held until the host has copied it (the former Python-owned
    `_GpuTrainedHandle`)."""

    var vocab: Optional[TrainedVocabulary]

    def __init__(out self):
        self.vocab = Optional[TrainedVocabulary]()


comptime BpeGpuStatePtr = MutPointer[BpeGpuState, MutUntrackedOrigin]
comptime BpeGpuTrainedPtr = MutPointer[BpeGpuTrained, MutUntrackedOrigin]


def _state(handle: Int) raises -> BpeGpuStatePtr:
    if handle == 0:
        raise Error("tokenizer gpu: the handle holds no tokenizer; bpe_gpu_load it")
    return BpeGpuStatePtr(unsafe_from_address=handle)


def _trained(handle: Int) raises -> BpeGpuTrainedPtr:
    if handle == 0:
        raise Error("tokenizer gpu: the handle holds no trained vocabulary")
    return BpeGpuTrainedPtr(unsafe_from_address=handle)


def _rank_text(address: Int, nbytes: Int) raises -> String:
    """The host's canonical rank text (a Mojo String's UTF-8 bytes) in one copy (the
    gbdt/fit_request.mojo `gbdt_string_at` form); the binding read it from a Python str."""
    if nbytes < 0 or (nbytes > 0 and address == 0):
        raise Error("tokenizer gpu: null or invalid rank text span")
    if nbytes == 0:
        return String()
    var view = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=nbytes)
    return String(StringSlice(unsafe_from_utf8=view))


def bpe_gpu_handle_load(text_address: Int, nbytes: Int) raises -> Int:
    """TOK_GPU_OP_BPE_LOAD: parse the canonical rank text and upload the tables once. The result is
    the handle word (this image's heap address of the `BpeGpuState`)."""
    var text = _rank_text(text_address, nbytes)
    var handle = BpeGpuState()
    var tok = BpeTokenizer(parse_rank_table(text, "<rank text>"), builtin_unicode_classes())
    var longest = 0
    for k in range(len(tok.ranks.length)):  # driver-loop: over vocabulary entries, once per tokenizer
        longest = max(longest, tok.ranks.length[k])
    handle.max_token_bytes = longest
    handle.ranks_rise = tok.ranks.ranks_rise()
    handle.table = BpeGpuTable(bpe_gpu_ctx(), tok)
    handle.tok = tok^
    var slot = unsafe_alloc[BpeGpuState](1)
    slot.unsafe_write(handle^)
    return Int(slot)


def bpe_gpu_handle_free(handle: Int) raises:
    """TOK_GPU_OP_BPE_FREE: the device tables and the parsed tokenizer released."""
    var state = _state(handle)
    state.unsafe_deinit_pointee()
    state.unsafe_free()


def bpe_gpu_handle_encode(handle: Int, text_addr: Int, lengths_addr: Int, ids_addr: Int, counts_addr: Int,
                          n_docs: Int, n: Int, cap: Int, allow: Bool, refuse: Bool = False) raises -> Int:
    """TOK_GPU_OP_BPE_ENCODE: `bpe_gpu_encode_batch` (the binding's checks and words): the text
    uploaded once, every step on the device, ids (int32, back to back) and counts (int64) read back
    once. Returns the id total. `refuse`: a document that holds the special token raises."""
    var owner = _state(handle)
    if not owner[].tok or not owner[].table:
        raise Error("tokenizer gpu: the handle holds no tokenizer; bpe_gpu_load it")
    if n_docs < 0 or n < 0:
        raise Error("bpe_encode_batch (gpu): n_docs and n_bytes must be >= 0")
    if cap < n:
        raise Error("bpe_encode_batch (gpu): out_cap must hold one id per byte")
    if n_docs == 0:
        return 0
    var text_address = text_addr if n > 0 else 0
    var lengths = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=lengths_addr)
    var ids_address = ids_addr if n > 0 else 0
    var counts_address = counts_addr
    # The document offsets from the caller's lengths (the host binding's admission, the same words).
    var offs = List[Int64](length=n_docs + 1, fill=Int64(0))
    for k in range(n_docs):  # driver-loop: over document lengths (admission, before the upload)
        if Int(lengths[unsafe_offset=k]) < 0:
            raise Error("bpe_encode_batch: document " + String(k) + " has a negative length")
        offs[k + 1] = offs[k] + lengths[unsafe_offset=k]
    if Int(offs[n_docs]) != n:
        raise Error("bpe_encode_batch: document lengths must sum to n_bytes " + String(n) + ", got 0 and "
            + String(Int(offs[n_docs])))
    if not owner[].ranks_rise:
        return _host_encode_batch(owner[].tok.value(), text_address, offs, allow, refuse, ids_address, counts_address)
    var eot_id = owner[].tok.value().eot_id()
    return bpe_gpu_encode_batch_into(owner[].table.value(), text_address, n, offs, allow, eot_id,
                                     ids_address, counts_address, refuse)


def _host_encode_batch(tok: BpeTokenizer, text_address: Int, offs: List[Int64], allow: Bool, refuse: Bool,
                       ids_address: Int, counts_address: Int) raises -> Int:
    """The documents encoded on the host's cores, each alone (the host column's body, impl/bpe.mojo's heap for a long
    word), for a table whose merges do not rank above the merges their parts need: the same ids and counts the device
    would write. Documents are shared among the workers by their order; each writes its ids at its own byte offset
    (a document has at most one id per byte), then one pass packs them."""
    var n_docs = len(offs) - 1
    var n = Int(offs[n_docs])
    var staged = List[Int32](length=max(n, 1), fill=Int32(0))
    var counts = List[Int](length=n_docs, fill=0)
    var failed = List[String](length=n_docs, fill=String())
    var tasks = max(1, min(host_predict_workers(), n_docs)) if n >= 16384 else 1
    var tok_at = Pointer(to=tok)
    var offs_at = offs.unsafe_ptr()
    var staged_at = staged.unsafe_ptr()
    var counts_at = counts.unsafe_ptr()
    var failed_at = Int(failed.unsafe_ptr())

    def _documents(task: Int) {imm tok_at, imm offs_at, imm staged_at, imm counts_at, imm failed_at, imm tasks,
                               imm n_docs, imm text_address, imm allow, imm refuse}:
        var k = task
        while k < n_docs:  # small-loop(one worker's documents)
            var a = Int(offs_at[unsafe_offset=k])
            var m = Int(offs_at[unsafe_offset=k + 1]) - a
            try:
                var doc = List[UInt8](capacity=max(m, 1))
                var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text_address + a)
                for i in range(m):  # small-loop(one document's bytes: the copy)
                    doc.append(src[unsafe_offset=i])
                var ids = tok_at[].encode_bytes(doc, allow, refuse)
                counts_at[unsafe_offset=k] = len(ids)
                for j in range(len(ids)):  # small-loop(one document's ids)
                    staged_at[unsafe_offset=a + j] = Int32(ids[j])
            except error:
                var mine = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=failed_at).unsafe_offset(k)
                mine[] = String(error)
            k += tasks

    if tasks == 1:
        _documents(0)
    else:
        host_parallelize(_documents, tasks, 64 * n)  # a byte: its table reads and its share of the merges
    var ids_out = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ids_address)
    var counts_out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts_address)
    var total = 0
    for k in range(n_docs):  # driver-loop: over the documents, one pack
        if failed[k].byte_length() > 0:
            raise Error(failed[k])
        var a = Int(offs[k])
        for j in range(counts[k]):  # small-loop(one document's ids)
            ids_out[unsafe_offset=total + j] = staged[a + j]
        total += counts[k]
        counts_out[unsafe_offset=k] = Int64(counts[k])
    _ = len(staged)
    _ = len(counts)
    _ = len(failed)
    return total


def bpe_gpu_handle_decode(handle: Int, ids_addr: Int, offsets_addr: Int, out_addr: Int, lens_addr: Int,
                          nseq: Int, nids: Int, cap: Int) raises -> Int:
    """TOK_GPU_OP_BPE_DECODE: `bpe_gpu_decode_batch` (the binding's checks and words). Returns the
    byte total, or -1 - position of the first id outside [0, n_vocab)."""
    var owner = _state(handle)
    if not owner[].tok or not owner[].table:
        raise Error("tokenizer gpu: the handle holds no tokenizer; bpe_gpu_load it")
    if nseq < 0 or nids < 0:
        raise Error("bpe_decode_batch (gpu): n_seq and n_ids must be >= 0")
    var offs_p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=offsets_addr)
    var offs = List[Int64](length=nseq + 1, fill=Int64(0))
    for k in range(nseq + 1):  # driver-loop: over sequence offsets (admission)
        offs[k] = offs_p[unsafe_offset=k]
        if k > 0 and Int(offs[k]) < Int(offs[k - 1]):
            raise Error("bpe_decode_batch (gpu): sequence offsets decrease at sequence " + String(k - 1))
    if Int(offs[0]) != 0 or Int(offs[nseq]) != nids:
        raise Error("bpe_decode_batch (gpu): sequence offsets must run from 0 to n_ids")
    var ids_address = ids_addr if nids > 0 else 0
    var out_address = out_addr if cap > 0 else 0
    var lens_address = lens_addr if nseq > 0 else 0
    return bpe_gpu_decode_batch_into(owner[].table.value(), Optional[MutPointer[Int64, MutAnyOrigin]](None),
        ids_address, offs, owner[].max_token_bytes, owner[].tok.value().eot_id(), out_address, cap,
        lens_address)


def bpe_gpu_trained_train(text_addr: Int, lengths_addr: Int, n_docs: Int, n: Int, vocab_size: Int,
                          min_frequency: Int) raises -> Int:
    """TOK_GPU_OP_BPE_TRAIN: `bpe_gpu_train` (the binding's checks and words; every step on the GPU,
    tokenizer/gpu/bpe_train_gpu.mojo `bpe_gpu_train_into`). The result is the trained handle word."""
    if n_docs < 1:
        raise Error("bpe_train: n_docs must be >= 1, got " + String(n_docs))
    if n < 0:
        raise Error("bpe_train: n_bytes must be >= 0, got " + String(n))
    var text_address = text_addr if n > 0 else 0
    var lengths = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=lengths_addr)
    var offs = List[Int64](length=n_docs + 1, fill=Int64(0))
    for k in range(n_docs):  # driver-loop: over document lengths (admission, before the upload)
        if Int(lengths[unsafe_offset=k]) < 0:
            raise Error("bpe_train: document " + String(k) + " has a negative length")
        offs[k + 1] = offs[k] + lengths[unsafe_offset=k]
    if Int(offs[n_docs]) != n:
        raise Error("bpe_train: document lengths must sum to n_bytes " + String(n) + ", got 0 and "
            + String(Int(offs[n_docs])))
    var handle = BpeGpuTrained()
    var ctx = bpe_gpu_ctx()
    var classes = BpeGpuClasses(ctx, builtin_unicode_classes())
    handle.vocab = bpe_gpu_train_into(classes, text_address, n, offs, vocab_size, min_frequency)
    var slot = unsafe_alloc[BpeGpuTrained](1)
    slot.unsafe_write(handle^)
    return Int(slot)


def bpe_gpu_trained_sizes(handle: Int, sizes_addr: Int) raises -> Int:
    """TOK_GPU_OP_BPE_TRAINED_SIZES: `[n_tokens, arena_bytes, n_merges, n_ties_broken, n_groups]`
    written as five int64 words at `sizes_addr` (the binding returned them as a Python list). The
    result is 5."""
    var owner = _trained(handle)
    if not owner[].vocab:
        raise Error("tokenizer gpu: the handle holds no trained vocabulary")
    ref v = owner[].vocab.value()
    var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=sizes_addr)
    out[unsafe_offset=0] = Int64(v.n_tokens())
    out[unsafe_offset=1] = Int64(len(v.arena))
    out[unsafe_offset=2] = Int64(v.n_merges())
    out[unsafe_offset=3] = Int64(v.n_ties_broken)
    out[unsafe_offset=4] = Int64(v.n_groups)
    return 5


def bpe_gpu_trained_copy(handle: Int, arena_addr: Int, lengths_addr: Int, left_addr: Int,
                         right_addr: Int) raises -> Int:
    """TOK_GPU_OP_BPE_TRAINED_COPY: the host binding's copy-out (token bytes in rank order, lengths,
    merges). Returns n_tokens."""
    var owner = _trained(handle)
    if not owner[].vocab:
        raise Error("tokenizer gpu: the handle holds no trained vocabulary")
    var nm = owner[].vocab.value().n_merges()
    var left_address = left_addr if nm > 0 else 0
    var right_address = right_addr if nm > 0 else 0
    ref v = owner[].vocab.value()
    fast_bpe_trained_copy_into(v, arena_addr, lengths_addr, nm, left_address, right_address)
    return v.n_tokens()


def bpe_gpu_trained_free(handle: Int) raises:
    """TOK_GPU_OP_BPE_TRAINED_FREE: one training's vocabulary released."""
    var trained = _trained(handle)
    trained.unsafe_deinit_pointee()
    trained.unsafe_free()

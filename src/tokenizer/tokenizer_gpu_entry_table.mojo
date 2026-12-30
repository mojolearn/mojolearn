# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes and word layouts of the GPU tokenizer's entry. Words only.

The entry is tokenizer/gpu/corpus_gpu.mojo `corpus_gpu_entry_dispatch`, which the tokenizer
unit's own functions call (tokenizer/corpus_entry.mojo). (The slots per tier and vendor it was
published in went with the separate images: docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.)

THE ABI (addresses and ints are 64-bit words):

  TOK_GPU_OP_CORPUS_TRAIN   addresses [span, cuts, pairs_out, words_out]
                            ints [m, n_cuts, document_bytes, vocab_size, min_frequency, pairs_cap]
      The documents of the m bytes at `span` (cut at the n_cuts sorted int64
      offsets at `cuts`, 0 and m included, each piece into documents of at
      most document_bytes bytes ending at the last 0x0A: the host
      `_cut_documents`), trained on the device. The merges (int32 pairs, room
      `pairs_cap` words) and [n_merges, n_ties, n_groups] (int64) are written;
      the result is the document count.
  TOK_GPU_OP_CORPUS_ENCODE  addresses [data, points, ranks_text, ids_out, bounds_out, stats_out]
                            ints [n, n_points, document_bytes, ranks_bytes]
      The host `bpe_encode_corpus_into` on the device: the n bytes cut at the
      sorted int64 split points, each document encoded alone with the
      canonical rank text's tokenizer, ids (int32, room n) back to back, the
      token offset of every split point (int64) and [n_documents, max_id,
      ids_above_255] (int64). The result is the id count.

The `mojolearn.models.Tokenizer` device side (tokenizer/gpu/vocab_gpu.mojo) is no entry operation: the GPU
library's Tokenizer calls it directly (transformer/hf_tokenizer_core.mojo). Its four operations (2 .. 5: load,
encode, decode, free) had no issuer left and were deleted on 2026-12-16 (lane w407a); their numbers stay unused.

The `mojolearn.models.tokenizer.pretokenize(device="gpu")` side (lane vdl-pretok, 2026-11-24,
tokenizer/gpu/pretokenize_gpu.mojo):

  TOK_GPU_OP_VOCAB_CUT      addresses [text, bounds_out]        ints [n, pattern]
      The pre-token boundaries of the n bytes at `text` under the pattern code
      (tokenizer/impl/pretokenize.mojo PATTERN_*: 0, 1 or 2; any other code is refused): the host `pretokenize_pattern`'s m + 1 offsets (int64,
      room n + 1), offset for offset. The result is the boundary count.

The `mojolearn.tokenizer.BpeTokenizer(device="gpu")` and `BpeVocabularyTrainer(device="gpu")` side
(lane FW-LM2, wave 6: the image's former by-name functions `bpe_gpu_load` ... `bpe_gpu_trained_copy`,
moved unchanged to tokenizer/gpu/bpe_gpu_entry.mojo):

  TOK_GPU_OP_BPE_LOAD       addresses [rank_text]               ints [n_bytes]
      The host's canonical rank text (UTF-8) parsed and its tables uploaded once. The result is the
      handle word (freed by TOK_GPU_OP_BPE_FREE).
  TOK_GPU_OP_BPE_ENCODE     addresses [handle, text, lengths, ids_out, counts_out]
                            ints [n_docs, n_bytes, out_cap, allow_endoftext]
      encode_batch: the text uploaded once, ids (int32, back to back) and counts (int64) read back
      once. The result is the id total.
  TOK_GPU_OP_BPE_DECODE     addresses [handle, ids, offsets, out, lens]   ints [n_seq, n_ids, out_cap]
      decode_batch of the int64 ids (sequence offsets int64). The result is the byte total, or
      -1 - p for the first id at position p outside [0, n_vocab).
  TOK_GPU_OP_BPE_FREE       addresses [handle]                  ints []
      The tables released. The result is 0.
  TOK_GPU_OP_BPE_TRAIN      addresses [text, lengths]           ints [n_docs, n_bytes, vocab_size, min_frequency]
      `BpeVocabularyTrainer.train` on the GPU. The result is the trained handle word (freed by
      TOK_GPU_OP_BPE_TRAINED_FREE).
  TOK_GPU_OP_BPE_TRAINED_SIZES  addresses [trained, sizes_out]  ints []
      [n_tokens, arena_bytes, n_merges, n_ties_broken, n_groups] as five int64 words. The result is 5.
  TOK_GPU_OP_BPE_TRAINED_COPY   addresses [trained, arena, lengths, left, right]   ints []
      The token bytes in rank order, the lengths and the merges copied out. The result is n_tokens.
  TOK_GPU_OP_BPE_TRAINED_FREE   addresses [trained]             ints []
      The trained vocabulary released. The result is 0.
"""

comptime TOK_GPU_OP_CORPUS_TRAIN = 0
comptime TOK_GPU_OP_CORPUS_ENCODE = 1
comptime TOK_GPU_OP_VOCAB_CUT = 6
comptime TOK_GPU_OP_BPE_LOAD = 7
comptime TOK_GPU_OP_BPE_ENCODE = 8
comptime TOK_GPU_OP_BPE_DECODE = 9
comptime TOK_GPU_OP_BPE_FREE = 10
comptime TOK_GPU_OP_BPE_TRAIN = 11
comptime TOK_GPU_OP_BPE_TRAINED_SIZES = 12
comptime TOK_GPU_OP_BPE_TRAINED_COPY = 13
comptime TOK_GPU_OP_BPE_TRAINED_FREE = 14
comptime TOK_GPU_OP_COUNT = 15

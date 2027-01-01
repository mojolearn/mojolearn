# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TEXT_FEATURES FAMILY (78) AS A MEMBER (lane w550-a17, 2026-12-20): scikit-learn 1.9.1's
`feature_extraction.text.CountVectorizer`, `TfidfVectorizer`, `HashingVectorizer`, `TfidfTransformer` and
`feature_extraction.FeatureHasher`, `DictVectorizer` as states of the C library made by name
(core/schema/feature_extraction_text.json), over the bodies of tokenizer/text_features.mojo (analysis, vocabulary,
hashing, records) and x_prep/tfidf_body.mojo (TF-IDF's weights and the row norms: the Normalizer's body).

KINDS (NEW word 0) AND NEW WORDS (the schema's "words"; TF_W_* below):
  0 CountVectorizer  1 TfidfVectorizer  2 HashingVectorizer   [1] input (0 'content', 1 'filename', 2 'file')
       [2] decode_error (0 'strict', 1 'replace', 2 'ignore': tokenizer/tokenizer_text.mojo UTF8_*) [3] strip_accents
       (0 None, 1 'ascii', 2 'unicode') [4] lowercase [7] analyzer (0 'word', 1 'char', 2 'char_wb') [8] [9]
       ngram_range [10] [11] max_df and its int flag [12] [13] min_df and its flag [14] max_features (-1 None)
       [15] binary [16] dtype (0 int64, 1 int32, 2 float64, 3 float32) [17] norm (-1 None, 0 'l1', 1 'l2')
       [18] use_idf [19] smooth_idf [20] sublinear_tf [21] n_features [22] alternate_sign; from word 23 the texts
       hook's tail (tokenizer/text_features_schema.mojo: encoding, token_pattern, stop_words, vocabulary)
  3 TfidfTransformer [17] norm [18] use_idf [19] smooth_idf [20] sublinear_tf
  4 FeatureHasher    [1] input_type (0 'dict', 1 'pair', 2 'string') [16] dtype [21] n_features [22] alternate_sign
  5 DictVectorizer   [4] sort [15] sparse [16] dtype; from word 23 the tail with the separator in the encoding's place
preprocessor / tokenizer (any value but None) and a callable analyzer / strip_accents are refused by the schema in
words (a Python callable is never called); input='file' is refused at fit naming 'content' and 'filename'.

METHODS: op TRANSFORM with a query (`flags` = query + 1), keywords in the option words, outputs a RESULT read right
after the call (the tokenizer family's form). Documents are X AS GIVEN: their UTF-8 bytes back to back (U8) and y each
one's length (the tokenizer's encode_batch form). A numeric X (TfidfTransformer, inverse_transform) is X as given,
float32 / float64 / int32 / int64 dense, or the admitted CSR block (MEMBER_X_CSR). Records (FeatureHasher,
DictVectorizer) are the option words the records hook packed.
  q0 fit -> self          q1 transform -> CSR          q2 fit_transform -> CSR       q3 inverse_transform -> lists
  q4 get_feature_names_out -> texts                    q5 restrict (DictVectorizer) -> self
  q6 partial_fit (HashingVectorizer) -> self
AS A STEP OF A COMPOSITION (lane w1095, audit w1095a; `_step_fit`, `_step_transform`), FIT and a TRANSFORM with no query:
TfidfTransformer reads a matrix; the three vectorizers read documents as a composition holds them (core/member_csr_x.mojo
FORM_DOCUMENTS, or a table's one column of texts), where the caller has them. A step's answer is float32: dense rows, or the
CSR a next step reads. The texts are analyzed and counted on the host on every column; on a GPU column the counts go up once
and TF-IDF's weights stay in hand-off slots, and unweighed counts go up with the step that reads them.
A CSR answer is the blocks indptr (I64, rows + 1), indices (I32, each row ascending), data (word 16's type) and shape (I64 [2]);
DictVectorizer with sparse=False answers the dense block (F64 rows x columns) instead.

ATTRIBUTES: vocabulary_ (texts in column order, FAMILY+7 / +8 lengths: the mapping term -> its position), idf_ (F64,
FAMILY+9), feature_names_ (DictVectorizer, the same blocks), SCALARS [fitted, n_columns, fixed_vocabulary_,
n_features_in_, TfidfVectorizer's norm and sublinear_tf at its fit].

SAVE / RESTORE: EXPORT by index gives the fitted blocks (the vocabulary texts and lengths, idf_, empty where there is
none, the scalars); IMPORT takes them back and DONE checks them.

BITS: counts and hashes are exact integers; TF-IDF's weights are float32 words in a fixed order
(x_prep/tfidf_body.mojo), computed on the device on a GPU column (`tfidf_csr_device`) and on the host column by the
same row body. SECOND BINARY: compiled into the C library only; the store is one process slot by name,
`MojolearnTextFeaturesStoreV4`, so a second library in the process has its own handles.

Cost (AGENTS.md "Care"): per call one store lookup, the option words read once, the bodies (parallel over documents
or rows); output buffers are the state's, replaced per call. Nothing per document here beyond the bodies' loops.
"""
from std.memory import unsafe_memcpy
from std.builtin.sort import sort
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_GIL_FREE, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    MEMBER_FAMILY_QUERY, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.abi.abi_given import MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN
from core.abi.abi_sparse import MEMBER_X_CSR
from core.abi.abi_core import MEMBER_CAN_FIT, MEMBER_HOME_HOST, MEMBER_IGNORES_Y, MEMBER_OP_FIT
from core.abi.abi_sparse import MEMBER_CAN_X_CSR
from core.abi.abi_sparse import MEMBER_DEVICE_DST_CSR, MEMBER_X_DOCUMENTS
from core.abi.abi_given import MEMBER_X_TEXTS
from core.abi.abi_chain import MEMBER_WRITES_CSR, MEMBER_FIT_WRITES_CSR  # lane w1131: a chain's words
from core.admission_table import table_documents  # audit w1095a: the documents of a table's one column of texts
from core.fold_x_word import fold_x_word
from core.member_csr_x import DocumentRows, csr_slots_asked, csr_slots_made, member_documents_given
from core.request_words import request_int
from core.member_call_words import member_option_span
from core.sparse_result import sparse_csr_words
from core.member_dtypes import member_dtype_bytes
from core.member_convert import member_convert  # the answer in the type `dtype` asks
from core.member_families import MEMBER_FAMILY_TEXT_FEATURES
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_store import MemberStore
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.py_str_repr import py_str_repr
from core.member_call_forms import RAGGED_ITEMS_BYTES, RAGGED_ITEMS_TEXT
from tokenizer.lm_corpus_files_run import corpus_run_read
from tokenizer.text_codecs import CODEC_UTF8, text_codec, text_docs_decoded
from tokenizer.text_features import (
    TextAnalyzer, TextDocs, TextVocab, TextCsr, DocTerms, TextRecords, text_analyzer_build, text_doc_terms, text_vocabulary,
    text_limit_features, text_csr_from_terms, text_csr_transform, text_hash_documents, text_hash_row,
    text_csr_of_sums, text_csr_values, text_csr_put, text_records_read, dict_vectorizer_features, TF_SAMPLE_DICT,
    TF_SAMPLE_LIST, TF_SAMPLE_TEXT, TF_ITEM_ENTRY, TF_ITEM_ELEMENT, TF_VALUE_NUMBER, TF_VALUE_TEXT, TF_VALUE_NONE, TF_VALUE_TEXTS,
)
from core.host_parallel import host_parallelize
from tokenizer.text_features_schema import (
    TF_WORDS, TF_TAIL_ENCODING, TF_TAIL_PATTERN, TF_TAIL_STOP_KIND, TF_TAIL_STOP_COUNT, TF_TAIL_VOCAB_KIND,
    TF_TAIL_VOCAB_COUNT, TF_TAIL_FIRST,
)
from x_prep.tfidf_body import (
    tfidf_idf, tfidf_csr_host, tfidf_csr_device, tfidf_fit_device, csr_document_frequency, TFIDF_NORM_NONE,
)

comptime TF_FAMILY = 78
comptime TF_KIND_COUNT_VECTORIZER = 0
comptime TF_KIND_TFIDF_VECTORIZER = 1
comptime TF_KIND_HASHING_VECTORIZER = 2
comptime TF_KIND_TFIDF_TRANSFORMER = 3
comptime TF_KIND_FEATURE_HASHER = 4
comptime TF_KIND_DICT_VECTORIZER = 5

comptime TF_W_INPUT = 1
comptime TF_W_DECODE = 2
comptime TF_W_STRIP = 3
comptime TF_W_LOWER = 4
comptime TF_W_ANALYZER = 7
comptime TF_W_NGRAM = 8
comptime TF_W_MAX_DF = 10
comptime TF_W_MIN_DF = 12
comptime TF_W_MAX_FEATURES = 14
comptime TF_W_BINARY = 15
comptime TF_W_DTYPE = 16
comptime TF_W_NORM = 17
comptime TF_W_USE_IDF = 18
comptime TF_W_SMOOTH = 19
comptime TF_W_SUBLINEAR = 20
comptime TF_W_N_FEATURES = 21
comptime TF_W_ALTERNATE = 22
comptime TF_W_SORT = 4      # DictVectorizer
comptime TF_W_SPARSE = 15   # DictVectorizer

comptime TF_Q_FIT = 0
comptime TF_Q_TRANSFORM = 1
comptime TF_Q_FIT_TRANSFORM = 2
comptime TF_Q_INVERSE = 3
comptime TF_Q_NAMES = 4
comptime TF_Q_RESTRICT = 5
comptime TF_Q_PARTIAL_FIT = 6

comptime TF_B_INDPTR = MEMBER_BLOCK_FAMILY          # I64 rows + 1
comptime TF_B_INDICES = MEMBER_BLOCK_FAMILY + 1     # I32 nnz
comptime TF_B_DATA = MEMBER_BLOCK_FAMILY + 2        # F64 nnz
comptime TF_B_SHAPE = MEMBER_BLOCK_FAMILY + 3       # I64 [rows, columns]
comptime TF_B_DENSE = MEMBER_BLOCK_FAMILY + 4       # F64 rows x columns (DictVectorizer sparse=False)
comptime TF_B_NAMES = MEMBER_BLOCK_FAMILY + 5       # U8: texts back to back (feature names, inverse_transform terms)
comptime TF_B_NAME_LENGTHS = MEMBER_BLOCK_FAMILY + 6  # I64: their byte counts
comptime TF_B_VOCAB = MEMBER_BLOCK_FAMILY + 7       # U8: the fitted vocabulary in column order
comptime TF_B_VOCAB_LENGTHS = MEMBER_BLOCK_FAMILY + 8  # I64
comptime TF_B_IDF = MEMBER_BLOCK_FAMILY + 9         # F64 columns
comptime TF_B_COUNTS = MEMBER_BLOCK_FAMILY + 10     # I64: per row of inverse_transform, its item count
comptime TF_B_VALUES = MEMBER_BLOCK_FAMILY + 11     # F64: DictVectorizer.inverse_transform's values
comptime TF_SAVED_COUNT = 4                         # by index: VOCAB, VOCAB_LENGTHS, IDF, MEMBER_BLOCK_SCALARS
comptime TF_SCALAR_COUNT = 6                        # [fitted, columns, fixed, n_features_in_, fit norm, fit sublinear]

comptime _CAPABILITIES = (MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_X_AS_GIVEN
    | MEMBER_Y_AS_GIVEN | MEMBER_GIL_FREE)
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216


struct TfSlot(Copyable, Movable, Defaultable):
    var kind: Int
    var words: List[Float64]
    var fitted: Bool
    var fixed: Bool
    var vocab: TextVocab
    var idf: List[Float32]  # empty: a fit with use_idf=False (transform then weighs without it, as scikit-learn's)
    var n_features_in: Int
    # TfidfVectorizer's norm and sublinear_tf as its last fit had them: scikit-learn's fit makes the TfidfTransformer
    # its transform runs, so a set_params after the fit takes effect at the next fit
    var fit_norm: Int
    var fit_sublinear: Bool
    # the RESULT blocks of the last call (replaced per call)
    var indptr: List[Int64]
    var indices: List[Int32]
    var data: List[Float64]
    # TF-IDF's (and a normed hashing's) answer in its own float32 words, `data` empty: widened into `data` when the
    # answer is read (`_answer_values`)
    var weights: List[Float32]
    var shape: List[Int64]
    var dense: List[Float64]
    var typed: List[UInt8]  # the last answer's values in the type `dtype` asks, when it is not float64 (`_typed_view`)
    var dense_rows: Int
    var names: List[UInt8]
    var name_lengths: List[Int64]
    var counts: List[Int64]
    var values: List[Float64]
    # the fitted blocks as exported (built at EXPORT from vocab / idf)
    var vocab_bytes: List[UInt8]
    var vocab_lengths: List[Int64]
    var idf_out: List[Float64]
    var scalars: List[Float64]

    def __init__(out self):
        self.kind = 0
        self.words = List[Float64]()
        self.fitted = False
        self.fixed = False
        self.vocab = TextVocab()
        self.idf = List[Float32]()
        self.n_features_in = 0
        self.fit_norm = 1
        self.fit_sublinear = False
        self.indptr = List[Int64]()
        self.indices = List[Int32]()
        self.data = List[Float64]()
        self.weights = List[Float32]()
        self.shape = List[Int64](length=2, fill=Int64(0))
        self.dense = List[Float64]()
        self.typed = List[UInt8]()
        self.dense_rows = 0
        self.names = List[UInt8]()
        self.name_lengths = List[Int64]()
        self.counts = List[Int64]()
        self.values = List[Float64]()
        self.vocab_bytes = List[UInt8]()
        self.vocab_lengths = List[Int64]()
        self.idf_out = List[Float64]()
        self.scalars = List[Float64](length=TF_SCALAR_COUNT, fill=0.0)


# V2 (lane w705): TfSlot gained `weights`; V3: `fit_norm`, `fit_sublinear`; V4 (lane w845): `typed`
comptime _STORE = MemberStore[TfSlot, "MojolearnTextFeaturesStoreV4", 4, "TEXT_FEATURES", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[TfSlot, MutUntrackedOrigin]


def tf_kind_name(kind: Int) -> String:
    if kind == TF_KIND_COUNT_VECTORIZER:
        return String("CountVectorizer")
    if kind == TF_KIND_TFIDF_VECTORIZER:
        return String("TfidfVectorizer")
    if kind == TF_KIND_HASHING_VECTORIZER:
        return String("HashingVectorizer")
    if kind == TF_KIND_TFIDF_TRANSFORMER:
        return String("TfidfTransformer")
    if kind == TF_KIND_FEATURE_HASHER:
        return String("FeatureHasher")
    return String("DictVectorizer")


# ---------------------------------------------------------------- words


@always_inline
def _w(slot: _SlotPtr, k: Int, default: Float64) -> Float64:
    return slot[].words[k] if k < len(slot[].words) else default


def _tail_text(slot: _SlotPtr, mut at: Int, count: Int) raises -> String:
    """`count` bytes packed eight a word from word `at` of the NEW words (advanced past them)."""
    if count <= 0:
        return String("")
    if at + (count + 7) // 8 > len(slot[].words):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES state's text words are short")
    var raw = List[UInt8](length=count, fill=UInt8(0))
    unsafe_memcpy(dest=raw.unsafe_ptr(), src=_U8P(unsafe_from_address=Int(slot[].words.unsafe_ptr()) + 8 * at),
                  count=count)
    at += (count + 7) // 8
    var t = String(StringSlice(unsafe_from_utf8=Span(raw)))
    return t^


struct _Tail(Movable):
    """The texts hook's tail, read once per fit or transform."""

    var encoding: String
    var has_pattern: Bool
    var pattern: String
    var stop_kind: Int
    var stop: List[String]
    var vocab_kind: Int
    var terms: List[String]
    var indices: List[Int]

    def __init__(out self):
        self.encoding = String("utf-8")
        self.has_pattern = True
        self.pattern = String("(?u)\\b\\w\\w+\\b")
        self.stop_kind = 0
        self.stop = List[String]()
        self.vocab_kind = 0
        self.terms = List[String]()
        self.indices = List[Int]()


def _tail(slot: _SlotPtr) raises -> _Tail:
    var t = _Tail()
    if len(slot[].words) < TF_TAIL_FIRST:
        return t^  # no hook ran: the defaults
    var enc_len = Int(slot[].words[TF_TAIL_ENCODING])
    var pat_len = Int(slot[].words[TF_TAIL_PATTERN])
    t.stop_kind = Int(slot[].words[TF_TAIL_STOP_KIND])
    var n_stop = Int(slot[].words[TF_TAIL_STOP_COUNT])
    t.vocab_kind = Int(slot[].words[TF_TAIL_VOCAB_KIND])
    var n_vocab = Int(slot[].words[TF_TAIL_VOCAB_COUNT])
    var at = TF_TAIL_FIRST
    t.encoding = _tail_text(slot, at, enc_len)
    t.has_pattern = pat_len >= 0
    t.pattern = _tail_text(slot, at, pat_len) if pat_len >= 0 else String("")
    for _ in range(n_stop):  # small-loop(the stop list, once per fit)
        var n = Int(slot[].words[at])
        at += 1
        t.stop.append(_tail_text(slot, at, n))
    for _ in range(n_vocab):  # small-loop(the given vocabulary, once per fit)
        var n = Int(slot[].words[at])
        at += 1
        t.terms.append(_tail_text(slot, at, n))
        if t.vocab_kind == 2:
            t.indices.append(Int(slot[].words[at]))
            at += 1
    return t^


def _options_at(call: _CallPtr) -> Int:
    return member_option_span(call)[0]


# ---------------------------------------------------------------- X as given


def _view_address(view: MemberMatrix, item: Int) -> Int:
    return view.data + view.offset * view.stride * item


def _decoded(slot: _SlotPtr, given: TextDocs, codec: Int, mut docs: DocumentRows) raises -> TextDocs:
    """Bytes documents of another codec than UTF-8 as UTF-8, kept in `docs` (lane w1373, tokenizer/text_codecs.mojo)."""
    var starts = List[Int]()
    var counts = List[Int]()
    var bytes = text_docs_decoded(given.at, given.sizes, given.count, codec, Int(_w(slot, TF_W_DECODE, 0.0)), starts, counts)
    swap(docs.owned, bytes)  # (the bytes `given` named may be the ones that leave here: they are read)
    swap(docs.starts, starts)
    swap(docs.sizes, counts)
    return TextDocs(Int(docs.starts.unsafe_ptr()), Int(docs.sizes.unsafe_ptr()), given.count)


def _documents(slot: _SlotPtr, call: _CallPtr, what: String, mut docs: DocumentRows, codec: Int) raises -> TextDocs:
    """The documents of a call, where they are, their addresses and byte counts in `docs` (kept by the caller past the
    analysis): a list of documents (core/member_csr_x.mojo FORM_DOCUMENTS: a composition's X, or a fold of it), the one
    column of texts of a table (a FeatureUnion's or a ColumnTransformer's entry), or their bytes back to back in X and each
    one's length in y (module note, METHODS). input='filename': each item is a path, read here (the bytes then held in
    `docs.owned`); 'file' refused. `codec`: the documents' own, `_analyzer`'s."""
    var given = _documents_given(call, what, docs)
    var input = Int(_w(slot, TF_W_INPUT, 0.0))
    if input == 2:
        raise Error("ValueError: input='file' passes file objects, which the core cannot read: give input='content' "
            + "(the documents themselves) or input='filename' (their paths)")
    if input == 1:
        var starts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=given.at)
        var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=given.sizes)
        var texts = List[UInt8]()
        var offsets = List[Int]()
        var counts = List[Int]()
        for k in range(given.count):  # one file read per document path
            var count = sizes.unsafe_load(k)
            var raw = List[UInt8](length=count, fill=UInt8(0))
            if count > 0:
                unsafe_memcpy(dest=raw.unsafe_ptr(), src=_U8P(unsafe_from_address=starts.unsafe_load(k)), count=count)
            var path = String(StringSlice(unsafe_from_utf8=Span(raw)))
            var bytes = corpus_run_read(path)
            offsets.append(len(texts))
            counts.append(len(bytes))
            texts.extend(Span(bytes))
        docs.owned = texts^
        var base = Int(docs.owned.unsafe_ptr())
        for k in range(len(offsets)):  # small-loop(the documents: the files' bytes no longer move)
            offsets[k] += base
        docs.starts = offsets^
        docs.sizes = counts^
        var files = TextDocs(Int(docs.starts.unsafe_ptr()), Int(docs.sizes.unsafe_ptr()), len(docs.starts))
        return files if codec == CODEC_UTF8 else _decoded(slot, files, codec, docs)
    if codec != CODEC_UTF8:
        # `encoding` is the codec of BYTES: a language's texts (a list of them through a composition, a table's column, an item
        # list core/member_call_forms.mojo `member_call_ragged` was told is texts) are not decoded, as in scikit-learn
        if member_documents_given(call[].x) or call[].x_text.given() or call[].x_text_info.cols == RAGGED_ITEMS_TEXT:
            return given
        if call[].x_text_info.cols == RAGGED_ITEMS_BYTES:
            raise Error("ValueError: a list of byte strings in another codec than UTF-8 is not served, for a language may hand "
                + "its texts so: decode them and give the texts, or give their files' paths (input='filename')")
        return _decoded(slot, given, codec, docs)
    return given


def _documents_given(call: _CallPtr, what: String, mut docs: DocumentRows) raises -> TextDocs:
    """`_documents` before input='filename' reads each one as a path."""
    var x = call[].x
    if member_documents_given(x):
        return TextDocs(request_int(x.data, 0), request_int(x.data, 1), x.rows)
    if call[].x_text.given():
        table_documents(x, call[].x_text, call[].x_text_info, docs)
        return TextDocs(Int(docs.starts.unsafe_ptr()), Int(docs.sizes.unsafe_ptr()), len(docs.starts))
    if x.given() and (x.dtype & 255) != MEMBER_U8:
        raise Error("TypeError: " + what + " takes documents (str or bytes): the C library takes their bytes as X "
            + "(MOJOLEARN_DTYPE_U8) and each one's length as y")
    var y = call[].y
    if not y.given():
        raise Error("ValueError: Iterable over raw text documents expected, string object received.")
    var total = x.rows * x.cols if x.given() else 0
    var address = _view_address(x, 1) if x.given() else 0
    var n = y.rows * y.cols
    var dtype = y.dtype & 255
    var summed = 0
    docs.starts = List[Int](capacity=n)
    docs.sizes = List[Int](capacity=n)
    for k in range(n):  # admission: one word per document
        var v: Int
        if dtype == MEMBER_I64:
            v = Int(_I64P(unsafe_from_address=_view_address(y, 8))[unsafe_offset=k])
        elif dtype == MEMBER_I32:
            v = Int(_I32P(unsafe_from_address=_view_address(y, 4))[unsafe_offset=k])
        else:
            raise Error("TypeError: mojolearn core C API: the documents' lengths (y) are int64 or int32")
        if v < 0:
            raise Error("ValueError: document " + String(k) + " has a negative length")
        docs.starts.append(address + summed)
        docs.sizes.append(v)
        summed += v
    if summed != total:
        raise Error("ValueError: the documents' lengths must sum to X's " + String(total) + " bytes, got "
            + String(summed))
    return TextDocs(Int(docs.starts.unsafe_ptr()), Int(docs.sizes.unsafe_ptr()), n)


def _analyzer(slot: _SlotPtr, mut codec: Int) raises -> TextAnalyzer:
    """The analyzer of a call, and in `codec` the codec of its bytes documents (tokenizer/text_codecs.mojo)."""
    var t = _tail(slot)
    codec = text_codec(t.encoding)
    if codec < 0:
        raise Error("ValueError: encoding " + py_str_repr(t.encoding) + " is not served: bytes documents are decoded as "
            + "'utf-8', 'latin-1', 'ascii', 'utf-16', 'utf-16-le' or 'utf-16-be'; decode any other codec first and give "
            + "the texts")
    var lo = Int(_w(slot, TF_W_NGRAM, 1.0))
    var hi = Int(_w(slot, TF_W_NGRAM + 1, 1.0))
    var analyzer = Int(_w(slot, TF_W_ANALYZER, 0.0))
    return text_analyzer_build(analyzer, _w(slot, TF_W_LOWER, 1.0) != 0.0, Int(_w(slot, TF_W_STRIP, 0.0)), lo, hi,
                               Int(_w(slot, TF_W_DECODE, 0.0)), t.pattern, t.has_pattern, t.stop,
                               t.stop_kind == 1, t.stop_kind != 0 and analyzer == 0)


def _fixed_vocabulary(slot: _SlotPtr) raises -> Bool:
    """`_validate_vocabulary`: a given vocabulary checked in scikit-learn's words and made the state's (True), else
    False."""
    var t = _tail(slot)
    if t.vocab_kind == 0:
        return False
    var v = TextVocab()
    if t.vocab_kind == 1:
        for i in range(len(t.terms)):  # the given terms, in order
            if t.terms[i] in v.index:
                raise Error("ValueError: Duplicate term in vocabulary: " + py_str_repr(t.terms[i]))
            v.index[t.terms[i].copy()] = len(v.terms)
            v.terms.append(t.terms[i].copy())
    else:
        var n = len(t.terms)
        # scikit-learn's order: repeated indices first (`len(set(values)) != len(vocabulary)`, over every value), then
        # the first index of range(n) missing (audit w550-a17a: an out-of-range index met before a repeat was refused
        # as missing)
        var sorted_ix = t.indices.copy()
        sort(sorted_ix)
        for i in range(1, n):  # small-loop(the given indices, sorted: a repeat is two neighbours)
            if sorted_ix[i] == sorted_ix[i - 1]:
                raise Error("ValueError: Vocabulary contains repeated indices.")
        var at = List[Int](length=n, fill=-1)
        for i in range(n):  # the given (term, index) pairs
            var j = t.indices[i]
            if j < 0 or j >= n:
                raise Error("ValueError: Vocabulary of size " + String(n) + " doesn't contain index "
                    + String(_first_missing(t.indices, n)) + ".")
            at[j] = i
        for j in range(n):  # the terms in column order
            v.index[t.terms[at[j]].copy()] = j
            v.terms.append(t.terms[at[j]].copy())
    if len(v.terms) == 0:
        raise Error("ValueError: empty vocabulary passed to fit")
    slot[].vocab = v^
    return True


def _first_missing(indices: List[Int], n: Int) -> Int:
    var seen = List[Bool](length=n, fill=False)
    for i in range(len(indices)):  # small-loop(the given indices)
        if indices[i] >= 0 and indices[i] < n:
            seen[indices[i]] = True
    for j in range(n):  # small-loop(the first index absent)
        if not seen[j]:
            return j
    return n


# ---------------------------------------------------------------- the answers


def _put_csr(slot: _SlotPtr, var m: TextCsr):
    # the arrays swapped in (AGENTS.md part 6: an owned field is transferred by a swap, the aggregate stays whole)
    swap(slot[].indptr, m.indptr)
    swap(slot[].indices, m.indices)
    swap(slot[].data, m.data)
    swap(slot[].weights, m.weights)
    slot[].shape[0] = Int64(m.rows)
    slot[].shape[1] = Int64(m.cols)
    slot[].dense = List[Float64]()
    slot[].dense_rows = 0


comptime _CONVERT_BLOCK = 16384
"""Words per host work item of `_answer_values` and `_fit_idf`: enough to pay for the claim."""


def _answer_values(slot: _SlotPtr):
    """The CSR answer's `data`: a TF-IDF answer's float32 weights widened to float64 (exact) at its first read, in
    blocks on the host's cores, and the float32 words freed. Any other answer: one compare. This is the pack of an answer
    that is float64 for its caller (scikit-learn's dtype) and lies in host memory: the weights themselves are made on the
    device from the counts to the last word (`_tfidf_values`), and no stage of a transform reads this."""
    var n = len(slot[].weights)
    if n == 0:
        return
    slot[].data = List[Float64](length=n, fill=0.0)
    var src = Int(slot[].weights.unsafe_ptr())
    var dst = Int(slot[].data.unsafe_ptr())
    var items = (n + _CONVERT_BLOCK - 1) // _CONVERT_BLOCK

    def _block(t: Int) {imm src, imm dst, imm n}:
        var s = _F32P(unsafe_from_address=src)
        var d = _F64P(unsafe_from_address=dst)
        for k in range(t * _CONVERT_BLOCK, min((t + 1) * _CONVERT_BLOCK, n)):  # one block's words
            d[unsafe_offset=k] = Float64(s[unsafe_offset=k])

    host_parallelize(_block, items, n)
    slot[].weights = List[Float32]()


def _answer_dtype(slot: _SlotPtr) -> Int:
    """The type the parameter `dtype` asks of the answer's values. TF-IDF weights and normed hashing values are
    fractions: an integer type is float64 for them, as in scikit-learn; TfidfTransformer has no `dtype` (float64)."""
    var kind = slot[].kind
    if kind == TF_KIND_TFIDF_TRANSFORMER:
        return MEMBER_F64
    var code = Int(_w(slot, TF_W_DTYPE, 2.0))
    var fractions = kind == TF_KIND_TFIDF_VECTORIZER or (
        kind == TF_KIND_HASHING_VECTORIZER and _w(slot, TF_W_NORM, -1.0) >= 0.0)
    if code == 3:
        return MEMBER_F32
    if code == 2 or fractions:
        return MEMBER_F64
    return MEMBER_I32 if code == 1 else MEMBER_I64


def _typed_view(slot: _SlotPtr, src: List[Float64], rows: Int, cols: Int, dtype: Int) raises -> MemberMatrix:
    """The float64 answer `src` (a list of the state) as a view of `dtype`: itself, or its one conversion over the
    host's cores into the state's `typed` words (read by the export right after)."""
    var held = Int(src.unsafe_ptr())
    if dtype == MEMBER_F64:
        return MemberMatrix(held, rows, cols, MEMBER_F64)
    slot[].typed = List[UInt8](unsafe_uninit_length=rows * cols * member_dtype_bytes(dtype))
    var typed = Int(slot[].typed.unsafe_ptr())
    member_convert(held, MEMBER_F64, cols, typed, dtype, rows, cols, False)
    return MemberMatrix(typed, rows, cols, dtype)


def _tfidf_values(slot: _SlotPtr, use_idf: Bool, norm: Int, sublinear: Bool, stays: List[Int]) raises:
    """TF-IDF's weights and norms of the state's CSR answer (x_prep/tfidf_body.mojo), in place over its float32 words
    (`weights`: the makers' WEIGHTS form), on this library's column: the device on a GPU column, the host's cores on
    the CPU column; the same row body. `stays` (a GPU column's, `_answer_slots`; empty: none): the slots the CSR is left in,
    its weights then never read back."""
    var nnz = len(slot[].weights)
    var rows = Int(slot[].shape[0])
    if nnz == 0:
        return
    var vals_at = Int(slot[].weights.unsafe_ptr())
    # idf_ read in place (audit w550-a17a: was a copy of every column's weight per call); one 1 when use_idf is off
    var one = List[Float32](length=1, fill=Float32(1))
    var idf_at = Int(slot[].idf.unsafe_ptr()) if use_idf else Int(one.unsafe_ptr())
    var idf_n = len(slot[].idf) if use_idf else 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        tfidf_csr_host(rows, Int(slot[].indptr.unsafe_ptr()), Int(slot[].indices.unsafe_ptr()),
                       vals_at, vals_at, idf_at, norm, use_idf, sublinear)
    else:
        tfidf_csr_device(rows, idf_n, Int(slot[].indptr.unsafe_ptr()), Int(slot[].indices.unsafe_ptr()),
                         vals_at, vals_at, idf_at, norm, use_idf, sublinear, stays)
    _ = len(one)
    _ = len(slot[].weights)


def _answer_slots(slot: _SlotPtr, call: _CallPtr) raises -> List[Int]:
    """THE FOLD X WORDS of the slots a next step asked this TRANSFORM's CSR in (core/member_csr_x.mojo `csr_slots_asked`),
    made for the state's answer as it now stands, and its entries told: the weights are then left there by
    `_tfidf_values`. Empty for every other call, and for an answer with no entry (`_step_answer` gives it as host fields)."""
    var words = List[Int]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var nnz = len(slot[].weights)
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 or not csr_slots_asked(call[].dst) or nnz == 0 or nnz > 2147483647:
            return words^
        var ids = csr_slots_made(call[].route, call[].dst, Int(slot[].shape[0]), nnz)
        for k in range(3):  # small-loop(the starts, the columns, the weights)
            words.append(fold_x_word(ids[k]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=call[].dst.data)[unsafe_offset=3] = nnz
    return words^


def _fit_idf(slot: _SlotPtr, n_samples: Int, cols: Int, indptr: Int, indices: Int) raises:
    """TfidfTransformer.fit's idf_ (use_idf), each column by `tfidf_idf` of the rows of the CSR that store it, on this
    library's column (lane w830: the counts and the logarithms on the device on a GPU column)."""
    var smooth = _w(slot, TF_W_SMOOTH, 1.0) != 0.0
    slot[].idf = List[Float32](length=cols, fill=Float32(0))
    var idf_at = Int(slot[].idf.unsafe_ptr())
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        tfidf_fit_device(n_samples, cols, indptr, indices, smooth, idf_at)
        return
    var df = List[Int]()
    csr_document_frequency(n_samples, cols, indptr, indices, df)
    var df_at = Int(df.unsafe_ptr())
    var items = (cols + _CONVERT_BLOCK - 1) // _CONVERT_BLOCK

    # one weight per column (one float32 word each), blocks of columns on the host's cores (audit w550-a17a: was one
    # serial loop over the columns)
    def _block(t: Int) {imm idf_at, imm df_at, imm cols, imm n_samples, imm smooth}:
        var w = _F32P(unsafe_from_address=idf_at)
        var d = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=df_at)
        for c in range(t * _CONVERT_BLOCK, min((t + 1) * _CONVERT_BLOCK, cols)):  # one block's columns
            w[unsafe_offset=c] = tfidf_idf(n_samples, d[unsafe_offset=c], smooth)

    if items > 0:
        host_parallelize(_block, items, cols * 16)
    _ = len(df)  # read through its address by the tasks above


def _not_fitted(slot: _SlotPtr, what: String) raises:
    """scikit-learn's `check_is_fitted` words (its default message names "this estimator" whatever the method:
    `what` is kept for the callers' reading only)."""
    _ = what
    raise Error("NotFittedError: This " + tf_kind_name(slot[].kind) + " instance is not fitted yet. Call 'fit' with "
        + "appropriate arguments before using this estimator.")


def _count_fit(slot: _SlotPtr, call: _CallPtr, transform: Bool) raises:
    """CountVectorizer / TfidfVectorizer fit and fit_transform (`fit_transform`: the vocabulary, the thresholds, the
    counts; TfidfVectorizer then idf_ and the weights)."""
    var held = DocumentRows()
    var codec = CODEC_UTF8
    var a = _analyzer(slot, codec)
    var docs = _documents(slot, call, "fit", held, codec)
    var fixed = _fixed_vocabulary(slot)
    var terms = List[DocTerms]()
    text_doc_terms(a, docs, terms)
    var binary = _w(slot, TF_W_BINARY, 0.0) != 0.0
    if not fixed:
        var v = text_vocabulary(terms)
        if len(v.terms) == 0:
            raise Error("ValueError: empty vocabulary; perhaps the documents only contain stop words")
        text_limit_features(v, docs.count, _w(slot, TF_W_MAX_DF, 1.0), _w(slot, TF_W_MAX_DF + 1, 0.0) != 0.0,
                            _w(slot, TF_W_MIN_DF, 1.0), _w(slot, TF_W_MIN_DF + 1, 1.0) != 0.0,
                            Int(_w(slot, TF_W_MAX_FEATURES, -1.0)), binary)
        slot[].vocab = v^
    slot[].fixed = fixed
    if slot[].kind == TF_KIND_TFIDF_VECTORIZER or _step_call(call):
        _put_csr(slot, text_csr_from_terms[True](terms, slot[].vocab, binary))
    else:
        _put_csr(slot, text_csr_from_terms(terms, slot[].vocab, binary))
    _ = len(held.starts)  # the texts were read through these addresses
    _ = len(held.sizes)
    _ = len(held.owned)
    if slot[].kind == TF_KIND_TFIDF_VECTORIZER:
        var use_idf = _w(slot, TF_W_USE_IDF, 1.0) != 0.0
        if use_idf:
            _fit_idf(slot, docs.count, len(slot[].vocab.terms), Int(slot[].indptr.unsafe_ptr()),
                     Int(slot[].indices.unsafe_ptr()))
        else:
            slot[].idf = List[Float32]()
        slot[].fit_norm = Int(_w(slot, TF_W_NORM, 1.0))
        slot[].fit_sublinear = _w(slot, TF_W_SUBLINEAR, 0.0) != 0.0
        if transform:
            _tfidf_values(slot, use_idf, slot[].fit_norm, slot[].fit_sublinear, _answer_slots(slot, call))
    slot[].fitted = True


def _count_transform(slot: _SlotPtr, call: _CallPtr) raises:
    if not slot[].fitted:
        # TfidfVectorizer.transform: check_is_fitted(msg="The TF-IDF vectorizer is not fitted") (idf_ needs a fit);
        # CountVectorizer.transform: `_check_vocabulary` (a given vocabulary serves unfitted)
        if slot[].kind == TF_KIND_TFIDF_VECTORIZER:
            raise Error("NotFittedError: The TF-IDF vectorizer is not fitted")
        if not _fixed_vocabulary(slot):
            raise Error("NotFittedError: Vocabulary not fitted or provided")
        slot[].fixed = True
    var held = DocumentRows()
    var codec = CODEC_UTF8
    var a = _analyzer(slot, codec)
    var docs = _documents(slot, call, "transform", held, codec)
    var binary = _w(slot, TF_W_BINARY, 0.0) != 0.0
    if slot[].kind == TF_KIND_TFIDF_VECTORIZER:
        _put_csr(slot, text_csr_transform[True](a, docs, slot[].vocab, binary))
        _tfidf_values(slot, len(slot[].idf) > 0, slot[].fit_norm, slot[].fit_sublinear, _answer_slots(slot, call))
    elif _step_call(call):
        _put_csr(slot, text_csr_transform[True](a, docs, slot[].vocab, binary))
    else:
        _put_csr(slot, text_csr_transform(a, docs, slot[].vocab, binary))
    _ = len(held.starts)  # the texts were read through these addresses
    _ = len(held.sizes)
    _ = len(held.owned)


def _hashing_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """HashingVectorizer.transform: the hashed counts, then `normalize` (the row body without idf)."""
    var held = DocumentRows()
    var codec = CODEC_UTF8
    var a = _analyzer(slot, codec)
    var docs = _documents(slot, call, "transform", held, codec)
    var n_features = Int(_w(slot, TF_W_N_FEATURES, 1048576.0))
    var alternate = _w(slot, TF_W_ALTERNATE, 1.0) != 0.0
    var binary = _w(slot, TF_W_BINARY, 0.0) != 0.0
    var norm = Int(_w(slot, TF_W_NORM, 1.0))
    if norm != TFIDF_NORM_NONE:
        _put_csr(slot, text_hash_documents[True](a, docs, n_features, alternate, binary))
        _tfidf_values(slot, False, norm, False, _answer_slots(slot, call))
    elif _step_call(call):
        _put_csr(slot, text_hash_documents[True](a, docs, n_features, alternate, binary))
    else:
        _put_csr(slot, text_hash_documents(a, docs, n_features, alternate, binary))
    _ = len(held.starts)  # the texts were read through these addresses
    _ = len(held.sizes)
    _ = len(held.owned)


def _hashing_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """HashingVectorizer.fit / partial_fit: the parameters checked (`_validate_ngram_range`, the pattern), nothing kept
    but `fitted`."""
    var codec = CODEC_UTF8
    _ = _analyzer(slot, codec)
    if call[].y.given() and not _step_call(call):  # (a step's X is checked where it is read, by its transform)
        var held = DocumentRows()
        _ = _documents(slot, call, "fit", held, codec)
    slot[].fitted = True


# ---------------------------------------------------------------- numeric X (TfidfTransformer, inverse_transform)


def _dense_value(x: MemberMatrix, k: Int) raises -> Float64:
    var d = x.dtype & 255
    if d == MEMBER_F32:
        return Float64(_F32P(unsafe_from_address=_view_address(x, 4))[unsafe_offset=k])
    if d == MEMBER_F64:
        return _F64P(unsafe_from_address=_view_address(x, 8))[unsafe_offset=k]
    if d == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=_view_address(x, 4))[unsafe_offset=k])
    if d == MEMBER_I64:
        return Float64(_I64P(unsafe_from_address=_view_address(x, 8))[unsafe_offset=k])
    raise Error("TypeError: X must be a numeric array (float32, float64, int32 or int64) or a sparse matrix")


@always_inline
def _dense_word[d: Int](base: Int, k: Int) -> Float64:
    """Element k of a dense X whose element type `d` (MEMBER_F32 / _F64 / _I32 / _I64) is chosen once, at compile time,
    by `_matrix`: the row bodies have no run-time branch on it."""
    comptime if d == MEMBER_F32:
        return Float64(_F32P(unsafe_from_address=base)[unsafe_offset=k])
    elif d == MEMBER_F64:
        return _F64P(unsafe_from_address=base)[unsafe_offset=k]
    elif d == MEMBER_I32:
        return Float64(_I32P(unsafe_from_address=base)[unsafe_offset=k])
    else:
        return Float64(_I64P(unsafe_from_address=base)[unsafe_offset=k])


def _dense_csr[d: Int, WEIGHTS: Bool](mut m: TextCsr, base: Int):
    """A dense X's nonzero entries (csr_array(X) drops the zeros; a NaN is stored) as the CSR of `m`, rows on the host's
    cores: each row's count, a scan of the offsets, each row written in place (audit w550-a17a: was one serial walk of
    every element with the element type branched and the view's address rebuilt per element)."""
    var rows = m.rows
    var cols = m.cols
    var ptr_at = Int(m.indptr.unsafe_ptr())

    def _count(r: Int) {imm base, imm cols, imm ptr_at}:
        var c = 0
        for j in range(cols):  # one row's columns
            if _dense_word[d](base, r * cols + j) != 0.0:
                c += 1
        _I64P(unsafe_from_address=ptr_at)[unsafe_offset=r + 1] = Int64(c)

    host_parallelize(_count, rows, rows * cols)
    for r in range(rows):  # the row starts (a scan)
        m.indptr[r + 1] = m.indptr[r] + m.indptr[r + 1]
    var nnz = Int(m.indptr[rows])
    m.indices = List[Int32](length=nnz, fill=Int32(0))
    var dat_at = text_csr_values[WEIGHTS](m, nnz)
    var ind_at = Int(m.indices.unsafe_ptr())

    def _place(r: Int) {imm base, imm cols, imm ptr_at, imm ind_at, imm dat_at}:
        var at = Int(_I64P(unsafe_from_address=ptr_at)[unsafe_offset=r])
        var ind = _I32P(unsafe_from_address=ind_at)
        for j in range(cols):  # one row's columns, ascending
            var v = _dense_word[d](base, r * cols + j)
            if v != 0.0:
                ind[unsafe_offset=at] = Int32(j)
                text_csr_put[WEIGHTS](dat_at, at, v)
                at += 1

    host_parallelize(_place, rows, rows * cols)


def _matrix[WEIGHTS: Bool](call: _CallPtr) raises -> TextCsr:
    """X as a CSR, its stored values as given (a dense float64 X keeps its words: DictVectorizer.inverse_transform
    answers them) or, with WEIGHTS, as the float32 words TF-IDF weighs in place (one rounding of a wider X): the
    admitted CSR block's rows copied, or a dense X's nonzero entries, rows on the host's
    cores (audit w550-a17a: were serial appends)."""
    var m = TextCsr()
    var x = call[].x
    m.rows = x.rows
    m.cols = x.cols
    var rows = m.rows
    m.indptr = List[Int64](length=rows + 1, fill=Int64(0))
    if rows <= 0:
        return m^
    if (call[].flags & MEMBER_X_CSR) != 0:
        var block = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=x.data)
        var ptr = _I32P(unsafe_from_address=block[unsafe_offset=0])
        var idx = _I32P(unsafe_from_address=block[unsafe_offset=1])
        var val = _F32P(unsafe_from_address=block[unsafe_offset=2])
        var first = Int64(ptr[unsafe_offset=0])
        for r in range(rows):  # the admitted CSR's int32 offsets widened (from its first row's start)
            m.indptr[r + 1] = Int64(ptr[unsafe_offset=r + 1]) - first
        var nnz = Int(m.indptr[rows])
        m.indices = List[Int32](length=nnz, fill=Int32(0))
        var dat_at = text_csr_values[WEIGHTS](m, nnz)
        var ind_at = Int(m.indices.unsafe_ptr())

        def _copy(r: Int) {imm ptr, imm idx, imm val, imm first, imm ind_at, imm dat_at}:
            var ind = _I32P(unsafe_from_address=ind_at)
            var at = Int(Int64(ptr[unsafe_offset=r]) - first)
            for k in range(Int(ptr[unsafe_offset=r]), Int(ptr[unsafe_offset=r + 1])):  # one row's stored entries (ascending: the admission's)
                ind[unsafe_offset=at] = idx[unsafe_offset=k]
                comptime if WEIGHTS:
                    _F32P(unsafe_from_address=dat_at)[unsafe_offset=at] = val[unsafe_offset=k]  # float32 to float32: the word itself
                else:
                    _F64P(unsafe_from_address=dat_at)[unsafe_offset=at] = Float64(val[unsafe_offset=k])
                at += 1

        host_parallelize(_copy, rows, nnz)
        return m^
    if m.cols <= 0:
        return m^
    var d = x.dtype & 255
    if d == MEMBER_F32:
        _dense_csr[MEMBER_F32, WEIGHTS](m, _view_address(x, 4))
    elif d == MEMBER_F64:
        _dense_csr[MEMBER_F64, WEIGHTS](m, _view_address(x, 8))
    elif d == MEMBER_I32:
        _dense_csr[MEMBER_I32, WEIGHTS](m, _view_address(x, 4))
    elif d == MEMBER_I64:
        _dense_csr[MEMBER_I64, WEIGHTS](m, _view_address(x, 8))
    else:
        raise Error("TypeError: X must be a numeric array (float32, float64, int32 or int64) or a sparse matrix")
    return m^


def _transformer_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """TfidfTransformer.fit: n_features_in_ and (use_idf) idf_ from the columns' document frequencies."""
    var m = _matrix[True](call)
    slot[].n_features_in = m.cols
    if _w(slot, TF_W_USE_IDF, 1.0) != 0.0:
        _fit_idf(slot, m.rows, m.cols, Int(m.indptr.unsafe_ptr()), Int(m.indices.unsafe_ptr()))
        _ = len(m.indices)  # read through their addresses above
        _ = len(m.indptr)
    else:
        slot[].idf = List[Float32]()
    slot[].fitted = True


def _transformer_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """TfidfTransformer.transform: X's stored values weighted and normed (a CSR answer whatever X's form)."""
    if not slot[].fitted:
        _not_fitted(slot, "transform")
    var m = _matrix[True](call)
    if m.cols != slot[].n_features_in:
        raise Error("ValueError: X has " + String(m.cols) + " features, but TfidfTransformer is expecting "
            + String(slot[].n_features_in) + " features as input.")
    _put_csr(slot, m^)
    _tfidf_values(slot, len(slot[].idf) > 0, Int(_w(slot, TF_W_NORM, 1.0)), _w(slot, TF_W_SUBLINEAR, 0.0) != 0.0,
                  _answer_slots(slot, call))


# ---------------------------------------------------------------- texts answers


def _put_texts(slot: _SlotPtr, texts: List[String]):
    slot[].names.clear()
    slot[].name_lengths.clear()
    for i in range(len(texts)):  # small-loop(the texts answered)
        var b = texts[i].as_bytes()
        for j in range(len(b)):  # small-loop(one text's bytes)
            slot[].names.append(b[j])
        slot[].name_lengths.append(Int64(len(b)))


def _names(slot: _SlotPtr) raises:
    """get_feature_names_out: the columns' names (the vocabulary in column order; DictVectorizer's feature_names_)."""
    if not slot[].fitted:
        if slot[].kind == TF_KIND_COUNT_VECTORIZER or slot[].kind == TF_KIND_TFIDF_VECTORIZER:
            if not _fixed_vocabulary(slot):
                raise Error("NotFittedError: Vocabulary not fitted or provided")
        else:
            _not_fitted(slot, "get_feature_names_out")
    _put_texts(slot, slot[].vocab.terms)


def _inverse_counts(slot: _SlotPtr, call: _CallPtr) raises:
    """CountVectorizer.inverse_transform (and DictVectorizer's): each row's nonzero columns' names (and, for
    DictVectorizer, the values): names texts, their lengths, each row's count."""
    if not slot[].fitted and not _fixed_vocabulary(slot):
        if slot[].kind == TF_KIND_DICT_VECTORIZER:
            _not_fitted(slot, "inverse_transform")
        raise Error("NotFittedError: Vocabulary not fitted or provided")
    var m = _matrix[False](call)
    var rows = m.rows
    var size = len(slot[].vocab.terms)
    # each row's nonzero count and its first column past the vocabulary (-1 none), rows on the host's cores; the
    # first such column in row order is refused, as the serial walk refused it (audit w550-a17a: was one serial walk)
    var counts = List[Int64](length=rows, fill=Int64(0))
    var bad = List[Int](length=rows, fill=-1)
    var ptr_at = Int(m.indptr.unsafe_ptr())
    var ind_at = Int(m.indices.unsafe_ptr())
    var dat_at = Int(m.data.unsafe_ptr())
    var counts_at = Int(counts.unsafe_ptr())
    var bad_at = Int(bad.unsafe_ptr())

    def _count(r: Int) {imm ptr_at, imm ind_at, imm dat_at, imm counts_at, imm bad_at, imm size}:
        var ip = _I64P(unsafe_from_address=ptr_at)
        var ix = _I32P(unsafe_from_address=ind_at)
        var dv = _F64P(unsafe_from_address=dat_at)
        var c = 0
        for k in range(Int(ip[unsafe_offset=r]), Int(ip[unsafe_offset=r + 1])):  # the row's stored columns, ascending
            if dv[unsafe_offset=k] == 0.0:
                continue  # an explicitly stored zero: scikit-learn reads X.nonzero() (audit w550-a17a)
            if Int(ix[unsafe_offset=k]) >= size:
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=r] = Int(ix[unsafe_offset=k])
                break
            c += 1
        _I64P(unsafe_from_address=counts_at)[unsafe_offset=r] = Int64(c)

    if rows > 0:
        host_parallelize(_count, rows, len(m.data))
    var starts = List[Int](length=rows + 1, fill=0)
    for r in range(rows):  # the first refusal in row order, and the rows' starts (a scan)
        if bad[r] >= 0:
            raise Error("IndexError: index " + String(bad[r]) + " is out of bounds for axis 0 with size "
                + String(size))
        starts[r + 1] = starts[r] + Int(counts[r])
    var total = starts[rows]
    var out = List[String](length=total, fill=String(""))
    slot[].values = List[Float64](length=total, fill=0.0)
    var out_at = Int(out.unsafe_ptr())
    var val_at = Int(slot[].values.unsafe_ptr())
    var starts_at = Int(starts.unsafe_ptr())
    var vocab_at = Pointer(to=slot[].vocab)

    def _fill(r: Int) {imm ptr_at, imm ind_at, imm dat_at, imm out_at, imm val_at, imm starts_at, imm vocab_at}:
        var ip = _I64P(unsafe_from_address=ptr_at)
        var ix = _I32P(unsafe_from_address=ind_at)
        var dv = _F64P(unsafe_from_address=dat_at)
        var names = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=out_at)
        var vals = _F64P(unsafe_from_address=val_at)
        var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=starts_at)[unsafe_offset=r]
        for k in range(Int(ip[unsafe_offset=r]), Int(ip[unsafe_offset=r + 1])):  # the row's nonzero columns, ascending
            if dv[unsafe_offset=k] == 0.0:
                continue
            names[unsafe_offset=at] = vocab_at[].terms[Int(ix[unsafe_offset=k])].copy()
            vals[unsafe_offset=at] = dv[unsafe_offset=k]
            at += 1

    if rows > 0:
        host_parallelize(_fill, rows, total)
    _ = len(m.indptr)  # the tasks read X's CSR and the offsets through their addresses: named past the split
    _ = len(m.indices)
    _ = len(m.data)
    _ = len(starts)
    slot[].counts = counts^
    _put_texts(slot, out)


# ---------------------------------------------------------------- records (FeatureHasher, DictVectorizer)


def _records(call: _CallPtr) raises -> TextRecords:
    var at = _options_at(call)
    if at == 0:
        raise Error("ValueError: Sample sequence X is empty.")
    return text_records_read(at, call[].param_count)


def _hasher_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """FeatureHasher.transform: each sample's (feature, value) entries by input_type, hashed (`text_hash_row`)."""
    var r = _records(call)
    var input_type = Int(_w(slot, TF_W_INPUT, 0.0))
    var n_features = Int(_w(slot, TF_W_N_FEATURES, 1048576.0))
    var alternate = _w(slot, TF_W_ALTERNATE, 1.0) != 0.0
    var n = len(r.kinds)
    if n == 0:
        raise Error("ValueError: Cannot vectorize empty sequence.")
    if input_type == 2 and r.kinds[0] == TF_SAMPLE_TEXT:
        raise Error("ValueError: Samples can not be a single string. The input must be an iterable over iterables "
            + "of strings.")
    var row_cols = List[List[Int]](length=n, fill=List[Int]())
    var row_sums = List[List[Float64]](length=n, fill=List[Float64]())
    var errors = List[String](length=n, fill=String(""))
    var r_at = Pointer(to=r)
    var cols_at = Int(row_cols.unsafe_ptr())
    var sums_at = Int(row_sums.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    # the samples on the host's cores (audit w550-a17a: was one serial loop), each into its own row; the first refusal
    # in sample order is raised, as the serial walk raised it
    def _sample(s: Int) {imm r_at, imm cols_at, imm sums_at, imm errors_at, imm input_type, imm n_features,
                         imm alternate}:
        try:
            var mc = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=cols_at).unsafe_offset(s)
            var ms = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=sums_at).unsafe_offset(s)
            _hasher_sample(r_at[], s, input_type, n_features, alternate, mc[], ms[])
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(s))[] = String(error)

    if n > 0:
        host_parallelize(_sample, n, len(r.items))
    # keep the records alive past the split: the tasks read them through r_at (Mojo frees a local at its last named
    # use, and the work argument above is read before the tasks run; audit w550-a17a)
    _ = len(r.items)
    for s in range(n):  # the first refusal, in sample order
        if errors[s].byte_length() > 0:
            raise Error(errors[s])
    _put_csr(slot, text_csr_of_sums(row_cols, row_sums, n_features, False))


def _hasher_sample(r: TextRecords, s: Int, input_type: Int, n_features: Int, alternate: Bool, mut cols: List[Int],
                   mut sums: List[Float64]) raises:
    """One FeatureHasher sample's (feature, value) entries by input_type, hashed into its row (`text_hash_row`)."""
    var feats = List[String]()
    var vals = List[Float64]()
    for i in range(r.starts[s], r.starts[s + 1]):  # the sample's items
        ref it = r.items[i]
        if input_type == 2:
            if it.tag != TF_ITEM_ELEMENT or it.vkind != TF_VALUE_TEXT:
                raise Error("TypeError: feature names must be strings")
            feats.append(it.text.copy())
            vals.append(1.0)
        else:
            if it.tag != TF_ITEM_ENTRY or (input_type == 0 and r.kinds[s] != TF_SAMPLE_DICT):
                raise Error("TypeError: FeatureHasher(input_type=" + ("'dict'" if input_type == 0 else "'pair'")
                    + ") takes " + ("dicts" if input_type == 0 else "(feature, value) pairs") + " as samples")
            if it.vkind == TF_VALUE_TEXT:
                feats.append(it.key + "=" + it.text)
                vals.append(1.0)
            elif it.vkind == TF_VALUE_NUMBER:
                feats.append(it.key.copy())
                vals.append(it.number)
            else:
                # Cython's `cdef double value = v` (_hashing_fast.pyx) refuses any other value in these words
                var tname = String("NoneType") if it.vkind == TF_VALUE_NONE else (
                    String("list") if it.vkind == TF_VALUE_TEXTS else it.text.copy())
                raise Error("TypeError: must be real number, not " + tname)
    text_hash_row(feats, vals, n_features, alternate, cols, sums)


def _dict_vocab(slot: _SlotPtr, feats: List[List[String]]):
    """DictVectorizer.fit's feature_names_ (first-seen order, sorted with sort=True) and vocabulary_."""
    var v = TextVocab()
    for s in range(len(feats)):  # the samples, in order
        for j in range(len(feats[s])):  # the sample's features
            if feats[s][j] not in v.index:
                v.index[feats[s][j].copy()] = len(v.terms)
                v.terms.append(feats[s][j].copy())
    if _w(slot, TF_W_SORT, 1.0) != 0.0:
        sort(v.terms)
        v.index = Dict[String, Int]()
        for i in range(len(v.terms)):  # the sorted names' positions
            v.index[v.terms[i].copy()] = i
    slot[].vocab = v^


def _separator(slot: _SlotPtr) raises -> String:
    var t = _tail(slot)
    return t.encoding.copy() if len(slot[].words) >= TF_TAIL_FIRST else String("=")


def _dict_transform(slot: _SlotPtr, call: _CallPtr, fitting: Bool, fit_words: Bool) raises:
    """DictVectorizer.fit / transform / fit_transform: the entries (`dict_vectorizer_features`), the names, the matrix
    (each row's columns ascending, a repeated feature kept twice as scipy keeps it; sparse=False sums them densely)."""
    var r = _records(call)
    if len(r.kinds) == 0:
        raise Error("ValueError: Sample sequence X is empty.")
    var feats = List[List[String]]()
    var values = List[List[Float64]]()
    # fit refuses in `fit`'s words, fit_transform and transform in `_transform`'s (scikit-learn's two loops)
    dict_vectorizer_features(r, _separator(slot), feats, values, fit_words)
    if fitting:
        _dict_vocab(slot, feats)
        slot[].fitted = True
    elif not slot[].fitted:
        _not_fitted(slot, "transform")
    var cols = len(slot[].vocab.terms)
    var sparse = _w(slot, TF_W_SPARSE, 1.0) != 0.0
    var n = len(feats)
    var row_cols = List[List[Int]](length=n, fill=List[Int]())
    var row_sums = List[List[Float64]](length=n, fill=List[Float64]())
    var feats_at = Pointer(to=feats)
    var values_at = Pointer(to=values)
    var vocab_at = Pointer(to=slot[].vocab)
    var cols_at = Int(row_cols.unsafe_ptr())
    var sums_at = Int(row_sums.unsafe_ptr())

    # the samples' rows on the host's cores, each into its own row (audit w550-a17a: was one serial loop); the
    # vocabulary is only read
    def _row(s: Int) {imm feats_at, imm values_at, imm vocab_at, imm cols_at, imm sums_at}:
        ref fs = feats_at[][s]
        ref vs = values_at[][s]
        var keys = List[Int]()
        for j in range(len(fs)):  # the sample's features with a column (others dropped, as transform drops them)
            var at = vocab_at[].index.get(fs[j])
            if at:
                keys.append(at.value() * (1 << 32) + j)
        sort(keys)
        var mc = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=cols_at).unsafe_offset(s)
        var ms = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=sums_at).unsafe_offset(s)
        for k in range(len(keys)):  # the row's entries, columns ascending (equal columns in input order)
            mc[].append(keys[k] >> 32)
            ms[].append(vs[keys[k] & ((1 << 32) - 1)])

    if n > 0:
        host_parallelize(_row, n, len(r.items))
    _ = len(feats)  # read by the tasks through feats_at / values_at: named past the split
    _ = len(values)
    var c = text_csr_of_sums(row_cols, row_sums, cols, False)
    if sparse:
        _put_csr(slot, c^)
        return
    slot[].dense = List[Float64](length=c.rows * cols, fill=0.0)
    slot[].dense_rows = c.rows
    var dense_at = Int(slot[].dense.unsafe_ptr())
    var ptr_at = Int(c.indptr.unsafe_ptr())
    var ind_at = Int(c.indices.unsafe_ptr())
    var dat_at = Int(c.data.unsafe_ptr())

    # the rows, densely, on the host's cores (repeated columns summed in input order: toarray(); audit w550-a17a: was
    # one serial loop)
    def _fill(r2: Int) {imm dense_at, imm ptr_at, imm ind_at, imm dat_at, imm cols}:
        var ip = _I64P(unsafe_from_address=ptr_at)
        var ix = _I32P(unsafe_from_address=ind_at)
        var dv = _F64P(unsafe_from_address=dat_at)
        var row = _F64P(unsafe_from_address=dense_at).unsafe_offset(r2 * cols)
        for k in range(Int(ip[unsafe_offset=r2]), Int(ip[unsafe_offset=r2 + 1])):  # one row's entries
            row[unsafe_offset=Int(ix[unsafe_offset=k])] += dv[unsafe_offset=k]

    if c.rows > 0:
        host_parallelize(_fill, c.rows, len(c.data))
    _ = len(c.indptr)  # the tasks read the CSR through its addresses: named past the split
    _ = len(c.indices)
    _ = len(c.data)
    slot[].indptr = List[Int64]()
    slot[].indices = List[Int32]()
    slot[].data = List[Float64]()
    slot[].weights = List[Float32]()
    slot[].shape[0] = Int64(c.rows)
    slot[].shape[1] = Int64(cols)


def _dict_restrict(slot: _SlotPtr, call: _CallPtr) raises:
    """DictVectorizer.restrict(support, indices=False): X is the support, a boolean mask (U8 / bool, or an int 0 / 1
    array without indices) or the kept positions (indices=True: option word 0 is 1); the kept names keep their order."""
    if not slot[].fitted:
        _not_fitted(slot, "restrict")
    var opt = _options_at(call)
    var by_index = opt != 0 and _F64P(unsafe_from_address=opt)[unsafe_offset=0] != 0.0
    var x = call[].x
    var n = x.rows * x.cols if x.given() else 0
    var keep = List[Int]()
    for k in range(n):  # the support's elements
        var v: Float64
        if (x.dtype & 255) == MEMBER_U8 or (x.dtype & 255) == 16:  # 16: MEMBER_BOOL, one byte an element
            v = Float64(_U8P(unsafe_from_address=_view_address(x, 1))[unsafe_offset=k])
        else:
            v = _dense_value(x, k)
        if by_index:
            # scikit-learn reads `feature_names_[i]`, a list: a negative index counts from the end, one past either end
            # is Python's list IndexError (audit w550-a17a)
            var j = Int(v)
            var size = len(slot[].vocab.terms)
            if j < 0:
                j += size
            if j < 0 or j >= size:
                raise Error("IndexError: list index out of range")
            keep.append(j)
        elif v != 0.0:
            keep.append(k)
    var v2 = TextVocab()
    for i in range(len(keep)):  # the kept names, in the support's order
        var name = slot[].vocab.terms[keep[i]].copy()
        if name not in v2.index:
            v2.index[name.copy()] = len(v2.terms)
            v2.terms.append(name^)
    slot[].vocab = v2^


# ---------------------------------------------------------------- NEW, EXPORT, IMPORT


def _new(call: _CallPtr) raises:
    if call[].param_count < 1 or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES member takes its kind and its NEW words")
    var words = _F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=0])
    if kind < TF_KIND_COUNT_VECTORIZER or kind > TF_KIND_DICT_VECTORIZER:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown TEXT_FEATURES member kind " + String(kind))
    var slot = TfSlot()
    slot.kind = kind
    for i in range(call[].param_count):  # small-loop(the NEW words, once per construction)
        slot.words.append(words[unsafe_offset=i])
    call[].state = _STORE.mint(slot^)


def _texts_view(mut buffer: List[UInt8]) -> MemberMatrix:
    return MemberMatrix(Int(buffer.unsafe_ptr()), 1 if len(buffer) > 0 else 0, len(buffer), MEMBER_U8)


def _fitted_blocks(slot: _SlotPtr):
    slot[].vocab_bytes.clear()
    slot[].vocab_lengths.clear()
    for i in range(len(slot[].vocab.terms)):  # the vocabulary's texts in column order
        var b = slot[].vocab.terms[i].as_bytes()
        for j in range(len(b)):  # small-loop(one term's bytes)
            slot[].vocab_bytes.append(b[j])
        slot[].vocab_lengths.append(Int64(len(b)))
    slot[].idf_out = List[Float64](capacity=len(slot[].idf))
    for c in range(len(slot[].idf)):  # idf_ widened (exact)
        slot[].idf_out.append(Float64(slot[].idf[c]))
    slot[].scalars[0] = 1.0 if slot[].fitted else 0.0
    slot[].scalars[1] = Float64(len(slot[].vocab.terms))
    slot[].scalars[2] = 1.0 if slot[].fixed else 0.0
    slot[].scalars[3] = Float64(slot[].n_features_in)
    slot[].scalars[4] = Float64(slot[].fit_norm)
    slot[].scalars[5] = 1.0 if slot[].fit_sublinear else 0.0


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    var block = call[].block
    var walked = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    if walked:
        # the SAVE walk: the fitted blocks only. Lane w723: it gave the last call's answers too, and raised at idf_ for
        # every class that has none, so no text vectorizer was saved or copied
        if block < 0 or block >= TF_SAVED_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES member has " + String(TF_SAVED_COUNT) + " saved blocks")
        block = MEMBER_BLOCK_SCALARS if block == TF_SAVED_COUNT - 1 else TF_B_VOCAB + block
    if walked and block == TF_B_IDF:
        _fitted_blocks(slot)
        var n = len(slot[].idf_out)  # none: no TF-IDF, use_idf=False or unfitted
        call[].dst = MemberMatrix(Int(slot[].idf_out.unsafe_ptr()), 1 if n > 0 else 0, n, MEMBER_F64)
    elif block == TF_B_INDPTR:
        call[].dst = MemberMatrix(Int(slot[].indptr.unsafe_ptr()), 1, len(slot[].indptr), MEMBER_I64)
    elif block == TF_B_INDICES:
        call[].dst = MemberMatrix(Int(slot[].indices.unsafe_ptr()), 1, len(slot[].indices), MEMBER_I32)
    elif block == TF_B_DATA:
        var asked = _answer_dtype(slot)
        if asked == MEMBER_F32 and len(slot[].weights) > 0:
            # a TF-IDF (or normed hashing) answer asked in float32: its own words, never widened
            call[].dst = MemberMatrix(Int(slot[].weights.unsafe_ptr()), 1, len(slot[].weights), MEMBER_F32)
        else:
            _answer_values(slot)
            call[].dst = _typed_view(slot, slot[].data, 1, len(slot[].data), asked)
    elif block == TF_B_SHAPE:
        call[].dst = MemberMatrix(Int(slot[].shape.unsafe_ptr()), 1, 2, MEMBER_I64)
    elif block == TF_B_DENSE:
        var cols = Int(slot[].shape[1])
        call[].dst = _typed_view(slot, slot[].dense, slot[].dense_rows, cols, _answer_dtype(slot))
    elif block == TF_B_NAMES:
        call[].dst = _texts_view(slot[].names)
    elif block == TF_B_NAME_LENGTHS:
        call[].dst = MemberMatrix(Int(slot[].name_lengths.unsafe_ptr()), 1, len(slot[].name_lengths), MEMBER_I64)
    elif block == TF_B_VOCAB:
        _fitted_blocks(slot)
        call[].dst = _texts_view(slot[].vocab_bytes)
    elif block == TF_B_VOCAB_LENGTHS:
        _fitted_blocks(slot)
        call[].dst = MemberMatrix(Int(slot[].vocab_lengths.unsafe_ptr()), 1, len(slot[].vocab_lengths), MEMBER_I64)
    elif block == TF_B_IDF:
        if slot[].kind != TF_KIND_TFIDF_VECTORIZER and slot[].kind != TF_KIND_TFIDF_TRANSFORMER:
            raise Error("AttributeError: '" + tf_kind_name(slot[].kind) + "' object has no attribute 'idf_'")
        if not slot[].fitted:
            raise Error("NotFittedError: " + tf_kind_name(slot[].kind) + " is not fitted yet. Call 'fit' with "
                + "appropriate arguments before using this attribute.")
        if len(slot[].idf) == 0:  # a fit with use_idf=False
            raise Error("AttributeError: '" + tf_kind_name(slot[].kind) + "' object has no attribute 'idf_'")
        _fitted_blocks(slot)
        call[].dst = MemberMatrix(Int(slot[].idf_out.unsafe_ptr()), 1, len(slot[].idf_out), MEMBER_F64)
    elif block == TF_B_COUNTS:
        call[].dst = MemberMatrix(Int(slot[].counts.unsafe_ptr()), 1, len(slot[].counts), MEMBER_I64)
    elif block == TF_B_VALUES:
        call[].dst = MemberMatrix(Int(slot[].values.unsafe_ptr()), 1, len(slot[].values), MEMBER_F64)
    elif block == MEMBER_BLOCK_SCALARS:
        _fitted_blocks(slot)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, TF_SCALAR_COUNT, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES member has no block " + String(block))
    call[].block = block
    call[].out_cols = TF_SAVED_COUNT


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """RESTORE: the fitted blocks back (the vocabulary's texts and lengths, idf_, the scalars), each of its element
    type; DONE checks the vocabulary's texts against their lengths and idf_ against the columns (transform reads
    idf_ at each stored column)."""
    var x = call[].x
    var block = call[].block
    var n = x.rows * x.cols if x.given() else 0
    if n > 0:
        var want = MEMBER_U8 if block == TF_B_VOCAB else (MEMBER_I64 if block == TF_B_VOCAB_LENGTHS else MEMBER_F64)
        if not x.dense_host(want):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES member's block " + String(block) + " is not of its element type")
    if block == TF_B_VOCAB:
        slot[].vocab_bytes = List[UInt8](length=n, fill=UInt8(0))
        if n > 0:
            unsafe_memcpy(dest=slot[].vocab_bytes.unsafe_ptr(), src=_U8P(unsafe_from_address=x.data), count=n)
    elif block == TF_B_VOCAB_LENGTHS:
        slot[].vocab_lengths.clear()
        for k in range(n):  # the terms' byte counts
            slot[].vocab_lengths.append(_I64P(unsafe_from_address=x.data)[unsafe_offset=k])
    elif block == TF_B_IDF:
        slot[].idf.clear()
        for k in range(n):  # idf_ (float32 words widened by EXPORT: narrowed back exactly)
            slot[].idf.append(Float32(_F64P(unsafe_from_address=x.data)[unsafe_offset=k]))
    elif block == MEMBER_BLOCK_SCALARS:
        if n != TF_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the TEXT_FEATURES scalars block is " + String(TF_SCALAR_COUNT) + " words")
        var p = _F64P(unsafe_from_address=x.data)
        slot[].fitted = p[unsafe_offset=0] != 0.0
        slot[].fixed = p[unsafe_offset=2] != 0.0
        for k in range(TF_SCALAR_COUNT):  # small-loop(the scalars, once per import)
            # (norm=None is -1: x_prep/tfidf_body.mojo TFIDF_NORM_NONE)
            if not (p[unsafe_offset=k] >= (-1.0 if k == 4 else 0.0) and p[unsafe_offset=k] <= 2147483647.0):
                raise Error("ValueError: mojolearn: a text vectorizer's saved scalar " + String(k) + " is "
                    + String(p[unsafe_offset=k]) + "; the state is damaged")
        slot[].n_features_in = Int(p[unsafe_offset=3])
        slot[].fit_norm = Int(p[unsafe_offset=4])
        slot[].fit_sublinear = p[unsafe_offset=5] != 0.0
        slot[].scalars[1] = p[unsafe_offset=1]
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var v = TextVocab()
    var at = 0
    for i in range(len(slot[].vocab_lengths)):  # the terms cut from the texts
        var m = Int(slot[].vocab_lengths[i])
        if m < 0 or at + m > len(slot[].vocab_bytes):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TEXT_FEATURES vocabulary's lengths exceed its texts")
        var term = String(from_utf8=Span(slot[].vocab_bytes)[at : at + m])
        v.index[term.copy()] = i
        v.terms.append(term^)
        at += m
    var columns = slot[].n_features_in if slot[].kind == TF_KIND_TFIDF_TRANSFORMER else len(v.terms)
    if (at != len(slot[].vocab_bytes) or len(v.terms) != Int(slot[].scalars[1])
            or (len(slot[].idf) > 0 and len(slot[].idf) != columns)):
        raise Error("ValueError: mojolearn: a saved " + tf_kind_name(slot[].kind) + " holds " + String(len(v.terms))
            + " terms and " + String(len(slot[].idf)) + " idf_ values for " + String(Int(slot[].scalars[1]))
            + " saved terms; the state is damaged")
    slot[].vocab = v^


# ---------------------------------------------------------------- the entry


def _call(slot: _SlotPtr, call: _CallPtr, query: Int) raises:
    var kind = slot[].kind
    if query == TF_Q_NAMES:
        _names(slot)
        return
    if kind == TF_KIND_COUNT_VECTORIZER or kind == TF_KIND_TFIDF_VECTORIZER:
        if query == TF_Q_FIT:
            _count_fit(slot, call, False)
        elif query == TF_Q_FIT_TRANSFORM:
            _count_fit(slot, call, True)
        elif query == TF_Q_TRANSFORM:
            _count_transform(slot, call)
        elif query == TF_Q_INVERSE:
            _inverse_counts(slot, call)
        else:
            member_unsupported(tf_kind_name(kind), MEMBER_OP_TRANSFORM)
    elif kind == TF_KIND_HASHING_VECTORIZER:
        if query == TF_Q_FIT or query == TF_Q_PARTIAL_FIT:
            _hashing_fit(slot, call)
        elif query == TF_Q_TRANSFORM or query == TF_Q_FIT_TRANSFORM:
            if query == TF_Q_FIT_TRANSFORM:
                _hashing_fit(slot, call)
            _hashing_transform(slot, call)
        else:
            member_unsupported(tf_kind_name(kind), MEMBER_OP_TRANSFORM)
    elif kind == TF_KIND_TFIDF_TRANSFORMER:
        if query == TF_Q_FIT:
            _transformer_fit(slot, call)
        elif query == TF_Q_FIT_TRANSFORM:
            _transformer_fit(slot, call)
            _transformer_transform(slot, call)
        elif query == TF_Q_TRANSFORM:
            _transformer_transform(slot, call)
        else:
            member_unsupported(tf_kind_name(kind), MEMBER_OP_TRANSFORM)
    elif kind == TF_KIND_FEATURE_HASHER:
        if query == TF_Q_FIT:
            slot[].fitted = True
        elif query == TF_Q_TRANSFORM or query == TF_Q_FIT_TRANSFORM:
            _hasher_transform(slot, call)
        else:
            member_unsupported(tf_kind_name(kind), MEMBER_OP_TRANSFORM)
    else:
        if query == TF_Q_FIT:
            _dict_transform(slot, call, True, True)
        elif query == TF_Q_FIT_TRANSFORM:
            _dict_transform(slot, call, True, False)
        elif query == TF_Q_TRANSFORM:
            _dict_transform(slot, call, False, False)
        elif query == TF_Q_INVERSE:
            _inverse_counts(slot, call)
        elif query == TF_Q_RESTRICT:
            _dict_restrict(slot, call)
        else:
            member_unsupported(tf_kind_name(kind), MEMBER_OP_TRANSFORM)


def _asked_kind(call: _CallPtr) raises -> Int:
    """The kind of the state asked, or of the NEW words of one not made yet (-1: neither is given)."""
    if call[].state != 0:
        return _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].kind
    if call[].params and call[].param_count >= 1:
        return Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
    return -1


@always_inline
def _vectorizer(kind: Int) -> Bool:
    """A class whose X is documents."""
    return kind >= TF_KIND_COUNT_VECTORIZER and kind <= TF_KIND_HASHING_VECTORIZER


@always_inline
def _step_call(call: _CallPtr) -> Bool:
    """A FIT or a TRANSFORM of a step of a composition, whose answer is float32 words: not one of the named methods
    (TRANSFORM with a query)."""
    return (call[].flags & MEMBER_FAMILY_QUERY) == 0


def _step_outputs(call: _CallPtr) raises:
    """OUTPUTS of the transform of a class that is a step of a composition: a vectorizer's columns are its vocabulary's or
    `n_features`, TfidfTransformer's are its X's; the records' classes' outputs are data-sized."""
    var kind = _asked_kind(call)
    if (kind != TF_KIND_TFIDF_TRANSFORMER and not _vectorizer(kind)) or call[].flags != MEMBER_OP_TRANSFORM:
        raise Error("NotImplementedError: mojolearn core: a TEXT_FEATURES member's outputs are data-sized: call the "
            + "method with mojolearn_member_call_named and read its RESULT")
    call[].out_cols = call[].x.cols
    if call[].state != 0:
        var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if kind == TF_KIND_HASHING_VECTORIZER:
            call[].out_cols = Int(_w(slot, TF_W_N_FEATURES, 1048576.0))
        elif kind != TF_KIND_TFIDF_TRANSFORMER:
            call[].out_cols = len(slot[].vocab.terms)
        elif slot[].fitted:
            call[].out_cols = slot[].n_features_in
    call[].out_dtype = MEMBER_F32


def _step_fit(slot: _SlotPtr, call: _CallPtr) raises:
    """FIT as a step of a composition. With `fit_output` TRANSFORM the training rows' answer is made too, from the one
    analysis of the documents (`_count_fit`)."""
    var answers = call[].fit_output == MEMBER_OP_TRANSFORM
    if slot[].kind == TF_KIND_TFIDF_TRANSFORMER:
        _transformer_fit(slot, call)
        if answers:
            _transformer_transform(slot, call)
    elif slot[].kind == TF_KIND_HASHING_VECTORIZER:
        _hashing_fit(slot, call)
        if answers:
            _hashing_transform(slot, call)
    else:
        _count_fit(slot, call, answers)
    if answers:
        _step_answer(slot, call)


def _step_transform(slot: _SlotPtr, call: _CallPtr) raises:
    """TRANSFORM as a step of a composition."""
    if slot[].kind == TF_KIND_TFIDF_TRANSFORMER:
        _transformer_transform(slot, call)
    elif slot[].kind == TF_KIND_HASHING_VECTORIZER:
        _hashing_transform(slot, call)
    else:
        _count_transform(slot, call)
    _step_answer(slot, call)


def _step_answer(slot: _SlotPtr, call: _CallPtr) raises:
    """The state's answer to a step of a composition: its own float32 words. Where the next step asked it in slots, nothing
    more (`_answer_slots`: they are there). With no dst, the CSR as the four fields of the caller's result list (what a next
    step that reads a CSR is handed, core/member_chain.mojo `member_step_csr`); else the dense rows, each written by one
    host task: its zeros, then its stored entries."""
    var rows = Int(slot[].shape[0])
    var cols = Int(slot[].shape[1])
    if csr_slots_asked(call[].dst) and request_int(call[].dst.data, 0) < 0:
        return
    if not call[].dst.given() and call[].result_sink != 0:
        sparse_csr_words(call[].result_sink, rows, cols, slot[].indptr, slot[].indices, slot[].weights)
        return
    var dst = call[].dst
    if dst.home != MEMBER_HOME_HOST or (dst.dtype & 255) != MEMBER_F32 or dst.rows != rows or dst.cols != cols:
        raise Error("TypeError: a " + tf_kind_name(slot[].kind) + " member writes transform as host float32 rows of "
            + String(cols) + " columns")
    if rows * cols == 0:
        return
    var base = _view_address(dst, 4)
    var stride = dst.stride
    var ptr_at = Int(slot[].indptr.unsafe_ptr())
    var ind_at = Int(slot[].indices.unsafe_ptr())
    var val_at = Int(slot[].weights.unsafe_ptr())

    def _row(r: Int) {imm base, imm stride, imm cols, imm ptr_at, imm ind_at, imm val_at}:
        var into = _F32P(unsafe_from_address=base + 4 * r * stride)
        for j in range(cols):  # one row's columns
            into[unsafe_offset=j] = Float32(0)
        var ptr = _I64P(unsafe_from_address=ptr_at)
        for k in range(Int(ptr[unsafe_offset=r]), Int(ptr[unsafe_offset=r + 1])):  # one row's stored entries
            var c = Int(_I32P(unsafe_from_address=ind_at)[unsafe_offset=k])
            into[unsafe_offset=c] += _F32P(unsafe_from_address=val_at)[unsafe_offset=k]  # (a place stored twice: their sum)

    host_parallelize(_row, rows, rows * cols)
    _ = len(slot[].weights)  # read through its address by the tasks above


def _step_bits(call: _CallPtr) raises -> Int:
    """What a class answers as a step of a composition; of a kind not known yet (the family's union), what any does. On a GPU
    column the classes whose values are weighed there leave the CSR there (MEMBER_DEVICE_DST_CSR); counts and signed hash
    counts are made on the host, like every text here, and go up once, with the step that reads them."""
    var kind = _asked_kind(call)
    if kind > TF_KIND_TFIDF_TRANSFORMER:
        return 0
    var bits = MEMBER_CAN_FIT | MEMBER_IGNORES_Y | MEMBER_WRITES_CSR | MEMBER_FIT_WRITES_CSR
    if kind < 0 or kind == TF_KIND_TFIDF_TRANSFORMER:
        bits |= MEMBER_CAN_X_CSR
    if _vectorizer(kind):
        bits |= MEMBER_X_TEXTS | MEMBER_X_DOCUMENTS
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kind == TF_KIND_TFIDF_TRANSFORMER or kind == TF_KIND_TFIDF_VECTORIZER:
            bits |= MEMBER_DEVICE_DST_CSR
        elif kind == TF_KIND_HASHING_VECTORIZER and call[].state != 0:
            if _w(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state)), TF_W_NORM, 1.0) >= 0.0:
                bits |= MEMBER_DEVICE_DST_CSR
    return bits


def _tf_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # The steps of a composition (lane w1095: FIT, and TRANSFORM with no query, `_step_answer`): TfidfTransformer, whose
        # X is a matrix, and (audit w1095a) the vectorizers, whose X is documents; the records' classes' X no composition holds
        return _CAPABILITIES | _step_bits(call)
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _step_outputs(call)
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_EXPORT:
        _export(slot, call)
        return 0
    if operation == MEMBER_OP_IMPORT:
        _import(slot, call)
        return 0
    if operation != MEMBER_OP_TRANSFORM or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        if slot[].kind <= TF_KIND_TFIDF_TRANSFORMER and operation == MEMBER_OP_FIT:
            _step_fit(slot, call)
            return 0
        if slot[].kind <= TF_KIND_TFIDF_TRANSFORMER and operation == MEMBER_OP_TRANSFORM:
            _step_transform(slot, call)
            return 0
        member_unsupported(tf_kind_name(slot[].kind), operation)
    _call(slot, call, call[].block)
    return 0


def tf_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the TEXT_FEATURES family (schema `MEMBER_ABI`)."""
    try:
        var word = _tf_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1

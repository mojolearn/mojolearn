# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TEXT FEATURE EXTRACTION, THE BODIES (lane w550-a17, 2026-12-20): scikit-learn 1.9.1's text vectorizers and
hashers (sklearn/feature_extraction/text.py, _hash.py, _hashing_fast.pyx, _dict_vectorizer.py) written once, on the
tokenizer family's Unicode code (no second table):

  THE ANALYZER (`TextAnalyzer`, `text_analyze`)  a document's bytes decoded (UTF-8 with `decode_error`:
        tokenizer/tokenizer_text.mojo `utf8_decode_into`, CPython's decoder), then `_preprocess`: str.lower()
        (StepTables `append_lower`, each character's full lowercase, and CPython's Final_Sigma rule here) and the
        accent strip (`text_strip_accents_unicode` / `_ascii`: NFKD by tokenizer/impl/unicode_nfc.mojo `normalize_form`,
        then the characters of nonzero canonical combining class, or every non-ASCII one, dropped), then
          word     the token pattern's matches (tokenizer/impl/regex.mojo THE PYTHON DIALECT, `re.findall`), the stop
                   words removed, word n-grams joined by one space (`_word_ngrams`)
          char     runs of two or more white-space characters made one space (`\\s\\s+`), character n-grams
          char_wb  the same, then each white-space-separated word padded with one space each side, its n-grams
                   (`_char_wb_ngrams`, a word shorter than n counted once)
  THE VOCABULARY (`text_vocabulary`)  every document's distinct features and counts (in parallel over documents),
        merged by hash shard (in parallel over shards: each feature lands in exactly one shard), the union sorted by
        code point (scikit-learn's `sorted(vocabulary.items())`; UTF-8 byte order is code point order), the document
        and term frequencies, then `max_df` / `min_df` / `max_features` (`_limit_features`)
  THE MATRIX (`text_csr_from_terms`, `text_csr_transform`)  CSR, each row's columns ascending, its counts exact
  HASHING (`text_hash_index`)  MurmurHash3 x86 32 of the feature's UTF-8 bytes, seed 0 (core/murmur3.mojo), the column
        abs(h) % n_features (-2**31 to (2**31 - 1 - (n_features - 1)) % n_features), the sign of h with
        alternate_sign; duplicates in a row summed in their input order (`sum_duplicates`, explicit zeros kept)
  RECORDS (`TextRecords`, `text_records_read`)  DictVectorizer's / FeatureHasher's samples as the parameter hook
        packed them from the caller's nested value (tokenizer/text_features_schema.mojo)
  STRINGS  `text_strip_tags` (re.sub(r"<([^>]+)>", " ", s) as a scan), the two accent strips

PARALLEL. Documents are independent: the analysis, the per-document counts and the CSR rows run on the host's cores
(core/host_parallel.mojo), each worker with its own regex scratch; the merge runs per hash shard. Every result is
independent of the worker count and the order the workers finish: features are keyed by their text, the vocabulary is
sorted, a row's columns are sorted, counts are exact integers.

HOST WORK BY NATURE (strings): the same statements on the CPU column and inside a GPU column's library; the numeric
part, TF-IDF's weights and norms, is x_prep/tfidf_body.mojo's, which the GPU column runs on the device.
"""
from std.builtin.sort import sort
from std.memory import unsafe_memcpy
from std.math import nan
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from core.murmur3 import murmur3_x86_32, murmur3_signed
from tokenizer.impl.regex import (
    Regex, RegexScratch, regex_compile_python, regex_find_all_python, python_space_ranges, set_has, property_set,
    set_union,
)
from tokenizer.impl.unicode_steps import StepTables, char_at, UC_MN, UC_ME, UC_CF, UC_LM, UC_SK, UC_LT
from tokenizer.impl.unicode_nfc import normalize_form, combining_class, utf8_append_codepoint
from tokenizer.tokenizer_text import utf8_decode_into
from tokenizer.english_stop_words import english_stop_words

comptime TF_ANALYZER_WORD = 0
comptime TF_ANALYZER_CHAR = 1
comptime TF_ANALYZER_CHAR_WB = 2
comptime TF_STRIP_NONE = 0
comptime TF_STRIP_ASCII = 1
comptime TF_STRIP_UNICODE = 2
#: the merge's hash shards (each feature in exactly one; a fixed count, so nothing depends on the core count)
comptime TF_SHARDS = 16
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _wb_ignorable() -> List[Int]:
    """Word_Break MidLetter, MidNumLet and Single_Quote (Unicode 16.0.0 WordBreakProperty.txt) as range pairs: with
    Mn, Me, Cf, Lm and Sk the Case_Ignorable property (DerivedCoreProperties.txt) CPython's Final_Sigma reads."""
    return [0x27, 0x27, 0x2E, 0x2E, 0x3A, 0x3A, 0xB7, 0xB7, 0x387, 0x387, 0x55F, 0x55F, 0x5F4, 0x5F4, 0x2018, 0x2019,
            0x2024, 0x2024, 0x2027, 0x2027, 0xFE13, 0xFE13, 0xFE52, 0xFE52, 0xFE55, 0xFE55, 0xFF07, 0xFF07, 0xFF0E,
            0xFF0E, 0xFF1A, 0xFF1A]


# ---------------------------------------------------------------- strings


@always_inline
def text_of(src: Span[UInt8, _], a: Int, b: Int) -> String:
    """The UTF-8 text of `src[a:b]` (whole characters)."""
    return String(StringSlice(unsafe_from_utf8=src[a:b]))


def text_bytes(text: String) -> List[UInt8]:
    var out = List[UInt8](capacity=text.byte_length())
    var b = text.as_bytes()
    for i in range(len(b)):  # small-loop(one text's bytes)
        out.append(b[i])
    return out^


def _is_ascii(src: Span[UInt8, _]) -> Bool:
    for i in range(len(src)):  # one pass over the text's bytes
        if src[i] >= 0x80:
            return False
    return True


def text_strip_accents_unicode(mut tables: StepTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """scikit-learn's `strip_accents_unicode(s)`: an ASCII text as it is; else NFKD, then every character whose
    canonical combining class is not 0 dropped (`unicodedata.combining(c)`)."""
    if not _is_ascii(src):
        tables.need_characters()
        tables.need_forms()
    return strip_accents_unicode_loaded(tables, src)


def strip_accents_unicode_loaded(tables: StepTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """`text_strip_accents_unicode` on tables already loaded (the vectorizers' workers read one shared copy)."""
    var out = List[UInt8](capacity=len(src))
    if _is_ascii(src):
        out.extend(src)
        return out^
    var nfkd = normalize_form[True, False](tables.forms, src)
    var i = 0
    while i < len(nfkd):  # one pass over the decomposed text's characters
        var c = char_at(Span(nfkd), i)
        if c[0] < 0 or combining_class(tables.forms, c[0]) == 0:
            for k in range(c[1]):  # small-loop(the bytes of one character)
                out.append(nfkd[i + k])
        i += c[1]
    return out^


def text_strip_accents_ascii(mut tables: StepTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """scikit-learn's `strip_accents_ascii(s)`: NFKD, then every non-ASCII character dropped
    (`.encode("ASCII", "ignore")`)."""
    if not _is_ascii(src):
        tables.need_characters()
        tables.need_forms()
    return strip_accents_ascii_loaded(tables, src)


def strip_accents_ascii_loaded(tables: StepTables, src: Span[UInt8, _]) raises -> List[UInt8]:
    """`text_strip_accents_ascii` on tables already loaded."""
    var out = List[UInt8](capacity=len(src))
    if _is_ascii(src):
        out.extend(src)
        return out^
    var nfkd = normalize_form[True, False](tables.forms, src)
    for i in range(len(nfkd)):  # one pass over the decomposed text's bytes
        if nfkd[i] < 0x80:
            out.append(nfkd[i])
    return out^


def text_strip_tags(src: Span[UInt8, _]) -> List[UInt8]:
    """scikit-learn's `strip_tags(s)`: re.compile(r"<([^>]+)>").sub(" ", s), as a scan: at each `<` (left to right)
    the match runs to the first `>` after at least one other character; each match becomes one space; the text resumes
    after it. A `<` with no such `>` is kept (and no later `<` can match either)."""
    var out = List[UInt8](capacity=len(src))
    var n = len(src)
    var i = 0
    while i < n:  # one pass over the text's bytes
        if src[i] == 60 and i + 1 < n and src[i + 1] != 62:
            var j = i + 2
            while j < n and src[j] != 62:  # the run of characters before the first '>'
                j += 1
            if j < n:
                out.append(32)
                i = j + 1
                continue
        out.append(src[i])
        i += 1
    return out^


# ---------------------------------------------------------------- the analyzer


struct TextAnalyzer(Movable):
    """A vectorizer's analysis settings and the tables they read, built once per fit or transform; read (never
    written) by every worker."""

    var analyzer: Int
    var lowercase: Bool
    var strip: Int
    var ngram_lo: Int
    var ngram_hi: Int
    var policy: Int
    var regex: Regex
    var stop: Dict[String, Int]
    var has_stop: Bool
    var tables: StepTables
    var space: List[Int]
    var cased: List[Int]
    var ignorable: List[Int]

    def __init__(out self):
        self.analyzer = TF_ANALYZER_WORD
        self.lowercase = True
        self.strip = TF_STRIP_NONE
        self.ngram_lo = 1
        self.ngram_hi = 1
        self.policy = 0
        self.regex = Regex()
        self.stop = Dict[String, Int]()
        self.has_stop = False
        self.tables = StepTables()
        self.space = List[Int]()
        self.cased = List[Int]()
        self.ignorable = List[Int]()


def text_analyzer_build(analyzer: Int, lowercase: Bool, strip: Int, ngram_lo: Int, ngram_hi: Int, policy: Int,
                        pattern: String, has_pattern: Bool, stop: List[String], stop_english: Bool,
                        has_stop: Bool) raises -> TextAnalyzer:
    """The analyzer of these settings, its tables loaded and its pattern compiled once (scikit-learn's
    `build_analyzer`): `_validate_ngram_range`'s refusal first, then the pattern (word only: at most one capturing
    group, in scikit-learn's words)."""
    if ngram_lo > ngram_hi:
        raise Error("ValueError: Invalid value for ngram_range=(" + String(ngram_lo) + ", " + String(ngram_hi)
            + ") lower boundary larger than the upper boundary.")
    var a = TextAnalyzer()
    a.analyzer = analyzer
    a.lowercase = lowercase
    a.strip = strip
    a.ngram_lo = ngram_lo
    a.ngram_hi = ngram_hi
    a.policy = policy
    a.tables.need_characters()
    if strip != TF_STRIP_NONE:
        a.tables.need_forms()
    a.space = python_space_ranges()
    if lowercase:
        a.cased = set_union(set_union(property_set(String("Lowercase"), a.tables, False),
                                      property_set(String("Uppercase"), a.tables, False)),
                            a.tables.category_ranges(1 << UC_LT))
        a.ignorable = set_union(a.tables.category_ranges((1 << UC_MN) | (1 << UC_ME) | (1 << UC_CF) | (1 << UC_LM)
                                                        | (1 << UC_SK)), _wb_ignorable())
    if analyzer == TF_ANALYZER_WORD:
        if not has_pattern:
            raise Error("TypeError: token_pattern is None: the word analyzer needs a pattern (a tokenizer callable "
                + "is not called; give token_pattern)")
        a.regex = regex_compile_python(pattern, a.tables)
        if a.regex.n_groups > 1:
            raise Error("ValueError: More than 1 capturing group in token pattern. Only a single group should be "
                + "captured.")
        if has_stop:
            var words = english_stop_words() if stop_english else stop.copy()
            for k in range(len(words)):  # small-loop(the stop list, once per analyzer)
                a.stop[words[k].copy()] = 1
            a.has_stop = True
    return a^


def _final_sigma(a: TextAnalyzer, cps: List[Int], i: Int) -> Bool:
    """CPython's `handle_capital_sigma`: a cased character before (case-ignorable ones skipped) and none after."""
    var j = i - 1
    while j >= 0 and set_has(a.ignorable, cps[j]):  # the case-ignorable characters before
        j -= 1
    if j < 0 or not set_has(a.cased, cps[j]):
        return False
    j = i + 1
    while j < len(cps) and set_has(a.ignorable, cps[j]):  # the case-ignorable characters after
        j += 1
    return j == len(cps) or not set_has(a.cased, cps[j])


def text_lower(a: TextAnalyzer, src: Span[UInt8, _]) raises -> List[UInt8]:
    """str.lower() of a valid UTF-8 text: each character's full lowercase (StepTables `append_lower`, the tokenizer's
    one table), U+03A3 by the Final_Sigma rule."""
    var out = List[UInt8](capacity=len(src))
    if _is_ascii(src):
        for i in range(len(src)):  # one pass over an ASCII text
            var b = src[i]
            out.append(b + 32 if b >= 65 and b <= 90 else b)
        return out^
    var cps = List[Int](capacity=len(src))
    var i = 0
    while i < len(src):  # one pass: the code points
        var c = char_at(src, i)
        cps.append(c[0])
        i += c[1]
    for k in range(len(cps)):  # one pass over the code points
        if cps[k] == 0x3A3:
            utf8_append_codepoint(out, 0x3C2 if _final_sigma(a, cps, k) else 0x3C3)
        elif cps[k] >= 0:
            a.tables.append_lower(cps[k], out)
    return out^


def text_preprocess(a: TextAnalyzer, src: Span[UInt8, _]) raises -> List[UInt8]:
    """scikit-learn's `_preprocess`: lower first, then the accent strip."""
    var t: List[UInt8]
    if a.lowercase:
        t = text_lower(a, src)
    else:
        t = List[UInt8](capacity=len(src))
        t.extend(src)
    if a.strip == TF_STRIP_UNICODE:
        return strip_accents_unicode_loaded(a.tables, Span(t))
    if a.strip == TF_STRIP_ASCII:
        return strip_accents_ascii_loaded(a.tables, Span(t))
    return t^


def _code_points(src: Span[UInt8, _], mut starts: List[Int]):
    """Each character's byte offset, and len(src) last."""
    starts.clear()
    var i = 0
    while i < len(src):  # one pass over the text's characters
        starts.append(i)
        i += char_at(src, i)[1]
    starts.append(len(src))


def text_white_spaces(a: TextAnalyzer, src: Span[UInt8, _]) -> List[UInt8]:
    """`_white_spaces.sub(" ", text)`: every run of two or more white-space characters (Python's `\\s`) made one
    space; a single one is kept as it is."""
    var out = List[UInt8](capacity=len(src))
    var i = 0
    var n = len(src)
    while i < n:  # one pass over the text's characters
        var c = char_at(src, i)
        if set_has(a.space, c[0]):
            var j = i + c[1]
            var run = 1
            while j < n:  # the rest of the white-space run
                var d = char_at(src, j)
                if not set_has(a.space, d[0]):
                    break
                run += 1
                j += d[1]
            if run >= 2:
                out.append(32)
            else:
                out.extend(src[i:j])
            i = j
            continue
        out.extend(src[i : i + c[1]])
        i += c[1]
    return out^


def _char_ngrams(a: TextAnalyzer, src: Span[UInt8, _], mut feats: List[String]):
    """`_char_ngrams` of the white-space-normalized text (code point n-grams)."""
    var starts = List[Int]()
    _code_points(src, starts)
    var m = len(starts) - 1
    var lo = a.ngram_lo
    if lo == 1:
        for i in range(m):  # every character
            feats.append(text_of(src, starts[i], starts[i + 1]))
        lo = 2
    for n in range(lo, min(a.ngram_hi + 1, m + 1)):  # small-loop(the n-gram lengths)
        for i in range(m - n + 1):  # every start of an n-gram
            feats.append(text_of(src, starts[i], starts[i + n]))


def _char_wb_ngrams(a: TextAnalyzer, src: Span[UInt8, _], mut feats: List[String]):
    """`_char_wb_ngrams`: each word of text.split() padded with one space each side, its n-grams; a padded word no
    longer than n gives itself once and ends the word's n-grams."""
    var n_all = len(src)
    var i = 0
    var word = List[UInt8]()
    var starts = List[Int]()
    while i < n_all:  # the words, one pass
        var c = char_at(src, i)
        if set_has(a.space, c[0]):
            i += c[1]
            continue
        var j = i
        while j < n_all:  # one word's characters
            var d = char_at(src, j)
            if set_has(a.space, d[0]):
                break
            j += d[1]
        word.clear()
        word.append(32)
        word.extend(src[i:j])
        word.append(32)
        _code_points(Span(word), starts)
        var w_len = len(starts) - 1
        for n in range(a.ngram_lo, a.ngram_hi + 1):  # small-loop(the n-gram lengths)
            var offset = 0
            feats.append(text_of(Span(word), starts[0], starts[min(n, w_len)]))
            while offset + n < w_len:  # the word's later n-grams
                offset += 1
                feats.append(text_of(Span(word), starts[offset], starts[offset + n]))
            if offset == 0:
                break
        i = j


def _word_ngrams(a: TextAnalyzer, var tokens: List[String], mut feats: List[String]):
    """`_word_ngrams`: the stop words dropped, then n-grams of min_n .. max_n tokens joined by one space."""
    var kept = List[String](capacity=len(tokens))
    for k in range(len(tokens)):  # one pass over the document's tokens
        if a.has_stop and tokens[k] in a.stop:
            continue
        kept.append(tokens[k].copy())
    var lo = a.ngram_lo
    var hi = a.ngram_hi
    if hi == 1:
        for k in range(len(kept)):  # the unigrams
            feats.append(kept[k].copy())
        return
    var m = len(kept)
    if lo == 1:
        for k in range(m):  # the unigrams first, as scikit-learn lists them
            feats.append(kept[k].copy())
        lo = 2
    for n in range(lo, min(hi + 1, m + 1)):  # small-loop(the n-gram lengths)
        for i in range(m - n + 1):  # every start of an n-gram
            var g = kept[i].copy()
            for j in range(i + 1, i + n):  # small-loop(one n-gram's later tokens)
                g += " "
                g += kept[j]
            feats.append(g^)


def text_analyze(a: TextAnalyzer, raw: Span[UInt8, _], mut scratch: RegexScratch, mut feats: List[String]) raises:
    """The features of one document (`build_analyzer()(doc)`), appended to `feats`."""
    var decoded = List[UInt8](capacity=len(raw))
    if len(raw) > 0:
        utf8_decode_into(Int(raw.unsafe_ptr()), len(raw), a.policy, decoded)
    var text = text_preprocess(a, Span(decoded))
    if a.analyzer == TF_ANALYZER_WORD:
        var found = List[Int]()
        regex_find_all_python(a.regex, Span(text), scratch, found)  # an empty text may still match an empty token
        var tokens = List[String](capacity=len(found) // 2)
        for k in range(0, len(found), 2):  # the matches, in order
            tokens.append(text_of(Span(text), found[k], found[k + 1]))
        _word_ngrams(a, tokens^, feats)
    elif a.analyzer == TF_ANALYZER_CHAR:
        var t = text_white_spaces(a, Span(text))
        _char_ngrams(a, Span(t), feats)
    else:
        var t = text_white_spaces(a, Span(text))
        _char_wb_ngrams(a, Span(t), feats)


# ---------------------------------------------------------------- documents and their counts


struct DocTerms(Copyable, Movable, Defaultable):
    """One document's distinct features (first-occurrence order), their counts and hash shards, or its refusal."""

    var keys: List[String]
    var counts: List[Int]
    var shards: List[Int]
    var error: String

    def __init__(out self):
        self.keys = List[String]()
        self.counts = List[Int]()
        self.shards = List[Int]()
        self.error = String("")


@always_inline
def text_shard(key: String) -> Int:
    """The merge shard of a feature: its MurmurHash3, seed 0, modulo TF_SHARDS (the same on every machine)."""
    var b = key.as_bytes()
    return Int(murmur3_x86_32(Int(b.unsafe_ptr()), len(b), UInt32(0)) % UInt32(TF_SHARDS))


@fieldwise_init
struct TextDocs(ImplicitlyCopyable, Movable):
    """The documents a call reads, where the caller has them: `at` the address of one Int address a document, `sizes` of one
    Int byte count a document (core/member_csr_x.mojo DocumentRows' words), kept by the caller. No text is copied."""

    var at: Int
    var sizes: Int
    var count: Int

    def bytes(self) -> Int:
        """The documents' bytes together, the work of an analysis: one addition a document."""
        var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=self.sizes)
        var total = 0
        for k in range(self.count):  # small-loop(the documents: one size each)
            total += sizes.unsafe_load(k)
        return total


def text_doc_terms(a: TextAnalyzer, docs: TextDocs, mut terms: List[DocTerms]) raises:
    """Every document's distinct features and counts, analyzed on the host's cores; the first refusal (in document order) is
    raised."""
    var n = docs.count
    terms.clear()
    for _ in range(n):  # small-loop(one empty record per document)
        terms.append(DocTerms())
    var a_at = Pointer(to=a)
    var terms_at = Int(terms.unsafe_ptr())

    def _doc(k: Int) {imm a_at, imm terms_at, imm docs}:
        var mine = MutPointer[DocTerms, MutUntrackedOrigin](unsafe_from_address=terms_at).unsafe_offset(k)
        try:
            var scratch = RegexScratch()
            var feats = List[String]()
            var starts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=docs.at)
            var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=docs.sizes)
            var raw = Span(unsafe_ptr=_U8P(unsafe_from_address=starts.unsafe_load(k)), length=sizes.unsafe_load(k))
            text_analyze(a_at[], raw, scratch, feats)
            var seen = Dict[String, Int]()
            for f in range(len(feats)):  # the document's features: their counts, first occurrence kept
                var at = seen.get(feats[f])
                if at:
                    mine[].counts[at.value()] += 1
                else:
                    seen[feats[f].copy()] = len(mine[].keys)
                    mine[].keys.append(feats[f].copy())
                    mine[].counts.append(1)
                    mine[].shards.append(text_shard(feats[f]))
        except error:
            mine[].error = String(error)

    if n > 0:
        host_parallelize(_doc, n, docs.bytes())
    for k in range(n):  # the first refusal, in document order
        if terms[k].error.byte_length() > 0:
            raise Error(terms[k].error)


struct TextVocab(Copyable, Movable, Defaultable):
    """A vocabulary: the features in column order, their index, and (fitted) document and term frequencies."""

    var terms: List[String]
    var index: Dict[String, Int]
    var df: List[Int]
    var tf: List[Int]

    def __init__(out self):
        self.terms = List[String]()
        self.index = Dict[String, Int]()
        self.df = List[Int]()
        self.tf = List[Int]()


struct _Shard(Copyable, Movable, Defaultable):
    var index: Dict[String, Int]
    var terms: List[String]
    var df: List[Int]
    var tf: List[Int]

    def __init__(out self):
        self.index = Dict[String, Int]()
        self.terms = List[String]()
        self.df = List[Int]()
        self.tf = List[Int]()


#: One term's look-up in a table of terms, in scalar operations (core/host_predict_threads.mojo's unit): its bytes
#: hashed, a probe, its bytes compared.
comptime _TERM_WORK = 192


def _terms_held(terms: List[DocTerms]) -> Int:
    """The documents' distinct features together (what the passes below read), one length a document."""
    var held = 0
    for k in range(len(terms)):  # small-loop(the documents: one length each)
        held += len(terms[k].keys)
    return held


def text_vocabulary(terms: List[DocTerms]) -> TextVocab:
    """The union of every document's features, sorted by code point, with each one's document frequency (the
    documents holding it) and term frequency (its count over all documents). One hash shard per worker: shard t
    takes the features whose `text_shard` is t from every document, in document order; the shards hold disjoint
    features, so their union sorted is the answer whatever ran first."""
    var shards = List[_Shard]()
    for _ in range(TF_SHARDS):  # small-loop(the shards)
        shards.append(_Shard())
    var shards_at = Int(shards.unsafe_ptr())
    var terms_at = Pointer(to=terms)
    var n = len(terms)

    def _shard(t: Int) {imm shards_at, imm terms_at, imm n}:
        var mine = MutPointer[_Shard, MutUntrackedOrigin](unsafe_from_address=shards_at).unsafe_offset(t)
        for k in range(n):  # every document, in order
            ref d = terms_at[][k]
            for j in range(len(d.keys)):  # the document's distinct features
                if d.shards[j] != t:
                    continue
                var at = mine[].index.get(d.keys[j])
                if at:
                    mine[].df[at.value()] += 1
                    mine[].tf[at.value()] += d.counts[j]
                else:
                    mine[].index[d.keys[j].copy()] = len(mine[].terms)
                    mine[].terms.append(d.keys[j].copy())
                    mine[].df.append(1)
                    mine[].tf.append(d.counts[j])

    host_parallelize(_shard, TF_SHARDS, _terms_held(terms) * (2 * TF_SHARDS + _TERM_WORK))  # every shard tests a term
    var v = TextVocab()
    for t in range(TF_SHARDS):  # small-loop(the shards: their features joined)
        for j in range(len(shards[t].terms)):  # one shard's features
            v.terms.append(shards[t].terms[j].copy())
    sort(v.terms)
    v.df = List[Int](capacity=len(v.terms))
    v.tf = List[Int](capacity=len(v.terms))
    for i in range(len(v.terms)):  # the sorted features: their frequencies and index
        var t = text_shard(v.terms[i])
        var at = shards[t].index.get(v.terms[i])
        var j = at.value() if at else 0
        v.df.append(shards[t].df[j])
        v.tf.append(shards[t].tf[j])
        v.index[v.terms[i].copy()] = i
    return v^


def text_limit_features(mut v: TextVocab, n_doc: Int, max_df: Float64, max_df_int: Bool, min_df: Float64,
                        min_df_int: Bool, max_features: Int, binary: Bool) raises:
    """scikit-learn's `fit_transform` thresholds and `_limit_features` on a sorted vocabulary: max_doc_count = max_df
    (an int) or max_df * n_doc, min_doc_count likewise; a feature is kept when min_doc_count <= df <= max_doc_count;
    then, past max_features kept, the max_features of largest term frequency (the document frequency with `binary`;
    equal frequencies: the earlier feature in sorted order first). The kept features keep their sorted order.
    `max_features` -1: no limit."""
    var high = max_df if max_df_int else identical_mul64(max_df, Float64(n_doc))
    var low = min_df if min_df_int else identical_mul64(min_df, Float64(n_doc))
    if high < low:
        raise Error("ValueError: max_df corresponds to < documents than min_df")
    var keep = List[Bool](length=len(v.terms), fill=False)
    var kept = 0
    for i in range(len(v.terms)):  # one pass: the document-frequency mask
        var d = Float64(v.df[i])
        if d <= high and d >= low:
            keep[i] = True
            kept += 1
    if max_features >= 0 and kept > max_features:
        # (-tfs[mask]).argsort()[:limit]: largest term frequency first. TIES: NumPy's default argsort (introsort, or
        # x86-simd-sort on CPUs that have it) is not stable, and which of the tied terms it keeps depends on the array
        # and on the machine, so scikit-learn's choice among tied terms is not defined; this library takes the earlier
        # term in sorted order, on every machine.
        # With binary=True the frequencies are the binary matrix's sums (scikit-learn fills X.data with 1 first): the
        # document frequencies.
        var order = List[Int](capacity=kept)
        for i in range(len(v.terms)):  # the kept features' positions, ascending
            if keep[i]:
                order.append(i)
        var tf_at = Int(v.df.unsafe_ptr()) if binary else Int(v.tf.unsafe_ptr())

        def larger_first(a: Int, b: Int) {imm tf_at} -> Bool:
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=tf_at)
            return p[unsafe_offset=a] > p[unsafe_offset=b] or (p[unsafe_offset=a] == p[unsafe_offset=b] and a < b)

        var span = Span(unsafe_ptr=order.unsafe_ptr(), length=len(order))
        sort(span, larger_first)
        for i in range(len(keep)):  # one pass: the mask cleared
            keep[i] = False
        for r in range(max_features):  # the max_features most frequent
            keep[order[r]] = True
        kept = max_features
        _ = len(v.tf)
        _ = len(v.df)
    if kept == 0:
        raise Error("ValueError: After pruning, no terms remain. Try a lower min_df or a higher max_df.")
    var out = TextVocab()
    for i in range(len(v.terms)):  # the kept features, in sorted order
        if keep[i]:
            out.index[v.terms[i].copy()] = len(out.terms)
            out.terms.append(v.terms[i].copy())
            out.df.append(v.df[i])
            out.tf.append(v.tf[i])
    v = out^


struct TextCsr(Movable):
    """A CSR result: int64 row starts, int32 columns (ascending in a row), its values in `data` (float64), or, made for
    TF-IDF's weights, in `weights` (float32: the words x_prep/tfidf_body.mojo reads and writes in place). One of the two
    is filled, chosen by the maker's compile-time WEIGHTS."""

    var rows: Int
    var cols: Int
    var indptr: List[Int64]
    var indices: List[Int32]
    var data: List[Float64]
    var weights: List[Float32]

    def __init__(out self):
        self.rows = 0
        self.cols = 0
        self.indptr = List[Int64]()
        self.indices = List[Int32]()
        self.data = List[Float64]()
        self.weights = List[Float32]()


def text_csr_values[WEIGHTS: Bool](mut m: TextCsr, nnz: Int) -> Int:
    """The value words of a CSR of `nnz` entries allocated (float32 `weights` with WEIGHTS, else float64 `data`); their
    address."""
    comptime if WEIGHTS:
        m.weights = List[Float32](length=nnz, fill=Float32(0))
        return Int(m.weights.unsafe_ptr())
    else:
        m.data = List[Float64](length=nnz, fill=0.0)
        return Int(m.data.unsafe_ptr())


@always_inline
def text_csr_put[WEIGHTS: Bool](at: Int, k: Int, v: Float64):
    """Entry k of the value words at `at` (`text_csr_values`' form): v, rounded once to float32 with WEIGHTS."""
    comptime if WEIGHTS:
        _F32P(unsafe_from_address=at)[unsafe_offset=k] = Float32(v)
    else:
        _F64P(unsafe_from_address=at)[unsafe_offset=k] = v


def _sorted_pairs(mut cols: List[Int], mut counts: List[Int]):
    """A row's (column, count) pairs sorted by column (the columns are distinct)."""
    var keys = List[Int](capacity=len(cols))
    for k in range(len(cols)):  # one pass: the pairs as sortable keys
        keys.append(cols[k] * (1 << 32) + counts[k])
    sort(keys)
    for k in range(len(keys)):  # one pass: the pairs back
        cols[k] = keys[k] >> 32
        counts[k] = keys[k] & ((1 << 32) - 1)


def text_csr_from_terms[WEIGHTS: Bool = False](terms: List[DocTerms], v: TextVocab, binary: Bool) -> TextCsr:
    """The count matrix of documents already counted (`text_doc_terms`) on vocabulary `v`: each document's features
    mapped to columns (a feature outside `v` dropped), its columns sorted. Rows in parallel: the sizes, a scan, the
    rows written in place."""
    var n = len(terms)
    var m = TextCsr()
    m.rows = n
    m.cols = len(v.terms)
    var row_cols = List[List[Int]](length=n, fill=List[Int]())
    var row_counts = List[List[Int]](length=n, fill=List[Int]())
    var terms_at = Pointer(to=terms)
    var v_at = Pointer(to=v)
    var cols_at = Int(row_cols.unsafe_ptr())
    var counts_at = Int(row_counts.unsafe_ptr())

    def _row(k: Int) {imm terms_at, imm v_at, imm cols_at, imm counts_at}:
        var mc = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=cols_at).unsafe_offset(k)
        var mn = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=counts_at).unsafe_offset(k)
        ref d = terms_at[][k]
        for j in range(len(d.keys)):  # the document's distinct features
            var at = v_at[].index.get(d.keys[j])
            if at:
                mc[].append(at.value())
                mn[].append(d.counts[j])
        _sorted_pairs(mc[], mn[])

    if n > 0:
        host_parallelize(_row, n, 64 * n + _terms_held(terms) * (_TERM_WORK + 64))  # a term: its look-up, its sort
    _csr_join[WEIGHTS](m, row_cols, row_counts, binary)
    return m^


def _csr_join[WEIGHTS: Bool](mut m: TextCsr, row_cols: List[List[Int]], row_counts: List[List[Int]], binary: Bool):
    """Rows of sorted (column, count) pairs joined into the CSR (the offsets by a scan; counts as float64, or float32
    with WEIGHTS; 1 with binary)."""
    var n = len(row_cols)
    m.indptr = List[Int64](length=n + 1, fill=Int64(0))
    for k in range(n):  # the row starts (a scan)
        m.indptr[k + 1] = m.indptr[k] + Int64(len(row_cols[k]))
    var nnz = Int(m.indptr[n])
    m.indices = List[Int32](length=nnz, fill=Int32(0))
    var dat_at = text_csr_values[WEIGHTS](m, nnz)
    var ind_at = Int(m.indices.unsafe_ptr())
    var ptr_at = Int(m.indptr.unsafe_ptr())
    var rc = Pointer(to=row_cols)
    var rn = Pointer(to=row_counts)

    def _place(k: Int) {imm ind_at, imm dat_at, imm ptr_at, imm rc, imm rn, imm binary}:
        var at = Int(_I64P(unsafe_from_address=ptr_at)[unsafe_offset=k])
        var ind = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ind_at)
        ref cs = rc[][k]
        ref ns = rn[][k]
        for j in range(len(cs)):  # one row's pairs
            ind[unsafe_offset=at + j] = Int32(cs[j])
            text_csr_put[WEIGHTS](dat_at, at + j, 1.0 if binary else Float64(ns[j]))

    if n > 0:
        host_parallelize(_place, n, nnz)


def text_csr_transform[WEIGHTS: Bool = False](a: TextAnalyzer, docs: TextDocs, v: TextVocab, binary: Bool) raises -> TextCsr:
    """CountVectorizer.transform: every document analyzed and counted on vocabulary `v` (`text_doc_terms`, then
    `text_csr_from_terms`)."""
    var terms = List[DocTerms]()
    text_doc_terms(a, docs, terms)
    return text_csr_from_terms[WEIGHTS](terms, v, binary)


# ---------------------------------------------------------------- hashing


@always_inline
def text_hash_index(h: UInt32, n_features: Int) -> Int:
    """The column of a feature hash (`_hashing_fast.transform`): abs(h) % n_features for the signed word h, and for
    h = -2**31 (whose abs is not an int32) (2**31 - 1 - (n_features - 1)) % n_features."""
    var s = murmur3_signed(h)
    if s == -2147483648:
        return (2147483647 - (n_features - 1)) % n_features
    return (s if s >= 0 else -s) % n_features


@always_inline
def text_hash_sign(h: UInt32) -> Float64:
    """`(h >= 0) * 2 - 1` of the signed word."""
    return 1.0 if murmur3_signed(h) >= 0 else -1.0


def text_hash_feature(key: String) -> UInt32:
    """MurmurHash3 x86 32 of the feature's UTF-8 bytes, seed 0 (`murmurhash3_bytes_s32(f.encode("utf-8"), 0)`)."""
    var b = key.as_bytes()
    return murmur3_x86_32(Int(b.unsafe_ptr()), len(b), UInt32(0))


def text_hash_row(feats: List[String], values: List[Float64], n_features: Int, alternate: Bool, mut cols: List[Int],
                  mut sums: List[Float64]):
    """One sample's hashed entries: each (feature, value) to its column with the hash's sign (alternate_sign), then
    the columns sorted with duplicates summed in their input order (`X.sum_duplicates()`: an entry that sums to zero is
    kept, as scipy keeps it). A zero value is skipped before hashing, as `_hashing_fast` skips it."""
    var keys = List[Int](capacity=len(feats))
    var vals = List[Float64](capacity=len(feats))
    for k in range(len(feats)):  # the sample's entries, in input order
        if values[k] == 0.0:
            continue
        var h = text_hash_feature(feats[k])
        var x = values[k]
        if alternate:
            x = x * text_hash_sign(h)
        keys.append(text_hash_index(h, n_features) * (1 << 32) + len(vals))
        vals.append(x)
    sort(keys)
    cols.clear()
    sums.clear()
    for k in range(len(keys)):  # the sorted entries: equal columns summed in input order
        var c = keys[k] >> 32
        var x = vals[keys[k] & ((1 << 32) - 1)]
        if len(cols) > 0 and cols[len(cols) - 1] == c:
            sums[len(sums) - 1] = sums[len(sums) - 1] + x
        else:
            cols.append(c)
            sums.append(x)


def text_hash_documents[WEIGHTS: Bool = False](a: TextAnalyzer, docs: TextDocs, n_features: Int, alternate: Bool,
                                               binary: Bool) raises -> TextCsr:
    """HashingVectorizer's hashed counts (before its norm): every document analyzed and hashed on the host's cores,
    each occurrence one entry of value 1 (input_type 'string'), binary making every stored entry 1."""
    var n = docs.count
    var row_cols = List[List[Int]](length=n, fill=List[Int]())
    var row_sums = List[List[Float64]](length=n, fill=List[Float64]())
    var errors = List[String](length=n, fill=String(""))
    var a_at = Pointer(to=a)
    var cols_at = Int(row_cols.unsafe_ptr())
    var sums_at = Int(row_sums.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def _doc(k: Int) {imm a_at, imm cols_at, imm sums_at, imm errors_at, imm docs, imm n_features, imm alternate}:
        try:
            var scratch = RegexScratch()
            var feats = List[String]()
            var starts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=docs.at)
            var sizes = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=docs.sizes)
            var raw = Span(unsafe_ptr=_U8P(unsafe_from_address=starts.unsafe_load(k)), length=sizes.unsafe_load(k))
            text_analyze(a_at[], raw, scratch, feats)
            var ones = List[Float64](length=len(feats), fill=1.0)
            var mc = MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=cols_at).unsafe_offset(k)
            var ms = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=sums_at).unsafe_offset(k)
            text_hash_row(feats, ones, n_features, alternate, mc[], ms[])
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(k))[] = String(error)

    if n > 0:
        host_parallelize(_doc, n, docs.bytes())
    for k in range(n):  # the first refusal, in document order
        if errors[k].byte_length() > 0:
            raise Error(errors[k])
    return text_csr_of_sums[WEIGHTS](row_cols, row_sums, n_features, binary)


def text_csr_of_sums[WEIGHTS: Bool = False](row_cols: List[List[Int]], row_sums: List[List[Float64]], cols: Int,
                                            binary: Bool) -> TextCsr:
    """Rows of sorted (column, value) pairs joined into a CSR (offsets by a scan), every value 1 with binary; the
    values float64, or float32 with WEIGHTS."""
    var n = len(row_cols)
    var m = TextCsr()
    m.rows = n
    m.cols = cols
    m.indptr = List[Int64](length=n + 1, fill=Int64(0))
    for k in range(n):  # the row starts (a scan)
        m.indptr[k + 1] = m.indptr[k] + Int64(len(row_cols[k]))
    var nnz = Int(m.indptr[n])
    m.indices = List[Int32](length=nnz, fill=Int32(0))
    var dat_at = text_csr_values[WEIGHTS](m, nnz)
    var ind_at = Int(m.indices.unsafe_ptr())
    var ptr_at = Int(m.indptr.unsafe_ptr())
    var rc = Pointer(to=row_cols)
    var rs = Pointer(to=row_sums)

    # the rows written in place on the host's cores (audit w550-a17a: was one serial copy), as `_csr_join` does
    def _place(k: Int) {imm ind_at, imm dat_at, imm ptr_at, imm rc, imm rs, imm binary}:
        var at = Int(_I64P(unsafe_from_address=ptr_at)[unsafe_offset=k])
        var ind = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ind_at)
        ref cs = rc[][k]
        ref vs = rs[][k]
        for j in range(len(cs)):  # one row's pairs
            ind[unsafe_offset=at + j] = Int32(cs[j])
            text_csr_put[WEIGHTS](dat_at, at + j, 1.0 if binary else vs[j])

    if n > 0:
        host_parallelize(_place, n, nnz)
    return m^


# ---------------------------------------------------------------- records (DictVectorizer, FeatureHasher)

comptime TF_SAMPLE_DICT = 0
comptime TF_SAMPLE_LIST = 1
comptime TF_SAMPLE_TEXT = 2
comptime TF_SAMPLE_OTHER = 3
comptime TF_ITEM_ENTRY = 1      # a dict entry (key, value), or a list element that is a (feature, value) pair
comptime TF_ITEM_ELEMENT = 2    # a list element (its value only)
comptime TF_VALUE_NUMBER = 0
comptime TF_VALUE_TEXT = 1
comptime TF_VALUE_NONE = 2
comptime TF_VALUE_TEXTS = 3     # a list / tuple of str
comptime TF_VALUE_OTHER = 4     # anything else: its type's name in `text`
#: words a packed item's header takes (tokenizer/text_features_schema.mojo writes this layout)
comptime TF_ITEM_WORDS = 6


struct TextRecordItem(Copyable, Movable):
    var tag: Int
    var vkind: Int
    var key: String
    var number: Float64
    var text: String
    var subs: List[String]

    def __init__(out self):
        self.tag = 0
        self.vkind = 0
        self.key = String("")
        self.number = 0.0
        self.text = String("")
        self.subs = List[String]()


struct TextRecords(Movable):
    """The caller's samples: each one's kind and its items `items[starts[i] : starts[i + 1]]`."""

    var kinds: List[Int]
    var type_names: List[String]
    var starts: List[Int]
    var items: List[TextRecordItem]

    def __init__(out self):
        self.kinds = List[Int]()
        self.type_names = List[String]()
        self.starts = [0]
        self.items = List[TextRecordItem]()


def _word_text(p: _F64P, mut at: Int, count: Int) -> String:
    """`count` bytes packed eight a word from word `at` (advanced past them) as text."""
    if count <= 0:
        return String("")
    var raw = List[UInt8](length=count, fill=UInt8(0))
    unsafe_memcpy(dest=raw.unsafe_ptr(), src=_U8P(unsafe_from_address=Int(p) + 8 * at), count=count)
    at += (count + 7) // 8
    var t = String(StringSlice(unsafe_from_utf8=Span(raw)))
    return t^


def text_records_read(address: Int, count: Int) raises -> TextRecords:
    """The samples the records hook packed at `address` (`count` words; tokenizer/text_features_schema.mojo, its
    layout): once per call, one pass."""
    var r = TextRecords()
    if count <= 0 or address == 0:
        raise Error("ValueError: Sample sequence X is empty.")
    var p = _F64P(unsafe_from_address=address)
    var at = 1
    var n = Int(p[unsafe_offset=0])
    for _ in range(n):  # the samples, in order
        if at + 3 > count:
            raise Error("mojolearn: internal error (please report it): the records words are short")
        r.kinds.append(Int(p[unsafe_offset=at]))
        var items = Int(p[unsafe_offset=at + 1])
        var name_len = Int(p[unsafe_offset=at + 2])
        at += 3
        r.type_names.append(_word_text(p, at, name_len))
        for _ in range(items):  # the sample's items
            if at + TF_ITEM_WORDS > count:
                raise Error("mojolearn: internal error (please report it): the records words are short")
            var it = TextRecordItem()
            it.tag = Int(p[unsafe_offset=at])
            it.vkind = Int(p[unsafe_offset=at + 1])
            var key_len = Int(p[unsafe_offset=at + 2])
            it.number = p[unsafe_offset=at + 3]
            var text_len = Int(p[unsafe_offset=at + 4])
            var subs = Int(p[unsafe_offset=at + 5])
            at += TF_ITEM_WORDS
            it.key = _word_text(p, at, key_len)
            it.text = _word_text(p, at, text_len)
            for _ in range(subs):  # small-loop(the strs of one list value)
                var sl = Int(p[unsafe_offset=at])
                at += 1
                it.subs.append(_word_text(p, at, sl))
            r.items.append(it^)
        r.starts.append(len(r.items))
    return r^


def text_python_type_text(r: TextRecords, it: TextRecordItem) -> String:
    """`<class 'name'>` of an unsupported value (its type's name as the caller's language gave it)."""
    return "<class '" + it.text + "'>"


def _dict_sample(r: TextRecords, s: Int, separator: String, fitting: Bool, mut fs: List[String],
                 mut vs: List[Float64]) raises:
    """One DictVectorizer sample's entries (`dict_vectorizer_features`)."""
    if r.kinds[s] != TF_SAMPLE_DICT:
        raise Error("AttributeError: '" + r.type_names[s] + "' object has no attribute 'items'")
    for i in range(r.starts[s], r.starts[s + 1]):  # the sample's entries
        ref it = r.items[i]
        if it.vkind == TF_VALUE_TEXT:
            fs.append(it.key + separator + it.text)
            vs.append(1.0)
        elif it.vkind == TF_VALUE_NUMBER:
            fs.append(it.key.copy())
            vs.append(it.number)
        elif it.vkind == TF_VALUE_NONE:
            fs.append(it.key.copy())
            vs.append(nan[DType.float64]())
        elif it.vkind == TF_VALUE_TEXTS:
            for j in range(len(it.subs)):  # the list value's strs
                fs.append(it.key + separator + it.subs[j])
                vs.append(1.0)
        elif it.text == "dict":
            if fitting:
                raise Error("TypeError: Unsupported value type <class 'dict'> for " + it.key + ".\n"
                    + "Mapping objects are not supported.")
            raise Error("TypeError: Unsupported value Type <class 'dict'> for " + it.key + ".\n"
                + "<class 'dict'> objects are not supported.")
        else:
            raise Error("TypeError: Unsupported type " + text_python_type_text(r, it) + " in iterable value. "
                + "Only iterables of string are supported.")


def dict_vectorizer_features(r: TextRecords, separator: String, mut feats: List[List[String]],
                             mut values: List[List[Float64]], fitting: Bool) raises:
    """DictVectorizer's (feature, value) entries of every sample, in order (`fit` / `_transform`): a str value
    `f + separator + v` with 1; a number its feature `f` with the value (None NaN, as numpy's float(None)); a list or
    tuple of str one `f + separator + vv` each with 1; anything else refused in scikit-learn's words. The samples on
    the host's cores, each into its own row; the first refusal in sample order is raised (audit w550-a17a: was one
    serial loop)."""
    var n = len(r.kinds)
    feats = List[List[String]](length=n, fill=List[String]())
    values = List[List[Float64]](length=n, fill=List[Float64]())
    var errors = List[String](length=n, fill=String(""))
    var r_at = Pointer(to=r)
    var sep_at = Pointer(to=separator)
    var feats_at = Int(feats.unsafe_ptr())
    var values_at = Int(values.unsafe_ptr())
    var errors_at = Int(errors.unsafe_ptr())

    def _sample(s: Int) {imm r_at, imm sep_at, imm feats_at, imm values_at, imm errors_at, imm fitting}:
        try:
            var mf = MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=feats_at).unsafe_offset(s)
            var mv = MutPointer[List[Float64], MutUntrackedOrigin](unsafe_from_address=values_at).unsafe_offset(s)
            _dict_sample(r_at[], s, sep_at[], fitting, mf[], mv[])
        except error:
            (MutPointer[String, MutUntrackedOrigin](unsafe_from_address=errors_at).unsafe_offset(s))[] = String(error)

    if n > 0:
        host_parallelize(_sample, n, len(r.items))
    for s in range(n):  # the first refusal, in sample order
        if errors[s].byte_length() > 0:
            raise Error(errors[s])

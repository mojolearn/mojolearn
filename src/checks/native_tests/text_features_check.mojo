# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The TEXT_FEATURES bodies (lane w550-a17, 2026-12-20) against answers that follow from the rules they reproduce,
worked by hand or published by the algorithm's authors:

  * core/murmur3.mojo: MurmurHash3_x86_32's published vectors ("" seed 0 -> 0, "" seed 1 -> 0x514E28B7, "test" ->
    0xBA6BD213, "Hello, world!" -> 0xC0363E43, the quick brown fox -> 0x2E4FF723) and scikit-learn's own
    (murmurhash3_32(b"Hello World!", seed=42) == 3565178, murmurhash3_32("foo") == -156908512); the column rule of
    `_hashing_fast` (abs of the signed hash, and -2**31's special column);
  * tokenizer/impl/regex.mojo THE PYTHON DIALECT: re.findall's spans of the default token pattern over text with a
    two-byte letter, of 'a*' (Python 3.7's empty matches: '', 'aa', ''), of a one-group pattern (the group's span),
    '$' before a final newline; the refusals of (?i), lookahead and a multiple repeat;
  * tokenizer/text_features.mojo: str.lower's final sigma, the accent strips and strip_tags, the word analyzer (stop
    words, bigrams), the vocabulary with max_df, the char_wb n-grams;
  * x_prep/tfidf_body.mojo: idf = ln(5 / 2) + 1 for n = 4, df = 1 with smoothing; one CSR row's l2 TF-IDF.

The fault arms core/sabotage/murmur3_mix.patch and x_prep/sabotage/tfidf_idf.patch each change one step these tests
read (tools/identity_lanes/native_faults.checks). Host code only: no device, no file.
"""
from std.testing import TestSuite, assert_equal, assert_true
from core.murmur3 import murmur3_x86_32, murmur3_signed
from tokenizer.impl.regex import RegexScratch, regex_compile_python, regex_find_all_python
from tokenizer.impl.unicode_steps import StepTables
from tokenizer.text_features import (
    TextAnalyzer, DocTerms, text_analyzer_build, text_analyze, text_lower, text_strip_accents_unicode,
    text_strip_accents_ascii, text_strip_tags, text_doc_terms, text_vocabulary, text_limit_features, text_hash_index,
    text_bytes, TextDocs, TF_ANALYZER_WORD, TF_ANALYZER_CHAR_WB,
)
from x_prep.tfidf_body import tfidf_idf, tfidf_csr_host, csr_document_frequency, TFIDF_NORM_L2


def _hash(text: String, seed: Int) -> UInt32:
    var b = text_bytes(text)
    var h = murmur3_x86_32(Int(b.unsafe_ptr()), len(b), UInt32(seed))
    _ = len(b)  # lane w611a: read through its address by the hash (the last-use rule)
    return h


def test_murmur3_published_vectors() raises:
    assert_equal(Int(_hash(String(""), 0)), 0)
    assert_equal(Int(_hash(String(""), 1)), 0x514E28B7)
    assert_equal(Int(_hash(String("test"), 0)), 0xBA6BD213)
    assert_equal(Int(_hash(String("Hello, world!"), 0)), 0xC0363E43)
    assert_equal(Int(_hash(String("The quick brown fox jumps over the lazy dog"), 0)), 0x2E4FF723)


def test_murmur3_scikit_learn_answers() raises:
    assert_equal(murmur3_signed(_hash(String("Hello World!"), 42)), 3565178)
    assert_equal(murmur3_signed(_hash(String("foo"), 0)), -156908512)
    assert_equal(Int(_hash(String("foo"), 0)), 4138058784)


def test_hash_column_rule() raises:
    # signed -5: column 5; -2**31: (2**31 - 1 - (16 - 1)) % 16 = 2147483632 % 16 = 0
    assert_equal(text_hash_index(UInt32(0xFFFFFFFB), 16), 5)
    assert_equal(text_hash_index(UInt32(0x80000000), 16), 0)
    assert_equal(text_hash_index(UInt32(37), 16), 5)


def _spans(pattern: String, text: String) raises -> List[Int]:
    var tables = StepTables()
    var r = regex_compile_python(pattern, tables)
    var w = RegexScratch()
    var found = List[Int]()
    var b = text_bytes(text)
    regex_find_all_python(r, Span(b), w, found)
    return found^


def test_python_dialect_findall() raises:
    # "Hi, a café! x2": H0 i1 ,2 _3 a4 _5 c6 a7 f8 é9-10 !11 _12 x13 2 14
    var s = _spans(String("(?u)\\b\\w\\w+\\b"), String("Hi, a caf\u00e9! x2"))
    assert_equal(len(s), 6)
    assert_equal(s[0], 0)
    assert_equal(s[1], 2)
    assert_equal(s[2], 6)
    assert_equal(s[3], 11)
    assert_equal(s[4], 13)
    assert_equal(s[5], 15)
    # re.findall('a*', 'baa') == ['', 'aa', '']
    var e = _spans(String("a*"), String("baa"))
    assert_equal(len(e), 6)
    assert_equal(e[0], 0)
    assert_equal(e[1], 0)
    assert_equal(e[2], 1)
    assert_equal(e[3], 3)
    assert_equal(e[4], 3)
    assert_equal(e[5], 3)
    # one group: its span (the first letters)
    var g = _spans(String("(\\w)\\w*"), String("ab cd"))
    assert_equal(len(g), 4)
    assert_equal(g[0], 0)
    assert_equal(g[1], 1)
    assert_equal(g[2], 3)
    assert_equal(g[3], 4)
    # '$' matches before a final newline
    var d = _spans(String("b$"), String("ab\n"))
    assert_equal(len(d), 2)
    assert_equal(d[0], 1)
    assert_equal(d[1], 2)


def test_python_dialect_refusals() raises:
    var patterns: List[String] = ["(?i)ab", "a(?=b)", "a**", "\\p{L}", "(a)\\1"]
    for k in range(len(patterns)):
        var said = String("")
        try:
            _ = _spans(patterns[k], String("ab"))
        except error:
            said = String(error)
        assert_true(said.startswith("ValueError: token_pattern"), patterns[k] + " refused: " + said)


def _text(b: List[UInt8]) -> String:
    return String(StringSlice(unsafe_from_utf8=Span(b)))


def test_lower_final_sigma_and_strips() raises:
    var empty = List[String]()
    var a = text_analyzer_build(TF_ANALYZER_CHAR_WB, True, 0, 1, 1, 0, String(""), False, empty, False, False)
    var src = text_bytes(String("\u039f\u0394\u039f\u03a3 \u03a3A"))
    # final sigma at the word's end; a sigma followed by a cased letter stays medial
    assert_equal(_text(text_lower(a, Span(src))), String("\u03bf\u03b4\u03bf\u03c2 \u03c3a"))
    var tables = StepTables()
    var u = text_bytes(String("caf\u00e9 na\u00efve \u00c5ngstr\u00f6m"))
    assert_equal(_text(text_strip_accents_unicode(tables, Span(u))), String("cafe naive Angstrom"))
    var c = text_bytes(String("cr\u00e8me \u00df \u2460"))
    assert_equal(_text(text_strip_accents_ascii(tables, Span(c))), String("creme  1"))
    var t = text_bytes(String("<p>Hi <b>there</b></p><>"))
    assert_equal(_text(text_strip_tags(Span(t))), String(" Hi  there  <>"))


def test_word_analyzer_stop_words_and_bigrams() raises:
    var empty = List[String]()
    var a = text_analyzer_build(TF_ANALYZER_WORD, True, 0, 1, 1, 0, String("(?u)\\b\\w\\w+\\b"), True, empty, True, True)
    var w = RegexScratch()
    var feats = List[String]()
    var doc = text_bytes(String("The cat and the hat"))
    text_analyze(a, Span(doc), w, feats)
    assert_equal(len(feats), 2)
    assert_equal(feats[0], String("cat"))
    assert_equal(feats[1], String("hat"))
    var b = text_analyzer_build(TF_ANALYZER_WORD, True, 0, 1, 2, 0, String("(?u)\\b\\w+\\b"), True, empty, False, False)
    var f2 = List[String]()
    var doc2 = text_bytes(String("a b c"))
    text_analyze(b, Span(doc2), w, f2)
    assert_equal(len(f2), 5)
    assert_equal(f2[3], String("a b"))
    assert_equal(f2[4], String("b c"))


def test_char_wb_ngrams() raises:
    var empty = List[String]()
    var a = text_analyzer_build(TF_ANALYZER_CHAR_WB, True, 0, 2, 2, 0, String(""), False, empty, False, False)
    var w = RegexScratch()
    var feats = List[String]()
    var doc = text_bytes(String("ab c"))
    text_analyze(a, Span(doc), w, feats)
    assert_equal(len(feats), 5)
    assert_equal(feats[0], String(" a"))
    assert_equal(feats[1], String("ab"))
    assert_equal(feats[2], String("b "))
    assert_equal(feats[3], String(" c"))
    assert_equal(feats[4], String("c "))


def test_vocabulary_and_max_df() raises:
    var empty = List[String]()
    var a = text_analyzer_build(TF_ANALYZER_WORD, True, 0, 1, 1, 0, String("(?u)\\b\\w+\\b"), True, empty, False, False)
    var docs = text_bytes(String("a ba c"))
    var base = Int(docs.unsafe_ptr())
    var starts: List[Int] = [base, base + 3]
    var sizes: List[Int] = [3, 3]
    var terms = List[DocTerms]()
    text_doc_terms(a, TextDocs(Int(starts.unsafe_ptr()), Int(sizes.unsafe_ptr()), 2), terms)
    _ = len(docs)  # lane w611a: read through its address by the call above (the last-use rule)
    _ = len(starts)
    _ = len(sizes)
    var v = text_vocabulary(terms)
    assert_equal(len(v.terms), 3)
    assert_equal(v.terms[0], String("a"))
    assert_equal(v.df[0], 2)
    # max_df = 1 (an int): 'a' (in both documents) is dropped
    text_limit_features(v, 2, 1.0, True, 1.0, True, -1, False)
    assert_equal(len(v.terms), 2)
    assert_equal(v.terms[0], String("b"))
    assert_equal(v.terms[1], String("c"))


def test_max_features_ties_and_binary() raises:
    # documents "a a b" and "b c": term frequencies a 2, b 2, c 1; document frequencies a 1, b 2, c 1 (audit w550-a17a)
    var empty = List[String]()
    var a = text_analyzer_build(TF_ANALYZER_WORD, True, 0, 1, 1, 0, String("(?u)\\b\\w+\\b"), True, empty, False, False)
    var docs = text_bytes(String("a a bb c"))
    var base = Int(docs.unsafe_ptr())
    var starts: List[Int] = [base, base + 5]
    var sizes: List[Int] = [5, 3]
    var terms = List[DocTerms]()
    text_doc_terms(a, TextDocs(Int(starts.unsafe_ptr()), Int(sizes.unsafe_ptr()), 2), terms)
    _ = len(docs)  # lane w611a: read through its address by the call above (the last-use rule)
    _ = len(starts)
    _ = len(sizes)
    var v = text_vocabulary(terms)
    # max_features=1 on counts: a and b tie at 2, the earlier in sorted order is kept
    text_limit_features(v, 2, 1.0, False, 1.0, True, 1, False)
    assert_equal(len(v.terms), 1)
    assert_equal(v.terms[0], String("a"))
    # binary=True: the frequencies are the document frequencies, b (2) is kept
    var w = text_vocabulary(terms)
    text_limit_features(w, 2, 1.0, False, 1.0, True, 1, True)
    assert_equal(len(w.terms), 1)
    assert_equal(w.terms[0], String("b"))
    # max_features=2 with binary: b, then a (tied with c at 1, earlier); kept in sorted order
    var u = text_vocabulary(terms)
    text_limit_features(u, 2, 1.0, False, 1.0, True, 2, True)
    assert_equal(len(u.terms), 2)
    assert_equal(u.terms[0], String("a"))
    assert_equal(u.terms[1], String("b"))


def test_tfidf_idf_and_row() raises:
    # ln(5 / 2) + 1 = 1.916290731874155
    assert_true(abs(Float64(tfidf_idf(4, 1, True)) - 1.916290731874155) < 1e-6)
    # ln(4 / 4) + 1 = 1 exactly
    assert_equal(tfidf_idf(4, 4, True), Float32(1))
    # one row (counts 3, 4 in columns 0, 1; idf 1): l2 -> 0.6, 0.8
    var indptr: List[Int64] = [0, 2]
    var indices: List[Int32] = [0, 1]
    var vals: List[Float32] = [3.0, 4.0]
    var idf: List[Float32] = [1.0, 1.0]
    tfidf_csr_host(1, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(vals.unsafe_ptr()),
                   Int(vals.unsafe_ptr()), Int(idf.unsafe_ptr()), TFIDF_NORM_L2, True, False)
    assert_true(abs(Float64(vals[0]) - 0.6) < 1e-7)
    assert_true(abs(Float64(vals[1]) - 0.8) < 1e-7)
    var df = List[Int]()
    csr_document_frequency(1, 3, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), df)
    # lane w611a: read through their addresses by the two calls above (the last-use rule)
    _ = len(indptr)
    _ = len(indices)
    _ = len(idf)
    assert_equal(df[0], 1)
    assert_equal(df[2], 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

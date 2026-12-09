/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_p3lm1.h: the LM_TOKENIZER family (70: BpeTokenizer, BpeVocabularyTrainer, TrainedBpeVocabulary,
 * lm_corpus.TokenizedCorpus, lm_corpus.TokenBatches) and the functions lm_corpus.prepare / require_vocabulary /
 * tokenizer_for through the C library (lane LM1, pass 3, 2026-12-07), included by capi_smoke.c after its helpers
 * (OK / CHECK / REFUSED / EXPECT_TEXT / last_error). Part "p3lm1".
 *
 * THE DECIDING TEST (docs/plans/C_LIBRARY_NN_SURFACE.md 14 row LM1): no tokenizer fixture existed under
 * checks/oracle_fixtures, so the case loads the vocabulary committed with the fixtures
 * (checks/oracle_fixtures/tokenizer_lm1/ranks.tsv: the 256 single bytes at their own values, then 256 "th",
 * 257 "the", 258 " the", 259 "at", 260 " s", 261 " sat"; n_vocab 263, <|endoftext|> 262) and compares the ids of a
 * stored text with the ids the BPE rule by rank gives over the GPT-2 pre-tokens: "the cat sat on the mat" is "the",
 * " cat", " sat", " on", " the", " mat" -> [257], [32, 99, 259], [261], [32, 111, 110], [258], [32, 109, 259] (each
 * step merges the adjacent pair whose concatenation has the lowest rank: " sat" is " ", s, a, t -> "at" (259) ->
 * " s" (260) -> " sat" (261)). decode(encode(x)) == x is a property; the identity's sha256 is compared between the
 * forms of one table (a trained vocabulary, its tokenizer, the rank file it writes), and its literal value is OWED
 * from Python once (the orchestrator: `BpeTokenizer.from_ranks_file(path).identity["sha256"]`, RESULT RUN OWED).
 * The corpus checks/oracle_fixtures/tokenizer_lm1/corpus.txt (two lines) encodes with that vocabulary to 28 ids:
 * line 1 the 12 above and 10 ("\n"), line 2 [257], [32, 100, 111, 103], [261], [32, 111, 110], [258],
 * [32, 108, 111, 103], [10]; TokenBatches(batch 1, length 4) step 0 reads ids[0:5], step 1 ids[4:9].
 *
 * The C forms (core/schema/lm_tokenizer.json, core/schema/functions/lm_corpus.json): every method is
 * mojolearn_member_call_named op TRANSFORM, flags = query + 1; a text or bytes is X (U8, 1 x n), ids X (I64), a list X
 * (its items back to back) and y (I64 lengths); the outputs are RESULT fields; a STATE OUTPUT is the RESULT field of
 * the output's name holding two int64 words [family, handle] (lane LM1 RESULT WIRING G3: the new state the caller
 * frees). Refusals: the Python doors' words (bindings/tokenizer_public_native_door.mojo,
 * bindings/lm_corpus_public_native_door.mojo; file:line at each case).
 */
#ifndef MOJOLEARN_SMOKE_P3LM1_H
#define MOJOLEARN_SMOKE_P3LM1_H

#include <stdlib.h>
#include <string.h>

enum { LM1_CAP = 4096 };

static const char *const LM1_RANKS = "src/checks/oracle_fixtures/tokenizer_lm1/ranks.tsv";
static const char *const LM1_CORPUS = "src/checks/oracle_fixtures/tokenizer_lm1/corpus.txt";
static const char *const LM1_WRITTEN = "build/capi/lm1_written_ranks.tsv";
static const char *const LM1_CACHE = "build/capi/lm1-cache";
static const char *const LM1_TEXT = "the cat sat on the mat";
static const int64_t LM1_IDS[12] = {257, 32, 99, 259, 261, 32, 111, 110, 258, 32, 109, 259};

/* a state by name from up to 4 named values (TEXT values in texts) */
static int64_t lm1_new(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                       const double *numbers, const int64_t *integers, const char *const *texts, int64_t *family,
                       int64_t *state) {
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named(name, n, n ? keys : NULL, n ? kinds : NULL, n ? numbers : NULL,
                                         n ? integers : NULL, texts, NULL, family, state);
}

/* one method: X (`x`, n elements of x_dtype, NULL: none), y (d int64 lengths, NULL: none), keywords, query; the RESULT
   handle in *result */
static int64_t lm1_call(int64_t family, int64_t state, int64_t query, const void *x, int64_t n, int64_t x_dtype,
                        const int64_t *y, int64_t d, int64_t nk, const char *const *keys, const int64_t *kinds,
                        const double *numbers, const int64_t *integers, const char *const *texts, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_TRANSFORM, x, x ? 1 : 0, x ? n : 0, x_dtype, y,
                                       y ? d : 0, y ? 1 : 0, MOJOLEARN_DTYPE_I64, NULL, 0, MOJOLEARN_DTYPE_F32, nk,
                                       nk ? keys : NULL, nk ? kinds : NULL, nk ? numbers : NULL,
                                       nk ? integers : NULL, texts, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                       NULL, NULL, NULL, NULL, query + 1, NULL, result);
}

/* RESULT field `name` (as stored) into buf of cap bytes: its element count (rows * max(cols, 1)) and *dtype; -1 when
   refused */
static int64_t lm1_field(int64_t result, const char *name, void *buf, int64_t cap, int64_t *dtype) {
    int64_t rows = -1, cols = -1;
    *dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, dtype) != 0) return -1;
    int64_t count = rows * (cols > 0 ? cols : 1);
    int64_t width = (*dtype == MOJOLEARN_DTYPE_U8) ? 1 : (*dtype == MOJOLEARN_DTYPE_I32 ? 4 : 8);
    CHECK(count >= 0 && count * width <= cap, "RESULT field %s: %lld elements do not fit", name, (long long)count);
    if (count < 0 || count * width > cap) return -1;
    if (count > 0 && mojolearn_result_get(result, name, buf, count * width, -1, &rows, &cols, dtype) != 0) return -1;
    return count;
}

/* the int64 view of an integer RESULT field (I32 or I64) */
static int64_t lm1_ints(int64_t result, const char *name, int64_t *out, int64_t cap) {
    static unsigned char raw[LM1_CAP * 8];
    int64_t dtype = -1;
    int64_t count = lm1_field(result, name, raw, (int64_t)sizeof raw, &dtype);
    if (count < 0 || count > cap) return -1;
    for (int64_t i = 0; i < count; i++) {
        if (dtype == MOJOLEARN_DTYPE_I32) {
            int32_t v;
            memcpy(&v, raw + 4 * i, 4);
            out[i] = v;
        } else {
            memcpy(&out[i], raw + 8 * i, 8);
        }
    }
    return count;
}

/* a U8 RESULT field as a NUL-ended string in buf (cap bytes); its byte count, -1 when refused */
static int64_t lm1_bytes(int64_t result, const char *name, char *buf, int64_t cap) {
    int64_t dtype = -1;
    int64_t count = lm1_field(result, name, buf, cap - 1, &dtype);
    CHECK(count < 0 || dtype == MOJOLEARN_DTYPE_U8, "RESULT field %s has dtype %lld (expected U8)", name,
          (long long)dtype);
    buf[count >= 0 ? count : 0] = 0;
    return count;
}

/* a text attribute of a state into buf (cap bytes, NUL-ended) */
static void lm1_text_attribute(const char *estimator, int64_t state, const char *name, char *buf, int64_t cap) {
    int64_t rows = 0, cols = 0, dtype = -1;
    buf[0] = 0;
    if (mojolearn_estimator_attribute(estimator, state, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) {
        CHECK(0, "%s.%s: %s", estimator, name, last_error());
        return;
    }
    CHECK(cols < cap, "%s.%s: %lld bytes", estimator, name, (long long)cols);
    if (cols >= cap) return;
    OK(mojolearn_estimator_attribute(estimator, state, name, buf, cap, -1, &rows, &cols, &dtype));
    buf[cols] = 0;
}

/* an integer scalar attribute (I64) */
static int64_t lm1_int_attribute(const char *estimator, int64_t state, const char *name) {
    int64_t v = -1, rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_estimator_attribute(estimator, state, name, &v, 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
    return v;
}

/* the state output [family, handle] of field `name`; its handle (0 when absent) */
static int64_t lm1_state_output(int64_t result, const char *name, int64_t *family) {
    int64_t words[2] = {-1, 0};
    int64_t count = lm1_ints(result, name, words, 2);
    CHECK(count == 2 && words[1] != 0, "state output %s: %lld words", name, (long long)count);
    *family = words[0];
    return count == 2 ? words[1] : 0;
}

/* encode(text) of a BpeTokenizer state: its ids into out (cap); the id count */
static int64_t lm1_encode(int64_t family, int64_t state, const char *text, int allow, int64_t *out, int64_t cap) {
    int64_t result = 0;
    const char *keys[1] = {"allow_endoftext"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double numbers[1] = {allow ? 1.0 : 0.0};
    int64_t integers[1] = {allow};
    OK(lm1_call(family, state, 1, text, (int64_t)strlen(text), MOJOLEARN_DTYPE_U8, NULL, 0, 1, keys, kinds, numbers,
                integers, NULL, &result));
    int64_t count = result ? lm1_ints(result, "ids", out, cap) : -1;
    if (result) mojolearn_result_free(result);
    return count;
}

/* decode(ids, errors) into buf: the byte count; -1 when refused (the refusal text in last_error) */
static int64_t lm1_decode(int64_t family, int64_t state, const int64_t *ids, int64_t n, const char *errors, char *buf,
                          int64_t cap) {
    int64_t result = 0;
    const char *keys[1] = {"errors"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const char *texts[1] = {errors};
    int64_t rc = lm1_call(family, state, 4, ids, n, MOJOLEARN_DTYPE_I64, NULL, 0, errors ? 1 : 0, keys, kinds,
                          numbers, integers, errors ? texts : NULL, &result);
    if (rc != 0) return -1;
    int64_t count = lm1_bytes(result, "text", buf, cap);
    mojolearn_result_free(result);
    return count;
}

static int lm1_same_ids(const int64_t *got, int64_t n, const int64_t *want, int64_t m) {
    if (n != m) return 0;
    for (int64_t i = 0; i < n; i++)
        if (got[i] != want[i]) return 0;
    return 1;
}

static int64_t lm1_tokenizer_from(const char *path, int64_t *family) {
    int64_t state = 0;
    const char *keys[1] = {"ranks_file"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const char *texts[1] = {path};
    OK(lm1_new("BpeTokenizer", 1, keys, kinds, numbers, integers, texts, family, &state));
    return state;
}

/* ---- BpeTokenizer over the committed vocabulary */
static void lm1_tokenizer(void) {
    int64_t family = -1;
    int64_t state = lm1_tokenizer_from(LM1_RANKS, &family);
    if (!state) return;
    CHECK(lm1_int_attribute("BpeTokenizer", state, "n_vocab") == 263, "BpeTokenizer.n_vocab");
    CHECK(lm1_int_attribute("BpeTokenizer", state, "eot_token") == 262, "BpeTokenizer.eot_token");
    char text[LM1_CAP];
    lm1_text_attribute("BpeTokenizer", state, "vocabulary_source", text, LM1_CAP);
    size_t len = strlen(text);
    CHECK(text[0] == '/' && len > 9 && !strcmp(text + len - 9, "ranks.tsv"),
          "vocabulary_source is the absolute rank file path: %s", text);
    lm1_text_attribute("BpeTokenizer", state, "identity", text, LM1_CAP);
    CHECK(strstr(text, "\"schema\": \"mojolearn.bpe-vocabulary.v1\"") && strstr(text, "\"n_ranks\": 262")
          && strstr(text, "\"n_vocab\": 263") && strstr(text, "\"endoftext_id\": 262") && strstr(text, "\"sha256\": \""),
          "BpeTokenizer.identity: %s", text);

    /* encode: the ids the BPE rule gives (module note) */
    int64_t ids[LM1_CAP];
    int64_t n = lm1_encode(family, state, LM1_TEXT, 0, ids, LM1_CAP);
    CHECK(lm1_same_ids(ids, n, LM1_IDS, 12), "encode(%s): %lld ids, not the expected 12", LM1_TEXT, (long long)n);
    /* allow_endoftext: the special token is one id only when allowed */
    int64_t eot[2] = {257, 262};
    n = lm1_encode(family, state, "the<|endoftext|>", 1, ids, LM1_CAP);
    CHECK(lm1_same_ids(ids, n, eot, 2), "encode('the<|endoftext|>', allow_endoftext=True): %lld ids", (long long)n);
    n = lm1_encode(family, state, "the<|endoftext|>", 0, ids, LM1_CAP);
    int has_eot = 0;
    for (int64_t i = 0; i < n; i++) has_eot |= ids[i] == 262;
    CHECK(n > 2 && !has_eot, "encode('the<|endoftext|>') reads the special token as text (%lld ids)", (long long)n);

    /* decode(encode(x)) == x; decode_bytes the same bytes */
    char back[LM1_CAP];
    int64_t m = lm1_decode(family, state, LM1_IDS, 12, NULL, back, LM1_CAP);
    CHECK(m == (int64_t)strlen(LM1_TEXT) && !strcmp(back, LM1_TEXT), "decode(encode(x)): '%s'", back);
    {
        int64_t result = 0;
        OK(lm1_call(family, state, 3, LM1_IDS, 12, MOJOLEARN_DTYPE_I64, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL,
                    &result));
        m = result ? lm1_bytes(result, "bytes", back, LM1_CAP) : -1;
        CHECK(m == (int64_t)strlen(LM1_TEXT) && !strcmp(back, LM1_TEXT), "decode_bytes: '%s'", back);
        if (result) mojolearn_result_free(result);
    }
    /* <|endoftext|> decodes to its text */
    int64_t only_eot[1] = {262};
    m = lm1_decode(family, state, only_eot, 1, NULL, back, LM1_CAP);
    CHECK(m == 13 && !strcmp(back, "<|endoftext|>"), "decode([262]): '%s'", back);

    /* the error policies (tokenizer/tokenizer_text.mojo, CPython's rule): b'\xff' is an invalid start byte */
    int64_t ff[1] = {255};
    m = lm1_decode(family, state, ff, 1, "replace", back, LM1_CAP);
    CHECK(m == 3 && (unsigned char)back[0] == 0xEF && (unsigned char)back[1] == 0xBF && (unsigned char)back[2] == 0xBD,
          "decode([255], 'replace') is U+FFFD (%lld bytes)", (long long)m);
    m = lm1_decode(family, state, ff, 1, "ignore", back, LM1_CAP);
    CHECK(m == 0, "decode([255], 'ignore') is empty (%lld bytes)", (long long)m);
    m = lm1_decode(family, state, ff, 1, "backslashreplace", back, LM1_CAP);
    CHECK(m == 4 && !strcmp(back, "\\xff"), "decode([255], 'backslashreplace'): '%s'", back);
    REFUSED(lm1_decode(family, state, ff, 1, "strict", back, LM1_CAP) >= 0 ? 0 : 1, "decode([255], 'strict')");
    EXPECT_TEXT("UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte");
    REFUSED(lm1_decode(family, state, ff, 1, "bogus", back, LM1_CAP) >= 0 ? 0 : 1, "decode(errors='bogus')");
    EXPECT_TEXT("ValueError: tokenizer decode requires a builtin UTF-8 error policy");
    /* an id outside [0, n_vocab) (bpe_check_ids) */
    int64_t bad[2] = {257, 263};
    REFUSED(lm1_decode(family, state, bad, 2, NULL, back, LM1_CAP) >= 0 ? 0 : 1, "decode([257, 263])");
    EXPECT_TEXT("ValueError: id 263 at position 1 is outside [0, 263)");

    /* encode_batch: each document alone (encode_batch(docs)[k] == encode(docs[k])) */
    {
        const char *joined = "the catsat on the mat";
        int64_t lengths[2] = {7, 14};
        int64_t result = 0;
        OK(lm1_call(family, state, 2, joined, (int64_t)strlen(joined), MOJOLEARN_DTYPE_U8, lengths, 2, 0, NULL, NULL,
                    NULL, NULL, NULL, &result));
        int64_t all[LM1_CAP], counts[4];
        int64_t n_all = result ? lm1_ints(result, "ids", all, LM1_CAP) : -1;
        int64_t n_counts = result ? lm1_ints(result, "counts", counts, 4) : -1;
        int64_t one[LM1_CAP], two[LM1_CAP];
        int64_t n1 = lm1_encode(family, state, "the cat", 0, one, LM1_CAP);
        int64_t n2 = lm1_encode(family, state, "sat on the mat", 0, two, LM1_CAP);
        CHECK(n_counts == 2 && counts[0] == n1 && counts[1] == n2 && n_all == n1 + n2
              && lm1_same_ids(all, n1, one, n1) && lm1_same_ids(all + n1, n2, two, n2),
              "encode_batch equals encode per document (%lld ids, counts %lld)", (long long)n_all,
              (long long)n_counts);
        if (result) mojolearn_result_free(result);
    }
    /* decode_batch: each sequence's text, its byte count */
    {
        int64_t seqs[2] = {257, 258};
        int64_t lengths[2] = {1, 1};
        int64_t result = 0;
        OK(lm1_call(family, state, 6, seqs, 2, MOJOLEARN_DTYPE_I64, lengths, 2, 0, NULL, NULL, NULL, NULL, NULL,
                    &result));
        int64_t lens[2] = {0, 0};
        int64_t n_lens = result ? lm1_ints(result, "lengths", lens, 2) : -1;
        m = result ? lm1_bytes(result, "text", back, LM1_CAP) : -1;
        CHECK(n_lens == 2 && lens[0] == 3 && lens[1] == 4 && m == 7 && !strcmp(back, "the the"),
              "decode_batch([[257], [258]]): '%s'", back);
        if (result) mojolearn_result_free(result);
    }
    OK(mojolearn_member_free(family, state));

    /* the constructor's refusals (`_bpe_init` :854-860) */
    int64_t none_state = 0;
    REFUSED(lm1_new("BpeTokenizer", 0, NULL, NULL, NULL, NULL, NULL, &family, &none_state), "BpeTokenizer()");
    EXPECT_TEXT("ValueError: BpeTokenizer needs a vocabulary; mojolearn ships none. Use from_ranks_file, from_files or "
                "from_token_bytes");
    {
        const char *keys[1] = {"ranks_file"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const char *texts[1] = {"/no/such/dir/ranks.tsv"};
        REFUSED(lm1_new("BpeTokenizer", 1, keys, kinds, numbers, integers, texts, &family, &none_state),
                "BpeTokenizer('/no/such/dir/ranks.tsv')");
        EXPECT_TEXT("FileNotFoundError: BpeTokenizer rank file does not exist: /no/such/dir/ranks.tsv");
    }
    /* from_ranks_file: the same table */
    {
        const char *keys[1] = {"path"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const char *texts[1] = {LM1_RANKS};
        int64_t again = 0;
        OK(lm1_new("BpeTokenizer.from_ranks_file", 1, keys, kinds, numbers, integers, texts, &family, &again));
        if (again) {
            n = lm1_encode(family, again, LM1_TEXT, 0, ids, LM1_CAP);
            CHECK(lm1_same_ids(ids, n, LM1_IDS, 12), "from_ranks_file: encode differs");
            OK(mojolearn_member_free(family, again));
        }
    }
}

/* ---- BpeVocabularyTrainer -> TrainedBpeVocabulary -> BpeTokenizer */
static void lm1_trainer(void) {
    int64_t family = -1, trainer = 0;
    {
        const char *keys[1] = {"vocab_size"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {100.0};
        int64_t integers[1] = {100};
        REFUSED(lm1_new("BpeVocabularyTrainer", 1, keys, kinds, numbers, integers, NULL, &family, &trainer),
                "BpeVocabularyTrainer(vocab_size=100)");
        EXPECT_TEXT("ValueError: vocab_size is below the 256 single-byte tokens");
    }
    {
        const char *keys[1] = {"backend"};
        int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
        double numbers[1] = {0.0};
        int64_t integers[1] = {0};
        const char *texts[1] = {"python"};
        REFUSED(lm1_new("BpeVocabularyTrainer", 1, keys, kinds, numbers, integers, texts, &family, &trainer),
                "BpeVocabularyTrainer(backend='python')");
        EXPECT_TEXT("ValueError: backend must be auto or mojo; Python training is a verification oracle only");
    }
    const char *keys[2] = {"vocab_size", "min_frequency"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double numbers[2] = {260.0, 1.0};
    int64_t integers[2] = {260, 1};
    OK(lm1_new("BpeVocabularyTrainer", 2, keys, kinds, numbers, integers, NULL, &family, &trainer));
    if (!trainer) return;
    const char *docs = "the cat sat on the matthe dog sat on the log";
    int64_t lengths[2] = {22, 22};
    int64_t result = 0;
    /* no document: `_trainer_train` :1191-1192 */
    int64_t none_lengths[1] = {0};
    REFUSED(lm1_call(family, trainer, 0, docs, 0, MOJOLEARN_DTYPE_U8, none_lengths, 0, 0, NULL, NULL, NULL, NULL, NULL,
                     &result), "train([])");
    OK(lm1_call(family, trainer, 0, docs, (int64_t)strlen(docs), MOJOLEARN_DTYPE_U8, lengths, 2, 0, NULL, NULL, NULL,
                NULL, NULL, &result));
    int64_t vfam = -1;
    int64_t vocab = result ? lm1_state_output(result, "vocabulary", &vfam) : 0;
    if (result) mojolearn_result_free(result);
    OK(mojolearn_member_free(family, trainer));
    if (!vocab) return;
    CHECK(lm1_int_attribute("TrainedBpeVocabulary", vocab, "n_tokens") == 260, "TrainedBpeVocabulary.n_tokens");
    char ident[LM1_CAP], ident2[LM1_CAP], text[LM1_CAP];
    lm1_text_attribute("TrainedBpeVocabulary", vocab, "identity", ident, LM1_CAP);
    /* render_ranks: the canonical rank text, the 256 single bytes first */
    OK(lm1_call(vfam, vocab, 0, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, &result));
    int64_t m = result ? lm1_bytes(result, "text", text, LM1_CAP) : -1;
    CHECK(m > 0 && !strncmp(text, "0\t00\n1\t01\n", 10), "render_ranks starts with the single bytes");
    if (result) mojolearn_result_free(result);
    /* tokenizer(): the same identity; decode(encode(x)) == x */
    OK(lm1_call(vfam, vocab, 4, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, &result));
    int64_t tfam = -1;
    int64_t tok = result ? lm1_state_output(result, "tokenizer", &tfam) : 0;
    if (result) mojolearn_result_free(result);
    if (tok) {
        lm1_text_attribute("BpeTokenizer", tok, "identity", ident2, LM1_CAP);
        CHECK(!strcmp(ident, ident2), "a trained vocabulary and its tokenizer have one identity");
        int64_t ids[LM1_CAP];
        int64_t n = lm1_encode(tfam, tok, "the dog sat on the log", 0, ids, LM1_CAP);
        char back[LM1_CAP];
        m = lm1_decode(tfam, tok, ids, n, NULL, back, LM1_CAP);
        CHECK(n > 0 && n < 22 && !strcmp(back, "the dog sat on the log"), "trained tokenizer round trip: '%s'", back);
        OK(mojolearn_member_free(tfam, tok));
    }
    /* write_ranks(path) then from_ranks_file(path): the same identity (build/capi holds the smoke's binary: it exists) */
    {
        const char *path = LM1_WRITTEN;
        const char *pkeys[1] = {"path"};
        int64_t pkinds[1] = {MOJOLEARN_VALUE_TEXT};
        double pnumbers[1] = {0.0};
        int64_t pintegers[1] = {0};
        const char *ptexts[1] = {path};
        OK(lm1_call(vfam, vocab, 2, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 1, pkeys, pkinds, pnumbers, pintegers,
                    ptexts, &result));
        m = result ? lm1_bytes(result, "path", text, LM1_CAP) : -1;
        CHECK(m > 0 && !strcmp(text, path), "write_ranks returns its path: '%s'", text);
        if (result) mojolearn_result_free(result);
        int64_t rfam = -1;
        int64_t reread = lm1_tokenizer_from(path, &rfam);
        if (reread) {
            lm1_text_attribute("BpeTokenizer", reread, "identity", ident2, LM1_CAP);
            CHECK(!strcmp(ident, ident2), "the written rank file has the trained vocabulary's identity");
            OK(mojolearn_member_free(rfam, reread));
        }
    }
    OK(mojolearn_member_free(vfam, vocab));
}

/* one lm_corpus function call by path with up to 6 values (TEXT values in texts, ESTIMATOR in integers); its result
   word (the state handle) in *handle */
static int64_t lm1_function(const char *path, const char *output, int64_t n, const char *const *keys,
                            const int64_t *kinds, const double *numbers, const int64_t *integers,
                            const char *const *texts, int64_t *handle) {
    int64_t function = -1, result = 0;
    *handle = 0;
    if (mojolearn_function_find(path, &function) != 0) return 1;
    double values[1] = {0.0};
    int64_t rc = mojolearn_function_call(function, n, keys, kinds, numbers, integers, texts, NULL, NULL, 0, NULL, NULL,
                                         NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, values, 1, &result);
    if (rc == 0) {
        if (result) {
            int64_t word[1] = {0};
            int64_t dtype = -1;
            if (lm1_field(result, output, word, 8, &dtype) == 1) *handle = word[0];
            mojolearn_result_free(result);
        }
        if (*handle == 0) *handle = (int64_t)values[0];
    }
    return rc;
}

/* ---- lm_corpus.prepare -> TokenizedCorpus -> TokenBatches; tokenizer_for, require_vocabulary */
static void lm1_corpus(void) {
    /* the cache under build/capi (the core makes the directories; a rerun finds its cache and re-hashes it) */
    const char *dir = LM1_CACHE;
    {
        const char *keys[2] = {"corpus", "vocab_size"};
        int64_t kinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_INT};
        double numbers[2] = {0.0, 0.0};
        int64_t integers[2] = {0, 0};
        const char *texts[2] = {LM1_CORPUS, NULL};
        int64_t h = 0;
        REFUSED(lm1_function("lm_corpus.prepare", "corpus", 2, keys, kinds, numbers, integers, texts, &h),
                "prepare(vocab_size=0)");
        EXPECT_TEXT("ValueError: mojolearn: vocab_size must be a positive int");
        const char *bkeys[2] = {"corpus", "vocab"};
        int64_t bkinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
        const char *btexts[2] = {LM1_CORPUS, "bytes"};
        REFUSED(lm1_function("lm_corpus.prepare", "corpus", 2, bkeys, bkinds, numbers, integers, btexts, &h),
                "prepare(vocab='bytes')");
        EXPECT_TEXT("ValueError: mojolearn: byte training has no vocabulary to prepare; use the byte schedule instead "
                    "of lm_corpus.prepare");
    }
    const char *keys[3] = {"corpus", "vocab", "cache_dir"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[3] = {0.0, 0.0, 0.0};
    int64_t integers[3] = {0, 0, 0};
    const char *texts[3] = {LM1_CORPUS, LM1_RANKS, dir};
    int64_t corpus = 0;
    OK(lm1_function("lm_corpus.prepare", "corpus", 3, keys, kinds, numbers, integers, texts, &corpus));
    if (!corpus) return;
    const int64_t family = 70; /* MOJOLEARN_FAMILY_LM_TOKENIZER (docs/plans/C_LIBRARY_NN_SURFACE.md section 8) */
    CHECK(lm1_int_attribute("TokenizedCorpus", corpus, "n_vocab") == 263, "TokenizedCorpus.n_vocab");
    /* batches(1, 4): the ids of the module note */
    const char *bkeys[2] = {"batch", "length"};
    int64_t bkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double bnumbers[2] = {1.0, 4.0};
    int64_t bintegers[2] = {1, 4};
    int64_t result = 0;
    OK(lm1_call(family, corpus, 1, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 2, bkeys, bkinds, bnumbers, bintegers, NULL,
                &result));
    int64_t bfam = -1;
    int64_t batches = result ? lm1_state_output(result, "batches", &bfam) : 0;
    if (result) mojolearn_result_free(result);
    if (batches) {
        CHECK(lm1_int_attribute("TokenBatches", batches, "modulus") == 23, "TokenBatches.modulus (28 - 0 - 4 - 1)");
        static const int64_t step0[5] = {257, 32, 99, 259, 261};
        static const int64_t step1[5] = {261, 32, 111, 110, 258};
        const char *skeys[1] = {"step_index"};
        int64_t skinds[1] = {MOJOLEARN_VALUE_INT};
        double snumbers[1] = {0.0};
        int64_t sintegers[1] = {0};
        int64_t got[16];
        OK(lm1_call(bfam, batches, 0, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 1, skeys, skinds, snumbers, sintegers,
                    NULL, &result));
        int64_t n = result ? lm1_ints(result, "batch", got, 16) : -1;
        CHECK(lm1_same_ids(got, n, step0, 5), "ids(0): %lld ids", (long long)n);
        if (result) mojolearn_result_free(result);
        snumbers[0] = 1.0;
        sintegers[0] = 1;
        OK(lm1_call(bfam, batches, 0, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 1, skeys, skinds, snumbers, sintegers,
                    NULL, &result));
        n = result ? lm1_ints(result, "batch", got, 16) : -1;
        CHECK(lm1_same_ids(got, n, step1, 5), "ids(1): %lld ids", (long long)n);
        if (result) mojolearn_result_free(result);
        /* prefetch(0, 2): both batches in order */
        const char *pkeys[2] = {"start_step", "steps"};
        int64_t pkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double pnumbers[2] = {0.0, 2.0};
        int64_t pintegers[2] = {0, 2};
        OK(lm1_call(bfam, batches, 1, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 2, pkeys, pkinds, pnumbers, pintegers,
                    NULL, &result));
        n = result ? lm1_ints(result, "batches", got, 16) : -1;
        CHECK(n == 10 && lm1_same_ids(got, 5, step0, 5) && lm1_same_ids(got + 5, 5, step1, 5), "prefetch(0, 2)");
        if (result) mojolearn_result_free(result);
        /* data_schedule: the record, with the vocabulary's identity */
        char schedule[LM1_CAP];
        OK(lm1_call(bfam, batches, 3, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, &result));
        int64_t m = result ? lm1_bytes(result, "schedule", schedule, LM1_CAP) : -1;
        CHECK(m > 0 && strstr(schedule, "\"schema\": \"mojolearn.byte-lm.tokens.v1\"") && strstr(schedule, "\"batch\": 1")
              && strstr(schedule, "\"length\": 4") && strstr(schedule, "\"n_vocab\": 263"), "data_schedule: %s", schedule);
        if (result) mojolearn_result_free(result);
        /* tokenizer_for(schedule, ranks): a tokenizer checked against it */
        if (m > 0) {
            const char *tkeys[2] = {"model", "vocabulary"};
            int64_t tkinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
            double tnumbers[2] = {0.0, 0.0};
            int64_t tintegers[2] = {0, 0};
            const char *ttexts[2] = {schedule, LM1_RANKS};
            int64_t tok = 0;
            OK(lm1_function("lm_corpus.tokenizer_for", "tokenizer", 2, tkeys, tkinds, tnumbers, tintegers, ttexts,
                            &tok));
            if (tok) {
                /* require_vocabulary('{}', tokenizer): no identity to check against (:529-530) */
                const char *rkeys[2] = {"model", "tokenizer"};
                int64_t rkinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_ESTIMATOR};
                double rnumbers[2] = {0.0, 0.0};
                int64_t rintegers[2] = {0, tok};
                const char *rtexts[2] = {"{}", NULL};
                int64_t same = 0;
                REFUSED(lm1_function("lm_corpus.require_vocabulary", "tokenizer", 2, rkeys, rkinds, rnumbers,
                                     rintegers, rtexts, &same), "require_vocabulary({}, tokenizer)");
                EXPECT_TEXT("ValueError: mojolearn: this model carries no vocabulary identity (a byte model, or "
                            "trained without lm_corpus); there is nothing to check a tokenizer against");
                rtexts[0] = schedule;
                OK(lm1_function("lm_corpus.require_vocabulary", "tokenizer", 2, rkeys, rkinds, rnumbers, rintegers,
                                rtexts, &same));
                CHECK(same == tok, "require_vocabulary returns the tokenizer given");
                OK(mojolearn_member_free(family, tok));
            }
        }
        OK(mojolearn_member_free(bfam, batches));
    }
    /* tokenizer(): checked against the manifest */
    OK(lm1_call(family, corpus, 0, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, &result));
    int64_t tfam = -1;
    int64_t tok = result ? lm1_state_output(result, "tokenizer", &tfam) : 0;
    if (result) mojolearn_result_free(result);
    if (tok) {
        CHECK(lm1_int_attribute("BpeTokenizer", tok, "n_vocab") == 263, "TokenizedCorpus.tokenizer().n_vocab");
        OK(mojolearn_member_free(tfam, tok));
    }
    OK(mojolearn_member_free(family, corpus));
}

/* ---- lane lm1b: the token-bytes constructions through MOJOLEARN_VALUE_BYTES (a token may hold the NUL byte) and the
   real parameters of an adopted state */

/* the light vocabulary: the 256 single bytes (0x00 among them), then 256 'th' and 257 'he': bytes back to back in
   `bytes`, lengths in `lengths`; the item count */
static int64_t lm1b_light_tokens(char *bytes, int64_t *lengths) {
    for (int i = 0; i < 256; i++) {
        bytes[i] = (char)i;
        lengths[i] = 1;
    }
    memcpy(bytes + 256, "thhe", 4);
    lengths[256] = 2;
    lengths[257] = 2;
    return 258;
}

/* get_param(key) of a state: its kind, and a TEXT value into buf (cap bytes, NUL-ended) */
static int64_t lm1b_param(int64_t state, const char *key, int64_t *integer, char *buf, int64_t cap) {
    int64_t kind = -1, length = 0, handle = 0;
    double number = 0.0;
    *integer = 0;
    buf[0] = 0;
    OK(mojolearn_estimator_get_param(state, key, &kind, &number, integer, buf, cap, &length, &handle));
    if (length >= 0 && length < cap) buf[length] = 0;
    return kind;
}

static void lm1b_token_bytes(void) {
    static char bytes[512];
    static int64_t lengths[300];
    int64_t n = lm1b_light_tokens(bytes, lengths);
    /* BpeTokenizer.from_token_bytes(tokens): "the" -> 'th' (256) then 'e' */
    const char *keys[1] = {"tokens"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BYTES};
    double numbers[1] = {0.0};
    int64_t integers[1] = {n};
    const char *texts[1] = {bytes};
    const int64_t *handles[1] = {lengths};
    int64_t family = -1, tok = 0;
    OK(mojolearn_estimator_new_with_handles("BpeTokenizer.from_token_bytes", 1, keys, kinds, numbers, integers, texts,
                                            NULL, handles, &family, &tok));
    if (tok) {
        CHECK(lm1_int_attribute("BpeTokenizer", tok, "n_vocab") == 259, "from_token_bytes: n_vocab");
        int64_t ids[16];
        int64_t want[2] = {256, 101};
        int64_t got = lm1_encode(family, tok, "the", 0, ids, 16);
        CHECK(lm1_same_ids(ids, got, want, 2), "from_token_bytes: encode('the') (%lld ids)", (long long)got);
        char source[LM1_CAP];
        lm1_text_attribute("BpeTokenizer", tok, "vocabulary_source", source, LM1_CAP);
        CHECK(!strcmp(source, "<token bytes>"), "from_token_bytes: vocabulary_source '%s'", source);
        OK(mojolearn_member_free(family, tok));
    }
    /* a str list is refused in the door's `_bytes_append` words */
    {
        int64_t tkinds[1] = {MOJOLEARN_VALUE_TEXTS};
        int64_t tintegers[1] = {2};
        const char *ttexts[1] = {"a\0b"};
        int64_t none = 0;
        REFUSED(mojolearn_estimator_new_with_handles("BpeTokenizer.from_token_bytes", 1, keys, tkinds, numbers,
                                                     tintegers, ttexts, NULL, NULL, &family, &none),
                "from_token_bytes(['a', 'b'])");
        EXPECT_TEXT("TypeError: encode_bytes takes bytes; use encode for str");
    }
    /* TrainedBpeVocabulary(tokens, merges, stats) by name: the merges and stats as given */
    const char *vkeys[3] = {"tokens", "merges", "stats"};
    int64_t vkinds[3] = {MOJOLEARN_VALUE_BYTES, MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_TEXT};
    double vnumbers[3] = {0.0, 3.0, 0.0};
    int64_t vintegers[3] = {n, 6, 0};
    const char *vtexts[3] = {bytes, NULL, "{\"n_ties_broken\": 3, \"tie_break\": \"given\"}"};
    static const double merge_words[6] = {116.0, 104.0, 256.0, 104.0, 101.0, 257.0};
    const double *vtuples[3] = {NULL, merge_words, NULL};
    const int64_t *vhandles[3] = {lengths, NULL, NULL};
    int64_t vfam = -1, vocab = 0;
    OK(mojolearn_estimator_new_with_handles("TrainedBpeVocabulary", 3, vkeys, vkinds, vnumbers, vintegers, vtexts,
                                            vtuples, vhandles, &vfam, &vocab));
    if (vocab) {
        CHECK(lm1_int_attribute("TrainedBpeVocabulary", vocab, "n_tokens") == 258, "TrainedBpeVocabulary.n_tokens");
        CHECK(lm1_int_attribute("TrainedBpeVocabulary", vocab, "n_ties_broken") == 3,
              "TrainedBpeVocabulary.n_ties_broken is stats['n_ties_broken']");
        char text[LM1_CAP];
        lm1_text_attribute("TrainedBpeVocabulary", vocab, "tie_break", text, LM1_CAP);
        CHECK(!strcmp(text, "given"), "TrainedBpeVocabulary.tie_break is stats['tie_break']: '%s'", text);
        int64_t m[8], rows = 0, cols = 0, dtype = -1;
        OK(mojolearn_estimator_attribute("TrainedBpeVocabulary", vocab, "merges", m, (int64_t)sizeof m,
                                         MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype));
        CHECK(rows == 2 && cols == 3 && m[0] == 116 && m[1] == 104 && m[2] == 256 && m[3] == 104 && m[5] == 257,
              "TrainedBpeVocabulary.merges as given");
        /* its tokenizer encodes as from_token_bytes does */
        int64_t result = 0;
        OK(lm1_call(vfam, vocab, 4, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, &result));
        int64_t tfam = -1;
        int64_t made = result ? lm1_state_output(result, "tokenizer", &tfam) : 0;
        if (result) mojolearn_result_free(result);
        if (made) {
            int64_t ids[16];
            int64_t want[2] = {256, 101};
            int64_t got = lm1_encode(tfam, made, "the", 0, ids, 16);
            CHECK(lm1_same_ids(ids, got, want, 2), "TrainedBpeVocabulary(...).tokenizer(): encode('the')");
            /* the adopted tokenizer's get_params: its real ranks_file (None: made from token bytes), never a token */
            int64_t integer = 0;
            char buf[LM1_CAP];
            int64_t kind = lm1b_param(made, "ranks_file", &integer, buf, LM1_CAP);
            CHECK(kind == MOJOLEARN_VALUE_NONE, "an adopted tokenizer's ranks_file is None (kind %lld)", (long long)kind);
            OK(mojolearn_member_free(tfam, made));
        }
        OK(mojolearn_member_free(vfam, vocab));
    }
    /* a merge id outside [0, n) (`trained_vocab_settle`) */
    {
        static const double bad_words[3] = {116.0, 999.0, 256.0};
        const double *btuples[3] = {NULL, bad_words, NULL};
        int64_t bintegers[3] = {n, 3, 0};
        int64_t bad = 0;
        REFUSED(mojolearn_estimator_new_with_handles("TrainedBpeVocabulary", 3, vkeys, vkinds, vnumbers, bintegers,
                                                     vtexts, btuples, vhandles, &vfam, &bad),
                "TrainedBpeVocabulary(merges=[(116, 999, 256)])");
        EXPECT_TEXT("ValueError: merge 0 names an id outside [0, 258)");
    }
}

/* the real parameters of the states a corpus adopts (get_params never answers a placeholder) */
static void lm1b_adopted_params(void) {
    const char *keys[3] = {"corpus", "vocab", "cache_dir"};
    int64_t kinds[3] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_TEXT};
    double numbers[3] = {0.0, 0.0, 0.0};
    int64_t integers[3] = {0, 0, 0};
    const char *texts[3] = {LM1_CORPUS, LM1_RANKS, LM1_CACHE};
    int64_t corpus = 0;
    OK(lm1_function("lm_corpus.prepare", "corpus", 3, keys, kinds, numbers, integers, texts, &corpus));
    if (!corpus) return;
    int64_t integer = 0;
    char dir[LM1_CAP];
    int64_t kind = lm1b_param(corpus, "tokens_dir", &integer, dir, LM1_CAP);
    CHECK(kind == MOJOLEARN_VALUE_TEXT && dir[0] != 0, "TokenizedCorpus get_params tokens_dir: '%s'", dir);
    const char *bkeys[2] = {"batch", "length"};
    int64_t bkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    double bnumbers[2] = {1.0, 4.0};
    int64_t bintegers[2] = {1, 4};
    int64_t result = 0;
    OK(lm1_call(70, corpus, 1, NULL, 0, MOJOLEARN_DTYPE_U8, NULL, 0, 2, bkeys, bkinds, bnumbers, bintegers, NULL,
                &result));
    int64_t bfam = -1;
    int64_t batches = result ? lm1_state_output(result, "batches", &bfam) : 0;
    if (result) mojolearn_result_free(result);
    if (batches) {
        char text[LM1_CAP];
        kind = lm1b_param(batches, "length", &integer, text, LM1_CAP);
        CHECK(kind == MOJOLEARN_VALUE_INT && integer == 4, "TokenBatches get_params length (kind %lld, %lld)",
              (long long)kind, (long long)integer);
        kind = lm1b_param(batches, "tokens_dir", &integer, text, LM1_CAP);
        CHECK(kind == MOJOLEARN_VALUE_TEXT && !strcmp(text, dir), "TokenBatches get_params tokens_dir: '%s'", text);
        OK(mojolearn_member_free(bfam, batches));
    }
    OK(mojolearn_member_free(70, corpus));
}

static void smoke_p3lm1(void) {
    lm1_tokenizer();
    lm1_trainer();
    lm1_corpus();
    lm1b_token_bytes();
    lm1b_adopted_params();
}

#endif /* MOJOLEARN_SMOKE_P3LM1_H */

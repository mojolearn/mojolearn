/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_adapters_thin.h: THE CORE FORMS through the C library (lane adapters-thin, 2026-12-09; Andrew: "things
 * that can be in core to reduce the thin adapters should be in core"), included by capi_smoke.c after its helpers (OK /
 * CHECK / REFUSED / last_error). Part "adapters_thin".
 *
 * THE LIST FORM (MOJOLEARN_CALL_FORM_LIST): a KNeighborsClassifier fitted on TWO outputs of labels answers
 * predict_proba's form[7] = MOJOLEARN_CALL_FORM_LIST; the RESULT call (n_dst 0) holds "predict_proba.0" (n x 2) and
 * "predict_proba.1" (n x 3), mojolearn_result_form answers FIELDS, 2 public fields, nested; mojolearn_result_count /
 * _name list the two parts and never "@nesting"; a dst call of the same fit is refused in the core's words. The same
 * class fitted on ONE output answers MOJOLEARN_CALL_FORM_DST, and its RESULT call the one field (VALUE form).
 *
 * DIGEST AS ONE TREE (thin-core audit): digest() of a value given as ONE TREE answers the same text as the same value
 * given as the old encoders' structure text: a folds-shaped list (kept a TREE for digest, never read as explicit
 * folds) and a text holding NUL (sent with its length, word 2 = bytes + 1) beside a bool and a float.
 */
#ifndef MOJOLEARN_SMOKE_ADAPTERS_THIN_H
#define MOJOLEARN_SMOKE_ADAPTERS_THIN_H

#include <string.h>

enum { AT_N = 6, AT_D = 2 };

static int64_t at_new_knn(int64_t *family, int64_t *state) {
    const char *keys[1] = {"n_neighbors"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {3.0};
    int64_t integers[1] = {3};
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_named("KNeighborsClassifier", 1, keys, kinds, numbers, integers, NULL, NULL, family,
                                         state);
}

/* lane fix-hand: fit_output 0 (no training-rows output; mojolearn_core.h FIT: "fit_output 0, or the operation ..."):
   it was -1, which the C layer reads as an operation and refuses "fit_output -1 needs dst", so neither fit ran */
static int64_t at_fit(int64_t family, int64_t state, const float *x, const double *y, int64_t outputs) {
    return mojolearn_member_fit(family, state, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32, y, AT_N, outputs,
                                MOJOLEARN_DTYPE_F64 | (outputs > 1 ? MOJOLEARN_LAYOUT_Y_MATRIX : 0), NULL, 0, -1,
                                MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t at_proba_result(int64_t family, int64_t state, const float *x, int64_t *result) {
    *result = 0;
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32,
                                       NULL, 0, 0, -1, NULL, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                       0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, result);
}

/* thin-core audit: digest() of one value given as the old encoders' structure TEXT and as ONE TREE (the form every
 * adapter sends now) answers the same JSON text: the core's writer is the old grammar. `n` nodes: words (2n), doubles
 * (n), texts (n NUL-ended back to back). 0 when the call answered (the text in out). */
static int64_t at_digest(const char *structure, int64_t n, const int64_t *words, const double *doubles,
                         const char *texts_buf, char *out, int64_t cap) {
    int64_t id = -1, result = 0;
    OK(mojolearn_function_find("digest", &id));
    const char *keys[1] = {"structure"};
    int64_t kinds[1] = {structure ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_TREE};
    double numbers[1] = {0.0};
    int64_t integers[1] = {structure ? 0 : n};
    const char *texts[1] = {structure ? structure : texts_buf};
    const double *tuples[1] = {doubles};
    const int64_t *handles[1] = {words};
    memset(out, 0, (size_t)cap);
    int64_t rc = mojolearn_function_call(id, 1, keys, kinds, numbers, integers, texts, structure ? NULL : tuples,
                                         structure ? NULL : handles, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                         NULL, NULL, NULL, 0, &result);
    if (rc == 0) rc = misc_b_result_text(result, out, cap);
    return rc;
}

static void at_digest_same(const char *what, const char *structure, int64_t n, const int64_t *words,
                           const double *doubles, const char *texts_buf) {
    char by_text[256], by_tree[256];
    int64_t rt = at_digest(structure, 0, NULL, NULL, NULL, by_text, (int64_t)sizeof by_text);
    CHECK(rt == 0, "digest of %s as its structure text refused: %s", what, last_error());
    int64_t rr = at_digest(NULL, n, words, doubles, texts_buf, by_tree, (int64_t)sizeof by_tree);
    CHECK(rr == 0, "digest of %s as a TREE refused: %s", what, last_error());
    if (rt == 0 && rr == 0)
        CHECK(strcmp(by_text, by_tree) == 0, "digest of %s: the TREE answers %s, the structure text %s", what, by_tree,
              by_text);
}

/* fix-py audit (capi/mojolearn_core.h "A NESTED VALUE": a container node's word is kind | (child count << 8), and
 * MOJOLEARN_VALUE_UNTYPED 1024 is read on a LEAF's word only): a list and a dict of 3, 4, 7, 8, 12, 15 and 16 children
 * are taken whole. Before the fix a count with bit 2 set (4 .. 7, 12 .. 15) carried bit 1024 and the C root refused the
 * container node as "UNTYPED on a kind other than FLOAT". The list of n INTs digests as "l<n>;i0;...", the dict of n
 * INT keys to INT values as "d<n>;i0;i0;...". */
static void smoke_adapters_thin_child_counts(void) {
    static const int sizes[7] = {3, 4, 7, 8, 12, 15, 16};
    for (int s = 0; s < 7; s++) {
        int n = sizes[s];
        for (int dict = 0; dict < 2; dict++) {
            int64_t nodes = 1 + (dict ? 2 * n : n);
            int64_t words[2 * 33];
            double doubles[33];
            char texts[33];
            char structure[256], what[32];
            size_t at = 0;
            memset(texts, 0, sizeof texts);
            words[0] = (dict ? MOJOLEARN_TREE_DICT : MOJOLEARN_TREE_LIST) | ((int64_t)n << 8);
            words[1] = 0;
            doubles[0] = 0.0;
            at += (size_t)snprintf(structure + at, sizeof structure - at, "%c%d;", dict ? 'd' : 'l', n);
            for (int64_t j = 1; j < nodes; j++) {
                int64_t v = dict ? (j - 1) / 2 : j - 1; /* a dict's key k then its value k */
                words[2 * j] = MOJOLEARN_VALUE_INT;
                words[2 * j + 1] = v;
                doubles[j] = (double)v;
                at += (size_t)snprintf(structure + at, sizeof structure - at, "i%lld;", (long long)v);
            }
            snprintf(what, sizeof what, "a %s of %d", dict ? "dict" : "list", n);
            at_digest_same(what, structure, nodes, words, doubles, texts);
        }
    }
}

static void smoke_adapters_thin_digest(void) {
    /* [[[0], [1]]]: folds-shaped data, kept a TREE for digest (never read as explicit folds) */
    const int64_t fold_words[12] = {MOJOLEARN_TREE_LIST | (1 << 8), 0, MOJOLEARN_TREE_LIST | (2 << 8), 0,
                                    MOJOLEARN_TREE_LIST | (1 << 8), 0, MOJOLEARN_VALUE_INT, 0,
                                    MOJOLEARN_TREE_LIST | (1 << 8), 0, MOJOLEARN_VALUE_INT, 1};
    const double fold_doubles[6] = {0, 0, 0, 0, 0, 1};
    static const char six_empty[6] = {0, 0, 0, 0, 0, 0};
    at_digest_same("[[[0], [1]]]", "l1;l2;l1;i0;l1;i1;", 6, fold_words, fold_doubles, six_empty);
    /* ['a\0b', True, 0.5]: a text holding NUL (sent with its length: word 2 = 3 bytes + 1), a bool, a float */
    const int64_t mixed_words[8] = {MOJOLEARN_TREE_LIST | (3 << 8), 0, MOJOLEARN_VALUE_TEXT, 4, MOJOLEARN_VALUE_BOOL, 0,
                                    MOJOLEARN_VALUE_FLOAT, 0};
    const double mixed_doubles[4] = {0, 0, 1, 0.5};
    static const char mixed_texts[] = "\0" "a\0b\0" "\0" "";
    at_digest_same("['a\\0b', True, 0.5]", "l3;s610062;Tf3fe0000000000000", 4, mixed_words, mixed_doubles,
                   mixed_texts);
    /* lane w461a (safe input): a TEXT node whose stated length would carry the next node's offset past int64 is
       refused in words before anything is reserved or read (before: the length reserved its whole claim, then the
       wrapped offset addressed text before the buffer) */
    {
        const int64_t long_words[6] = {MOJOLEARN_TREE_LIST | (2 << 8), 0, MOJOLEARN_VALUE_TEXT, 4,
                                       MOJOLEARN_VALUE_TEXT, INT64_MAX};
        const double long_doubles[3] = {0, 0, 0};
        static const char long_texts[] = "\0" "a\0b\0" "x";
        char out[64];
        int64_t rc = at_digest(NULL, 3, long_words, long_doubles, long_texts, out, (int64_t)sizeof out);
        CHECK(rc != 0, "a TREE text node of length INT64_MAX after another text was not refused");
        CHECK(strstr(last_error(), "states a text length past any buffer") != NULL,
              "a TREE text node of length INT64_MAX: %s", last_error());
    }
    smoke_adapters_thin_child_counts();
}

static void smoke_adapters_thin(void) {
    smoke_adapters_thin_digest();
    const float x[AT_N * AT_D] = {0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f};
    /* two outputs: output 0 two classes, output 1 three classes (row-major n x 2) */
    const double y2[AT_N * 2] = {0, 0, 0, 1, 0, 2, 1, 0, 1, 1, 1, 2};
    const double y1[AT_N] = {0, 0, 0, 1, 1, 1};
    int64_t family = -1, state = 0, form[8] = {0}, result = 0, rform[4] = {0}, count = 0;
    char name[64];
    int64_t length = 0;

    OK(at_new_knn(&family, &state));
    OK(at_fit(family, state, x, y2, 2));
    OK(mojolearn_member_output_form(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, AT_N, AT_D, 0, -1, form));
    CHECK(form[7] == MOJOLEARN_CALL_FORM_LIST, "two outputs: form[7] is %lld, not MOJOLEARN_CALL_FORM_LIST",
          (long long)form[7]);
    OK(at_proba_result(family, state, x, &result));
    if (result != 0) {
        OK(mojolearn_result_form(result, rform));
        CHECK(rform[0] == MOJOLEARN_RESULT_FORM_FIELDS && rform[1] == 2 && rform[2] == 1,
              "the list RESULT's form is (%lld, %lld, %lld), not (FIELDS, 2, nested)", (long long)rform[0],
              (long long)rform[1], (long long)rform[2]);
        OK(mojolearn_result_count(result, &count));
        CHECK(count == 2, "the list RESULT lists %lld public fields, not 2", (long long)count);
        OK(mojolearn_result_name(result, 1, name, (int64_t)sizeof name, &length));
        CHECK(strcmp(name, "predict_proba.1") == 0, "public field 1 is %s, not predict_proba.1", name);
        int64_t rank = 0, shape[8] = {0};
        OK(mojolearn_result_shape(result, "predict_proba.1", &rank, shape));
        CHECK(rank == 2 && shape[0] == AT_N && shape[1] == 3, "output 1's part is %lld-d %lld x %lld, not 6 x 3",
              (long long)rank, (long long)shape[0], (long long)shape[1]);
        OK(mojolearn_result_shape(result, "@nesting", &rank, shape)); /* still read by name */
        {
            /* lane fields-form: mojolearn_result_read answers the same form words and lists the public fields, then the
             * '@' form fields ("@nesting" among them), in ONE call; a capacity of one field is no refusal: the sizes */
            int64_t rf[MOJOLEARN_RESULT_READ_WORDS] = {0}, words[MOJOLEARN_RESULT_FIELD_WORDS * 16] = {0};
            char names[1024] = "guard";
            words[0] = -1;
            OK(mojolearn_result_read(result, rf, words, 1, names, (int64_t)sizeof names));
            CHECK(rf[6] == 0 && rf[0] == rform[0] && rf[1] == 2 && rf[2] == 1 && rf[3] == rform[3] && rf[4] >= 3,
                  "a short read answers (%lld, %lld, %lld, filled %lld, form fields %lld), not the sizes",
                  (long long)rf[0], (long long)rf[1], (long long)rf[2], (long long)rf[6], (long long)rf[4]);
            CHECK(words[0] == -1 && strcmp(names, "guard") == 0, "short field capacity wrote a partial directory");
            OK(mojolearn_result_read(result, rf, words, 16, names, rf[5] - 1));
            CHECK(rf[6] == 0 && words[0] == -1 && strcmp(names, "guard") == 0,
                  "short name capacity wrote a partial directory");
            OK(mojolearn_result_read(result, rf, words, 16, names, (int64_t)sizeof names));
            CHECK(rf[6] == 1, "a read of 16 fields is not whole (filled %lld)", (long long)rf[6]);
            const char *field1 = names + words[0];  /* (field 1's name starts where field 0's ended) */
            CHECK(strcmp(field1, "predict_proba.1") == 0, "read field 1 is %s, not predict_proba.1", field1);
            CHECK(words[MOJOLEARN_RESULT_FIELD_WORDS + 2] == 2 && words[MOJOLEARN_RESULT_FIELD_WORDS + 3] == AT_N &&
                      words[MOJOLEARN_RESULT_FIELD_WORDS + 4] == 3,
                  "read field 1 is %lld-d %lld x %lld, not 6 x 3", (long long)words[MOJOLEARN_RESULT_FIELD_WORDS + 2],
                  (long long)words[MOJOLEARN_RESULT_FIELD_WORDS + 3], (long long)words[MOJOLEARN_RESULT_FIELD_WORDS + 4]);
            int nesting = 0;
            for (int64_t i = rf[1], at = words[MOJOLEARN_RESULT_FIELD_WORDS * (rf[1] - 1)]; i < rf[1] + rf[4]; i++) {
                nesting |= strcmp(names + at, "@nesting") == 0;
                at = words[MOJOLEARN_RESULT_FIELD_WORDS * i];
            }
            CHECK(nesting, "the read lists no @nesting form field after the public fields");
        }
        mojolearn_result_free(result);
    }
    {
        float dst[AT_N * 5];
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT_PROBA, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32,
                                      NULL, 0, 0, -1, NULL, 0, -1, dst, AT_N, 5, MOJOLEARN_DTYPE_F32, 0, NULL),
                "a dst call of a two-output fit's predict_proba");
    }
    mojolearn_member_free(family, state);

    OK(at_new_knn(&family, &state));
    OK(at_fit(family, state, x, y1, 1));
    OK(mojolearn_member_output_form(family, state, MOJOLEARN_OP_PREDICT_PROBA, 0, AT_N, AT_D, 0, -1, form));
    CHECK(form[7] == MOJOLEARN_CALL_FORM_DST, "one output: form[7] is %lld, not MOJOLEARN_CALL_FORM_DST",
          (long long)form[7]);
    OK(at_proba_result(family, state, x, &result));
    if (result != 0) {
        OK(mojolearn_result_form(result, rform));
        CHECK(rform[0] == MOJOLEARN_RESULT_FORM_VALUE && rform[1] == 1 && rform[2] == 0,
              "the one-output RESULT's form is (%lld, %lld, %lld), not (VALUE, 1, 0)", (long long)rform[0],
              (long long)rform[1], (long long)rform[2]);
        mojolearn_result_free(result);
    }
    /* One state, one X shape, and the same destination extents across fits.
       A refit changing only the label dtype must invalidate the old form before any write. */
    int64_t cached[MOJOLEARN_X_FORM_WORDS] = {0};
    OK(mojolearn_member_call_form(family, state, MOJOLEARN_OP_PREDICT, MOJOLEARN_CALL_KEEP_FORM,
                                  x, AT_N, AT_D, MOJOLEARN_DTYPE_F32, NULL, 0, 0, -1, 0, cached));
    CHECK(cached[16] < 0 && cached[2] == MOJOLEARN_DTYPE_F64, "f64 label predict needs a checked f64 form");
    const int32_t classes[AT_N] = {0, 0, 0, 1, 1, 1};
    OK(mojolearn_member_fit(family, state, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32, classes, AT_N, 1, MOJOLEARN_DTYPE_I32,
                            NULL, 0, -1, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, -1, 0, NULL, NULL, NULL, NULL,
                            NULL, NULL));
    if (cached[16] < 0) {
        double out[AT_N] = {0}, untouched[AT_N] = {0};
        void *dsts[1] = {out};
        const int64_t rank = 1, rows = AT_N, dtype = MOJOLEARN_DTYPE_F64;
        const int64_t *shape = &rows;
        CHECK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, AT_N, AT_D, MOJOLEARN_DTYPE_F32,
                                            NULL, 0, 0, -1, NULL, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                            0, NULL, NULL, NULL, NULL, NULL, 1, dsts, &rank, &shape, &dtype,
                                            -cached[16], NULL, NULL) == MOJOLEARN_FORM_STALE, "refit changed the cached label dtype");
        CHECK(memcmp(out, untouched, sizeof out) == 0, "stale label dtype wrote before its refusal");
    }
    mojolearn_member_free(family, state);
}

#endif

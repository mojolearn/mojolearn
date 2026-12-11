/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_core_asks.h: THE LAST ADAPTER-SIDE INTERPRETATION, MOVED INTO THE CORE, through the C library (lane
 * core-asks, 2026-12-11; ~/mojolearn-evidence/briefs-20261210/behind-c-CORE-ENTRIES.md "audit adopt-py" 1-3 and "audit
 * adopt-jl-lean" B5 for function values), included by capi_smoke.c after its helpers (OK / CHECK / REFUSED /
 * last_error). Part "core_asks". Each form is sent as a language holds it, marked MOJOLEARN_VALUE_UNTYPED, and checked
 * against the form the adapter chose before (the same answer), or against the core's refusal in its words:
 *
 *   a byte string (BYTES of one item)       AffinityPropagation(preference=b"\x01\x02\x03") answers the preference
 *                                           NUMBERS [1, 2, 3] gives ("array" in the type: its byte values); KMeans'
 *                                           n_clusters given one is refused naming "<bytes object>"
 *   a function given with its name          SelectKBest(score_func=<f_classif, CALLABLE | UNTYPED, its name>) answers
 *                                           the score_func the TEXT "f_classif" gives ("callable_by_name")
 *   a type given with its name, a FUNCTION  metrics.contingency_matrix(dtype=<numpy's float32, OBJECT | UNTYPED>)
 *   value                                   answers as dtype="float32" ("type_as_name", read by the FUNCTION's own
 *                                           params at decode: item 4)
 *   a listed container                      preference=<range(1, 4): a TREE LIST, root text "<range object>"> as
 *                                           NUMBERS [1, 2, 3]; KMeans' n_clusters given one is refused naming
 *                                           "<range object>"
 *   a dict                                  preference=<{1: 0.5, 2: 0.25}: a TREE DICT> as its keys, NUMBERS [1, 2]
 *   a tuple holding None                    Adafactor(eps=<(None, 1e-3): a TREE TUPLE>) as NUMBERS with the NONE NaN
 *   X given as its columns                  LinearRegression.predict(X.0=..., X.1=...): mojolearn_member_call_form_named
 *                                           sizes it as the whole X's mojolearn_member_call_form does, and the call
 *                                           answers the whole X's predictions (item 1)
 *   labels_dict                             LogisticRegressionCV.scores_ through mojolearn_estimator_present: one
 *                                           field per class label for three classes, one (the second label) for two
 *                                           (item 3)
 */
#ifndef MOJOLEARN_SMOKE_CORE_ASKS_H
#define MOJOLEARN_SMOKE_CORE_ASKS_H

#include <string.h>

/* get_param of `key` of a state: its kind and integer word (a list's count); -1 kind when refused */
static void ca_param(int64_t state, const char *key, int64_t *kind, int64_t *integer, char *text, int64_t cap) {
    double number = 0.0;
    int64_t length = 0, handle = 0;
    *kind = -1;
    *integer = 0;
    if (text) text[0] = 0;
    if (mojolearn_estimator_get_param(state, key, kind, &number, integer, text, cap, &length, &handle) != 0) *kind = -1;
}

/* one named value made by name: rc of the construction, the state (0 refused) */
static int64_t ca_make(const char *name, const char *key, int64_t kind, double number, int64_t integer,
                       const char *text, const double *tuple, const int64_t *handle, int64_t *family, int64_t *state) {
    const char *keys[1] = {key};
    int64_t kinds[1] = {kind};
    double numbers[1] = {number};
    int64_t integers[1] = {integer};
    const char *texts[1] = {text};
    const double *tuples[1] = {tuple};
    const int64_t *handles[1] = {handle};
    *family = -1;
    *state = 0;
    return mojolearn_estimator_new_with_handles(name, 1, keys, kinds, numbers, integers, texts, tuples, handles, family,
                                                state);
}

/* two constructions of `name` with `key` given two ways (the untyped form and the form the adapter chose before):
   both made, and get_param answers the same kind and count */
static void ca_same(const char *what, const char *name, const char *key, int64_t kind_a, double number_a,
                    int64_t integer_a, const char *text_a, const double *tuple_a, const int64_t *handle_a,
                    int64_t kind_b, double number_b, int64_t integer_b, const char *text_b, const double *tuple_b) {
    int64_t fa = -1, sa = 0, fb = -1, sb = 0;
    int64_t ra = ca_make(name, key, kind_a, number_a, integer_a, text_a, tuple_a, handle_a, &fa, &sa);
    CHECK(ra == 0, "%s: the untyped form refused: %s", what, last_error());
    int64_t rb = ca_make(name, key, kind_b, number_b, integer_b, text_b, tuple_b, NULL, &fb, &sb);
    CHECK(rb == 0, "%s: the typed form refused: %s", what, last_error());
    if (sa && sb) {
        int64_t ka = -1, ia = 0, kb = -1, ib = 0;
        char ta[128], tb[128];
        ca_param(sa, key, &ka, &ia, ta, (int64_t)sizeof ta);
        ca_param(sb, key, &kb, &ib, tb, (int64_t)sizeof tb);
        CHECK(ka >= 0 && ka == kb && ia == ib && strcmp(ta, tb) == 0,
              "%s: get_param answers kind %lld count %lld '%s' untyped, kind %lld count %lld '%s' typed", what,
              (long long)ka, (long long)ia, ta, (long long)kb, (long long)ib, tb);
    }
    if (sa) OK(mojolearn_member_free(fa, sa));
    if (sb) OK(mojolearn_member_free(fb, sb));
}

/* KMeans(n_clusters=<value>) refused at its stage (the construction, else the fit), in words naming `named` */
static void ca_kmeans_refused(const char *what, int64_t kind, double number, int64_t integer, const char *text, const double *tuple,
                              const int64_t *handle, const char *named) {
    static const double x[8] = {0, 0, 0, 1, 5, 5, 5, 6};
    int64_t family = -1, state = 0;
    int64_t rc = ca_make("KMeans", "n_clusters", kind, number, integer, text, tuple, handle, &family, &state);
    if (rc == 0 && state) {
        rc = mojolearn_member_fit(family, state, x, 4, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, -1, NULL, 0,
                                  MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
    }
    CHECK(rc != 0, "%s: KMeans served n_clusters given as %s", what, named);
    if (rc != 0) CHECK(strstr(last_error(), named) != NULL, "%s: refused without naming %s: %s", what, named,
                       last_error());
    if (state) OK(mojolearn_member_free(family, state));
}

static void ca_values(void) {
    /* a byte string where the type takes an array: its byte values (python_capi `_pack` listed bytes there) */
    {
        static const char raw[3] = {1, 2, 3};
        static const int64_t lengths[1] = {3};
        static const double as_numbers[3] = {1, 2, 3};
        ca_same("bytes as an array", "AffinityPropagation", "preference", MOJOLEARN_VALUE_BYTES | MOJOLEARN_VALUE_UNTYPED,
                0.0, 1, raw, NULL, lengths, MOJOLEARN_VALUE_NUMBERS, 0.0, 3, NULL, as_numbers);
        ca_kmeans_refused("bytes", MOJOLEARN_VALUE_BYTES | MOJOLEARN_VALUE_UNTYPED, 0.0, 1, raw, NULL, lengths,
                          "<bytes object>");
        ca_kmeans_refused("bytearray", MOJOLEARN_VALUE_BYTES | MOJOLEARN_VALUE_UNTYPED, 1.0, 1, raw, NULL, lengths,
                          "<bytearray object>");
    }
    /* a listed container: a TREE whose root LIST holds the items, its text the container's description */
    {
        static const int64_t words[8] = {MOJOLEARN_TREE_LIST | (3 << 8), 0, MOJOLEARN_VALUE_INT, 1,
                                         MOJOLEARN_VALUE_INT, 2, MOJOLEARN_VALUE_INT, 3};
        static const double doubles[4] = {0, 1, 2, 3};
        static const char texts[] = "<range object>\0\0\0";
        static const double as_numbers[3] = {1, 2, 3};
        ca_same("a range as an array", "AffinityPropagation", "preference", MOJOLEARN_VALUE_TREE | MOJOLEARN_VALUE_UNTYPED,
                0.0, 4, texts, doubles, words, MOJOLEARN_VALUE_NUMBERS, 0.0, 3, NULL, as_numbers);
        ca_kmeans_refused("a range", MOJOLEARN_VALUE_TREE | MOJOLEARN_VALUE_UNTYPED, 0.0, 4, texts, doubles, words,
                          "<range object>");
    }
    /* a dict where the type takes an array and no dict: the list of its keys */
    {
        static const int64_t words[10] = {MOJOLEARN_TREE_DICT | (2 << 8), 0, MOJOLEARN_VALUE_INT, 1,
                                          MOJOLEARN_VALUE_FLOAT, 0, MOJOLEARN_VALUE_INT, 2, MOJOLEARN_VALUE_FLOAT, 0};
        static const double doubles[5] = {0, 1, 0.5, 2, 0.25};
        static const char texts[5] = {0, 0, 0, 0, 0};
        static const double keys_numbers[2] = {1, 2};
        ca_same("a dict's keys as an array", "AffinityPropagation", "preference",
                MOJOLEARN_VALUE_TREE | MOJOLEARN_VALUE_UNTYPED, 0.0, 5, texts, doubles, words, MOJOLEARN_VALUE_NUMBERS,
                0.0, 2, NULL, keys_numbers);
    }
    /* a tuple holding None among numbers where the type takes a tuple: NUMBERS with the NONE NaN */
    {
        static const int64_t words[6] = {MOJOLEARN_TREE_TUPLE | (2 << 8), 0, MOJOLEARN_VALUE_NONE, 0,
                                         MOJOLEARN_VALUE_FLOAT, 0};
        static const double doubles[3] = {0, 0, 1e-3};
        static const char texts[3] = {0, 0, 0};
        uint64_t none_bits = MOJOLEARN_NONE_NAN_BITS;
        double eps_pair[2] = {0.0, 1e-3};
        memcpy(&eps_pair[0], &none_bits, sizeof none_bits);
        ca_same("a tuple holding None", "Adafactor", "eps", MOJOLEARN_VALUE_TREE | MOJOLEARN_VALUE_UNTYPED, 0.0, 3,
                texts, doubles, words, MOJOLEARN_VALUE_NUMBERS, 0.0, 2, NULL, eps_pair);
    }
    /* a function of the package given with its name where the parameter is "callable_by_name" */
    {
        ca_same("a function by name", "SelectKBest", "score_func", MOJOLEARN_VALUE_CALLABLE | MOJOLEARN_VALUE_UNTYPED,
                0.0, 0, "<function f_classif>", (const double *)(const void *)"f_classif", NULL, MOJOLEARN_VALUE_TEXT,
                0.0, 0, "f_classif", NULL);
    }
}

/* metrics.contingency_matrix(labels_true, labels_pred, dtype=<value>): rc, and the answer's dtype (-1 none) */
static int64_t ca_contingency(int64_t kind, double number, const char *text, const char *name, int64_t *dtype) {
    static const int64_t a[6] = {0, 0, 1, 1, 2, 2};
    static const int64_t b[6] = {0, 1, 1, 1, 2, 0};
    static const int64_t shape[1] = {6};
    int64_t id = -1, result = 0;
    *dtype = -1;
    OK(mojolearn_function_find("metrics.contingency_matrix", &id));
    const char *keys[1] = {"dtype"};
    int64_t kinds[1] = {kind};
    double numbers[1] = {number};
    int64_t integers[1] = {0};
    const char *texts[1] = {text};
    const double *tuples[1] = {(const double *)(const void *)name};
    const char *akeys[2] = {"labels_true", "labels_pred"};
    const void *arrays[2] = {a, b};
    int64_t ranks[2] = {1, 1};
    const int64_t *shapes[2] = {shape, shape};
    int64_t dtypes[2] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_I64};
    int64_t rc = mojolearn_function_call(id, 1, keys, kinds, numbers, integers, texts, name ? tuples : NULL, NULL, 2,
                                         akeys, arrays, ranks, shapes, dtypes, 0, NULL, NULL, NULL, NULL, NULL, 0,
                                         &result);
    if (rc == 0 && result != 0) {
        int64_t rows = 0, cols = 0;
        OK(mojolearn_result_get(result, "matrix", NULL, 0, -1, &rows, &cols, dtype));
        OK(mojolearn_result_free(result));
    }
    return rc;
}

static void ca_function_values(void) {
    /* a type given with its name to a FUNCTION's "type_as_name" parameter: read by the function's own params */
    int64_t named = -1, typed = -1;
    int64_t rn = ca_contingency(MOJOLEARN_VALUE_OBJECT | MOJOLEARN_VALUE_UNTYPED, 1.0, "<dtype[float32] object>",
                                "float32", &named);
    int64_t rt = ca_contingency(MOJOLEARN_VALUE_TEXT, 0.0, "float32", NULL, &typed);
    CHECK(rn == 0 && rt == 0, "contingency_matrix(dtype=<float32 by name>) answered %lld, dtype='float32' %lld: %s",
          (long long)rn, (long long)rt, last_error());
    CHECK(named == MOJOLEARN_DTYPE_F32 && typed == MOJOLEARN_DTYPE_F32,
          "contingency_matrix dtype by name answers dtype %lld, the text %lld; expected float32", (long long)named,
          (long long)typed);
}

/* LinearRegression.predict with X given whole and as its two columns ("X.0", "X.1"): the same form, the same answer */
static void ca_columns_form(void) {
    static const double x[8] = {0, 0, 0, 1, 1, 0, 1, 1};
    static const double c0[4] = {0, 0, 1, 1}, c1[4] = {0, 1, 0, 1};
    static const double y[4] = {0, 1, 2, 3};
    int64_t family = -1, state = 0;
    OK(mojolearn_estimator_new_named("LinearRegression", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
    if (state == 0) return;
    OK(mojolearn_member_fit(family, state, x, 4, 2, MOJOLEARN_DTYPE_F64, y, 4, 1, MOJOLEARN_DTYPE_F64, NULL, 0,
                            MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
    int64_t whole[MOJOLEARN_X_FORM_WORDS], cols[MOJOLEARN_X_FORM_WORDS];
    OK(mojolearn_member_call_form(family, state, MOJOLEARN_OP_PREDICT, 0, x, 4, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0, -1,
                                  0, whole));
    const char *keys[2] = {"X.0", "X.1"};
    int64_t kinds[2] = {MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_ARRAY};
    double numbers[2] = {0.0, 0.0};
    int64_t integers[2] = {4, 4};
    const double *tuples[2] = {c0, c1};
    int64_t rc = mojolearn_member_call_form_named(family, state, MOJOLEARN_OP_PREDICT, 0, NULL, 0, 0, -1, NULL, 0, 0,
                                                  -1, 2, keys, kinds, numbers, integers, tuples, 0, cols);
    CHECK(rc == 0, "mojolearn_member_call_form_named of X as its columns refused: %s", last_error());
    if (rc == 0) {
        CHECK(cols[0] == whole[0] && cols[1] == whole[1] && cols[2] == whole[2] && cols[3] == whole[3] &&
                  cols[7] == whole[7],
              "the columns' form (%lld x %lld, dtype %lld, rank %lld, form %lld) is not the whole X's (%lld x %lld, "
              "dtype %lld, rank %lld, form %lld)", (long long)cols[0], (long long)cols[1], (long long)cols[2],
              (long long)cols[3], (long long)cols[7], (long long)whole[0], (long long)whole[1], (long long)whole[2],
              (long long)whole[3], (long long)whole[7]);
    }
    if (rc == 0 && whole[7] == MOJOLEARN_CALL_FORM_DST && whole[0] == 4 && whole[3] >= 1 && whole[3] <= 2) {
        double out_whole[8] = {0}, out_cols[8] = {0};
        void *dw[1] = {out_whole}, *dc[1] = {out_cols};
        const int64_t *dshape[1] = {&whole[4]};
        int64_t drank[1] = {whole[3]}, ddtype[1] = {whole[2]};
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, x, 4, 2, MOJOLEARN_DTYPE_F64, NULL, 0, 0,
                                       -1, NULL, 0, -1, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                                       NULL, NULL, NULL, 1, dw, drank, dshape, ddtype, 0, NULL, NULL));
        OK(mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, -1, NULL, 0, 0, -1, NULL, 0, -1,
                                       2, keys, kinds, numbers, integers, NULL, tuples, NULL, 0, NULL, NULL, NULL,
                                       NULL, NULL, 1, dc, drank, dshape, ddtype, 0, NULL, NULL));
        CHECK(memcmp(out_whole, out_cols, sizeof out_whole) == 0, "predict of X as its columns differs from X whole");
    }
    OK(mojolearn_member_free(family, state));
}

/* LogisticRegressionCV.scores_ ({class label: the table}) through mojolearn_estimator_present: the public field count */
static int64_t ca_scores_fields(const int64_t *labels) {
    static const double x[24] = {0, 0, 0, 1, 1, 0, 1, 1, 5, 5, 5, 6, 6, 5, 6, 6, 10, 10, 10, 11, 11, 10, 11, 11};
    int64_t family = -1, state = 0, count = -1, result = 0;
    const char *keys[1] = {"cv"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {2.0};
    int64_t integers[1] = {2};
    OK(mojolearn_estimator_new_named("LogisticRegressionCV", 1, keys, kinds, numbers, integers, NULL, NULL, &family,
                                     &state));
    if (state == 0) return -1;
    int64_t rc = mojolearn_member_fit(family, state, x, 12, 2, MOJOLEARN_DTYPE_F64, labels, 12, 1, MOJOLEARN_DTYPE_I64,
                                      NULL, 0, MOJOLEARN_DTYPE_F32, MOJOLEARN_CLASSES_LABELS, 0, 0, NULL, 0, 0, 0, 0,
                                      NULL, NULL, NULL, NULL, NULL, NULL);
    CHECK(rc == 0, "LogisticRegressionCV fit refused: %s", last_error());
    if (rc == 0) {
        OK(mojolearn_estimator_present(state, "scores_", &result));
        if (result != 0) {
            OK(mojolearn_result_count(result, &count));
            int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0}, words[4 * MOJOLEARN_RESULT_FIELD_WORDS] = {0};
            char names[32];
            OK(mojolearn_result_read(result, form, words, 4, names, sizeof names));
            CHECK(form[0] == MOJOLEARN_RESULT_FORM_SHARED_TABLE && form[6] == 1,
                  "scores_ directory did not return its shared table");
            if (form[6] == 1 && count > 0 && count <= 3) {
                int64_t start = 0;
                for (int64_t i = 0; i < count; ++i) {
                    const int64_t *w = &words[i * MOJOLEARN_RESULT_FIELD_WORDS];
                    int64_t rows = 0, cols = 0, dtype = -1;
                    OK(mojolearn_result_get(result, names + start, NULL, 0, -1, &rows, &cols, &dtype));
                    CHECK(dtype == MOJOLEARN_DTYPE_F32 && rows > 0 && cols > 0 && w[12] == words[12] && w[12] != 0,
                          "scores_ key %s did not read the shared table", names + start);
                    start = w[0];
                }
            }
            OK(mojolearn_result_free(result));
        }
    }
    OK(mojolearn_member_free(family, state));
    return count;
}

static void ca_labels_dict(void) {
    static const int64_t three[12] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
    static const int64_t two[12] = {0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    int64_t n3 = ca_scores_fields(three), n2 = ca_scores_fields(two);
    CHECK(n3 == 3, "scores_ of three classes answers %lld fields, one per label", (long long)n3);
    CHECK(n2 == 1, "scores_ of two classes answers %lld fields, the second label's only", (long long)n2);
}

static void smoke_core_asks(void) {
    ca_values();
    ca_function_values();
    ca_columns_form();
    ca_labels_dict();
}

#endif

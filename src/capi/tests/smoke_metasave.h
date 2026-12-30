/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_metasave.h: lane META-SAVE (2026-12-06), part "metasave", included by capi_smoke.c after its helpers
 * (OK / CHECK / REFUSED / last_error). Every meta-estimator the C library makes by name is fitted on a small fixture,
 * SAVED to bytes (mojolearn_model_save's two calls), FREED, LOADED back (mojolearn_model_load) and asked again:
 *
 *   each class  predict (and predict_proba / decision_function / transform where the class has them) of the loaded
 *               state equal BYTE FOR BYTE to the saved state's (an operation the saved state refused is refused by the
 *               loaded one in the same words); mojolearn_member_digest / _training_digest equal (or refused alike);
 *               the class name kept; mojolearn_estimator_model_format(class) and mojolearn_model_format(bytes) both
 *               "mojolearn-meta-1"; the LOADED state saved again (its nested estimators' handles are freed by then:
 *               the copy the meta-estimator kept at construction is read) loads again and predicts the same bytes
 *   classes     VotingClassifier (soft), VotingRegressor, StackingClassifier / StackingRegressor (cv=2),
 *               OneVsRestClassifier (three classes), CalibratedClassifierCV (cv=2), MultiOutputRegressor,
 *               MultiOutputClassifier (two labelled outputs), BaggingClassifier (oob_score: oob_score_ equal),
 *               BaggingRegressor, AdaBoostClassifier, AdaBoostRegressor, GridSearchCV and RandomizedSearchCV (best_index_
 *               and mean_test_score equal), RFE (transform too); IterativeImputer: its save refused in words (not
 *               served: core/member_meta_archive.mojo module note)
 *   three deep  StackingClassifier over a VotingClassifier over a OneVsRestClassifier(LogisticRegression) and a
 *               GaussianNB (the nested handles kept alive until the save: a freed nested meta-estimator's own nested
 *               settings are not kept by the C construction; refused in words then)
 *   hostile     four files refused with a message, nothing read past the buffer: a saved file cut in half (the length
 *               word disagrees), a nested estimator whose length word is larger than the bytes left, a nested
 *               estimator class this library does not describe, a nesting deeper than the cap (14 levels > 10)
 *
 * Expectations come from the definition of a save (the loaded model answers what the saved one answered), never from
 * the library's own numbers. One part, serial by nature (one library load, small fits).
 *
 * Lane conv-a (2026-12-09): the round trip of every class (nested handles kept alive), BaggingClassifier's oob_score_,
 * RFE, IterativeImputer's save refusal and the three-deep stack moved to member_cases_conv_a.json (metasave_*; C
 * recoverable at 5962180d95). What stays here (C interface): the handle-lifetime round trip (VotingClassifier whose
 * nested handles are freed at once, the state freed before the load, the loaded one saved again from the
 * construction's copy), mojolearn_estimator_model_format by class, the searches (their grid is
 * mojolearn_estimator_grid's: a dict of lists, no version-2 value; FORM NEEDED) and the hostile files.
 */
#ifndef MOJOLEARN_SMOKE_METASAVE_H
#define MOJOLEARN_SMOKE_METASAVE_H

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef MOJOLEARN_FAMILY_ENSEMBLE

enum { MS_N = 8, MS_D = 3, MS3_N = 12, MS3_D = 2, MSR_N = 12, MSR_D = 2 };

/* two groups of 4 (x0 near 0, x0 near 10) */
static const float MS_X[MS_N * MS_D] = {
    0.0f, 1.0f, 2.0f,   0.5f, 1.5f, 2.5f,   1.0f, 0.0f, 1.0f,   0.25f, 2.0f, 0.5f,
    10.0f, 11.0f, 12.0f, 10.5f, 11.5f, 12.5f, 11.0f, 10.0f, 11.0f, 10.25f, 12.0f, 10.5f,
};
static const int32_t MS_Y[MS_N] = {0, 0, 0, 0, 1, 1, 1, 1};
/* a regression: y = 2 x0 - x1 + 0.5 plus a fixed perturbation */
static const float MSR_X[MSR_N * MSR_D] = {
    0.0f, 1.0f,  1.0f, 0.5f,  2.0f, 1.5f,  3.0f, 0.0f,  4.0f, 2.0f,  5.0f, 1.0f,
    6.0f, 2.5f,  7.0f, 0.5f,  8.0f, 3.0f,  9.0f, 1.5f,  10.0f, 2.0f,  11.0f, 0.0f,
};
static const float MSR_Y[MSR_N] = {-0.4f, 2.1f, 2.4f, 6.6f, 6.4f, 9.6f, 10.0f, 14.1f, 13.4f, 17.0f, 18.6f, 22.4f};

/* ---- construction */

typedef struct {
    int64_t n;
    const char *keys[8];
    int64_t kinds[8];
    double numbers[8];
    int64_t integers[8];
    const char *texts[8];
    const int64_t *handles[8];
} ms_args;

static void ms_init(ms_args *a) { memset(a, 0, sizeof *a); }

static void ms_put(ms_args *a, const char *key, int64_t kind, double number, int64_t integer, const char *text,
                   const int64_t *handles) {
    int64_t i = a->n++;
    a->keys[i] = key;
    a->kinds[i] = kind;
    a->numbers[i] = number;
    a->integers[i] = integer;
    a->texts[i] = text;
    a->handles[i] = handles;
}
static void ms_est(ms_args *a, const char *key, int64_t h) { ms_put(a, key, MOJOLEARN_VALUE_ESTIMATOR, 0, h, NULL, NULL); }
static void ms_list(ms_args *a, const char *key, int64_t n, const int64_t *list, const char *names) {
    ms_put(a, key, MOJOLEARN_VALUE_ESTIMATOR_LIST, 0, n, names, list);
}
static void ms_int(ms_args *a, const char *key, int64_t v) { ms_put(a, key, MOJOLEARN_VALUE_INT, (double)v, v, NULL, NULL); }
static void ms_text(ms_args *a, const char *key, const char *v) { ms_put(a, key, MOJOLEARN_VALUE_TEXT, 0, 0, v, NULL); }

static int64_t ms_new(const char *est, const ms_args *a, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_with_handles(est, a->n, a->keys, a->kinds, a->numbers, a->integers, a->texts, NULL,
                                            a->handles, family, &state));
    return state;
}

static int64_t ms_leaf(const char *est, int64_t *family) {
    int64_t state = 0;
    OK(mojolearn_estimator_new_named(est, 0, NULL, NULL, NULL, NULL, NULL, NULL, family, &state));
    return state;
}

static int64_t ms_fit_codes(int64_t f, int64_t s, const float *x, int64_t n, int64_t d, const int32_t *y, int64_t k) {
    return mojolearn_member_fit(f, s, x, n, d, MOJOLEARN_DTYPE_F32, y, n, 1, MOJOLEARN_DTYPE_I32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, k, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

static int64_t ms_fit_targets(int64_t f, int64_t s, const float *x, int64_t n, int64_t d, const float *y, int64_t t) {
    return mojolearn_member_fit(f, s, x, n, d, MOJOLEARN_DTYPE_F32, y, n, t, MOJOLEARN_DTYPE_F32, NULL, 0,
                                MOJOLEARN_DTYPE_F32, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* ---- one operation's answer (or its refusal words) */

typedef struct {
    int64_t rc, rows, cols, dtype;
    unsigned char *bytes;
    size_t size;
    char err[512];
} ms_out;

static size_t ms_elem(int64_t dtype) {
    int64_t code = dtype & 255;
    return (code == MOJOLEARN_DTYPE_F32 || code == MOJOLEARN_DTYPE_I32) ? 4 : 8;
}

static void ms_run(int64_t f, int64_t s, int64_t op, const float *x, int64_t n, int64_t d, ms_out *o) {
    memset(o, 0, sizeof *o);
    o->rc = mojolearn_member_outputs(f, s, op, 0, n, d, 0, &o->rows, &o->cols, &o->dtype);
    if (o->rc == 0) {
        if (o->rows <= 0) o->rows = n;
        o->size = (size_t)(o->rows * o->cols) * ms_elem(o->dtype);
        o->bytes = calloc(o->size ? o->size : 1, 1);
        o->rc = mojolearn_member_call(f, s, op, x, n, d, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, o->bytes,
                                      o->rows, o->cols, o->dtype, 0, NULL);
    }
    if (o->rc != 0) snprintf(o->err, sizeof o->err, "%s", last_error());
}

static void ms_same(const char *est, int64_t op, const ms_out *a, const ms_out *b, const char *what) {
    CHECK(a->rc == b->rc, "%s op %lld (%s): saved state rc %lld (%s), loaded rc %lld (%s)", est, (long long)op, what,
          (long long)a->rc, a->err, (long long)b->rc, b->err);
    if (a->rc != b->rc) return;
    if (a->rc != 0) {
        CHECK(!strcmp(a->err, b->err), "%s op %lld (%s): refused in other words\n  saved:  %s\n  loaded: %s", est,
              (long long)op, what, a->err, b->err);
        return;
    }
    CHECK(a->rows == b->rows && a->cols == b->cols && a->dtype == b->dtype,
          "%s op %lld (%s): shape %lld x %lld dtype %lld, loaded %lld x %lld dtype %lld", est, (long long)op, what,
          (long long)a->rows, (long long)a->cols, (long long)a->dtype, (long long)b->rows, (long long)b->cols,
          (long long)b->dtype);
    CHECK(a->size == b->size && !memcmp(a->bytes, b->bytes, a->size), "%s op %lld (%s): the loaded state answers "
          "other bytes", est, (long long)op, what);
}

/* both digests (or their refusal words) */
typedef struct { int64_t rc, rt; char d[80], t[80], err[512]; } ms_digests;

static void ms_digest(int64_t f, int64_t s, ms_digests *g) {
    int64_t len = 0;
    memset(g, 0, sizeof *g);
    g->rc = mojolearn_member_digest(f, s, g->d, (int64_t)sizeof g->d, &len);
    if (g->rc != 0) snprintf(g->err, sizeof g->err, "%s", last_error());
    g->rt = mojolearn_member_training_digest(f, s, g->t, (int64_t)sizeof g->t, &len);
}

static unsigned char *ms_save(int64_t f, int64_t s, int64_t *len, const char *est) {
    *len = 0;
    int64_t rc = mojolearn_model_save(f, s, NULL, 0, len);
    CHECK(rc == 0 && *len > 32, "%s: mojolearn_model_save sizing refused (%lld bytes): %s", est, (long long)*len,
          last_error());
    if (rc != 0 || *len <= 0) return NULL;
    unsigned char *bytes = malloc((size_t)*len);
    OK(mojolearn_model_save(f, s, bytes, *len, len));
    char tag[64];
    int64_t tl = 0;
    OK(mojolearn_model_format(bytes, *len, tag, (int64_t)sizeof tag, &tl));
    CHECK(tl == 16 && !strncmp(tag, "mojolearn-meta-1", 16), "%s: the saved bytes' format is '%.*s'", est, (int)tl,
          tag);
    return bytes;
}

enum { MS_OPS = 5 };

/* THE ROUND TRIP of one fitted META state `s` of class `est` (it is FREED here): `ops` its operations over x */
static void ms_round(const char *est, int64_t f, int64_t s, const float *x, int64_t n, int64_t d, const int64_t *ops,
                     int nops, int resave) {
    ms_out before[MS_OPS], after[MS_OPS];
    ms_digests dg_before, dg_after;
    char tag[64];
    int64_t tl = 0;
    OK(mojolearn_estimator_model_format(est, tag, (int64_t)sizeof tag, &tl));
    CHECK(tl == 16 && !strncmp(tag, "mojolearn-meta-1", 16), "%s: mojolearn_estimator_model_format '%.*s'", est,
          (int)tl, tag);
    for (int i = 0; i < nops; i++) ms_run(f, s, ops[i], x, n, d, &before[i]);
    ms_digest(f, s, &dg_before);
    int64_t len = 0;
    unsigned char *bytes = ms_save(f, s, &len, est);
    OK(mojolearn_member_free(f, s));
    if (!bytes) {
        for (int i = 0; i < nops; i++) free(before[i].bytes);
        return;
    }
    int64_t f2 = -1, s2 = 0;
    OK(mojolearn_model_load(bytes, len, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2));
    if (s2 != 0) {
        char name[128];
        int64_t nl = 0;
        OK(mojolearn_estimator_class(s2, name, (int64_t)sizeof name, &nl));
        CHECK(nl == (int64_t)strlen(est) && !strncmp(name, est, (size_t)nl), "%s: the loaded class is '%.*s'", est,
              (int)nl, name);
        for (int i = 0; i < nops; i++) {
            ms_run(f2, s2, ops[i], x, n, d, &after[i]);
            ms_same(est, ops[i], &before[i], &after[i], "save, free, load");
        }
        ms_digest(f2, s2, &dg_after);
        CHECK(dg_before.rc == dg_after.rc && (dg_before.rc != 0 || !strcmp(dg_before.d, dg_after.d)),
              "%s: digest_ %s (%s), loaded %s", est, dg_before.d, dg_before.err, dg_after.d);
        CHECK(dg_before.rt == dg_after.rt && (dg_before.rt != 0 || !strcmp(dg_before.t, dg_after.t)),
              "%s: training_digest_ %s, loaded %s", est, dg_before.t, dg_after.t);
        if (resave) {
            /* the LOADED state saved again: its nested handles are freed, the construction's copy is read */
            int64_t len2 = 0;
            unsigned char *again = ms_save(f2, s2, &len2, est);
            if (again) {
                int64_t f3 = -1, s3 = 0;
                OK(mojolearn_model_load(again, len2, MOJOLEARN_DEVICE_DEFAULT, &f3, &s3));
                for (int i = 0; s3 != 0 && i < nops; i++) {
                    ms_out third;
                    ms_run(f3, s3, ops[i], x, n, d, &third);
                    ms_same(est, ops[i], &before[i], &third, "saved again from the loaded state");
                    free(third.bytes);
                }
                if (s3) OK(mojolearn_member_free(f3, s3));
                free(again);
            }
        }
        for (int i = 0; i < nops; i++) free(after[i].bytes);
        OK(mojolearn_member_free(f2, s2));
    }
    for (int i = 0; i < nops; i++) free(before[i].bytes);
    free(bytes);
    printf("capi_smoke: metasave %s saved %lld bytes, loaded, same answers\n", est, (long long)len);
}

static const int64_t MS_CLS_OPS[2] = {MOJOLEARN_OP_PREDICT, MOJOLEARN_OP_PREDICT_PROBA};
static const int64_t MS_REG_OPS[1] = {MOJOLEARN_OP_PREDICT};

/* ---- the classes */

/* KEPT (C interface, handle lifetime): VotingClassifier(soft) whose nested handles are FREED right after construction
 * (the meta-estimator holds clones), its fitted state freed before the load, and the loaded state saved again from the
 * construction's copy. The round trips of every class with live handles are member cases metasave_* of
 * member_cases_conv_a.json (lane conv-a) */
static void ms_vote_lifetime(void) {
    int64_t f1 = -1, f2 = -1, family = -1;
    int64_t a1 = ms_leaf("LogisticRegression", &f1);
    int64_t a2 = ms_leaf("GaussianNB", &f2);
    int64_t list[2] = {a1, a2};
    ms_args a;
    ms_init(&a);
    ms_list(&a, "estimators", 2, list, "a\x1f" "b");
    ms_text(&a, "voting", "soft");
    int64_t state = ms_new("VotingClassifier", &a, &family);
    OK(mojolearn_member_free(f1, a1)); /* the meta-estimator holds clones */
    OK(mojolearn_member_free(f2, a2));
    if (!state) return;
    OK(ms_fit_codes(family, state, MS_X, MS_N, MS_D, MS_Y, 2));
    ms_round("VotingClassifier", family, state, MS_X, MS_N, MS_D, MS_CLS_OPS, 2, 1);
}

/* KEPT (C interface): mojolearn_estimator_model_format of every meta class whose round trip is a member case */
static void ms_class_formats(void) {
    static const char *const classes[] = {"StackingClassifier", "VotingRegressor", "StackingRegressor",
                                          "OneVsRestClassifier", "CalibratedClassifierCV", "MultiOutputRegressor",
                                          "MultiOutputClassifier", "BaggingClassifier", "BaggingRegressor",
                                          "AdaBoostClassifier", "AdaBoostRegressor", "RFE"};
    for (size_t i = 0; i < sizeof classes / sizeof classes[0]; i++) {
        char tag[64];
        int64_t tl = 0;
        OK(mojolearn_estimator_model_format(classes[i], tag, (int64_t)sizeof tag, &tl));
        CHECK(tl == 16 && !strncmp(tag, "mojolearn-meta-1", 16), "%s: mojolearn_estimator_model_format '%.*s'",
              classes[i], (int)tl, tag);
    }
}

/* field `field` of the RESULT attribute `attr` as float64 (n values at most); the count, -1 on a refusal */
static int64_t ms_result(int64_t state, const char *attr, const char *field, double *dst, int64_t n) {
    int64_t result = 0, rows = 0, cols = 0, dtype = 0;
    if (mojolearn_estimator_result(state, attr, &result) != 0) return -1;
    int64_t rc = mojolearn_result_get(result, field, dst, n * (int64_t)sizeof(double), MOJOLEARN_DTYPE_F64, &rows,
                                      &cols, &dtype);
    mojolearn_result_free(result);
    return rc == 0 ? (rows > 0 ? rows : 1) : -1;
}

static void ms_searches(void) {
    const char *names[2] = {"GridSearchCV", "RandomizedSearchCV"};
    const double alphas[3] = {0.1, 1.0, 10.0};
    const int64_t kinds[3] = {MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_FLOAT};
    const int64_t ints[3] = {0, 0, 0};
    for (int c = 0; c < 2; c++) {
        int64_t fr = -1, family = -1;
        int64_t ridge = ms_leaf("Ridge", &fr);
        ms_args a;
        ms_init(&a);
        ms_est(&a, "estimator", ridge);
        ms_int(&a, "cv", 3);
        if (c == 1) {
            ms_int(&a, "n_iter", 2);
            ms_int(&a, "random_state", 0);
        }
        int64_t state = ms_new(names[c], &a, &family);
        OK(mojolearn_member_free(fr, ridge));
        if (!state) continue;
        OK(mojolearn_estimator_grid(state, 0, "alpha", 3, kinds, alphas, ints, NULL, NULL, NULL));
        OK(ms_fit_targets(family, state, MSR_X, MSR_N, MSR_D, MSR_Y, 1));
        double best = -1, means[3] = {0, 0, 0};
        CHECK(ms_result(state, "best_index_", "best_index_", &best, 1) == 1, "%s best_index_: %s", names[c],
              last_error());
        int64_t m = ms_result(state, "cv_results_", "mean_test_score", means, 3);
        int64_t len = 0;
        unsigned char *bytes = ms_save(family, state, &len, names[c]);
        if (bytes) {
            int64_t f2 = -1, s2 = 0;
            OK(mojolearn_model_load(bytes, len, MOJOLEARN_DEVICE_DEFAULT, &f2, &s2));
            if (s2) {
                double best2 = -2, means2[3] = {1, 1, 1};
                CHECK(ms_result(s2, "best_index_", "best_index_", &best2, 1) == 1 && best2 == best,
                      "%s loaded best_index_ %g, saved %g: %s", names[c], best2, best, last_error());
                /* lane sfix-meta: the m rows read, not the whole buffer: RandomizedSearchCV(n_iter=2) answers 2 rows,
                 * and the third word of each buffer is its initializer (0 saved, 1 loaded), so a whole-buffer memcmp
                 * failed a search whose loaded rows were equal */
                CHECK(ms_result(s2, "cv_results_", "mean_test_score", means2, 3) == m && m > 0 && m <= 3
                      && !memcmp(means, means2, (size_t)m * sizeof means[0]),
                      "%s loaded mean_test_score differs (%lld rows: %.17g %.17g vs %.17g %.17g): %s", names[c],
                      (long long)m, means2[0], means2[1], means[0], means[1], last_error());
                OK(mojolearn_member_free(f2, s2));
            }
            free(bytes);
        }
        ms_round(names[c], family, state, MSR_X, MSR_N, MSR_D, MS_REG_OPS, 1, 1);
    }
}

/* ---- hostile files: a little writer of the format (core/member_meta_archive.mojo module note) */

typedef struct { unsigned char *b; size_t n, cap; } ms_buf;

static void ms_grow(ms_buf *w, size_t more) {
    if (w->n + more > w->cap) {
        w->cap = (w->n + more) * 2 + 64;
        w->b = realloc(w->b, w->cap);
    }
}
static void ms_word(ms_buf *w, int64_t v) {
    ms_grow(w, 8);
    for (int k = 0; k < 8; k++) w->b[w->n++] = (unsigned char)(((uint64_t)v >> (8 * k)) & 255);
}
static void ms_patch(ms_buf *w, size_t at, int64_t v) {
    for (int k = 0; k < 8; k++) w->b[at + k] = (unsigned char)(((uint64_t)v >> (8 * k)) & 255);
}
static void ms_textw(ms_buf *w, const char *t) {
    size_t n = strlen(t);
    ms_word(w, (int64_t)n);
    ms_grow(w, n + 8);
    memcpy(w->b + w->n, t, n);
    w->n += n;
    while (w->n % 8) w->b[w->n++] = 0;
}
static int64_t ms_version = 0; /* the version word (bytes 16 .. 23) of a file this library saved */
static void ms_head(ms_buf *w) {
    ms_grow(w, 16);
    memcpy(w->b, "mojolearn-meta-1", 16);
    w->n = 16;
    /* the version of the file ms_hostile saved first (core/member_meta_archive.mojo META_ARCHIVE_VERSION): with a
       version written here by hand every hostile file was refused for it before the defect it carries was reached */
    ms_word(w, ms_version);
    ms_word(w, 0); /* the length, patched last */
}
/* the end of a file: its CLASSES section (none named), the byte it starts at, then the length word of the head */
static void ms_end(ms_buf *w) {
    int64_t at = (int64_t)w->n;
    ms_word(w, 0);
    ms_word(w, at);
    ms_patch(w, 24, (int64_t)w->n);
}
/* a VALUE of kind ESTIMATOR_LIST with `h` handles (the markers and children follow) */
static void ms_list_value(ms_buf *w, int64_t h) {
    ms_word(w, MOJOLEARN_VALUE_ESTIMATOR_LIST);
    ms_word(w, 0); /* number */
    ms_word(w, h); /* integer */
    ms_word(w, 0); /* cols */
    ms_textw(w, "");
    ms_word(w, 0); /* numbers */
    ms_word(w, 0); /* keys */
    ms_word(w, 0); /* exact */
    ms_word(w, 0); /* texts */
    ms_word(w, 0); /* extents */
    ms_word(w, -1); /* element type: unsaid */
    ms_word(w, h);
}
static void ms_named_tail(ms_buf *w) {
    ms_word(w, 0); /* grid */
    ms_word(w, 0); /* the grid's list mark */
    for (int k = 0; k < 4; k++) ms_word(w, 0); /* folds */
}
/* a chain of VotingClassifier settings nested `levels` deep (the innermost with no values) */
static void ms_chain(ms_buf *w, int levels, int top) {
    ms_textw(w, "VotingClassifier");
    ms_word(w, top);
    if (levels == 0) {
        ms_word(w, 0);
        ms_named_tail(w);
        return;
    }
    ms_word(w, 1);
    ms_textw(w, "estimators");
    ms_list_value(w, 1);
    ms_word(w, 1); /* a CHILD follows */
    size_t at = w->n;
    ms_word(w, 0);
    ms_chain(w, levels - 1, 0);
    ms_patch(w, at, (int64_t)(w->n - at - 8));
    ms_named_tail(w);
}

static void ms_refused_load(ms_buf *w, const char *what, const char *words) {
    int64_t f = -1, s = 0;
    REFUSED(mojolearn_model_load(w->b, (int64_t)w->n, MOJOLEARN_DEVICE_DEFAULT, &f, &s), what);
    CHECK(strstr(last_error(), words) != NULL, "%s: refused in other words: %s (want ...%s...)", what, last_error(),
          words);
    if (s) mojolearn_member_free(f, s);
}

static void ms_hostile(void) {
    /* 1. a saved file cut in half */
    int64_t f1 = -1, f2 = -1, family = -1;
    int64_t lr = ms_leaf("LogisticRegression", &f1);
    int64_t nb = ms_leaf("GaussianNB", &f2);
    int64_t list[2] = {lr, nb};
    ms_args a;
    ms_init(&a);
    ms_list(&a, "estimators", 2, list, "lr\x1f" "nb");
    int64_t state = ms_new("VotingClassifier", &a, &family);
    OK(mojolearn_member_free(f1, lr));
    OK(mojolearn_member_free(f2, nb));
    if (state) {
        OK(ms_fit_codes(family, state, MS_X, MS_N, MS_D, MS_Y, 2));
        int64_t len = 0;
        unsigned char *bytes = ms_save(family, state, &len, "VotingClassifier");
        if (bytes) {
            for (int k = 0; len >= 24 && k < 8; k++) ms_version |= (int64_t)((uint64_t)bytes[16 + k] << (8 * k));
            ms_buf cut = {bytes, (size_t)(len / 2), (size_t)len};
            ms_refused_load(&cut, "a saved file cut in half", "truncated");
            free(bytes);
        }
        OK(mojolearn_member_free(family, state));
    }
    /* 2. a nested estimator's length word larger than the bytes left */
    ms_buf w = {NULL, 0, 0};
    ms_head(&w);
    ms_textw(&w, "VotingClassifier");
    ms_word(&w, 1);
    ms_word(&w, 1);
    ms_textw(&w, "estimators");
    ms_list_value(&w, 1);
    ms_word(&w, 1);
    ms_word(&w, (int64_t)1 << 40);
    ms_end(&w);
    ms_refused_load(&w, "a nested length larger than the file", "remain");
    /* 3. a nested estimator class this library does not describe */
    w.n = 0;
    ms_head(&w);
    ms_textw(&w, "VotingClassifier");
    ms_word(&w, 1);
    ms_word(&w, 1);
    ms_textw(&w, "estimators");
    ms_list_value(&w, 1);
    ms_word(&w, 1);
    size_t at = w.n;
    ms_word(&w, 0);
    ms_textw(&w, "NoSuchEstimator");
    ms_word(&w, 0);
    ms_word(&w, 0);
    ms_named_tail(&w);
    ms_patch(&w, at, (int64_t)(w.n - at - 8));
    ms_named_tail(&w);
    ms_end(&w);
    ms_refused_load(&w, "an unknown nested class", "does not describe");
    /* 4. nesting deeper than the cap (14 levels; the cap is 10) */
    w.n = 0;
    ms_head(&w);
    ms_chain(&w, 14, 1);
    ms_end(&w);
    ms_refused_load(&w, "a nesting deeper than the cap", "deeper than");
    free(w.b);
}

static void smoke_metasave(void) {
    ms_vote_lifetime();
    ms_class_formats();
    ms_searches();
    ms_hostile();
}

#else
static void smoke_metasave(void) { printf("capi_smoke: SKIP metasave (no MOJOLEARN_FAMILY_ENSEMBLE)\n"); }
#endif

#endif

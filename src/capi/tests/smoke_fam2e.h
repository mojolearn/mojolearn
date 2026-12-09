/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_fam2e.h: THE DECOMPOSITION AND MANIFOLD FAMILIES FROM PLAIN C (lane fam2-e, family wave pass 2, 2026-12-06):
 * Pls 22, Decomposition 31, XDecomp 32, Manifold 33, Cholesky 38, Tsne 42, routed by core/member_route_rows_fam2e.mojo.
 * Included by capi/tests/capi_smoke.c after its helpers (CHECK, OK, REFUSED, EXPECT_TEXT, last_error, the conformance
 * fixture of conformance.h); `smoke_fam2e()` is called from its main. Runs on the library's own column (CPU or one GPU
 * vendor, identical or fast): every state is made BY NAME on MOJOLEARN_DEVICE_DEFAULT.
 *
 * ONE CASE PER ESTIMATOR CLASS the C path serves (26 of the 27 in the six schema files; every one routed): construct
 * by name with non-default parameters, fit on the conformance fixture the schema names (spec C29: the shared 12 x 3 X;
 * the non-negative "counts" X for NMF, LatentDirichletAllocation and AlternatingLeastSquares, whose schema entries
 * name it; y the row number where the fit takes y; a 3 x 3 SPD matrix for Cholesky), call EVERY method the schema lists (by index:
 * mojolearn_estimator_method) and read EVERY attribute (mojolearn_estimator_attribute_info / _attribute), each output
 * checked finite; a method or attribute the schema marks c_pending must be refused in its "is not served yet" words.
 * Then ONE refusal with its exact text at its stage (the door's words from the schema: an enum's text, or the one
 * numeric_mode text of spec C28), the fitted digest printed ("capi_smoke: digest <est> <hex>", identical columns
 * only: a fast state has none) and DETERMINISM: a second fit of the same construction gives the same digest.
 * Expected values come from the Python behaviour cited beside each check (lane RESULT files) or are properties
 * (shapes, finiteness, determinism, Cholesky's residual A X - B).
 *
 * LatentDirichletAllocation.partial_fit is c_pending (core/schema/xdecomp.json): refused in its "is not served yet"
 * words. IncrementalPCA.partial_fit is served by the member (its state's own partial fit, no call words) and MUST
 * succeed: a partial fit is mojolearn_member_fit with flags MOJOLEARN_OP_PARTIAL_FIT (lane PASS2-WIRE, ABI 8: the
 * wiring item W4 of audit lane afam2-e, made on the fit's call because partial_fit takes the fit's y and weights).
 *
 * UMAP is run twice: init='random' (the start on the route's two x_decomp images) and init='multi_component' (no
 * image: core/manifold_member.mojo `_start` decides it by its code; audit lane afam2-e).
 */
#ifndef MOJOLEARN_SMOKE_FAM2E_H
#define MOJOLEARN_SMOKE_FAM2E_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAM2E_MODE_TEXT "ValueError: numeric_mode must be fast, identical or None"
#define FAM2E_MAX_PARAMS 6 /* a case's own parameters (at most 5) plus the one bad parameter of its fit refusal */

typedef struct {
    const char *estimator;
    int n;                                     /* named parameters given at construction */
    const char *keys[FAM2E_MAX_PARAMS];
    int64_t kinds[FAM2E_MAX_PARAMS];
    double numbers[FAM2E_MAX_PARAMS];
    const char *texts[FAM2E_MAX_PARAMS];
    int counts;                                /* 1: fit on the counts fixture (the schema's "fixture": "counts") */
    const char *bad_key;                       /* the one refusal: this parameter, a TEXT value ... */
    const char *bad_text;                      /* ... with this spelling ... */
    int bad_construct;                         /* ... refused at construction (1) or at fit (0) ... */
    const char *refusal;                       /* ... in these words */
    int no_y;                                  /* 1: an optional y is not given (an unsupervised fit) */
} fam2e_case;

static int64_t fam2e_column_mode = -1;
/* the running case's no_y (fam2e_run sets it, every fit of the case reads it through fam2e_fit_y) */
static int fam2e_no_y = 0;

static int fam2e_has(const char *text, const char *part) { return strstr(text, part) != NULL; }

static int64_t fam2e_size(int64_t dtype) {
    if (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_I64) return 8;
    if (dtype == MOJOLEARN_DTYPE_U8) return 1;
    return 4;
}

/* every float word of a buffer finite (integer dtypes: nothing to check) */
static int fam2e_finite(const void *data, int64_t count, int64_t dtype) {
    if (dtype == MOJOLEARN_DTYPE_F32) {
        const float *f = (const float *)data;
        for (int64_t i = 0; i < count; i++)
            if (!isfinite(f[i])) return 0;
    } else if (dtype == MOJOLEARN_DTYPE_F64) {
        const double *d = (const double *)data;
        for (int64_t i = 0; i < count; i++)
            if (!isfinite(d[i])) return 0;
    }
    return 1;
}

/* the fit's y as its method takes it: the conformance targets (row numbers) or class codes */
static void fam2e_fit_y(const char *est, const void **y, int64_t *y_rows, int64_t *y_dtype, int64_t *classes) {
    int64_t inputs = 0;
    OK(mojolearn_estimator_method(est, "fit", 0, NULL, 0, NULL, NULL, NULL, &inputs, NULL, NULL, NULL, NULL));
    *y = NULL;
    *y_rows = 0;
    *y_dtype = MOJOLEARN_DTYPE_F32;
    *classes = 0;
    if (fam2e_no_y) return; /* an optional y left out: UMAP's unsupervised fit */
    if (inputs & MOJOLEARN_INPUT_Y_CODES) {
        *y = MOJOLEARN_CONFORMANCE_Y_CODES;
        *y_rows = MOJOLEARN_CONFORMANCE_ROWS;
        *y_dtype = MOJOLEARN_DTYPE_I32;
        *classes = MOJOLEARN_CONFORMANCE_CLASSES;
    } else if (inputs & MOJOLEARN_INPUT_Y) {
        *y = MOJOLEARN_CONFORMANCE_Y;
        *y_rows = MOJOLEARN_CONFORMANCE_ROWS;
    }
}

static int64_t fam2e_new(const fam2e_case *k, const double *const *tuples, const int64_t *integers, int64_t *family,
                         int64_t *state) {
    return mojolearn_estimator_new_named(k->estimator, k->n, k->keys, k->kinds, k->numbers, integers, k->texts, tuples,
                                         family, state);
}

static int64_t fam2e_fit(const char *est, int64_t family, int64_t state, const float *x) {
    const void *y;
    int64_t y_rows, y_dtype, classes;
    fam2e_fit_y(est, &y, &y_rows, &y_dtype, &classes);
    return mojolearn_member_fit(family, state, x, MOJOLEARN_CONFORMANCE_ROWS, MOJOLEARN_CONFORMANCE_COLS,
                                MOJOLEARN_DTYPE_F32, y, y_rows, y_rows ? 1 : 0, y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32,
                                classes, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* the digest of a fitted state into text (65 bytes); "" on a fast column (refused there in digest_'s words) */
static void fam2e_digest(const char *est, int64_t family, int64_t state, char *text) {
    int64_t length = 0;
    text[0] = '\0';
    if (fam2e_column_mode != MOJOLEARN_MODE_IDENTICAL) {
        REFUSED(mojolearn_member_digest(family, state, text, 65, &length), "the digest of a fast state");
        text[0] = '\0';
        return;
    }
    /* lane CAPI-STATE: served (Python's digest_, 64 hex digits) or refused in words (text ""), as its case says */
    (void)digest_or_refused(est, family, state, text);
}

/* every method of the schema on a fitted state (fit itself excepted); `x` the fit's X */
static void fam2e_methods(const char *est, int64_t family, int64_t state, const float *x) {
    int64_t count = -1;
    OK(mojolearn_estimator_method(est, NULL, -1, NULL, 0, &count, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
    float *transformed = NULL; /* the last TRANSFORM output: an inverse_transform's input */
    int64_t transformed_cols = 0;
    const int64_t rows = MOJOLEARN_CONFORMANCE_ROWS, cols = MOJOLEARN_CONFORMANCE_COLS;
    for (int64_t m = 0; m < count; m++) {
        char name[64];
        int64_t op = -1, fit_output = 0, inputs = 0, output = -1, out_dtype = -1, role = -1, query = -1;
        OK(mojolearn_estimator_method(est, NULL, m, name, sizeof name, NULL, &op, &fit_output, &inputs, &output,
                                      &out_dtype, &role, &query));
        if (op == MOJOLEARN_OP_FIT && fit_output == 0) continue; /* fit: the case's own */
        if (op == MOJOLEARN_OP_NAMES) {
            /* get_feature_names_out (decision (a), lane W1C-CORE; the 19 c_pending names methods converted by W1C-GEN
             * 61a00b1bc7): a RESULT of names through mojolearn_member_call_named (smoke_fam2d.h smoke_names_call);
             * SparseCoder's stays c_pending (Python counts its dictionary PARAMETER) and is refused in its words */
            if (smoke_names_call(est, family, state, -1) < 0)
                CHECK(fam2e_has(last_error(), "is not served yet"), "%s.%s refused: %s", est, name, last_error());
            continue;
        }
        if ((inputs & MOJOLEARN_INPUT_NO_X) && query >= 0
            && (output == MOJOLEARN_OUTPUT_ROWS || output == MOJOLEARN_OUTPUT_RESULT)) {
            /* lane P3-M-XDEC: an X-less query whose array is not sized by X's rows (FactorAnalysis get_covariance /
             * get_precision, MinCovDet get_precision: n_features_in_ x n_features_in_; the pending
             * get_feature_names_out), or a RESULT query with required keywords (AlternatingLeastSquares recommend /
             * similar_items, lane AUDIT-P3-M-XDEC), is called with its own size and words in
             * capi/tests/smoke_p3xdec.h */
            printf("capi_smoke: %s.%s: an X-less query, called in smoke_p3xdec\n", est, name);
            continue;
        }
        const void *y = NULL;
        int64_t y_rows = 0, y_dtype = MOJOLEARN_DTYPE_F32;
        if (inputs & MOJOLEARN_INPUT_Y_CODES) {
            y = MOJOLEARN_CONFORMANCE_Y_CODES;
            y_rows = rows;
            y_dtype = MOJOLEARN_DTYPE_I32;
        } else if (inputs & MOJOLEARN_INPUT_Y) {
            y = MOJOLEARN_CONFORMANCE_Y;
            y_rows = rows;
        }
        const float *in = x;
        int64_t in_cols = cols;
        int64_t asked = op == MOJOLEARN_OP_FIT ? fit_output : op;
        if (op == MOJOLEARN_OP_INVERSE_TRANSFORM) {
            if (transformed == NULL) {
                printf("capi_smoke: %s.%s: no transform output before it, not called\n", est, name);
                continue;
            }
            in = transformed;
            in_cols = transformed_cols;
        }
        int64_t width = 1, dtype = out_dtype;
        void *dst = NULL;
        if (output == MOJOLEARN_OUTPUT_ROWS) {
            int64_t odt = -1;
            int64_t rc = mojolearn_member_outputs(family, state, asked, 0, 0, in_cols, y_rows ? 1 : 0, NULL, &width, &odt);
            if (rc != 0) {
                CHECK(fam2e_has(last_error(), "is not served yet"), "%s.%s outputs refused: %s", est, name, last_error());
                continue;
            }
            if (dtype < 0) dtype = odt >= 0 ? odt : MOJOLEARN_DTYPE_F32;
            dst = calloc((size_t)(rows * (width > 0 ? width : 1)), (size_t)fam2e_size(dtype));
        }
        double value = NAN;
        int64_t rc;
        if (op == MOJOLEARN_OP_FIT) {
            /* fit_transform / fit_predict: a refit that also writes the training rows' output */
            const void *fy;
            int64_t fy_rows, fy_dtype, classes;
            fam2e_fit_y(est, &fy, &fy_rows, &fy_dtype, &classes);
            rc = mojolearn_member_fit(family, state, in, rows, in_cols, MOJOLEARN_DTYPE_F32, fy, fy_rows,
                                      fy_rows ? 1 : 0, fy_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, classes, 0, fit_output,
                                      dst, rows, width, dtype, 0, NULL, NULL, NULL, NULL, NULL, NULL);
        } else if (op == MOJOLEARN_OP_PARTIAL_FIT) {
            /* partial_fit: mojolearn_member_fit with flags MOJOLEARN_OP_PARTIAL_FIT (ABI 8, lane PASS2-WIRE), one more
             * batch over the fitted state with the fit's y; no output */
            const void *fy;
            int64_t fy_rows, fy_dtype, classes;
            fam2e_fit_y(est, &fy, &fy_rows, &fy_dtype, &classes);
            rc = mojolearn_member_fit(family, state, in, rows, in_cols, MOJOLEARN_DTYPE_F32, fy, fy_rows,
                                      fy_rows ? 1 : 0, fy_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, classes,
                                      MOJOLEARN_OP_PARTIAL_FIT, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL);
        } else {
            /* lane P3-M-XDEC: a method without X (Isomap reconstruction_error: a SCORE query) is called without one */
            const float *call_x = (inputs & MOJOLEARN_INPUT_NO_X) ? NULL : in;
            rc = mojolearn_member_call(family, state, op, call_x, call_x ? rows : 0, call_x ? in_cols : 0,
                                       MOJOLEARN_DTYPE_F32, y, y_rows, y_rows ? 1 : 0, y_dtype, NULL, 0, 0, dst,
                                       dst ? rows : 0, dst ? width : 0, dtype, query >= 0 ? query + 1 : 0, &value);
        }
        if (rc != 0) {
            /* "n_dst 2": a two-output fit_transform (PLS: Python's (x_scores, y_scores)) given this loop's one dst,
               refused in the C API's words; served with two dsts (smoke_p3xdec.h; rt-classical) */
            CHECK(fam2e_has(last_error(), "is not served yet") || fam2e_has(last_error(), "n_dst 2"),
                  "%s.%s refused: %s", est, name, last_error());
        } else if (output == MOJOLEARN_OUTPUT_ROWS) {
            CHECK(width >= 1 && fam2e_finite(dst, rows * width, dtype), "%s.%s: %lld columns, not all finite", est,
                  name, (long long)width);
            if (asked == MOJOLEARN_OP_TRANSFORM && dtype == MOJOLEARN_DTYPE_F32) {
                free(transformed);
                transformed = (float *)dst;
                transformed_cols = width;
                dst = NULL;
            }
        } else if (output == MOJOLEARN_OUTPUT_SCALAR) {
            CHECK(isfinite(value), "%s.%s = %g", est, name, value);
        }
        free(dst);
    }
    free(transformed);
}

/* every attribute of the schema on a fitted state, each read whole and checked finite */
static void fam2e_attributes(const char *est, int64_t state) {
    int64_t count = -1;
    OK(mojolearn_estimator_attribute_info(est, NULL, 0, NULL, 0, &count, NULL, NULL));
    for (int64_t a = 0; a < count; a++) {
        char name[64];
        OK(mojolearn_estimator_attribute_info(est, NULL, a, name, sizeof name, NULL, NULL, NULL));
        int64_t r = 0, c = 0, t = -1;
        /* a LIST attribute (pass 3, ABI 9: UMAP's graph_, lane M-MANI): every item read and checked finite */
        int64_t items = -1;
        if (mojolearn_estimator_attribute_items(est, state, name, &items) == 0 && items >= 0) {
            for (int64_t i = 0; i < items; i++) {
                OK(mojolearn_estimator_attribute_item(est, state, name, i, NULL, 0, -1, &r, &c, &t));
                int64_t item_bytes = r * c * fam2e_size(t);
                void *item = calloc((size_t)(item_bytes > 0 ? item_bytes : 1), 1);
                OK(mojolearn_estimator_attribute_item(est, state, name, i, item, item_bytes, -1, &r, &c, &t));
                CHECK(fam2e_finite(item, r * c, t), "%s.%s[%lld] not finite", est, name, (long long)i);
                free(item);
            }
            continue;
        }
        if (mojolearn_estimator_attribute(est, state, name, NULL, 0, -1, &r, &c, &t) != 0) {
            CHECK(fam2e_has(last_error(), "is not served yet"), "%s.%s refused: %s", est, name, last_error());
            continue;
        }
        int64_t bytes = r * c * fam2e_size(t);
        void *dst = calloc((size_t)(bytes > 0 ? bytes : 1), 1);
        OK(mojolearn_estimator_attribute(est, state, name, dst, bytes, -1, &r, &c, &t));
        CHECK(fam2e_finite(dst, r * c, t), "%s.%s (%lld x %lld) not finite", est, name, (long long)r, (long long)c);
        free(dst);
    }
}

/* one attribute as a float64 scalar */
static double fam2e_scalar(const char *est, int64_t state, const char *name) {
    double v = NAN;
    int64_t r = 0, c = 0, t = -1;
    OK(mojolearn_estimator_attribute(est, state, name, &v, (int64_t)sizeof v, MOJOLEARN_DTYPE_F64, &r, &c, &t));
    CHECK(r == 1 && c == 1, "%s.%s is %lld x %lld, not a scalar", est, name, (long long)r, (long long)c);
    return v;
}

/* THE CASE: construct, fit, every method and attribute, the digest twice (determinism), the one refusal */
static void fam2e_run(const fam2e_case *k, const double *const *tuples, const int64_t *integers, const float *x) {
    int64_t family = -1, state = 0;
    char first[65] = "", second[65] = "";
    fam2e_no_y = k->no_y;
    for (int round = 0; round < 2; round++) {
        state = 0;
        OK(fam2e_new(k, tuples, integers, &family, &state));
        if (state == 0) return;
        OK(fam2e_fit(k->estimator, family, state, x));
        if (round == 0) {
            fam2e_methods(k->estimator, family, state, x);
            /* the methods refit some states (fit_transform): fit again before the attributes and the digest */
            OK(fam2e_fit(k->estimator, family, state, x));
            fam2e_attributes(k->estimator, state);
            /* AlternatingLeastSquares has no n_features_in_ (core/schema/xdecomp.json): its name is tested FIRST, so
             * the attribute is never asked of it (audit lane afam2-e: it was asked, and OK() failed, before) */
            CHECK(strcmp(k->estimator, "AlternatingLeastSquares") == 0 ||
                      fam2e_scalar(k->estimator, state, "n_features_in_") == MOJOLEARN_CONFORMANCE_COLS,
                  "%s.n_features_in_", k->estimator);
        }
        fam2e_digest(k->estimator, family, state, round == 0 ? first : second);
        if (round == 1) break;
        OK(mojolearn_member_free(family, state));
    }
    if (first[0] != '\0') {
        printf("capi_smoke: digest %s %s\n", k->estimator, first);
        CHECK(strcmp(first, second) == 0, "%s: two fits of one construction, two digests %s / %s", k->estimator, first,
              second);
    }
    OK(mojolearn_member_free(family, state));
    /* the one refusal, at its stage, in the door's words */
    const char *bk[1] = {k->bad_key};
    int64_t bkk[1] = {MOJOLEARN_VALUE_TEXT};
    double bnn[1] = {0.0};
    const char *bt[1] = {k->bad_text};
    state = 0;
    if (k->bad_construct) {
        REFUSED(mojolearn_estimator_new_named(k->estimator, 1, bk, bkk, bnn, NULL, bt, NULL, &family, &state),
                k->estimator);
        EXPECT_TEXT(k->refusal);
        return;
    }
    /* the case's own parameters plus the bad one (an estimator whose construction needs a parameter keeps it) */
    fam2e_case bad = *k;
    if (bad.n < FAM2E_MAX_PARAMS) {
        bad.keys[bad.n] = k->bad_key;
        bad.kinds[bad.n] = MOJOLEARN_VALUE_TEXT;
        bad.numbers[bad.n] = 0.0;
        bad.texts[bad.n] = k->bad_text;
        bad.n++;
    }
    OK(fam2e_new(&bad, tuples, integers, &family, &state));
    if (state == 0) return;
    REFUSED(fam2e_fit(k->estimator, family, state, x), k->estimator);
    EXPECT_TEXT(k->refusal);
    OK(mojolearn_member_free(family, state));
}

#define FAM2E_I MOJOLEARN_VALUE_INT
#define FAM2E_F MOJOLEARN_VALUE_FLOAT
#define FAM2E_T MOJOLEARN_VALUE_TEXT
#define FAM2E_B MOJOLEARN_VALUE_BOOL

static void smoke_fam2e(void) {
    int64_t device = -1, vendor = -1;
    OK(mojolearn_core_column(&device, &vendor, &fam2e_column_mode));
    for (int f = 22; f <= 42; f++) {
        if (f != 22 && f != 31 && f != 32 && f != 33 && f != 38 && f != 42) continue;
        OK(mojolearn_member_route_check(f, MOJOLEARN_DEVICE_DEFAULT, MOJOLEARN_MODE_DEFAULT));
        int64_t devices = -1, modes = -1;
        OK(mojolearn_member_capabilities(f, 0, NULL, &devices, &modes));
        CHECK(devices == ((int64_t)1 << device), "family %d devices mask %lld", f, (long long)devices);
    }
    /* the two conformance fixtures (spec C29; conformance.h): the shared X and the non-negative counts X */
    const float *fx = MOJOLEARN_CONFORMANCE_X;
    const float *cx = MOJOLEARN_CONFORMANCE_COUNTS_X;

    /* the cases (non-default parameters; the refusal of each: an enum's door text where the class has one, else the
     * one numeric_mode text of spec C28, which every class here checks at fit) */
    static const fam2e_case cases[] = {
        {"PLSRegression", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"PLSCanonical", 2, {"n_components", "algorithm"}, {FAM2E_I, FAM2E_T}, {1, 0}, {NULL, "svd"}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"CCA", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        /* PCA svd_solver='randomized': its power_iteration_normalizer is read (core/schema/decomposition.json
         * read_when svd_solver randomized), so 'bogus' is refused at fit_data in the door's words */
        {"PCA", 3, {"n_components", "svd_solver", "random_state"}, {FAM2E_I, FAM2E_T, FAM2E_I}, {2, 0, 3},
         {NULL, "randomized", NULL}, 0,
         "power_iteration_normalizer", "bogus", 0, "power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'"},
        {"TruncatedSVD", 2, {"n_components", "random_state"}, {FAM2E_I, FAM2E_I}, {2, 3}, {NULL, NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"IncrementalPCA", 1, {"n_components"}, {FAM2E_I}, {2}, {NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"NMF", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 50},
         {NULL, NULL, NULL}, 1, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        /* compute_inverse_components=True: inverse_components_ is served only with it (inverse_transform without it
         * computes the pseudo-inverse at its first call and keeps it unsaved since 2026-12-06,
         * core/xdecomp_member.mojo `_rp_lazy_inverse`, as scikit-learn computes it); the digest of a state without
         * it (2 blocks) is the generic conformance digest's (lane cfix-e) */
        {"GaussianRandomProjection", 3, {"n_components", "random_state", "compute_inverse_components"},
         {FAM2E_I, FAM2E_I, FAM2E_B}, {2, 5, 1}, {NULL, NULL, NULL}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"SparseRandomProjection", 3, {"n_components", "random_state", "compute_inverse_components"},
         {FAM2E_I, FAM2E_I, FAM2E_B}, {2, 5, 1}, {NULL, NULL, NULL}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"FastICA", 2, {"n_components", "random_state"}, {FAM2E_I, FAM2E_I}, {2, 0}, {NULL, NULL}, 0,
         "algorithm", "bogus", 0, "algorithm must be 'parallel' or 'deflation'"},
        {"FactorAnalysis", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0,
         "rotation", "bogus", 0, "rotation must be None, 'varimax' or 'quartimax'"},
        {"DictionaryLearning", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 0, 5}, {NULL, NULL, NULL}, 0, "fit_algorithm", "bogus", 0, "fit_algorithm must be 'lars' or 'cd'"},
        {"MiniBatchDictionaryLearning", 4, {"n_components", "random_state", "batch_size", "max_iter"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 4, 2}, {NULL, NULL, NULL, NULL}, 0,
         "fit_algorithm", "bogus", 0, "fit_algorithm must be 'lars' or 'cd'"},
        {"SparsePCA", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 5},
         {NULL, NULL, NULL}, 0, "method", "bogus", 0, "method must be 'lars' or 'cd'"},
        {"MiniBatchSparsePCA", 4, {"n_components", "random_state", "batch_size", "max_iter"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 4, 2}, {NULL, NULL, NULL, NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"MinCovDet", 1, {"random_state"}, {FAM2E_I}, {3}, {NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"EllipticEnvelope", 2, {"random_state", "contamination"}, {FAM2E_I, FAM2E_F}, {3, 0.2}, {NULL, NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"LatentDirichletAllocation", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 0, 5}, {NULL, NULL, NULL}, 1, "learning_method", "bogus", 0, "learning_method must be 'batch' or 'online'"},
        {"Isomap", 2, {"n_neighbors", "n_components"}, {FAM2E_I, FAM2E_I}, {8, 2}, {NULL, NULL}, 0,
         "path_method", "bogus", 0, "path_method must be 'auto', 'FW' or 'D'"},
        {"LocallyLinearEmbedding", 3, {"n_neighbors", "n_components", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {8, 2, 0}, {NULL, NULL, NULL}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"MDS", 4, {"n_components", "n_init", "max_iter", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 1, 50, 0}, {NULL, NULL, NULL, NULL}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        {"ClassicalMDS", 1, {"n_components"}, {FAM2E_I}, {2}, {NULL}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        /* calculate_training_loss=True (lane P3-M-XDEC): training_loss_ is served with it and refused in Python's
         * missing-attribute words without it (core/xdecomp_member.mojo XDECOMP_BLOCK_ALS_LOSS) */
        {"AlternatingLeastSquares", 4, {"factors", "iterations", "random_state", "calculate_training_loss"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_B}, {2, 3, 0, 1}, {NULL, NULL, NULL, NULL}, 1, "numeric_mode", "bogus", 0,
         FAM2E_MODE_TEXT},
        /* UMAP init='random': the start runs on the route's x_decomp images (route.second / third, words 24 .. 29);
         * n_components=40 is refused at construction (bindings/umap_parameters_native_door.mojo; fam1-e RESULT).
         * UMAP's y is optional: this case fits SUPERVISED on the row numbers with target_metric='l2' (the default
         * 'categorical' target, labels encoded by the core, is smoke_p3mani's: pass 3, lane M-MANI), the next one
         * UNSUPERVISED (no y, the common use) */
        {"UMAP", 5, {"n_neighbors", "n_epochs", "init", "random_state", "target_metric"},
         {FAM2E_I, FAM2E_I, FAM2E_T, FAM2E_I, FAM2E_T}, {5, 10, 0, 0, 0}, {NULL, NULL, "random", NULL, "l2"}, 0,
         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
        /* init='multi_component' (code -1): no x_decomp image is read although the route carries them (afam2-e) */
        {"UMAP", 4, {"n_neighbors", "n_epochs", "init", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_T, FAM2E_I},
         {5, 10, 0, 0}, {NULL, NULL, "multi_component", NULL}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT, 1},
        {"TSNE", 3, {"perplexity", "max_iter", "init"}, {FAM2E_F, FAM2E_I, FAM2E_T}, {3.0, 250, 0},
         {NULL, NULL, "random"}, 0, "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT},
    };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        fam2e_run(&cases[c], NULL, NULL, cases[c].counts ? cx : fx);
    fam2e_no_y = 0;

    int64_t family = -1, state = 0;
    /* known values from the Python door (lane RESULT files): PCA(n_components=2).n_components_ 2 (fam1-e); TSNE's
     * learning_rate_ for perplexity 3 on 12 rows max(12 / 12 / 4, 50) = 50 (afam1-e); IncrementalPCA's
     * n_samples_seen_ the fit's 12 rows */
    {
        const char *k[1] = {"n_components"};
        int64_t kk[1] = {FAM2E_I};
        double nn[1] = {2};
        OK(mojolearn_estimator_new_named("PCA", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(fam2e_fit("PCA", family, state, fx));
        CHECK(fam2e_scalar("PCA", state, "n_components_") == 2.0, "PCA(n_components=2).n_components_");
        OK(mojolearn_member_free(family, state));
        OK(mojolearn_estimator_new_named("IncrementalPCA", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(fam2e_fit("IncrementalPCA", family, state, fx));
        CHECK(fam2e_scalar("IncrementalPCA", state, "n_samples_seen_") == (double)MOJOLEARN_CONFORMANCE_ROWS,
              "IncrementalPCA.n_samples_seen_");
        OK(mojolearn_member_free(family, state));
        const char *tk[2] = {"perplexity", "init"};
        int64_t tkk[2] = {FAM2E_F, FAM2E_T};
        double tnn[2] = {3.0, 0};
        const char *ttt[2] = {NULL, "random"};
        OK(mojolearn_estimator_new_named("TSNE", 2, tk, tkk, tnn, NULL, ttt, NULL, &family, &state));
        OK(fam2e_fit("TSNE", family, state, fx));
        CHECK(fam2e_scalar("TSNE", state, "learning_rate_") == 50.0, "TSNE(perplexity=3).learning_rate_");
        OK(mojolearn_member_free(family, state));
        /* UMAP(n_components=40) refused at construction, in the door's words */
        const char *uk[1] = {"n_components"};
        int64_t ukk[1] = {FAM2E_I};
        double unn[1] = {40};
        REFUSED(mojolearn_estimator_new_named("UMAP", 1, uk, ukk, unn, NULL, NULL, NULL, &family, &state),
                "UMAP(n_components=40)");
        EXPECT_TEXT("ValueError: UMAP n_components must be in [1, 32]");
    }

    /* SparseCoder: its dictionary (2 atoms x 3 features) is an ARRAY named at construction, packed INLINE into the
     * member's words (core/xdecomp_member.mojo `_coder_inline`) */
    {
        static const double atoms[6] = {1.0, 0.0, 0.0, 0.0, 0.6, 0.8};
        const double *tuples[2] = {atoms, NULL};
        int64_t integers[2] = {6, 0};
        static const fam2e_case coder = {"SparseCoder", 2, {"dictionary", "transform_algorithm"},
                                         {MOJOLEARN_VALUE_ARRAY, FAM2E_T}, {3, 0}, {NULL, "lasso_cd"}, 0,
                                         "numeric_mode", "bogus", 0, FAM2E_MODE_TEXT};
        fam2e_run(&coder, tuples, integers, fx);
    }

    /* Cholesky: A (3 x 3 SPD) = L L^T with jitter 0.0; solve(B) checked by its residual A X - B; info_ 0; jitter=None
     * takes the profile's ridge (route word 3, a positive 2^-20: gaussian_process/estimator.mojo); jitter='x' is
     * refused at construction in the door's words (bindings/linalg_native_door.mojo:223) */
    {
        const float a[9] = {4.0f, 2.0f, 0.4f, 2.0f, 5.0f, 1.0f, 0.4f, 1.0f, 3.0f};
        const float b[3] = {1.0f, -2.0f, 0.5f};
        float sol[3] = {0, 0, 0};
        const char *k[1] = {"jitter"};
        int64_t kk[1] = {FAM2E_F};
        double nn[1] = {0.0};
        OK(mojolearn_estimator_new_named("Cholesky", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, a, 3, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                                0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        OK(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, b, 3, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, sol, 3,
                                 1, MOJOLEARN_DTYPE_F32, 0, NULL));
        for (int i = 0; i < 3; i++) {
            double r = -b[i];
            for (int j = 0; j < 3; j++) r += (double)a[i * 3 + j] * sol[j];
            CHECK(fabs(r) <= 1e-4, "Cholesky.solve residual row %d: %g", i, r);
        }
        CHECK(fam2e_scalar("Cholesky", state, "info_") == 0.0, "Cholesky.info_");
        CHECK(fam2e_scalar("Cholesky", state, "jitter_") == 0.0, "Cholesky(jitter=0.0).jitter_");
        fam2e_attributes("Cholesky", state);
        char text[65];
        fam2e_digest("Cholesky", family, state, text);
        if (text[0] != '\0') printf("capi_smoke: digest Cholesky %s\n", text);
        REFUSED(mojolearn_member_call(family, state, MOJOLEARN_OP_PREDICT, b, 2, 1, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0,
                                      sol, 2, 1, MOJOLEARN_DTYPE_F32, 0, NULL), "Cholesky.solve with 2 rows");
        OK(mojolearn_member_free(family, state));
        OK(mojolearn_estimator_new_named("Cholesky", 0, NULL, NULL, NULL, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, a, 3, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                                0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        double ridge = fam2e_scalar("Cholesky", state, "jitter_");
        CHECK(ridge > 0.0 && ridge < 1e-5, "Cholesky(jitter=None).jitter_ %g (the profile's ridge)", ridge);
        OK(mojolearn_member_free(family, state));
        const char *bt[1] = {"x"};
        int64_t bkk[1] = {FAM2E_T};
        REFUSED(mojolearn_estimator_new_named("Cholesky", 1, k, bkk, nn, NULL, bt, NULL, &family, &state),
                "Cholesky(jitter='x')");
        EXPECT_TEXT("TypeError: mojolearn Cholesky: jitter must be a float, 0.0 or None");
    }
}

#endif /* MOJOLEARN_SMOKE_FAM2E_H */

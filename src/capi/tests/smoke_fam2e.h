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
 * Lane csmoke2-a (2026-12-09): DETERMINISM (two fits, one digest; a fast digest refused), n_features_in_, each class's
 * refusal, the known values and Cholesky's info_ / jitter_ / refusals moved to member_cases_csmoke_a.json (fam2e_*; C
 * recoverable at 830ccb6d3b). Here stay the walk (FORM W) and the route / capability entries; Cholesky's residual
 * moved to member_cases_conv_a.json (lane conv-a, 2026-12-09: linalg.matmul of A and the solve; C at 5962180d95).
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

#define FAM2E_MAX_PARAMS 6 /* a case's own parameters (at most 5) */

typedef struct {
    const char *estimator;
    int n;                                     /* named parameters given at construction */
    const char *keys[FAM2E_MAX_PARAMS];
    int64_t kinds[FAM2E_MAX_PARAMS];
    double numbers[FAM2E_MAX_PARAMS];
    const char *texts[FAM2E_MAX_PARAMS];
    int counts;                                /* 1: fit on the counts fixture (the schema's "fixture": "counts") */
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

/* the digest of a fitted state into text (65 bytes), printed by the walk; "" on a fast column (its refusal there:
   the member cases fam2e_<class>) */
static void fam2e_digest(const char *est, int64_t family, int64_t state, char *text) {
    text[0] = '\0';
    if (fam2e_column_mode != MOJOLEARN_MODE_IDENTICAL) return;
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
        if (op == MOJOLEARN_OP_TRANSFORM && strcmp(name, "correct_covariance") == 0) {
            /* a query of the fitted state whose answer is n_features_in_ x n_features_in_ (its values are judged by the
               verify tests of lane w1107) */
            float corrected[MOJOLEARN_CONFORMANCE_COLS * MOJOLEARN_CONFORMANCE_COLS];
            OK(mojolearn_member_call(family, state, op, x, rows, cols, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0,
                                     corrected, cols, cols, MOJOLEARN_DTYPE_F32, query + 1, NULL));
            CHECK(fam2e_finite(corrected, cols * cols, MOJOLEARN_DTYPE_F32), "%s.%s is not finite", est, name);
            continue;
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
            int64_t call_rows = rows;
            /* lane w694: error_norm(comp_cov) (lane w520-s3a, MinCovDet and EllipticEnvelope) takes an n_features x
               n_features covariance, not the fit's rows: given the fitted covariance_ itself, whose difference from
               covariance_ is zero, so the default squared, scaled Frobenius norm is exactly 0 (checked below) */
            float *comp_cov = NULL;
            int is_error_norm = strcmp(name, "error_norm") == 0;
            if (is_error_norm) {
                int64_t cr = 0, cc = 0, ct = -1;
                OK(mojolearn_estimator_attribute(est, state, "covariance_", NULL, 0, -1, &cr, &cc, &ct));
                CHECK(cr == cols && cc == cols && ct == MOJOLEARN_DTYPE_F32, "%s.covariance_ %lld x %lld dtype %lld",
                      est, (long long)cr, (long long)cc, (long long)ct);
                comp_cov = (float *)calloc((size_t)(cols * cols), sizeof(float));
                OK(mojolearn_estimator_attribute(est, state, "covariance_", comp_cov,
                                                 (int64_t)(cols * cols * sizeof(float)), -1, &cr, &cc, &ct));
                call_x = comp_cov;
                call_rows = cols;
            }
            rc = mojolearn_member_call(family, state, op, call_x, call_x ? call_rows : 0, call_x ? in_cols : 0,
                                       MOJOLEARN_DTYPE_F32, y, y_rows, y_rows ? 1 : 0, y_dtype, NULL, 0, 0, dst,
                                       dst ? rows : 0, dst ? width : 0, dtype, query >= 0 ? query + 1 : 0, &value);
            if (is_error_norm && rc == 0)
                CHECK(value == 0.0, "%s.error_norm(covariance_) = %g, not 0", est, value);
            free(comp_cov);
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
            if (state_attribute(state, name)) continue;
            /* an attribute of another setting (UMAP's rad_orig_ and rad_emb_, of output_dens=True): Python's own words */
            char absent[160];
            snprintf(absent, sizeof absent, "AttributeError: '%s' object has no attribute '%s'", est, name);
            CHECK(fam2e_has(last_error(), "is not served yet") || strcmp(last_error(), absent) == 0, "%s.%s refused: %s",
                  est, name, last_error());
            continue;
        }
        int64_t bytes = r * c * fam2e_size(t);
        void *dst = calloc((size_t)(bytes > 0 ? bytes : 1), 1);
        OK(mojolearn_estimator_attribute(est, state, name, dst, bytes, -1, &r, &c, &t));
        CHECK(fam2e_finite(dst, r * c, t), "%s.%s (%lld x %lld) not finite", est, name, (long long)r, (long long)c);
        free(dst);
    }
}

/* THE CASE: construct, fit, every method and attribute (FORM W: the walk stays here), the digest printed. The two fits'
 * one digest, n_features_in_ and the one refusal at its stage are member cases (member_cases_csmoke_a.json fam2e_*,
 * lane csmoke2-a; C recoverable at 830ccb6d3b) */
static void fam2e_run(const fam2e_case *k, const double *const *tuples, const int64_t *integers, const float *x) {
    int64_t family = -1, state = 0;
    char first[65] = "";
    fam2e_no_y = k->no_y;
    OK(fam2e_new(k, tuples, integers, &family, &state));
    if (state == 0) return;
    OK(fam2e_fit(k->estimator, family, state, x));
    fam2e_methods(k->estimator, family, state, x);
    /* the methods refit some states (fit_transform): fit again before the attributes and the digest */
    OK(fam2e_fit(k->estimator, family, state, x));
    fam2e_attributes(k->estimator, state);
    fam2e_digest(k->estimator, family, state, first);
    if (first[0] != '\0') printf("capi_smoke: digest %s %s\n", k->estimator, first);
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

    /* the cases (non-default parameters; each one's refusal, n_features_in_ and two-fit digest: member cases
     * fam2e_<class>, fam2e_<class>_<refusal> of member_cases_csmoke_a.json, lane csmoke2-a) */
    static const fam2e_case cases[] = {
        {"PLSRegression", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0, 0},
        {"PLSCanonical", 2, {"n_components", "algorithm"}, {FAM2E_I, FAM2E_T}, {1, 0}, {NULL, "svd"}, 0, 0},
        {"CCA", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0, 0},
        {"PCA", 3, {"n_components", "svd_solver", "random_state"}, {FAM2E_I, FAM2E_T, FAM2E_I}, {2, 0, 3},
         {NULL, "randomized", NULL}, 0, 0},
        {"TruncatedSVD", 2, {"n_components", "random_state"}, {FAM2E_I, FAM2E_I}, {2, 3}, {NULL, NULL}, 0, 0},
        {"IncrementalPCA", 1, {"n_components"}, {FAM2E_I}, {2}, {NULL}, 0, 0},
        {"NMF", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 50},
         {NULL, NULL, NULL}, 1, 0},
        /* compute_inverse_components=True: inverse_components_ is served only with it (inverse_transform without it
         * computes the pseudo-inverse at its first call and keeps it unsaved since 2026-12-06,
         * core/xdecomp_member.mojo `_rp_lazy_inverse`, as scikit-learn computes it) */
        {"GaussianRandomProjection", 3, {"n_components", "random_state", "compute_inverse_components"},
         {FAM2E_I, FAM2E_I, FAM2E_B}, {2, 5, 1}, {NULL, NULL, NULL}, 0, 0},
        {"SparseRandomProjection", 3, {"n_components", "random_state", "compute_inverse_components"},
         {FAM2E_I, FAM2E_I, FAM2E_B}, {2, 5, 1}, {NULL, NULL, NULL}, 0, 0},
        {"FastICA", 2, {"n_components", "random_state"}, {FAM2E_I, FAM2E_I}, {2, 0}, {NULL, NULL}, 0, 0},
        {"FactorAnalysis", 1, {"n_components"}, {FAM2E_I}, {1}, {NULL}, 0, 0},
        {"DictionaryLearning", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 0, 5}, {NULL, NULL, NULL}, 0, 0},
        {"MiniBatchDictionaryLearning", 4, {"n_components", "random_state", "batch_size", "max_iter"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 4, 2}, {NULL, NULL, NULL, NULL}, 0, 0},
        {"SparsePCA", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 5},
         {NULL, NULL, NULL}, 0, 0},
        {"MiniBatchSparsePCA", 4, {"n_components", "random_state", "batch_size", "max_iter"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I}, {2, 0, 4, 2}, {NULL, NULL, NULL, NULL}, 0, 0},
        {"MinCovDet", 1, {"random_state"}, {FAM2E_I}, {3}, {NULL}, 0, 0},
        {"EllipticEnvelope", 2, {"random_state", "contamination"}, {FAM2E_I, FAM2E_F}, {3, 0.2}, {NULL, NULL}, 0, 0},
        {"LatentDirichletAllocation", 3, {"n_components", "random_state", "max_iter"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 0, 5}, {NULL, NULL, NULL}, 1, 0},
        {"Isomap", 2, {"n_neighbors", "n_components"}, {FAM2E_I, FAM2E_I}, {8, 2}, {NULL, NULL}, 0, 0},
        {"LocallyLinearEmbedding", 3, {"n_neighbors", "n_components", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_I},
         {8, 2, 0}, {NULL, NULL, NULL}, 0, 0},
        {"MDS", 4, {"n_components", "n_init", "max_iter", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_I},
         {2, 1, 50, 0}, {NULL, NULL, NULL, NULL}, 0, 0},
        {"ClassicalMDS", 1, {"n_components"}, {FAM2E_I}, {2}, {NULL}, 0, 0},
        /* calculate_training_loss=True (lane P3-M-XDEC): training_loss_ is served with it and refused in Python's
         * missing-attribute words without it (core/xdecomp_member.mojo XDECOMP_BLOCK_ALS_LOSS) */
        {"AlternatingLeastSquares", 4, {"factors", "iterations", "random_state", "calculate_training_loss"},
         {FAM2E_I, FAM2E_I, FAM2E_I, FAM2E_B}, {2, 3, 0, 1}, {NULL, NULL, NULL, NULL}, 1, 0},
        /* UMAP init='random': the start runs on the route's x_decomp images (route.second / third, words 24 .. 29).
         * UMAP's y is optional: this case fits SUPERVISED on the row numbers with target_metric='l2' (the default
         * 'categorical' target, labels encoded by the core, is smoke_p3mani's: pass 3, lane M-MANI), the next one
         * UNSUPERVISED (no y, the common use) */
        {"UMAP", 5, {"n_neighbors", "n_epochs", "init", "random_state", "target_metric"},
         {FAM2E_I, FAM2E_I, FAM2E_T, FAM2E_I, FAM2E_T}, {5, 10, 0, 0, 0}, {NULL, NULL, "random", NULL, "l2"}, 0, 0},
        /* init='multi_component' (code -1): no x_decomp image is read although the route carries them (afam2-e) */
        {"UMAP", 4, {"n_neighbors", "n_epochs", "init", "random_state"}, {FAM2E_I, FAM2E_I, FAM2E_T, FAM2E_I},
         {5, 10, 0, 0}, {NULL, NULL, "multi_component", NULL}, 0, 1},
        {"TSNE", 3, {"perplexity", "max_iter", "init"}, {FAM2E_F, FAM2E_I, FAM2E_T}, {3.0, 250, 0},
         {NULL, NULL, "random"}, 0, 0},
    };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        fam2e_run(&cases[c], NULL, NULL, cases[c].counts ? cx : fx);
    fam2e_no_y = 0;

    int64_t family = -1, state = 0;
    /* (the known values PCA n_components_ 2, IncrementalPCA n_samples_seen_ 12, TSNE learning_rate_ 50 and the
     * UMAP(n_components=40) refusal: member cases fam2e_known_*, lane csmoke2-a) */

    /* SparseCoder: its dictionary (2 atoms x 3 features) is an ARRAY named at construction, packed INLINE into the
     * member's words (core/xdecomp_member.mojo `_coder_inline`) */
    {
        static const double atoms[6] = {1.0, 0.0, 0.0, 0.0, 0.6, 0.8};
        const double *tuples[2] = {atoms, NULL};
        int64_t integers[2] = {6, 0};
        static const fam2e_case coder = {"SparseCoder", 2, {"dictionary", "transform_algorithm"},
                                         {MOJOLEARN_VALUE_ARRAY, FAM2E_T}, {3, 0}, {NULL, "lasso_cd"}, 0, 0};
        fam2e_run(&coder, tuples, integers, fx);
    }

    /* Cholesky: A (3 x 3 SPD) = L L^T with jitter 0.0. The attribute walk stays (FORM W). The solve's residual A X - B
     * (member case fam2e_cholesky_solve_residual of member_cases_conv_a.json, lane conv-a: linalg.matmul), info_,
     * jitter_ (0, and the profile's ridge for jitter=None), the 2-row solve's refusal and jitter='x' are member cases */
    {
        const float a[9] = {4.0f, 2.0f, 0.4f, 2.0f, 5.0f, 1.0f, 0.4f, 1.0f, 3.0f};
        const char *k[1] = {"jitter"};
        int64_t kk[1] = {FAM2E_F};
        double nn[1] = {0.0};
        OK(mojolearn_estimator_new_named("Cholesky", 1, k, kk, nn, NULL, NULL, NULL, &family, &state));
        OK(mojolearn_member_fit(family, state, a, 3, 3, MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, MOJOLEARN_DTYPE_F32,
                                0, 0, 0, NULL, 0, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        fam2e_attributes("Cholesky", state);
        OK(mojolearn_member_free(family, state));
    }
}

#endif /* MOJOLEARN_SMOKE_FAM2E_H */

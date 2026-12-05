/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_glue.c: the R adapter's .Call glue over the core's flat C API (mojolearn_core.h,
 * libmojolearn_core). Nothing here comes from the Python adapter; every computation is the core's.
 *
 * Written against mojolearn_core.h at lane CAPI commit f341a65731 (MOJOLEARN_CORE_ABI_VERSION 1).
 *
 * THE BOUNDARY COPY. R matrices are column-major doubles (or 32-bit integers); the core's members take
 * dense row-major float32 (header: "DTYPES"). Each X, y and weights vector is converted ONCE per call,
 * in one pass, into a buffer from R_alloc (row-major float32; an integer NA becomes NaN, a double NA
 * stays NaN). R reclaims R_alloc memory when the .Call returns or raises, so no buffer leaks when
 * Rf_error longjmps. Outputs are written by the core into an R_alloc float32 / int32 buffer and copied
 * once into the column-major R result. A later version can skip the X copy for a one-column X or for
 * a core that takes column-major (a stride per column) or float64 views.
 *
 * THE STATE. The core owns the fitted state; R holds its handle in an external pointer whose address
 * is a malloc'd {family, state} pair, tagged `mojolearn_state`. A C finalizer (R_RegisterCFinalizerEx,
 * onexit TRUE) frees it exactly once: mojolearn_member_free, free() of the pair, then the pointer is
 * cleared and the tag set to `mojolearn_freed`. Every entry refuses a cleared pointer: with the tag
 * `mojolearn_freed` it was freed; with the tag `mojolearn_state` and a NULL address it came back from
 * saveRDS / readRDS or load() (R writes no address), and the error says so.
 *
 * ERRORS. A nonzero return becomes Rf_error carrying mojolearn_core_last_error's text (copied to a
 * stack buffer first: nothing malloc'd is held across the longjmp).
 */
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <R.h>
#include <Rinternals.h>

#include "mojolearn_core.h"

#define ML_ERROR_CAP 2048

typedef struct {
    int64_t family;
    int64_t state;
} ml_handle;

/* ---- errors ------------------------------------------------------------------------------------ */

static void ml_raise_core(const char *what, int64_t rc) {
    char text[ML_ERROR_CAP];
    text[0] = '\0';
    int64_t len = mojolearn_core_last_error(text, (int64_t)sizeof text);
    if (len <= 0) {
        Rf_error("mojolearn core: %s failed (code %lld) with no error text", what, (long long)rc);
    }
    Rf_error("mojolearn core: %s", text);
}

#define ML_CHECK(what, call)                         \
    do {                                             \
        int64_t ml_rc_ = (call);                     \
        if (ml_rc_ != 0) ml_raise_core(what, ml_rc_); \
    } while (0)

static void ml_check_abi(void) {
    int64_t have = mojolearn_core_abi_version();
    if (have != MOJOLEARN_CORE_ABI_VERSION) {
        Rf_error("mojolearn: libmojolearn_core has C API version %lld but this package was built against "
                 "version %d: reinstall the package against the library it loads",
                 (long long)have, MOJOLEARN_CORE_ABI_VERSION);
    }
}

/* ---- argument conversion (one copy at the boundary) -------------------------------------------- */

static int ml_flag(SEXP x, const char *arg) {
    if (!Rf_isLogical(x) || XLENGTH(x) != 1 || LOGICAL(x)[0] == NA_LOGICAL) {
        Rf_error("%s must be TRUE or FALSE", arg);
    }
    return LOGICAL(x)[0];
}

static double ml_number(SEXP x, const char *arg) {
    if (TYPEOF(x) == INTSXP && XLENGTH(x) == 1 && INTEGER(x)[0] != NA_INTEGER) return (double)INTEGER(x)[0];
    if (TYPEOF(x) == REALSXP && XLENGTH(x) == 1) return REAL(x)[0];
    Rf_error("%s must be one number", arg);
    return 0.0; /* not reached */
}

static int64_t ml_whole(SEXP x, const char *arg) {
    double v = ml_number(x, arg);
    if (!R_FINITE(v) || v != floor(v) || fabs(v) > 9007199254740992.0) {
        Rf_error("%s must be a whole number", arg);
    }
    return (int64_t)v;
}

/* The rows / columns of a numeric matrix X (double or integer), refused otherwise. */
static void ml_matrix_shape(SEXP X, const char *arg, int64_t *rows, int64_t *cols) {
    if (TYPEOF(X) != REALSXP && TYPEOF(X) != INTSXP) {
        Rf_error("%s must be a numeric (double or integer) matrix", arg);
    }
    SEXP dim = Rf_getAttrib(X, R_DimSymbol);
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) Rf_error("%s must be a matrix", arg);
    *rows = INTEGER(dim)[0];
    *cols = INTEGER(dim)[1];
}

static void *ml_alloc(int64_t count, size_t elem) {
    if (count <= 0) return NULL;
    if ((uint64_t)count > (uint64_t)(SIZE_MAX / elem)) Rf_error("mojolearn: the data is too large");
    return (void *)R_alloc((size_t)count, (int)elem);
}

/* X (rows x cols, column-major double or integer) -> row-major float32, one pass. */
static float *ml_rows_f32(SEXP X, int64_t rows, int64_t cols) {
    float *out = (float *)ml_alloc(rows * cols, sizeof(float));
    if (out == NULL) return NULL;
    if (TYPEOF(X) == REALSXP) {
        const double *src = REAL(X);
        for (int64_t j = 0; j < cols; j++) {
            const double *col = src + j * rows;
            for (int64_t i = 0; i < rows; i++) out[i * cols + j] = (float)col[i];
        }
    } else {
        const int *src = INTEGER(X);
        for (int64_t j = 0; j < cols; j++) {
            const int *col = src + j * rows;
            for (int64_t i = 0; i < rows; i++) {
                int v = col[i];
                out[i * cols + j] = v == NA_INTEGER ? NAN : (float)v;
            }
        }
    }
    return out;
}

/* A numeric vector of length n -> float32 (NULL for R NULL). */
static float *ml_vector_f32(SEXP v, int64_t n, const char *arg) {
    if (Rf_isNull(v)) return NULL;
    if ((TYPEOF(v) != REALSXP && TYPEOF(v) != INTSXP) || XLENGTH(v) != n) {
        Rf_error("%s must be a numeric vector of length %lld", arg, (long long)n);
    }
    float *out = (float *)ml_alloc(n, sizeof(float));
    for (int64_t i = 0; i < n; i++) {
        if (TYPEOF(v) == REALSXP) {
            out[i] = (float)REAL(v)[i];
        } else {
            int x = INTEGER(v)[i];
            out[i] = x == NA_INTEGER ? NAN : (float)x;
        }
    }
    return out;
}

/* ---- the state handle -------------------------------------------------------------------------- */

static SEXP ml_tag_state(void) { return Rf_install("mojolearn_state"); }
static SEXP ml_tag_freed(void) { return Rf_install("mojolearn_freed"); }

/* Frees the core state once; safe on a cleared pointer. Never raises (a finalizer must not). */
static void ml_release(SEXP ptr) {
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    if (h == NULL) return;
    R_ClearExternalPointer(ptr);
    R_SetExternalPtrTag(ptr, ml_tag_freed());
    /* mojolearn_member_free never refuses a live handle; a nonzero return here is a handle the store
     * no longer knows, and there is nothing to do about it in a finalizer. */
    (void)mojolearn_member_free(h->family, h->state);
    free(h);
}

static void ml_finalize(SEXP ptr) { ml_release(ptr); }

/* NEW: a state of `family` from params, wrapped at once in an external pointer with its finalizer
 * (so a refusal in the later fit leaves nothing to leak). The result is PROTECTed: the caller
 * UNPROTECTs it (one slot). */
static SEXP ml_new(int64_t family, const double *params, int64_t n_params) {
    ml_check_abi();
    int64_t state = 0;
    ML_CHECK("member_new", mojolearn_member_new(family, params, n_params, MOJOLEARN_DEVICE_CPU, &state));
    ml_handle *h = (ml_handle *)malloc(sizeof(ml_handle));
    if (h == NULL) {
        (void)mojolearn_member_free(family, state);
        Rf_error("mojolearn: out of memory for a model handle");
    }
    h->family = family;
    h->state = state;
    SEXP ptr = PROTECT(R_MakeExternalPtr(h, ml_tag_state(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, ml_finalize, TRUE);
    return ptr;
}

/* The live handle behind an R state, or an R error that says why there is none. */
static ml_handle *ml_live(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP) Rf_error("mojolearn: this is not a model state");
    SEXP tag = R_ExternalPtrTag(ptr);
    if (tag != ml_tag_state() && tag != ml_tag_freed()) Rf_error("mojolearn: this is not a model state");
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    if (h == NULL) {
        if (tag == ml_tag_freed()) Rf_error("mojolearn: this model's native state was freed; refit the model");
        Rf_error("mojolearn: this model's native state does not survive saveRDS / readRDS, save / load or "
                 "a new R session (the core's state lives in the process that fitted it): refit the model");
    }
    ml_check_abi();
    return h;
}

/* ---- outputs ----------------------------------------------------------------------------------- */

/* Runs `op` over X and returns its output as an R matrix (rows x out_cols): double for a float32
 * output, integer for an int32 one. default_dtype is used when the member does not say. */
static SEXP ml_run(SEXP state, SEXP X, int64_t op, int64_t default_dtype, const char *what) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t out_cols = 0, out_dtype = -1;
    ML_CHECK(what, mojolearn_member_outputs(h->family, h->state, op, cols, 0, &out_cols, &out_dtype));
    if (out_dtype < 0) out_dtype = default_dtype;
    if (out_cols < 0 || out_cols > INT_MAX) Rf_error("mojolearn: the core answered %lld output columns", (long long)out_cols);
    if (out_dtype != MOJOLEARN_DTYPE_F32 && out_dtype != MOJOLEARN_DTYPE_I32) {
        Rf_error("mojolearn: %s output dtype %lld is not taken by this R adapter", what, (long long)out_dtype);
    }
    const float *x = ml_rows_f32(X, rows, cols);
    void *dst = ml_alloc(rows * out_cols, 4); /* float32 and int32: 4 bytes */
    ML_CHECK(what, mojolearn_member_call(h->family, h->state, op, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, dst, rows, out_cols, out_dtype, 0, NULL));
    SEXP out;
    if (out_dtype == MOJOLEARN_DTYPE_F32) {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)out_cols));
        double *o = REAL(out);
        const float *d = (const float *)dst;
        for (int64_t j = 0; j < out_cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = (double)d[i * out_cols + j];
    } else {
        out = PROTECT(Rf_allocMatrix(INTSXP, (int)rows, (int)out_cols));
        int *o = INTEGER(out);
        const int32_t *d = (const int32_t *)dst;
        for (int64_t j = 0; j < out_cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = (int)d[i * out_cols + j];
    }
    UNPROTECT(1);
    return out;
}

SEXP ml_transform(SEXP state, SEXP X) {
    return ml_run(state, X, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_DTYPE_F32, "transform");
}

SEXP ml_predict(SEXP state, SEXP X) {
    return ml_run(state, X, MOJOLEARN_OP_PREDICT, MOJOLEARN_DTYPE_F32, "predict");
}

/* An exported block as a row-major float32 / float64 buffer (R_alloc), with its shape. */
static void *ml_export(ml_handle *h, int64_t block, int64_t *rows, int64_t *cols, int64_t *dtype,
                       const char *what) {
    ML_CHECK(what, mojolearn_member_export(h->family, h->state, block, 0, NULL, 0, rows, cols, dtype));
    size_t elem = (*dtype == MOJOLEARN_DTYPE_F64 || *dtype == MOJOLEARN_DTYPE_I64) ? 8 : 4;
    if (*rows < 0 || *cols < 0 || *rows > INT_MAX || *cols > INT_MAX) Rf_error("mojolearn: %s has a bad shape", what);
    int64_t count = *rows * *cols;
    void *buf = ml_alloc(count, elem);
    if (buf == NULL) return NULL;
    ML_CHECK(what, mojolearn_member_export(h->family, h->state, block, 0, buf, count * (int64_t)elem,
                                           rows, cols, dtype));
    return buf;
}

/* Element (i, j) of an exported row-major block as a double. */
static double ml_block_at(const void *buf, int64_t dtype, int64_t cols, int64_t i, int64_t j) {
    int64_t k = i * cols + j;
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: return (double)((const float *)buf)[k];
        case MOJOLEARN_DTYPE_F64: return ((const double *)buf)[k];
        case MOJOLEARN_DTYPE_I32: return (double)((const int32_t *)buf)[k];
        default: return (double)((const int64_t *)buf)[k];
    }
}

/* ---- StandardScaler (MOJOLEARN_FAMILY_SCALER, capi/README.md: 6 words) ------------------------- */

SEXP ml_scaler_fit(SEXP X, SEXP with_mean, SEXP with_std) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    double params[6] = {0.0, (double)ml_flag(with_mean, "with_mean"), (double)ml_flag(with_std, "with_std"),
                        0.0, 0.0, 1.0};
    const float *x = ml_rows_f32(X, rows, cols);
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_SCALER, params, 6);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, NULL, 0, 0, 0));
    UNPROTECT(1);
    return ptr;
}

/* ---- KMeans (MOJOLEARN_FAMILY_KMEANS, 8 words) -------------------------------------------------- */

SEXP ml_kmeans_fit(SEXP X, SEXP n_clusters, SEXP init, SEXP n_init, SEXP max_iter, SEXP tol, SEXP seed,
                   SEXP metric, SEXP oversampling) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t seed64 = ml_whole(seed, "random_state");
    double seed_bits;
    memcpy(&seed_bits, &seed64, sizeof seed_bits); /* an int64 travels as its bits (capi/README.md) */
    double params[8] = {(double)ml_whole(n_clusters, "n_clusters"), (double)ml_whole(init, "init"),
                        (double)ml_whole(n_init, "n_init"), (double)ml_whole(max_iter, "max_iter"),
                        ml_number(tol, "tol"), seed_bits, (double)ml_whole(metric, "metric"),
                        ml_number(oversampling, "oversampling_factor")};
    const float *x = ml_rows_f32(X, rows, cols);
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_KMEANS, params, 8);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, NULL, 0, 0, 0));
    /* The training rows' labels: mojolearn_member_fit has no output buffer (the member's fit_output),
     * so they are a PREDICT over the same rows after the fit (C API finding, r/README.md). */
    SEXP labels = PROTECT(ml_run(ptr, X, MOJOLEARN_OP_PREDICT, MOJOLEARN_DTYPE_I32, "predict"));
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, ptr);
    SEXP flat = PROTECT(Rf_allocVector(INTSXP, XLENGTH(labels)));
    if (TYPEOF(labels) == INTSXP) {
        memcpy(INTEGER(flat), INTEGER(labels), (size_t)XLENGTH(labels) * sizeof(int));
    } else {
        for (R_xlen_t i = 0; i < XLENGTH(labels); i++) INTEGER(flat)[i] = (int)REAL(labels)[i];
    }
    SET_VECTOR_ELT(out, 1, flat);
    UNPROTECT(4); /* flat, out, labels, ptr */
    return out;
}

SEXP ml_kmeans_centers(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, dtype;
    void *buf = ml_export(h, MOJOLEARN_BLOCK_FAMILY, &rows, &cols, &dtype, "export of the centers");
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
    double *o = REAL(out);
    for (int64_t j = 0; j < cols; j++)
        for (int64_t i = 0; i < rows; i++) o[i + j * rows] = ml_block_at(buf, dtype, cols, i, j);
    UNPROTECT(1);
    return out;
}

/* ---- LinearRegression / Ridge (MOJOLEARN_FAMILY_LINEAR, 3 words) ------------------------------- */

SEXP ml_linear_fit(SEXP X, SEXP y, SEXP weights, SEXP kind, SEXP fit_intercept, SEXP alpha) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    double params[3] = {(double)ml_whole(kind, "kind"), (double)ml_flag(fit_intercept, "fit_intercept"),
                        ml_number(alpha, "alpha")};
    const float *x = ml_rows_f32(X, rows, cols);
    const float *yv = ml_vector_f32(y, rows, "y");
    const float *w = ml_vector_f32(weights, rows, "sample_weight");
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_LINEAR, params, 3);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         yv, rows, 1, MOJOLEARN_DTYPE_F32, w, w ? rows : 0, 0, 0));
    UNPROTECT(1);
    return ptr;
}

/* list(coef = one per feature, intercept): the COEF block (float32 1 x features) and the first word
 * of the SCALARS block (float64 [intercept, y mean]), glm/linear_member.mojo. */
SEXP ml_linear_coef(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, dtype;
    void *coef = ml_export(h, MOJOLEARN_BLOCK_COEF, &rows, &cols, &dtype, "export of the coefficients");
    if (rows != 1) Rf_error("mojolearn: the coefficients block has %lld rows; this slice takes one target", (long long)rows);
    SEXP b = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)cols));
    for (int64_t j = 0; j < cols; j++) REAL(b)[j] = ml_block_at(coef, dtype, cols, 0, j);
    int64_t srows, scols, sdtype;
    void *scalars = ml_export(h, MOJOLEARN_BLOCK_SCALARS, &srows, &scols, &sdtype, "export of the intercept");
    if (srows * scols < 1) Rf_error("mojolearn: the scalars block is empty");
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, b);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(ml_block_at(scalars, sdtype, scols, 0, 0)));
    UNPROTECT(2);
    return out;
}

/* ---- RandomForest (MOJOLEARN_FAMILY_FOREST, 13 + 3 x 16 words, capi/README.md) ----------------- */

#define ML_FOREST_SLOTS 16
#define ML_FOREST_HEAD 13

static void ml_forest_slot(double *params, int slot, int64_t value) {
    double bits;
    memcpy(&bits, &value, sizeof bits);
    params[ML_FOREST_HEAD + 3 * slot] = bits;
    params[ML_FOREST_HEAD + 3 * slot + 1] = (double)value;
    params[ML_FOREST_HEAD + 3 * slot + 2] = 0.0;
}

static void ml_forest_slot_real(double *params, int slot, double value) {
    int64_t whole = (int64_t)value;
    double bits;
    memcpy(&bits, &whole, sizeof bits);
    params[ML_FOREST_HEAD + 3 * slot] = bits;
    params[ML_FOREST_HEAD + 3 * slot + 1] = value;
    params[ML_FOREST_HEAD + 3 * slot + 2] = 0.0;
}

SEXP ml_forest_fit(SEXP X, SEXP y, SEXP weights, SEXP kind, SEXP n_classes, SEXP n_estimators,
                   SEXP criterion, SEXP max_depth, SEXP min_samples_split, SEXP min_samples_leaf,
                   SEXP mf_form, SEXP mf_value, SEXP bootstrap, SEXP seed) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t k = ml_whole(kind, "kind");
    if (k != 0 && k != 1) Rf_error("kind must be 0 (classifier) or 1 (regressor)");
    if (!Rf_isString(criterion) || XLENGTH(criterion) != 1) Rf_error("criterion must be one string");
    if (!Rf_isString(mf_form) || XLENGTH(mf_form) != 1) Rf_error("max_features form must be one string");
    const char *crit = CHAR(STRING_ELT(criterion, 0));
    const char *form = CHAR(STRING_ELT(mf_form, 0));
    double crit_code;
    if (strcmp(crit, "gini") == 0) crit_code = 0;
    else if (strcmp(crit, "entropy") == 0) crit_code = 1;
    else if (strcmp(crit, "squared_error") == 0) crit_code = 2;
    else Rf_error("criterion '%s' is not in this slice", crit);
    double form_code, mf_count = 0, mf_fraction = 0, mf = ml_number(mf_value, "max_features");
    if (strcmp(form, "sqrt") == 0) form_code = 1;
    else if (strcmp(form, "log2") == 0) form_code = 2;
    else if (strcmp(form, "count") == 0) { form_code = 3; mf_count = mf; }
    else if (strcmp(form, "fraction") == 0) { form_code = 4; mf_fraction = mf; }
    else Rf_error("max_features form '%s' is not known", form);

    double params[ML_FOREST_HEAD + 3 * ML_FOREST_SLOTS];
    memset(params, 0, sizeof params);
    params[0] = (double)k;      /* kind */
    params[1] = 0;              /* layout: the RF slots */
    params[2] = crit_code;
    params[3] = form_code;
    params[4] = mf_count;
    params[5] = mf_fraction;
    /* [6] .. [11] 0: no n_bins=None tree, no ET max_samples, identical tier, sequential predict engine,
     * no importances, no out-of-bag */
    params[12] = ML_FOREST_SLOTS;
    int64_t depth = ml_whole(max_depth, "max_depth");
    int64_t seed64 = Rf_isNull(seed) ? 0 : ml_whole(seed, "random_state");
    ml_forest_slot(params, 0, 0);    /* rows: written by the fit */
    ml_forest_slot(params, 1, 0);    /* cols: written by the fit */
    ml_forest_slot(params, 2, 0);    /* classes: written by the fit */
    ml_forest_slot(params, 3, ml_whole(n_estimators, "n_estimators"));
    ml_forest_slot(params, 4, depth < 0 ? 2147483647 : depth);
    ml_forest_slot(params, 5, -1);   /* max_leaves */
    ml_forest_slot(params, 6, 0);    /* feature fraction: written by the fit */
    ml_forest_slot(params, 7, 128);  /* n_bins */
    ml_forest_slot(params, 8, ml_whole(min_samples_leaf, "min_samples_leaf"));
    ml_forest_slot(params, 9, ml_whole(min_samples_split, "min_samples_split"));
    ml_forest_slot_real(params, 10, 0.0);  /* min_impurity_decrease */
    ml_forest_slot(params, 11, ml_flag(bootstrap, "bootstrap"));
    ml_forest_slot_real(params, 12, 1.0);  /* max_samples */
    ml_forest_slot(params, 13, seed64);
    ml_forest_slot(params, 14, 4);         /* n_streams */
    ml_forest_slot(params, 15, 4096);      /* max_batch_size */

    const float *x = ml_rows_f32(X, rows, cols);
    const float *w = ml_vector_f32(weights, rows, "sample_weight");
    const void *yv;
    int64_t y_dtype, classes = 0;
    if (k == 0) {
        if (TYPEOF(y) != INTSXP || XLENGTH(y) != rows) Rf_error("y must be integer class codes, one per row");
        classes = ml_whole(n_classes, "classes");
        int32_t *codes = (int32_t *)ml_alloc(rows, sizeof(int32_t));
        for (int64_t i = 0; i < rows; i++) codes[i] = (int32_t)INTEGER(y)[i];
        yv = codes;
        y_dtype = MOJOLEARN_DTYPE_I32;
    } else {
        yv = ml_vector_f32(y, rows, "y");
        y_dtype = MOJOLEARN_DTYPE_F32;
    }
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_FOREST, params, ML_FOREST_HEAD + 3 * ML_FOREST_SLOTS);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         yv, rows, 1, y_dtype, w, w ? rows : 0, classes, 0));
    UNPROTECT(1);
    return ptr;
}

/* ---- lifetime ---------------------------------------------------------------------------------- */

SEXP ml_is_live(SEXP state) {
    if (TYPEOF(state) != EXTPTRSXP) return Rf_ScalarLogical(FALSE);
    return Rf_ScalarLogical(R_ExternalPtrTag(state) == ml_tag_state() && R_ExternalPtrAddr(state) != NULL);
}

SEXP ml_free(SEXP state) {
    if (TYPEOF(state) != EXTPTRSXP ||
        (R_ExternalPtrTag(state) != ml_tag_state() && R_ExternalPtrTag(state) != ml_tag_freed())) {
        Rf_error("mojolearn: this is not a model state");
    }
    ml_release(state);
    return R_NilValue;
}

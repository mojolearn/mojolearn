/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_glue.c: the R adapter's .Call glue over the core's flat C API (mojolearn_core.h,
 * libmojolearn_core). Nothing here comes from the Python adapter; every computation is the core's.
 *
 * Written against mojolearn_core.h at lane CAPI commit fc9c2ac58c (MOJOLEARN_CORE_ABI_VERSION 2); the call
 * sequences, argument orders and buffer sizes follow capi/tests/capi_smoke.c, the library's working C caller.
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
 * HYPERPARAMETERS start from mojolearn_member_defaults (the Python constructors' defaults, from the library)
 * and only the words R was given are overwritten; the NEW words are kept in the external pointer's
 * `prot` slot so a saved state can be restored into a state made with the same words.
 *
 * ADMISSION (finite X / y / weights, empty X, class codes in range, row counts) is the library's, with the
 * Python doors' words; the glue passes every length as R has it and checks only R types.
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

/* A numeric vector -> float32, its length in *n (NULL and 0 for R NULL). Lengths are not compared with
 * X here: the library refuses a mismatch in its own words. */
static float *ml_vector_f32(SEXP v, int64_t *n, const char *arg) {
    *n = 0;
    if (Rf_isNull(v)) return NULL;
    if (TYPEOF(v) != REALSXP && TYPEOF(v) != INTSXP) Rf_error("%s must be a numeric vector", arg);
    *n = (int64_t)XLENGTH(v);
    float *out = (float *)ml_alloc(*n, sizeof(float));
    for (int64_t i = 0; i < *n; i++) {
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
    /* a nonzero return is a handle the store no longer knows: nothing to do about it in a finalizer */
    (void)mojolearn_member_free(h->family, h->state);
    free(h);
}

static void ml_finalize(SEXP ptr) { ml_release(ptr); }

/* NEW from the words (a REALSXP the caller has PROTECTed), wrapped at once in an external pointer
 * with its finalizer (a refusal in the later fit leaves nothing to leak); the words ride in the
 * pointer's prot slot for a later save. The result is PROTECTed: the caller UNPROTECTs one slot. */
static SEXP ml_new(int64_t family, SEXP words) {
    ml_check_abi();
    int64_t state = 0;
    ML_CHECK("member_new", mojolearn_member_new(family, REAL(words), (int64_t)XLENGTH(words),
                                                MOJOLEARN_DEVICE_CPU, &state));
    ml_handle *h = (ml_handle *)malloc(sizeof(ml_handle));
    if (h == NULL) {
        (void)mojolearn_member_free(family, state);
        Rf_error("mojolearn: out of memory for a model handle");
    }
    h->family = family;
    h->state = state;
    SEXP ptr = PROTECT(R_MakeExternalPtr(h, ml_tag_state(), words));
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
                 "a new R session (the core's state lives in the process that fitted it): save it with "
                 "mojolearn_save_state() and bring it back with mojolearn_restore_state(), or refit the model");
    }
    return h;
}

/* The library's default words for (family, kind), PROTECTed (the caller UNPROTECTs one slot). */
static SEXP ml_defaults(int64_t family, int64_t kind) {
    int64_t n = 0;
    ML_CHECK("member_defaults", mojolearn_member_defaults(family, kind, NULL, 0, &n));
    SEXP w = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    ML_CHECK("member_defaults", mojolearn_member_defaults(family, kind, REAL(w), n, &n));
    return w;
}

static void ml_set_word(SEXP words, R_xlen_t i, double v) {
    if (i >= XLENGTH(words)) Rf_error("mojolearn: the library's default block has %lld words; word %lld was asked",
                                      (long long)XLENGTH(words), (long long)i);
    REAL(words)[i] = v;
}

/* ---- outputs ----------------------------------------------------------------------------------- */

/* A row-major float32 / int32 buffer -> a column-major R matrix (double / integer). */
static SEXP ml_to_r(const void *dst, int64_t rows, int64_t cols, int64_t dtype) {
    SEXP out;
    if (dtype == MOJOLEARN_DTYPE_F32) {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        double *o = REAL(out);
        const float *d = (const float *)dst;
        for (int64_t j = 0; j < cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = (double)d[i * cols + j];
    } else {
        out = PROTECT(Rf_allocMatrix(INTSXP, (int)rows, (int)cols));
        int *o = INTEGER(out);
        const int32_t *d = (const int32_t *)dst;
        for (int64_t j = 0; j < cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = (int)d[i * cols + j];
    }
    UNPROTECT(1);
    return out;
}

/* The width and dtype of `op`'s output for `features` input columns (capi_smoke.c: outputs first). */
static void ml_outputs(ml_handle *h, int64_t op, int64_t features, int64_t default_dtype, const char *what,
                       int64_t *out_cols, int64_t *out_dtype) {
    *out_cols = 0;
    *out_dtype = -1;
    ML_CHECK(what, mojolearn_member_outputs(h->family, h->state, op, features, 0, out_cols, out_dtype));
    if (*out_dtype < 0) *out_dtype = default_dtype;
    if (*out_cols < 0 || *out_cols > INT_MAX) Rf_error("mojolearn: the core answered %lld output columns", (long long)*out_cols);
    if (*out_dtype != MOJOLEARN_DTYPE_F32 && *out_dtype != MOJOLEARN_DTYPE_I32) {
        Rf_error("mojolearn: %s output dtype %lld is not taken by this R adapter", what, (long long)*out_dtype);
    }
}

/* Runs `op` over X; the output as an R matrix (rows x out_cols). */
static SEXP ml_run(SEXP state, SEXP X, int64_t op, int64_t default_dtype, const char *what) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, out_cols, out_dtype;
    ml_matrix_shape(X, "X", &rows, &cols);
    ml_outputs(h, op, cols, default_dtype, what, &out_cols, &out_dtype);
    const float *x = ml_rows_f32(X, rows, cols);
    void *dst = ml_alloc(rows * out_cols, 4); /* float32 and int32: 4 bytes */
    ML_CHECK(what, mojolearn_member_call(h->family, h->state, op, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, dst, rows, out_cols, out_dtype, 0, NULL));
    return ml_to_r(dst, rows, out_cols, out_dtype);
}

SEXP ml_transform(SEXP state, SEXP X) {
    return ml_run(state, X, MOJOLEARN_OP_TRANSFORM, MOJOLEARN_DTYPE_F32, "transform");
}

SEXP ml_predict(SEXP state, SEXP X) {
    return ml_run(state, X, MOJOLEARN_OP_PREDICT, MOJOLEARN_DTYPE_F32, "predict");
}

static size_t ml_elem(int64_t dtype) {
    return (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_I64) ? 8 : (dtype == MOJOLEARN_DTYPE_U8 ? 1 : 4);
}

/* A block (by name, or by index with MOJOLEARN_BLOCK_BY_INDEX) copied into an R_alloc buffer: size, then
 * copy (capi_smoke.c). *name and *count may be NULL. */
static void *ml_export(ml_handle *h, int64_t block, int64_t flags, int64_t *rows, int64_t *cols, int64_t *dtype,
                       int64_t *name, int64_t *count, const char *what) {
    ML_CHECK(what, mojolearn_member_export(h->family, h->state, block, flags, NULL, 0, rows, cols, dtype, name, count));
    if (*rows < 0 || *cols < 0 || *rows > INT_MAX || *cols > INT_MAX) Rf_error("mojolearn: %s has a bad shape", what);
    size_t elem = ml_elem(*dtype);
    int64_t n = *rows * *cols;
    void *buf = ml_alloc(n, elem);
    if (buf == NULL) return NULL;
    ML_CHECK(what, mojolearn_member_export(h->family, h->state, block, flags, buf, n * (int64_t)elem,
                                           rows, cols, dtype, name, NULL));
    return buf;
}

/* Element (i, j) of an exported row-major block as a double. */
static double ml_block_at(const void *buf, int64_t dtype, int64_t cols, int64_t i, int64_t j) {
    int64_t k = i * cols + j;
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: return (double)((const float *)buf)[k];
        case MOJOLEARN_DTYPE_F64: return ((const double *)buf)[k];
        case MOJOLEARN_DTYPE_I32: return (double)((const int32_t *)buf)[k];
        case MOJOLEARN_DTYPE_U8: return (double)((const uint8_t *)buf)[k];
        default: return (double)((const int64_t *)buf)[k];
    }
}

/* ---- StandardScaler (MOJOLEARN_FAMILY_SCALER kind 0; words [1] with_mean, [2] with_std) ---------- */

SEXP ml_scaler_fit(SEXP X, SEXP with_mean, SEXP with_std) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    SEXP words = ml_defaults(MOJOLEARN_FAMILY_SCALER, 0);
    ml_set_word(words, 1, (double)ml_flag(with_mean, "with_mean"));
    ml_set_word(words, 2, (double)ml_flag(with_std, "with_std"));
    const float *x = ml_rows_f32(X, rows, cols);
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_SCALER, words);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, NULL, 0, 0, 0, 0, NULL, 0, 0, 0));
    UNPROTECT(2); /* ptr, words */
    return ptr;
}

/* ---- KMeans (MOJOLEARN_FAMILY_KMEANS; all 8 words given by R) ---------------------------------- */

SEXP ml_kmeans_fit(SEXP X, SEXP n_clusters, SEXP init, SEXP n_init, SEXP max_iter, SEXP tol, SEXP seed,
                   SEXP metric, SEXP oversampling) {
    int64_t rows, cols;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t seed64 = ml_whole(seed, "random_state");
    double seed_bits;
    memcpy(&seed_bits, &seed64, sizeof seed_bits); /* an int64 travels as its bits (capi/README.md) */
    SEXP words = ml_defaults(MOJOLEARN_FAMILY_KMEANS, 0);
    ml_set_word(words, 0, (double)ml_whole(n_clusters, "n_clusters"));
    ml_set_word(words, 1, (double)ml_whole(init, "init"));
    ml_set_word(words, 2, (double)ml_whole(n_init, "n_init"));
    ml_set_word(words, 3, (double)ml_whole(max_iter, "max_iter"));
    ml_set_word(words, 4, ml_number(tol, "tol"));
    ml_set_word(words, 5, seed_bits);
    ml_set_word(words, 6, (double)ml_whole(metric, "metric"));
    ml_set_word(words, 7, ml_number(oversampling, "oversampling_factor"));
    const float *x = ml_rows_f32(X, rows, cols);
    int32_t *labels = (int32_t *)ml_alloc(rows, sizeof(int32_t));
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_KMEANS, words);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    /* fit_predict: the training labels written by the fit itself (fit_output PREDICT, capi_smoke.c) */
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         NULL, 0, 0, 0, NULL, 0, 0, 0,
                                         MOJOLEARN_OP_PREDICT, labels, rows, 1, MOJOLEARN_DTYPE_I32));
    SEXP flat = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rows));
    for (int64_t i = 0; i < rows; i++) INTEGER(flat)[i] = (int)labels[i];
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, ptr);
    SET_VECTOR_ELT(out, 1, flat);
    UNPROTECT(4); /* out, flat, ptr, words */
    return out;
}

SEXP ml_kmeans_centers(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, dtype;
    void *buf = ml_export(h, MOJOLEARN_BLOCK_FAMILY, 0, &rows, &cols, &dtype, NULL, NULL, "export of the centers");
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
    double *o = REAL(out);
    for (int64_t j = 0; j < cols; j++)
        for (int64_t i = 0; i < rows; i++) o[i + j * rows] = ml_block_at(buf, dtype, cols, i, j);
    UNPROTECT(1);
    return out;
}

/* ---- LinearRegression / Ridge (MOJOLEARN_FAMILY_LINEAR kind 0 / 1; [1] fit_intercept, [2] alpha) -- */

SEXP ml_linear_fit(SEXP X, SEXP y, SEXP weights, SEXP kind, SEXP fit_intercept, SEXP alpha) {
    int64_t rows, cols, ny, nw;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t k = ml_whole(kind, "kind");
    SEXP words = ml_defaults(MOJOLEARN_FAMILY_LINEAR, k);
    ml_set_word(words, 1, (double)ml_flag(fit_intercept, "fit_intercept"));
    if (k == 1) ml_set_word(words, 2, ml_number(alpha, "alpha"));
    const float *x = ml_rows_f32(X, rows, cols);
    const float *yv = ml_vector_f32(y, &ny, "y");
    const float *w = ml_vector_f32(weights, &nw, "sample_weight");
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_LINEAR, words);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         yv, ny, 1, MOJOLEARN_DTYPE_F32, w, nw, 0, 0, 0, NULL, 0, 0, 0));
    UNPROTECT(2); /* ptr, words */
    return ptr;
}

/* list(coef = one per feature, intercept): the COEF block (float32 1 x features) and the first word
 * of the SCALARS block (float64 [intercept, y mean]). */
SEXP ml_linear_coef(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, dtype;
    void *coef = ml_export(h, MOJOLEARN_BLOCK_COEF, 0, &rows, &cols, &dtype, NULL, NULL, "export of the coefficients");
    if (rows != 1) Rf_error("mojolearn: the coefficients block has %lld rows; this slice takes one target", (long long)rows);
    SEXP b = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)cols));
    for (int64_t j = 0; j < cols; j++) REAL(b)[j] = ml_block_at(coef, dtype, cols, 0, j);
    int64_t srows, scols, sdtype;
    void *scalars = ml_export(h, MOJOLEARN_BLOCK_SCALARS, 0, &srows, &scols, &sdtype, NULL, NULL,
                              "export of the intercept");
    if (srows * scols < 1) Rf_error("mojolearn: the scalars block is empty");
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, b);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(ml_block_at(scalars, sdtype, scols, 0, 0)));
    UNPROTECT(2);
    return out;
}

/* ---- RandomForest (MOJOLEARN_FAMILY_FOREST kind 0 / 1) -----------------------------------------
 * The library's constructor defaults (13 head words + 3 per slot, capi/README.md); a setting R was not
 * given (NULL) keeps the library's word. */

#define ML_FOREST_HEAD 13

static void ml_forest_slot(SEXP words, int64_t slot, int64_t value) {
    double slots = REAL(words)[12];
    if (slot >= (int64_t)slots) Rf_error("mojolearn: the forest's default block has %g slots; slot %lld was asked",
                                         slots, (long long)slot);
    double bits;
    memcpy(&bits, &value, sizeof bits);
    ml_set_word(words, ML_FOREST_HEAD + 3 * slot, bits);       /* int value as int64 bits */
    ml_set_word(words, ML_FOREST_HEAD + 3 * slot + 1, (double)value);
    ml_set_word(words, ML_FOREST_HEAD + 3 * slot + 2, 0.0);
}

SEXP ml_forest_fit(SEXP X, SEXP y, SEXP weights, SEXP kind, SEXP n_classes, SEXP n_estimators,
                   SEXP criterion, SEXP max_depth, SEXP min_samples_split, SEXP min_samples_leaf,
                   SEXP mf_form, SEXP mf_value, SEXP bootstrap, SEXP seed) {
    int64_t rows, cols, nw;
    ml_matrix_shape(X, "X", &rows, &cols);
    int64_t k = ml_whole(kind, "kind");
    if (k != 0 && k != 1) Rf_error("kind must be 0 (classifier) or 1 (regressor)");
    SEXP words = ml_defaults(MOJOLEARN_FAMILY_FOREST, k);
    if (XLENGTH(words) < ML_FOREST_HEAD) Rf_error("mojolearn: the forest's default block is too short");
    if (!Rf_isNull(criterion)) {
        if (!Rf_isString(criterion) || XLENGTH(criterion) != 1) Rf_error("criterion must be one string");
        const char *crit = CHAR(STRING_ELT(criterion, 0));
        double code;
        if (strcmp(crit, "gini") == 0) code = 0;
        else if (strcmp(crit, "entropy") == 0) code = 1;
        else if (strcmp(crit, "squared_error") == 0) code = 2;
        else Rf_error("criterion '%s' is not in this slice", crit);
        ml_set_word(words, 2, code);
    }
    if (!Rf_isNull(mf_form)) {
        if (!Rf_isString(mf_form) || XLENGTH(mf_form) != 1) Rf_error("max_features form must be one string");
        const char *form = CHAR(STRING_ELT(mf_form, 0));
        double mf = ml_number(mf_value, "max_features");
        if (strcmp(form, "sqrt") == 0) { ml_set_word(words, 3, 1); ml_set_word(words, 5, 1.0); }
        else if (strcmp(form, "log2") == 0) { ml_set_word(words, 3, 2); ml_set_word(words, 5, 1.0); }
        else if (strcmp(form, "count") == 0) { ml_set_word(words, 3, 3); ml_set_word(words, 4, mf); ml_set_word(words, 5, 1.0); }
        else if (strcmp(form, "fraction") == 0) { ml_set_word(words, 3, 4); ml_set_word(words, 5, mf); }
        else Rf_error("max_features form '%s' is not known", form);
    }
    if (!Rf_isNull(n_estimators)) ml_forest_slot(words, 3, ml_whole(n_estimators, "n_estimators"));
    if (!Rf_isNull(max_depth)) ml_forest_slot(words, 4, ml_whole(max_depth, "max_depth"));
    if (!Rf_isNull(min_samples_leaf)) ml_forest_slot(words, 8, ml_whole(min_samples_leaf, "min_samples_leaf"));
    if (!Rf_isNull(min_samples_split)) ml_forest_slot(words, 9, ml_whole(min_samples_split, "min_samples_split"));
    if (!Rf_isNull(bootstrap)) ml_forest_slot(words, 11, ml_flag(bootstrap, "bootstrap"));
    if (!Rf_isNull(seed)) ml_forest_slot(words, 13, ml_whole(seed, "random_state"));

    const float *x = ml_rows_f32(X, rows, cols);
    const float *w = ml_vector_f32(weights, &nw, "sample_weight");
    const void *yv;
    int64_t ny, y_dtype, classes = 0;
    if (k == 0) {
        /* R integers are int32: the class codes are passed as they are (borrowed for the call) */
        if (TYPEOF(y) != INTSXP) Rf_error("y must be integer class codes");
        yv = INTEGER(y);
        ny = (int64_t)XLENGTH(y);
        y_dtype = MOJOLEARN_DTYPE_I32;
        classes = ml_whole(n_classes, "classes");
    } else {
        yv = ml_vector_f32(y, &ny, "y");
        y_dtype = MOJOLEARN_DTYPE_F32;
    }
    SEXP ptr = ml_new(MOJOLEARN_FAMILY_FOREST, words);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, x, rows, cols, MOJOLEARN_DTYPE_F32,
                                         yv, ny, 1, y_dtype, w, nw, classes, 0, 0, NULL, 0, 0, 0));
    UNPROTECT(2); /* ptr, words */
    return ptr;
}

/* ---- fitted shape ------------------------------------------------------------------------------ */

/* c(features, outputs, classes) of a fitted state (mojolearn_member_shape). */
SEXP ml_shape(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t f = 0, o = 0, c = 0;
    ML_CHECK("member_shape", mojolearn_member_shape(h->family, h->state, &f, &o, &c));
    SEXP out = PROTECT(Rf_allocVector(INTSXP, 3));
    INTEGER(out)[0] = (int)f;
    INTEGER(out)[1] = (int)o;
    INTEGER(out)[2] = (int)c;
    UNPROTECT(1);
    return out;
}

/* ---- save / restore (export every block by index, import them into a new state) ---------------- */

static SEXP ml_named_list(int n, const char **names) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, n));
    for (int i = 0; i < n; i++) SET_STRING_ELT(nm, i, Rf_mkChar(names[i]));
    Rf_setAttrib(out, R_NamesSymbol, nm);
    UNPROTECT(2);
    return out;
}

/* list(abi, family, words, classes, blocks = list(list(name, rows, cols, dtype, data = raw), ...)).
 * The block bytes are the core's, in this machine's byte order. */
SEXP ml_save(SEXP state) {
    ml_handle *h = ml_live(state);
    SEXP words = R_ExternalPtrProtected(state);
    if (TYPEOF(words) != REALSXP) Rf_error("mojolearn: this state carries no NEW words to save");
    int64_t f = 0, o = 0, classes = 0;
    ML_CHECK("member_shape", mojolearn_member_shape(h->family, h->state, &f, &o, &classes));
    int64_t count = 0, name = 0, br = 0, bc = 0, bt = 0;
    ML_CHECK("export", mojolearn_member_export(h->family, h->state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0,
                                               &br, &bc, &bt, &name, &count));
    if (count < 1 || count > INT_MAX) Rf_error("mojolearn: the state answered %lld blocks", (long long)count);
    static const char *block_names[] = {"name", "rows", "cols", "dtype", "data"};
    SEXP blocks = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)count));
    for (int64_t i = 0; i < count; i++) {
        void *buf = ml_export(h, i, MOJOLEARN_BLOCK_BY_INDEX, &br, &bc, &bt, &name, NULL, "export");
        size_t bytes = (size_t)(br * bc) * ml_elem(bt);
        SEXP b = PROTECT(ml_named_list(5, block_names));
        SET_VECTOR_ELT(b, 0, Rf_ScalarReal((double)name));
        SET_VECTOR_ELT(b, 1, Rf_ScalarInteger((int)br));
        SET_VECTOR_ELT(b, 2, Rf_ScalarInteger((int)bc));
        SET_VECTOR_ELT(b, 3, Rf_ScalarInteger((int)bt));
        SEXP raw = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)bytes));
        if (bytes) memcpy(RAW(raw), buf, bytes);
        SET_VECTOR_ELT(b, 4, raw);
        SET_VECTOR_ELT(blocks, (R_xlen_t)i, b);
        UNPROTECT(2);
    }
    static const char *names[] = {"abi", "family", "words", "classes", "blocks"};
    SEXP out = PROTECT(ml_named_list(5, names));
    SET_VECTOR_ELT(out, 0, Rf_ScalarInteger((int)mojolearn_core_abi_version()));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal((double)h->family));
    SET_VECTOR_ELT(out, 2, Rf_duplicate(words));
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger((int)classes));
    SET_VECTOR_ELT(out, 4, blocks);
    UNPROTECT(2);
    return out;
}

/* RESTORE = new with the saved words, then import every saved block, the last with MOJOLEARN_IMPORT_DONE. */
SEXP ml_restore(SEXP family, SEXP words, SEXP classes, SEXP blocks) {
    ml_check_abi();
    if (TYPEOF(words) != REALSXP) Rf_error("mojolearn: the saved words must be a double vector");
    if (TYPEOF(blocks) != VECSXP || XLENGTH(blocks) < 1) Rf_error("mojolearn: the saved state has no blocks");
    int64_t fam = ml_whole(family, "family");
    int64_t cls = ml_whole(classes, "classes");
    SEXP w = PROTECT(Rf_duplicate(words));
    SEXP ptr = ml_new(fam, w);
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    R_xlen_t n = XLENGTH(blocks);
    for (R_xlen_t i = 0; i < n; i++) {
        SEXP b = VECTOR_ELT(blocks, i);
        if (TYPEOF(b) != VECSXP || XLENGTH(b) != 5) Rf_error("mojolearn: saved block %lld is malformed", (long long)i + 1);
        int64_t name = ml_whole(VECTOR_ELT(b, 0), "block name");
        int64_t br = ml_whole(VECTOR_ELT(b, 1), "block rows");
        int64_t bc = ml_whole(VECTOR_ELT(b, 2), "block cols");
        int64_t bt = ml_whole(VECTOR_ELT(b, 3), "block dtype");
        SEXP raw = VECTOR_ELT(b, 4);
        if (TYPEOF(raw) != RAWSXP || br < 0 || bc < 0 || bt < 0 || bt > MOJOLEARN_DTYPE_U8 ||
            (uint64_t)XLENGTH(raw) != (uint64_t)(br * bc) * ml_elem(bt)) {
            Rf_error("mojolearn: saved block %lld does not hold rows x cols elements of its dtype", (long long)i + 1);
        }
        ML_CHECK("import", mojolearn_member_import(h->family, h->state, name, i == n - 1 ? MOJOLEARN_IMPORT_DONE : 0,
                                                   RAW(raw), br, bc, bt, i == n - 1 ? cls : 0));
    }
    UNPROTECT(2); /* ptr, w */
    return ptr;
}

/* ---- lifetime and version ---------------------------------------------------------------------- */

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

/* Called from .onLoad: refuses a library of another C API version before any model is made. */
SEXP ml_abi_check(void) {
    ml_check_abi();
    return Rf_ScalarInteger((int)mojolearn_core_abi_version());
}

/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_glue.c: THE R ADAPTER'S GENERIC .Call GLUE over the core's flat C API (mojolearn_core.h ABI 5,
 * libmojolearn_core). Nothing here names an estimator, a parameter, a default, a choice, a word position or an
 * attribute's storage: the estimators are made BY NAME from named values (mojolearn_estimator_new_named, the
 * core's defaults, checks and refusal texts and stages), fitted and called by operation (mojolearn_member_fit /
 * _call), and their attributes read BY NAME (mojolearn_estimator_attribute). The R wrappers that call these entry
 * points are generated from capi/mojolearn_api.json (tools/ops/gen_adapters.py --lang r). Lane ADAPTER-GEN,
 * 2026-12-05; replaces the per-estimator glue written against ABI 2 (ml_scaler_fit, ml_kmeans_fit, ml_linear_fit,
 * ml_forest_fit, ml_kmeans_centers, ml_linear_coef).
 *
 * THE RUNTIME'S FIVE DUTIES (capi/README.md "ADDING A LANGUAGE"):
 *   1. load and check: ml_abi_check compares the library's ABI version and schema hash with this header's and
 *      with the hash the generated R wrappers were made from, and refuses a mismatch in words;
 *   2. values: R values arrive already sorted into (kind, number, integer, bits, text, tuple) by R/model.R
 *      `.ml_values`; here they become the C arrays of mojolearn_estimator_new_named (an INT as an exact int64:
 *      a whole double converted exactly, or a bit64::integer64's own bits);
 *   3. arrays in and out: R matrices are column-major doubles (R/model.R turns an integer matrix into doubles so
 *      that an NA stays NaN); X and a regressor's y are passed AS THEY ARE, as MOJOLEARN_DTYPE_F64 |
 *      MOJOLEARN_LAYOUT_COLUMN_MAJOR: the core casts them once into row-major float32 (header "DTYPES", ABI 5),
 *      split over the host's cores; no copy here. Sample weights (the API takes float32) are converted here in
 *      one pass into an R_alloc buffer; outputs come back in an R_alloc buffer and are copied once into the
 *      column-major R result. R reclaims R_alloc memory when the .Call returns or raises, so nothing leaks when
 *      Rf_error longjmps;
 *   4. errors: a nonzero return becomes Rf_error carrying mojolearn_core_last_error's text (copied to a stack
 *      buffer first: nothing malloc'd is held across the longjmp);
 *   5. lifetime: the core owns the state; R holds it in an external pointer whose address is a malloc'd
 *      {family, state, estimator} record, tagged `mojolearn_state`. A C finalizer (R_RegisterCFinalizerEx,
 *      onexit TRUE) frees it exactly once: mojolearn_member_free, free() of the record, then the pointer is
 *      cleared and tagged `mojolearn_freed`. Every entry refuses a cleared pointer: with the tag `mojolearn_freed`
 *      it was freed; with the tag `mojolearn_state` and a NULL address it came back from saveRDS / readRDS or
 *      load() (R writes no address), and the error says so.
 *
 * Cost: every entry is one public call (a construction, a fit, a predict, an attribute read): the per-call work
 * is the one boundary copy of each array (one pass) and the core call; nothing loops over parameters per row.
 */
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <R.h>
#include <Rinternals.h>

#include "mojolearn_core.h"

#define ML_ERROR_CAP 2048
#define ML_NAME_CAP 128

typedef struct {
    int64_t family;
    int64_t state;
    char estimator[ML_NAME_CAP];
} ml_handle;

/* ---- errors ------------------------------------------------------------------------------------ */

static void ml_raise_core(const char *what, int64_t rc) {
    char text[ML_ERROR_CAP];
    text[0] = '\0';
    int64_t len = mojolearn_core_last_error(text, (int64_t)sizeof text);
    if (len <= 0) {
        Rf_error("mojolearn core: %s failed (code %lld) with no error text", what, (long long)rc);
    }
    Rf_error("%s", text);
}

#define ML_CHECK(what, call)                         \
    do {                                             \
        int64_t ml_rc_ = (call);                     \
        if (ml_rc_ != 0) ml_raise_core(what, ml_rc_); \
    } while (0)

/* ---- 1. load and check --------------------------------------------------------------------------- */

static void ml_check_library(void) {
    int64_t have = mojolearn_core_abi_version();
    if (have != MOJOLEARN_CORE_ABI_VERSION) {
        Rf_error("mojolearn: libmojolearn_core has C API version %lld but this package was built against "
                 "version %d: reinstall the package against the library it loads",
                 (long long)have, MOJOLEARN_CORE_ABI_VERSION);
    }
    int64_t hash = mojolearn_core_schema_hash();
    if (hash != (int64_t)MOJOLEARN_SCHEMA_HASH) {
        Rf_error("mojolearn: libmojolearn_core was built from estimator schema %lld but this package's header "
                 "from schema %lld: rebuild the library and reinstall the package from one checkout",
                 (long long)hash, (long long)MOJOLEARN_SCHEMA_HASH);
    }
}

/* Called from .onLoad with the schema hash the generated R wrappers were made from (a decimal string: an R double
 * cannot hold 60 bits). Returns the library's ABI version. */
SEXP ml_abi_check(SEXP wrappers_hash) {
    ml_check_library();
    if (!Rf_isString(wrappers_hash) || XLENGTH(wrappers_hash) != 1) Rf_error("mojolearn: the wrappers' schema hash is one string");
    const char *text = CHAR(STRING_ELT(wrappers_hash, 0));
    char *end = NULL;
    long long want = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || (int64_t)want != mojolearn_core_schema_hash()) {
        Rf_error("mojolearn: the package's R wrappers were generated from estimator schema %s but "
                 "libmojolearn_core was built from schema %lld: regenerate (python3 tools/ops/gen_adapters.py "
                 "--lang r) and reinstall from one checkout", text, (long long)mojolearn_core_schema_hash());
    }
    return Rf_ScalarInteger((int)mojolearn_core_abi_version());
}

/* ---- 3. arrays (one copy at the boundary) -------------------------------------------------------- */

/* R's own matrices, as the core takes them (ABI 5): column-major doubles, cast once by the core. */
#define ML_R_MATRIX (MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR)

static void ml_matrix_shape(SEXP X, int64_t *rows, int64_t *cols) {
    if (TYPEOF(X) != REALSXP) Rf_error("X must be a double matrix (R/model.R converts an integer one)");
    SEXP dim = Rf_getAttrib(X, R_DimSymbol);
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) Rf_error("X must be a matrix");
    *rows = INTEGER(dim)[0];
    *cols = INTEGER(dim)[1];
}

static void *ml_alloc(int64_t count, size_t elem) {
    if (count <= 0) return NULL;
    if ((uint64_t)count > (uint64_t)(SIZE_MAX / elem)) Rf_error("mojolearn: the data is too large");
    return (void *)R_alloc((size_t)count, (int)elem);
}

/* Sample weights -> float32 (the API takes float32 weights), its length in *n (NULL and 0 for R NULL); one pass
 * over n values. Lengths are the library's to refuse. */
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

/* y as it is (borrowed for the call): class codes (an R integer vector: R's int is int32) when classes > 0, else
 * a regressor's targets as doubles (R/model.R makes them double), cast once by the core. */
static const void *ml_y(SEXP y, int64_t classes, int64_t *n, int64_t *dtype) {
    *n = 0;
    *dtype = MOJOLEARN_DTYPE_F32;
    if (Rf_isNull(y)) return NULL;
    *n = (int64_t)XLENGTH(y);
    if (classes > 0) {
        if (TYPEOF(y) != INTSXP) Rf_error("mojolearn: class codes must be an integer vector");
        *dtype = MOJOLEARN_DTYPE_I32;
        return (const void *)INTEGER(y);
    }
    if (TYPEOF(y) != REALSXP) Rf_error("mojolearn: y must be a double vector (R/model.R converts it)");
    *dtype = MOJOLEARN_DTYPE_F64;
    return (const void *)REAL(y);
}

static size_t ml_elem(int64_t dtype) {
    return (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_I64) ? 8 : (dtype == MOJOLEARN_DTYPE_U8 ? 1 : 4);
}

/* Element k of a row-major buffer of `dtype` as a double. */
static double ml_at(const void *buf, int64_t dtype, int64_t k) {
    switch (dtype) {
        case MOJOLEARN_DTYPE_F32: return (double)((const float *)buf)[k];
        case MOJOLEARN_DTYPE_F64: return ((const double *)buf)[k];
        case MOJOLEARN_DTYPE_I32: return (double)((const int32_t *)buf)[k];
        case MOJOLEARN_DTYPE_U8: return (double)((const uint8_t *)buf)[k];
        default: return (double)((const int64_t *)buf)[k];
    }
}

/* A row-major buffer -> a column-major R matrix: integer for int32 (cluster numbers, class codes), else double. */
static SEXP ml_to_r(const void *dst, int64_t rows, int64_t cols, int64_t dtype) {
    if (rows > INT_MAX || cols > INT_MAX) Rf_error("mojolearn: an output of %lld x %lld is too large for R",
                                                  (long long)rows, (long long)cols);
    SEXP out;
    if (dtype == MOJOLEARN_DTYPE_I32) {
        out = PROTECT(Rf_allocMatrix(INTSXP, (int)rows, (int)cols));
        int *o = INTEGER(out);
        const int32_t *d = (const int32_t *)dst;
        for (int64_t j = 0; j < cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = (int)d[i * cols + j];
    } else {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        double *o = REAL(out);
        for (int64_t j = 0; j < cols; j++)
            for (int64_t i = 0; i < rows; i++) o[i + j * rows] = ml_at(dst, dtype, i * cols + j);
    }
    UNPROTECT(1);
    return out;
}

/* ---- 5. the state handle ------------------------------------------------------------------------- */

static SEXP ml_tag_state(void) { return Rf_install("mojolearn_state"); }
static SEXP ml_tag_freed(void) { return Rf_install("mojolearn_freed"); }

/* Frees the core state once; safe on a cleared pointer. Never raises (a finalizer must not). */
static void ml_release(SEXP ptr) {
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    if (h == NULL) return;
    R_ClearExternalPtr(ptr);
    R_SetExternalPtrTag(ptr, ml_tag_freed());
    /* a nonzero return is a handle the store no longer knows: nothing to do about it in a finalizer */
    (void)mojolearn_member_free(h->family, h->state);
    free(h);
}

static void ml_finalize(SEXP ptr) { ml_release(ptr); }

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

static const char *ml_string(SEXP x, const char *arg) {
    if (!Rf_isString(x) || XLENGTH(x) != 1 || STRING_ELT(x, 0) == NA_STRING) Rf_error("%s must be one string", arg);
    return CHAR(STRING_ELT(x, 0));
}

/* ---- 2. values: NEW from named values ------------------------------------------------------------ */

/* The state of `estimator` from named values (keys, kinds MOJOLEARN_VALUE_*, numbers, integers, bits, texts),
 * wrapped at once in an external pointer with its finalizer. Returns it PROTECTed: the caller UNPROTECTs one slot.
 * An INT travels EXACT as an int64 (INTEGERS STAY INTEGERS): integers[i] is a whole double (R's integer, or a whole
 * double the R runtime sorted as an int: every double above 2**53 is whole, so it converts exactly), or, with
 * bits[i] TRUE, the int64's own bits (a bit64::integer64, whose NA is refused). A whole double outside int64 is
 * refused in words, never wrapped or zeroed. */
static SEXP ml_new(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                   SEXP tuples) {
    ml_check_library();
    const char *name = ml_string(estimator, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    if (!Rf_isString(keys)) Rf_error("mojolearn: the named values are malformed (keys is not a character vector)");
    R_xlen_t n = XLENGTH(keys);
    if (TYPEOF(kinds) != INTSXP || TYPEOF(numbers) != REALSXP || TYPEOF(integers) != REALSXP ||
        TYPEOF(bits) != LGLSXP || !Rf_isString(texts) || XLENGTH(kinds) != n || XLENGTH(numbers) != n ||
        XLENGTH(integers) != n || XLENGTH(bits) != n || XLENGTH(texts) != n || TYPEOF(tuples) != VECSXP ||
        XLENGTH(tuples) != n) {
        Rf_error("mojolearn: the named values are malformed (keys, kinds, numbers, integers, bits, texts and tuples "
                 "of one length)");
    }
    const char **k = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    const char **t = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    int64_t *kd = (int64_t *)ml_alloc((int64_t)n, sizeof(int64_t));
    int64_t *iv = (int64_t *)ml_alloc((int64_t)n, sizeof(int64_t));
    const double **tp = (const double **)ml_alloc((int64_t)n, sizeof(double *));
    for (R_xlen_t i = 0; i < n; i++) {
        k[i] = CHAR(STRING_ELT(keys, i));
        t[i] = STRING_ELT(texts, i) == NA_STRING ? NULL : CHAR(STRING_ELT(texts, i));
        kd[i] = (int64_t)INTEGER(kinds)[i];
        iv[i] = 0;
        tp[i] = NULL;
        if (kd[i] == MOJOLEARN_VALUE_NUMBERS) {
            /* a tuple of numbers: the R double vector as it is (borrowed for the call), its length in integers */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != REALSXP) Rf_error("mojolearn: %s: a tuple value is a double vector", k[i]);
            tp[i] = REAL(tv);
            iv[i] = (int64_t)XLENGTH(tv);
            continue;
        }
        if (kd[i] != MOJOLEARN_VALUE_INT) continue;
        double whole = REAL(integers)[i];
        if (LOGICAL(bits)[i] == TRUE) {
            int64_t raw;
            memcpy(&raw, &whole, sizeof raw);
            if (raw == INT64_MIN) Rf_error("%s is NA: give a value (NULL for None)", k[i]);
            iv[i] = raw;
        } else if (whole == floor(whole) && whole >= -9223372036854775808.0 && whole < 9223372036854775808.0) {
            iv[i] = (int64_t)whole;
        } else {
            Rf_error("%s = %.17g is not a whole number an int64 holds (give a bit64::integer64 for an exact large "
                     "integer)", k[i], whole);
        }
    }
    int64_t family = -1, state = 0;
    ML_CHECK("estimator_new_named", mojolearn_estimator_new_named(name, (int64_t)n, k, kd, REAL(numbers), iv, t, tp,
                                                                  &family, &state));
    ml_handle *h = (ml_handle *)malloc(sizeof(ml_handle));
    if (h == NULL) {
        (void)mojolearn_member_free(family, state);
        Rf_error("mojolearn: out of memory for a model handle");
    }
    h->family = family;
    h->state = state;
    memcpy(h->estimator, name, strlen(name) + 1);
    SEXP ptr = PROTECT(R_MakeExternalPtr(h, ml_tag_state(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, ml_finalize, TRUE);
    return ptr;
}

SEXP ml_new_named(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                  SEXP tuples) {
    SEXP ptr = ml_new(estimator, keys, kinds, numbers, integers, bits, texts, tuples);
    UNPROTECT(1);
    return ptr;
}

/* ---- the method of a name (the core's words) ----------------------------------------------------- */

/* c(op, fit_output, inputs, output, output_dtype, role) of `method` of `estimator`; the core refuses an unknown one
 * with Python's AttributeError words. */
SEXP ml_method(SEXP estimator, SEXP method) {
    int64_t op = 0, fo = 0, in = 0, out = 0, dt = 0, role = 0;
    ML_CHECK("estimator_method", mojolearn_estimator_method(ml_string(estimator, "estimator"),
                                                            ml_string(method, "method"), 0, NULL, 0, NULL, &op, &fo,
                                                            &in, &out, &dt, &role));
    SEXP v = PROTECT(Rf_allocVector(INTSXP, 6));
    INTEGER(v)[0] = (int)op;
    INTEGER(v)[1] = (int)fo;
    INTEGER(v)[2] = (int)in;
    INTEGER(v)[3] = (int)out;
    INTEGER(v)[4] = (int)dt;
    INTEGER(v)[5] = (int)role;
    UNPROTECT(1);
    return v;
}

/* ---- fit and call -------------------------------------------------------------------------------- */

/* FIT the state on X (and y, weights; classes > 0: y holds class codes). fit_output 0: returns NULL; else the
 * operation whose output for the training rows the fit also writes, out_cols x out_dtype per row (the R runtime
 * sizes it from the manifest's output shape rule), returned as an R matrix. */
SEXP ml_fit(SEXP state, SEXP X, SEXP y, SEXP weights, SEXP classes, SEXP fit_output, SEXP out_cols, SEXP out_dtype) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, ny, nw, y_dtype;
    ml_matrix_shape(X, &rows, &cols);
    int64_t k = (int64_t)Rf_asInteger(classes);
    int64_t op = (int64_t)Rf_asInteger(fit_output);
    int64_t oc = (int64_t)Rf_asInteger(out_cols);
    int64_t od = (int64_t)Rf_asInteger(out_dtype);
    const void *yv = ml_y(y, k, &ny, &y_dtype);
    const float *w = ml_vector_f32(weights, &nw, "sample_weight");
    void *dst = NULL;
    if (op != 0) {
        if (oc < 0 || (od != MOJOLEARN_DTYPE_F32 && od != MOJOLEARN_DTYPE_I32)) Rf_error("mojolearn: fit output shape");
        dst = ml_alloc(rows * oc, 4);
    }
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, REAL(X), rows, cols, ML_R_MATRIX, yv, ny, 1, y_dtype,
                                         w, nw, k, 0, op, dst, op != 0 ? rows : 0, op != 0 ? oc : 0, od));
    if (op == 0) return R_NilValue;
    return ml_to_r(dst, rows, oc, od);
}

/* One operation over a fitted state: a rows x (mojolearn_member_outputs columns) R matrix, or (SCORE) one double.
 * y only for SCORE (class codes when classes > 0). */
SEXP ml_call(SEXP state, SEXP op_, SEXP X, SEXP y, SEXP classes) {
    ml_handle *h = ml_live(state);
    int64_t op = (int64_t)Rf_asInteger(op_);
    int64_t rows, cols, ny = 0, y_dtype = MOJOLEARN_DTYPE_F32;
    ml_matrix_shape(X, &rows, &cols);
    const void *yv = ml_y(y, (int64_t)Rf_asInteger(classes), &ny, &y_dtype);
    if (op == MOJOLEARN_OP_SCORE) {
        double value = 0.0;
        ML_CHECK("score", mojolearn_member_call(h->family, h->state, op, REAL(X), rows, cols, ML_R_MATRIX, yv, ny, 1,
                                                y_dtype, NULL, 0, 0, 0, 0, &value));
        return Rf_ScalarReal(value);
    }
    int64_t out_cols = 0, out_dtype = -1;
    ML_CHECK("outputs", mojolearn_member_outputs(h->family, h->state, op, cols, 0, &out_cols, &out_dtype));
    if (out_dtype < 0) out_dtype = MOJOLEARN_DTYPE_F32;
    if (out_cols < 0 || out_cols > INT_MAX) Rf_error("mojolearn: the core answered %lld output columns", (long long)out_cols);
    if (out_dtype != MOJOLEARN_DTYPE_F32 && out_dtype != MOJOLEARN_DTYPE_I32) {
        Rf_error("mojolearn: output dtype %lld is not taken by this R adapter", (long long)out_dtype);
    }
    void *dst = ml_alloc(rows * out_cols, 4); /* float32 and int32: 4 bytes */
    ML_CHECK("call", mojolearn_member_call(h->family, h->state, op, REAL(X), rows, cols, ML_R_MATRIX, NULL, 0, 0, 0,
                                           dst, rows, out_cols, out_dtype, 0, NULL));
    return ml_to_r(dst, rows, out_cols, out_dtype);
}

/* ---- attributes by name -------------------------------------------------------------------------- */

/* Fitted attribute `name` (the core says where it is and refuses an unknown name): a scalar (rank 0), a vector
 * (rank 1) or a matrix (rank 2); an int64 attribute (n_features_in_ ...) as an R integer when it fits. */
SEXP ml_attribute(SEXP state, SEXP name) {
    ml_handle *h = ml_live(state);
    const char *attribute = ml_string(name, "attribute");
    int64_t rank = 0, adt = 0;
    ML_CHECK("attribute", mojolearn_estimator_attribute_info(h->estimator, attribute, 0, NULL, 0, NULL, &rank, &adt));
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, NULL, 0, &rows, &cols, &dtype));
    int64_t count = rows * cols;
    void *buf = ml_alloc(count, ml_elem(dtype));
    if (count > 0) {
        ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, buf,
                                                            count * (int64_t)ml_elem(dtype), &rows, &cols, &dtype));
    }
    if (rank == 2) return ml_to_r(buf, rows, cols, dtype);
    SEXP out;
    int whole = dtype == MOJOLEARN_DTYPE_I64 || dtype == MOJOLEARN_DTYPE_I32;
    if (whole) {
        out = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)count));
        for (int64_t i = 0; i < count; i++) {
            double v = ml_at(buf, dtype, i);
            INTEGER(out)[i] = fabs(v) <= (double)INT_MAX ? (int)v : NA_INTEGER;
        }
    } else {
        out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)count));
        for (int64_t i = 0; i < count; i++) REAL(out)[i] = ml_at(buf, dtype, i);
    }
    UNPROTECT(1);
    return out;
}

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

static void *ml_export(ml_handle *h, int64_t block, int64_t *rows, int64_t *cols, int64_t *dtype, int64_t *name,
                       int64_t *count) {
    ML_CHECK("export", mojolearn_member_export(h->family, h->state, block, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, rows, cols,
                                               dtype, name, count));
    if (*rows < 0 || *cols < 0 || *rows > INT_MAX || *cols > INT_MAX) Rf_error("mojolearn: a block has a bad shape");
    int64_t n = *rows * *cols;
    void *buf = ml_alloc(n, ml_elem(*dtype));
    if (buf == NULL) return NULL;
    ML_CHECK("export", mojolearn_member_export(h->family, h->state, block, MOJOLEARN_BLOCK_BY_INDEX, buf,
                                               n * (int64_t)ml_elem(*dtype), rows, cols, dtype, name, NULL));
    return buf;
}

/* list(abi, schema_hash, estimator, classes, blocks = list(list(name, rows, cols, dtype, data = raw), ...)). The
 * block bytes are the core's, in this machine's byte order; the named values are the R model's own params. */
SEXP ml_save(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t f = 0, o = 0, classes = 0;
    ML_CHECK("member_shape", mojolearn_member_shape(h->family, h->state, &f, &o, &classes));
    int64_t count = 0, name = 0, br = 0, bc = 0, bt = 0;
    ML_CHECK("export", mojolearn_member_export(h->family, h->state, 0, MOJOLEARN_BLOCK_BY_INDEX, NULL, 0, &br, &bc, &bt,
                                               &name, &count));
    if (count < 1 || count > INT_MAX) Rf_error("mojolearn: the state answered %lld blocks", (long long)count);
    static const char *block_names[] = {"name", "rows", "cols", "dtype", "data"};
    SEXP blocks = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)count));
    for (int64_t i = 0; i < count; i++) {
        void *buf = ml_export(h, i, &br, &bc, &bt, &name, NULL);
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
    static const char *names[] = {"abi", "schema_hash", "estimator", "classes", "blocks"};
    char hash[32];
    snprintf(hash, sizeof hash, "%lld", (long long)mojolearn_core_schema_hash());
    SEXP out = PROTECT(ml_named_list(5, names));
    SET_VECTOR_ELT(out, 0, Rf_ScalarInteger((int)mojolearn_core_abi_version()));
    SET_VECTOR_ELT(out, 1, Rf_mkString(hash));
    SET_VECTOR_ELT(out, 2, Rf_mkString(h->estimator));
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger((int)classes));
    SET_VECTOR_ELT(out, 4, blocks);
    UNPROTECT(2);
    return out;
}

static int64_t ml_whole(SEXP x, const char *arg) {
    double v = Rf_asReal(x);
    if (!R_FINITE(v) || v != floor(v) || fabs(v) > 9007199254740992.0) Rf_error("mojolearn: %s must be a whole number", arg);
    return (int64_t)v;
}

/* RESTORE = NEW from the saved named values, then import every saved block, the last with MOJOLEARN_IMPORT_DONE. */
SEXP ml_restore(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                SEXP tuples, SEXP classes, SEXP blocks) {
    if (TYPEOF(blocks) != VECSXP || XLENGTH(blocks) < 1) Rf_error("mojolearn: the saved state has no blocks");
    int64_t cls = ml_whole(classes, "classes");
    SEXP ptr = ml_new(estimator, keys, kinds, numbers, integers, bits, texts, tuples);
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
    UNPROTECT(1); /* ptr */
    return ptr;
}

/* ---- lifetime ------------------------------------------------------------------------------------ */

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

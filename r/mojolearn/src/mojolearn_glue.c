/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_glue.c: THE R ADAPTER'S GENERIC .Call GLUE over the core's flat C API (mojolearn_core.h ABI 9: nested
 * estimators as state handles, a search's grid, a fit's warnings as text, the public functions with ranks and
 * RESULT handles, lane P3-W1; ABI 8: array and dict values, a method's query as mojolearn_member_call's flags;
 * written against ABI 7, libmojolearn_core). Nothing here names an estimator, a parameter, a default, a choice, a word position or an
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
 *   3. arrays in and out, AS R HOLDS THEM, with no copy loop here (ABI 6, lane CORE-ADMIT): X, a regressor's y and
 *      the sample weights are R's column-major doubles (R/model.R turns an integer matrix or vector into doubles so
 *      that an NA stays NaN), passed as MOJOLEARN_DTYPE_F64 (| MOJOLEARN_LAYOUT_COLUMN_MAJOR): the core casts them
 *      once; a classifier's labels go with MOJOLEARN_CLASSES_LABELS and the core encodes them, predicts and scores
 *      them and keeps classes_ (THE LABELS RULE, ABI 9 amended: no adapter encodes): NUMERIC labels as R's doubles,
 *      TEXT labels (a character vector; a factor as.character'ed by R/model.R) packed ONCE into one buffer of
 *      NUL-ended UTF-8 values (ml_text: the one copy of y this adapter makes). Every output (a fit output, a call's result, an
 *      attribute) is allocated here as the R matrix or vector it becomes and the core writes it in R's dtype and
 *      layout (float64 or int32, column-major) once. R reclaims R_alloc memory when the .Call returns or raises,
 *      so nothing leaks when Rf_error longjmps;
 *   4. errors: a nonzero return becomes Rf_error carrying mojolearn_core_last_error's text (copied to a stack
 *      buffer first: nothing malloc'd is held across the longjmp);
 *   5. lifetime: the core owns the state; R holds it in an external pointer whose address is a malloc'd
 *      {family, state, estimator} record, tagged `mojolearn_state`. A C finalizer (R_RegisterCFinalizerEx,
 *      onexit TRUE) frees it exactly once: mojolearn_member_free, free() of the record, then the pointer is
 *      cleared and tagged `mojolearn_freed`. Every entry refuses a cleared pointer: with the tag `mojolearn_freed`
 *      it was freed; with the tag `mojolearn_state` and a NULL address it came back from saveRDS / readRDS or
 *      load() (R writes no address), and the error says so.
 *
 * Cost: every entry is one public call (a construction, a fit, a predict, an attribute read): the core call and
 * the allocation of its R result; the one conversion of each array is the core's (split over the host's cores);
 * nothing here loops over the data, except the one copy of TEXT labels into their buffer (ml_text) and the split of
 * a TEXT attribute at its NULs (ml_text_attribute, once per read).
 *
 * THREADS (capi/mojolearn_core.h "THREADS"): R calls this glue from its main thread only, one .Call at a time, so
 * every rule the header leaves to the caller holds by construction (one state one thread; a family without
 * MOJOLEARN_GIL_FREE one operation at a time; the functions one call at a time, mojolearn_function_describe's *flags
 * read and not needed); the glue holds no lock and starts no thread. The error text is read on the thread whose call
 * refused (ml_raise_core, at once).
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

/* As ml_raise_core, for a refusal met while a RESULT handle is held: the refusal's text is read FIRST (the header's
 * THREADS: before this thread's next call that may refuse), then the result is freed, then the error raised. */
static void ml_raise_core_freeing(const char *what, int64_t rc, int64_t result) {
    char text[ML_ERROR_CAP];
    text[0] = '\0';
    int64_t len = mojolearn_core_last_error(text, (int64_t)sizeof text);
    (void)mojolearn_result_free(result);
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

/* ---- 3. arrays (as R holds them; the core converts once) ------------------------------------------- */

/* R's own matrices and vectors, as the core takes and writes them (ABI 6): column-major doubles / int32. */
#define ML_R_MATRIX (MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR)
#define ML_R_INTEGERS (MOJOLEARN_DTYPE_I32 | MOJOLEARN_LAYOUT_COLUMN_MAJOR)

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

/* Sample weights as R holds them (R/model.R makes them double): the core casts the doubles once (ABI 6). Their
 * length is the library's to refuse. */
static const void *ml_weights(SEXP v, int64_t *n) {
    *n = 0;
    if (Rf_isNull(v)) return NULL;
    if (TYPEOF(v) != REALSXP) Rf_error("mojolearn: sample_weight must be a double vector (R/model.R converts it)");
    *n = (int64_t)XLENGTH(v);
    return (const void *)REAL(v);
}

/* TEXT LABELS (ABI 9 amended, capi/mojolearn_core.h "THE LABELS RULE"): R's character labels (a character vector; a
 * factor arrives as.character'ed from R/model.R) as ONE buffer of the values' UTF-8 bytes, each followed by a NUL
 * (MOJOLEARN_DTYPE_TEXT): the one copy of the labels this adapter makes, R_alloc'd for this .Call. Each value is read
 * in UTF-8 (translateCharUTF8: enc2utf8's C form; the value's own bytes when it is ASCII or UTF-8 already). R's NA is
 * a value the core cannot see in text: refused here. Two passes over the n value pointers (the lengths, then the
 * copy); no sort, no lookup: the core encodes. *count the values. */
static const void *ml_text(SEXP v, const char *what, int64_t *count) {
    R_xlen_t n = XLENGTH(v);
    *count = (int64_t)n;
    const char **at = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    size_t bytes = 0;
    for (R_xlen_t i = 0; i < n; i++) {  /* one label of the caller's: its UTF-8 bytes */
        SEXP s = STRING_ELT(v, i);
        if (s == NA_STRING) Rf_error("%s has NA labels: a label must be a class", what);
        at[i] = translateCharUTF8(s);
        bytes += strlen(at[i]) + 1;
    }
    char *buf = (char *)ml_alloc(bytes > 0 ? (int64_t)bytes : 1, 1);
    size_t off = 0;
    for (R_xlen_t i = 0; i < n; i++) {
        size_t len = strlen(at[i]) + 1;  /* with its NUL */
        memcpy(buf + off, at[i], len);
        off += len;
    }
    return (const void *)buf;
}

/* y as it is (borrowed for the call), or packed once when it is text: a classifier's labels (R/model.R `.ml_labels`):
 * character labels as one TEXT buffer (ml_text), numeric labels as R's doubles (both with classes =
 * MOJOLEARN_CLASSES_LABELS at a fit: the core encodes them and keeps classes_; a score's y in the same form), or a
 * regressor's targets (doubles: a vector, or a column-major matrix of several targets), cast or encoded once by the
 * core. *n rows, *cols. No adapter encoding: R never passes class codes. */
static const void *ml_y(SEXP y, int64_t *n, int64_t *cols, int64_t *dtype) {
    *n = 0;
    *cols = 0;
    *dtype = MOJOLEARN_DTYPE_F32;
    if (Rf_isNull(y)) return NULL;
    *n = (int64_t)XLENGTH(y);
    *cols = 1;
    if (TYPEOF(y) == STRSXP) {
        *dtype = MOJOLEARN_DTYPE_TEXT;
        return ml_text(y, "y", n);
    }
    if (TYPEOF(y) != REALSXP) Rf_error("mojolearn: y must be a double vector or matrix (R/model.R converts it)");
    SEXP dim = Rf_getAttrib(y, R_DimSymbol);
    if (TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2) {
        *n = INTEGER(dim)[0];
        *cols = INTEGER(dim)[1];
    }
    *dtype = ML_R_MATRIX; /* a vector's layout is the same either way */
    return (const void *)REAL(y);
}

static size_t ml_elem(int64_t dtype) {
    return (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_I64) ? 8 : (dtype == MOJOLEARN_DTYPE_U8 ? 1 : 4);
}

/* The R result of an output of `dtype` (the member's or the labels'): an integer matrix for int32 (cluster
 * numbers, class codes), a double matrix for every other dtype (float32 values, float64 / int64 labels).
 * PROTECTed: the caller UNPROTECTs it. *dst_dtype: what the core writes into it (R's dtype, column-major). */
static SEXP ml_result(int64_t rows, int64_t cols, int64_t dtype, int64_t *dst_dtype, void **dst) {
    if (rows > INT_MAX || cols > INT_MAX || rows < 0 || cols < 0) {
        Rf_error("mojolearn: an output of %lld x %lld does not fit an R matrix", (long long)rows, (long long)cols);
    }
    SEXP out;
    if (dtype == MOJOLEARN_DTYPE_I32) {
        out = PROTECT(Rf_allocMatrix(INTSXP, (int)rows, (int)cols));
        *dst_dtype = ML_R_INTEGERS;
        *dst = (void *)INTEGER(out);
    } else {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        *dst_dtype = ML_R_MATRIX;
        *dst = (void *)REAL(out);
    }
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

/* ---- 2. values: named values (a NEW, a fit's keywords) --------------------------------------------- */

/* The C arrays of a list of named values (R/model.R `.ml_values`: keys, kinds MOJOLEARN_VALUE_*, numbers, integers,
 * bits, texts, tuples), R_alloc'd for this .Call. An INT travels EXACT as an int64 (INTEGERS STAY INTEGERS):
 * integers[i] is a whole double (R's integer, or a whole double the R runtime sorted as an int: every double above
 * 2**53 is whole, so it converts exactly), or, with bits[i] TRUE, the int64's own bits (a bit64::integer64, whose NA
 * is refused). A whole double outside int64 is refused in words, never wrapped or zeroed. */
typedef struct {
    int64_t n;
    const char **keys;
    const char **texts;
    int64_t *kinds;
    int64_t *integers;
    const double *numbers;
    const double **tuples;
    const int64_t **handles; /* ABI 9: an ESTIMATOR_LIST value's handles (NULL for every other value) */
} ml_named;

static void ml_named_of(SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts, SEXP tuples,
                        ml_named *out) {
    if (!Rf_isString(keys)) Rf_error("mojolearn: the named values are malformed (keys is not a character vector)");
    R_xlen_t n = XLENGTH(keys);
    if (TYPEOF(kinds) != INTSXP || TYPEOF(numbers) != REALSXP || TYPEOF(integers) != REALSXP ||
        TYPEOF(bits) != LGLSXP || !Rf_isString(texts) || XLENGTH(kinds) != n || XLENGTH(numbers) != n ||
        XLENGTH(integers) != n || XLENGTH(bits) != n || XLENGTH(texts) != n || TYPEOF(tuples) != VECSXP ||
        XLENGTH(tuples) != n) {
        Rf_error("mojolearn: the named values are malformed (keys, kinds, numbers, integers, bits, texts and tuples "
                 "of one length)");
    }
    out->n = (int64_t)n;
    out->keys = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    out->texts = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    out->kinds = (int64_t *)ml_alloc((int64_t)n, sizeof(int64_t));
    out->integers = (int64_t *)ml_alloc((int64_t)n, sizeof(int64_t));
    out->tuples = (const double **)ml_alloc((int64_t)n, sizeof(double *));
    out->handles = (const int64_t **)ml_alloc((int64_t)n, sizeof(int64_t *));
    out->numbers = n > 0 ? REAL(numbers) : NULL;
    for (R_xlen_t i = 0; i < n; i++) {
        out->keys[i] = CHAR(STRING_ELT(keys, i));
        out->texts[i] = STRING_ELT(texts, i) == NA_STRING ? NULL : CHAR(STRING_ELT(texts, i));
        out->kinds[i] = (int64_t)INTEGER(kinds)[i];
        out->integers[i] = 0;
        out->tuples[i] = NULL;
        out->handles[i] = NULL;
        if (out->kinds[i] == MOJOLEARN_VALUE_NUMBERS || out->kinds[i] == MOJOLEARN_VALUE_ARRAY) {
            /* a tuple of numbers, or (ABI 8) an ARRAY: the R double vector as it is (borrowed for the call; R/model.R
             * hands an array's elements row-major and its column count in numbers[i]), its length in integers */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != REALSXP) Rf_error("mojolearn: %s: a tuple / array value is a double vector", out->keys[i]);
            out->tuples[i] = REAL(tv);
            out->integers[i] = (int64_t)XLENGTH(tv);
            continue;
        }
        if (out->kinds[i] == MOJOLEARN_VALUE_DICT) {
            /* ABI 8: a DICT: its values as a double vector; text keys joined by "\x1f" in texts[i] (n entries), or
             * texts[i] NA and the vector n keys then n values */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != REALSXP) Rf_error("mojolearn: %s: a dict value is a double vector", out->keys[i]);
            out->tuples[i] = REAL(tv);
            out->integers[i] = out->texts[i] != NULL ? (int64_t)XLENGTH(tv) : (int64_t)(XLENGTH(tv) / 2);
            continue;
        }
        if (out->kinds[i] != MOJOLEARN_VALUE_INT) continue;
        double whole = REAL(integers)[i];
        if (LOGICAL(bits)[i] == TRUE) {
            int64_t raw;
            memcpy(&raw, &whole, sizeof raw);
            if (raw == INT64_MIN) Rf_error("%s is NA: give a value (NULL for None)", out->keys[i]);
            out->integers[i] = raw;
        } else if (whole == floor(whole) && whole >= -9223372036854775808.0 && whole < 9223372036854775808.0) {
            out->integers[i] = (int64_t)whole;
        } else {
            Rf_error("%s = %.17g is not a whole number an int64 holds (give a bit64::integer64 for an exact large "
                     "integer)", out->keys[i], whole);
        }
    }
}

static SEXP ml_named_list(int n, const char **names); /* below, with the saved state */

/* ABI 9: the nested estimators of named values (R/model.R `.ml_values`' `handles`: a list of one entry per value,
 * NULL for a value that names none). An ESTIMATOR value's entry is the nested model's state (an external pointer:
 * its core handle travels in integers[i]); an ESTIMATOR_LIST value's entry is a list of states and the words "drop"
 * / "passthrough" (MOJOLEARN_HANDLE_DROP / _PASSTHROUGH), its handles R_alloc'd for this .Call. The R runtime keeps
 * every state it made for the call alive until the .Call returns (the core clones them, so they may go after). */
static void ml_handles_of(SEXP handles, ml_named *v) {
    if (Rf_isNull(handles)) return;
    if (TYPEOF(handles) != VECSXP || XLENGTH(handles) != v->n) Rf_error("mojolearn: the nested estimators are malformed");
    for (int64_t i = 0; i < v->n; i++) {
        SEXP e = VECTOR_ELT(handles, (R_xlen_t)i);
        if (v->kinds[i] == MOJOLEARN_VALUE_ESTIMATOR) {
            v->integers[i] = ml_live(e)->state;
        } else if (v->kinds[i] == MOJOLEARN_VALUE_ESTIMATOR_LIST) {
            if (TYPEOF(e) != VECSXP) Rf_error("mojolearn: %s: a list of estimators is an R list", v->keys[i]);
            R_xlen_t m = XLENGTH(e);
            int64_t *words = (int64_t *)ml_alloc((int64_t)m, sizeof(int64_t));
            for (R_xlen_t k = 0; k < m; k++) {
                SEXP one = VECTOR_ELT(e, k);
                if (Rf_isString(one) && XLENGTH(one) == 1 && !strcmp(CHAR(STRING_ELT(one, 0)), "drop")) {
                    words[k] = MOJOLEARN_HANDLE_DROP;
                } else if (Rf_isString(one) && XLENGTH(one) == 1 && !strcmp(CHAR(STRING_ELT(one, 0)), "passthrough")) {
                    words[k] = MOJOLEARN_HANDLE_PASSTHROUGH;
                } else {
                    words[k] = ml_live(one)->state;
                }
            }
            v->integers[i] = (int64_t)m;
            v->handles[i] = words;
        }
    }
}

/* The state of `estimator` from named values, wrapped at once in an external pointer with its finalizer. Returns it
 * PROTECTed: the caller UNPROTECTs one slot. `handles` (ABI 9): the nested estimators (ml_handles_of), or NULL. */
static SEXP ml_new(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                   SEXP tuples, SEXP handles) {
    ml_check_library();
    const char *name = ml_string(estimator, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, &v);
    ml_handles_of(handles, &v);
    int64_t family = -1, state = 0;
    /* ABI 9: one construction call for every estimator (new_named's body with the nested estimators' handles) */
    ML_CHECK("estimator_new", mojolearn_estimator_new_with_handles(name, v.n, v.keys, v.kinds, v.numbers, v.integers,
                                                                   v.texts, v.tuples, v.handles, &family, &state));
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
                  SEXP tuples, SEXP handles) {
    SEXP ptr = ml_new(estimator, keys, kinds, numbers, integers, bits, texts, tuples, handles);
    UNPROTECT(1);
    return ptr;
}

/* ABI 9: one (dict, key) entry of a search's param_grid on its unfitted state (mojolearn_estimator_grid): the
 * candidates as named values whose keys are all `key` (R/model.R `.ml_grid`). */
SEXP ml_grid(SEXP state, SEXP grid, SEXP key, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits,
             SEXP texts, SEXP tuples, SEXP handles) {
    ml_handle *h = ml_live(state);
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, &v);
    ml_handles_of(handles, &v);
    ML_CHECK("estimator_grid", mojolearn_estimator_grid(h->state, (int64_t)Rf_asInteger(grid), ml_string(key, "key"),
                                                        v.n, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                                        v.handles));
    return R_NilValue;
}

/* ABI 9: the warnings a fit left on the state (mojolearn_estimator_notice), as list(text = <character>,
 * category = <integer>) in the order Python raises them; R/model.R raises each with warning(). */
SEXP ml_notices(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t count = 0;
    ML_CHECK("estimator_notice", mojolearn_estimator_notice(h->family, h->state, -1, NULL, 0, NULL, NULL, &count));
    if (count > INT_MAX) Rf_error("mojolearn: too many warnings");
    static const char *names[] = {"text", "category"};
    SEXP out = PROTECT(ml_named_list(2, names));
    SEXP texts = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)count));
    SEXP cats = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)count));
    for (int64_t i = 0; i < count; i++) {
        char fixed[ML_ERROR_CAP];
        char *text = fixed;
        int64_t length = 0, category = 0;
        int64_t rc = mojolearn_estimator_notice(h->family, h->state, i, text, (int64_t)sizeof fixed, &length,
                                                &category, NULL);
        if (rc != 0 && length >= (int64_t)sizeof fixed) {
            /* the text buffer protocol: a notice longer than the stack buffer, asked again at its length */
            text = (char *)ml_alloc(length + 1, 1);
            rc = mojolearn_estimator_notice(h->family, h->state, i, text, length + 1, &length, &category, NULL);
        }
        if (rc != 0) ml_raise_core("estimator_notice", rc);
        SET_STRING_ELT(texts, (R_xlen_t)i, Rf_mkCharCE(text, CE_UTF8));
        INTEGER(cats)[i] = (int)category;
    }
    SET_VECTOR_ELT(out, 0, texts);
    SET_VECTOR_ELT(out, 1, cats);
    UNPROTECT(3);
    return out;
}

/* ---- ABI 9: the functions (mojolearn_function_*; R/model.R `.ml_function_call`) -------------------------- */

/* The id of the function at `path` (the R runtime keeps it: once per path per session). */
SEXP ml_function_find(SEXP path) {
    ml_check_library();
    int64_t id = -1;
    ML_CHECK("function_find", mojolearn_function_find(ml_string(path, "path"), &id));
    return Rf_ScalarInteger((int)id);
}

/* ONE CALL of function `id`: the named values (as ml_new_named's) and the arrays, `arrays` a list of
 * list(data, shape, column_major) (R/model.R `.ml_function_array`: data a double or integer vector, shape its
 * extents, column_major TRUE for an R matrix; an array of rank above 2 comes row-major). Returns the visible outputs
 * as a named list: a scalar a number, an array of rank 0-2 an R vector / matrix the core wrote in R's layout, a
 * data-sized output or one of rank above 2 copied from the RESULT (rank above 2: a row-major double vector with the
 * attribute "ml_row_major_dims", which the R runtime turns into an R array); an output absent for these values is
 * NULL. */
SEXP ml_function_call(SEXP id_, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                      SEXP tuples, SEXP handles, SEXP array_keys, SEXP arrays) {
    int64_t id = (int64_t)Rf_asInteger(id_);
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, &v);
    ml_handles_of(handles, &v);
    if (!Rf_isString(array_keys) || TYPEOF(arrays) != VECSXP || XLENGTH(array_keys) != XLENGTH(arrays)) {
        Rf_error("mojolearn: the function's arrays are malformed");
    }
    int64_t na = (int64_t)XLENGTH(arrays);
    const char **akeys = (const char **)ml_alloc(na, sizeof(char *));
    const void **adata = (const void **)ml_alloc(na, sizeof(void *));
    int64_t *aranks = (int64_t *)ml_alloc(na, sizeof(int64_t));
    const int64_t **ashapes = (const int64_t **)ml_alloc(na, sizeof(int64_t *));
    int64_t *adtypes = (int64_t *)ml_alloc(na, sizeof(int64_t));
    for (int64_t i = 0; i < na; i++) {
        SEXP a = VECTOR_ELT(arrays, (R_xlen_t)i);
        if (TYPEOF(a) != VECSXP || XLENGTH(a) != 3) Rf_error("mojolearn: array %lld is malformed", (long long)i + 1);
        SEXP data = VECTOR_ELT(a, 0), shape = VECTOR_ELT(a, 1);
        if (TYPEOF(shape) != INTSXP || XLENGTH(shape) > MOJOLEARN_FUNCTION_RANK_MAX) {
            Rf_error("mojolearn: array %lld's shape is an integer vector of at most %d extents", (long long)i + 1,
                     MOJOLEARN_FUNCTION_RANK_MAX);
        }
        akeys[i] = CHAR(STRING_ELT(array_keys, (R_xlen_t)i));
        aranks[i] = (int64_t)XLENGTH(shape);
        int64_t *extents = (int64_t *)ml_alloc(aranks[i] > 0 ? aranks[i] : 1, sizeof(int64_t));
        for (int64_t k = 0; k < aranks[i]; k++) extents[k] = (int64_t)INTEGER(shape)[k];
        ashapes[i] = extents;
        int64_t layout = (Rf_asLogical(VECTOR_ELT(a, 2)) == TRUE && aranks[i] == 2) ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0;
        if (TYPEOF(data) == REALSXP) {
            adata[i] = REAL(data);
            adtypes[i] = MOJOLEARN_DTYPE_F64 | layout;
        } else if (TYPEOF(data) == INTSXP) {
            adata[i] = INTEGER(data);
            adtypes[i] = MOJOLEARN_DTYPE_I32 | layout;
        } else {
            Rf_error("mojolearn: %s: an array is a double or integer vector", akeys[i]);
        }
    }
    /* the visible outputs: their kinds, dtypes and sizes for these values and shapes */
    /* *flags (the thread word): R is one thread, one call at a time, so a function without MOJOLEARN_GIL_FREE is
     * serialized already (THREADS); not read further */
    int64_t n_params = 0, n_arrays = 0, n_out = 0, devices = 0, modes = 0, thread_flags = 0;
    ML_CHECK("function_describe", mojolearn_function_describe(id, &n_params, &n_arrays, &n_out, &devices, &modes,
                                                              &thread_flags));
    int64_t *okind = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    char **oname = (char **)ml_alloc(n_out > 0 ? n_out : 1, sizeof(char *));
    int64_t *sranks = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    int64_t *sshapes = (int64_t *)ml_alloc((n_out > 0 ? n_out : 1) * MOJOLEARN_FUNCTION_RANK_MAX, sizeof(int64_t));
    int64_t *sdtypes = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    for (int64_t k = 0; k < n_out; k++) {
        /* THE TEXT BUFFER PROTOCOL (ABI 9 amended): *length is always written; a name that does not fit ML_NAME_CAP
         * is refused with nothing written, then asked again with *length + 1 bytes (one call for every name that
         * fits, the common case) */
        oname[k] = (char *)ml_alloc(ML_NAME_CAP, 1);
        int64_t dtype = 0, rank = 0, length = 0;
        int64_t rc = mojolearn_function_output(id, k, oname[k], ML_NAME_CAP, &length, &okind[k], &dtype, &rank);
        if (rc != 0 && length >= ML_NAME_CAP) {
            oname[k] = (char *)ml_alloc(length + 1, 1);
            rc = mojolearn_function_output(id, k, oname[k], length + 1, &length, &okind[k], &dtype, &rank);
        }
        if (rc != 0) ml_raise_core("function_output", rc);
    }
    ML_CHECK("function_outputs", mojolearn_function_outputs(id, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                            v.tuples, v.handles, na, akeys, aranks, ashapes, sranks,
                                                            sshapes, sdtypes));
    /* an ARRAY output of rank 0-2 whose size is known now is written by the core into its R object (R's layout,
     * converted once); every other non-scalar output is kept in the RESULT and copied out after */
    SEXP out = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_out));
    SEXP out_names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n_out));
    void **dsts = (void **)ml_alloc(n_out > 0 ? n_out : 1, sizeof(void *));
    int64_t *dranks = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    const int64_t **dshapes = (const int64_t **)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t *));
    int64_t *ddtypes = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    for (int64_t k = 0; k < n_out; k++) {
        SET_STRING_ELT(out_names, (R_xlen_t)k, Rf_mkChar(oname[k]));
        dsts[k] = NULL;
        dranks[k] = 0;
        dshapes[k] = NULL;
        ddtypes[k] = 0;
        int64_t *s = &sshapes[MOJOLEARN_FUNCTION_RANK_MAX * k];
        if (okind[k] != MOJOLEARN_OUTPUT_KIND_ARRAY || sdtypes[k] < 0 || sranks[k] > 2 || (sranks[k] > 0 && s[0] < 0)) {
            continue;
        }
        int64_t rows = sranks[k] >= 1 ? s[0] : 1, cols = sranks[k] == 2 ? s[1] : 1;
        void *dst = NULL;
        int64_t dst_dtype = 0;
        SEXP obj = ml_result(rows, cols, sdtypes[k] == MOJOLEARN_DTYPE_I32 ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64,
                             &dst_dtype, &dst);
        if (sranks[k] < 2) Rf_setAttrib(obj, R_DimSymbol, R_NilValue); /* a vector (or one number) */
        SET_VECTOR_ELT(out, (R_xlen_t)k, obj);
        UNPROTECT(1); /* obj: held by `out` */
        dsts[k] = dst;
        dranks[k] = sranks[k];
        dshapes[k] = s;
        ddtypes[k] = dst_dtype;
    }
    double *values = (double *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(double));
    int64_t result = 0;
    ML_CHECK("function_call", mojolearn_function_call(id, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                      v.tuples, v.handles, na, akeys, adata, aranks, ashapes, adtypes,
                                                      n_out,
                                                      (void *const *)dsts, dranks, dshapes, ddtypes, values, n_out,
                                                      &result));
    int64_t scalar = 0;
    for (int64_t k = 0; k < n_out; k++) {
        if (okind[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            double x = values[scalar++];
            if (sdtypes[k] >= 0) SET_VECTOR_ELT(out, (R_xlen_t)k, Rf_ScalarReal(x)); /* absent: NULL */
            continue;
        }
        if (dsts[k] != NULL || sdtypes[k] < 0 || result == 0) continue;
        /* kept in the RESULT: its rank and shape, then one copy in R's dtype and layout */
        int64_t rows = 0, cols = 0, dtype = 0, rank = 0, shape[MOJOLEARN_FUNCTION_RANK_MAX];
        int64_t rc = mojolearn_result_shape(result, oname[k], &rank, shape);
        if (rc == 0) rc = mojolearn_result_get(result, oname[k], NULL, 0, -1, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        int64_t width = cols > 0 ? cols : 1;
        SEXP obj;
        if (rank <= 2) {
            void *dst = NULL;
            int64_t dst_dtype = 0;
            obj = ml_result(rows, width, dtype == MOJOLEARN_DTYPE_I32 ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64,
                            &dst_dtype, &dst);
            if (rank < 2) Rf_setAttrib(obj, R_DimSymbol, R_NilValue);
            rc = mojolearn_result_get(result, oname[k], dst, rows * width * (int64_t)ml_elem(dst_dtype & 255),
                                      dst_dtype, &rows, &cols, &dtype);
        } else {
            /* rank above 2: the row-major flat doubles and the extents; R/model.R makes the R array (one aperm) */
            obj = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)(rows * width)));
            rc = mojolearn_result_get(result, oname[k], REAL(obj), rows * width * 8, MOJOLEARN_DTYPE_F64, &rows, &cols,
                                      &dtype);
            SEXP dims = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rank));
            for (int64_t a = 0; a < rank; a++) INTEGER(dims)[a] = (int)shape[a];
            Rf_setAttrib(obj, Rf_install("ml_row_major_dims"), dims);
            UNPROTECT(1); /* dims: held by obj */
        }
        SET_VECTOR_ELT(out, (R_xlen_t)k, obj);
        UNPROTECT(1); /* obj: held by `out` */
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    }
    (void)mojolearn_result_free(result);
    Rf_setAttrib(out, R_NamesSymbol, out_names);
    UNPROTECT(2);
    return out;
}

/* A TEST PROBE of THE TEXT BUFFER PROTOCOL (ABI 9 amended; tests/testthat/test-sizing.R; not exported): output
 * `index`'s name of function `id` asked with a buffer of `cap` bytes, as list(rc, length, name): a short buffer is
 * refused (rc != 0) with *length written and nothing in the buffer; cap = length + 1 answers the name. */
SEXP ml_text_protocol(SEXP id_, SEXP index_, SEXP cap_) {
    int64_t cap = (int64_t)Rf_asInteger(cap_);
    if (cap < 1) Rf_error("mojolearn: cap is at least 1");
    char *buf = (char *)ml_alloc(cap, 1);
    memset(buf, 0, (size_t)cap);
    int64_t length = -1, kind = 0, dtype = 0, rank = 0;
    int64_t rc = mojolearn_function_output((int64_t)Rf_asInteger(id_), (int64_t)Rf_asInteger(index_), buf, cap,
                                           &length, &kind, &dtype, &rank);
    static const char *names[] = {"rc", "length", "name"};
    SEXP out = PROTECT(ml_named_list(3, names));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal((double)rc));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal((double)length));
    SET_VECTOR_ELT(out, 2, Rf_mkString(buf));
    UNPROTECT(1);
    return out;
}

/* ---- the method of a name (the core's words) ----------------------------------------------------- */

/* c(op, fit_output, inputs, output, output_dtype, role, query) of `method` of `estimator` (query -1: none; ABI 8);
 * the core refuses an unknown one with Python's AttributeError words. */
SEXP ml_method(SEXP estimator, SEXP method) {
    int64_t op = 0, fo = 0, in = 0, out = 0, dt = 0, role = 0, query = -1;
    ML_CHECK("estimator_method", mojolearn_estimator_method(ml_string(estimator, "estimator"),
                                                            ml_string(method, "method"), 0, NULL, 0, NULL, &op, &fo,
                                                            &in, &out, &dt, &role, &query));
    SEXP v = PROTECT(Rf_allocVector(INTSXP, 7));
    INTEGER(v)[0] = (int)op;
    INTEGER(v)[1] = (int)fo;
    INTEGER(v)[2] = (int)in;
    INTEGER(v)[3] = (int)out;
    INTEGER(v)[4] = (int)dt;
    INTEGER(v)[5] = (int)role;
    INTEGER(v)[6] = (int)query;
    UNPROTECT(1);
    return v;
}

/* ---- fit and call -------------------------------------------------------------------------------- */

/* FIT the state on X (and y, weights; classes = MOJOLEARN_CLASSES_LABELS: y holds a classifier's labels, text or
 * numbers, which the core encodes; 0 otherwise). fit_output 0: returns NULL; else the operation whose output for the
 * training rows the fit also writes, SIZED BY THE CORE (ABI 9 amended, the two-call protocol: asked of this UNFITTED
 * state with op = fit_output, the call's rows, X's and y's columns; the member answers from its constructor words,
 * KMeans' n_clusters, or refuses in its words), allocated here as that R matrix (out_dtype: the method's dtype, used
 * when the member does not say) and written by the core. keywords: NULL, or the fit method's keywords as named
 * values (list(keys, kinds, numbers, integers, bits, texts, tuples): R/model.R `.ml_values`), checked by the core
 * at their stages (ABI 6). */
SEXP ml_fit(SEXP state, SEXP X, SEXP y, SEXP weights, SEXP classes, SEXP fit_output, SEXP out_dtype, SEXP keywords) {
    ml_handle *h = ml_live(state);
    int64_t rows, cols, ny, ycols, nw, y_dtype;
    ml_matrix_shape(X, &rows, &cols);
    int64_t k = (int64_t)Rf_asInteger(classes);
    int64_t op = (int64_t)Rf_asInteger(fit_output);
    int64_t od = (int64_t)Rf_asInteger(out_dtype);
    const void *yv = ml_y(y, &ny, &ycols, &y_dtype);
    const void *w = ml_weights(weights, &nw);
    ml_named kw = {0, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    if (!Rf_isNull(keywords)) {
        if (TYPEOF(keywords) != VECSXP || XLENGTH(keywords) != 7) Rf_error("mojolearn: the fit keywords are malformed");
        ml_named_of(VECTOR_ELT(keywords, 0), VECTOR_ELT(keywords, 1), VECTOR_ELT(keywords, 2), VECTOR_ELT(keywords, 3),
                    VECTOR_ELT(keywords, 4), VECTOR_ELT(keywords, 5), VECTOR_ELT(keywords, 6), &kw);
    }
    SEXP out = R_NilValue;
    void *dst = NULL;
    int64_t dst_dtype = 0;
    int64_t orows = 0, oc = 0;
    if (op != 0) {
        /* ASK (ABI 10: MOJOLEARN_SIZE_FIT_OUTPUT, a fit output sized from the settings and THIS X, fitted or not: a
           refit on wider X is never sized by the last fit), ALLOCATE, then the fit writes it */
        int64_t asked = -1;
        ML_CHECK("outputs", mojolearn_member_outputs(h->family, h->state, op, MOJOLEARN_SIZE_FIT_OUTPUT, rows, cols,
                                                     ycols, &orows, &oc, &asked));
        out = ml_result(orows, oc, asked >= 0 ? asked : od, &dst_dtype, &dst);
    }
    ML_CHECK("fit", mojolearn_member_fit(h->family, h->state, REAL(X), rows, cols, ML_R_MATRIX, yv, ny, ycols, y_dtype,
                                         w, nw, MOJOLEARN_DTYPE_F64, k, 0, op, dst, orows, oc, dst_dtype, kw.n,
                                         kw.keys, kw.kinds, kw.numbers, kw.integers, kw.texts, kw.tuples));
    if (op == 0) return R_NilValue;
    UNPROTECT(1);
    return out;
}

/* One operation over a fitted state: an out_rows x out_cols R matrix (mojolearn_member_outputs: the two-call
 * protocol, asked with this call's flags and rows) written by the core, or (SCORE) one double. y only for SCORE: the
 * labels in the form the fit took them (text: one TEXT buffer; numbers: doubles), or a regressor's targets. A
 * classifier fitted on text labels answers PREDICT with the class INDEX (int32): R/model.R maps it through classes_. */
SEXP ml_call(SEXP state, SEXP op_, SEXP X, SEXP y, SEXP query_, SEXP weights) {
    ml_handle *h = ml_live(state);
    int64_t op = (int64_t)Rf_asInteger(op_);
    /* ABI 8: the method's query (ml_method's 7th word; -1 none) travels as mojolearn_member_call's flags = query + 1 */
    int64_t query = (int64_t)Rf_asInteger(query_);
    int64_t flags = query >= 0 ? query + 1 : 0;
    int64_t rows, cols, ny = 0, ycols = 0, y_dtype = MOJOLEARN_DTYPE_F32;
    ml_matrix_shape(X, &rows, &cols);
    const void *yv = ml_y(y, &ny, &ycols, &y_dtype);
    if (op == MOJOLEARN_OP_SCORE) {
        double value = 0.0;
        /* ABI 8 (lane PASS2-WIRE): score's sample_weight (NULL: none), doubles cast once by the core */
        int64_t nw = 0;
        const void *w = ml_weights(weights, &nw);
        ML_CHECK("score", mojolearn_member_call(h->family, h->state, op, REAL(X), rows, cols, ML_R_MATRIX, yv, ny, ycols,
                                                y_dtype, w, nw, MOJOLEARN_DTYPE_F64, NULL, 0, 0, 0, flags, &value));
        return Rf_ScalarReal(value);
    }
    int64_t out_rows = 0, out_cols = 0, out_dtype = -1;
    /* ABI 9 amended (lane P3-W1B): the call's flags size a query method by its own rule (refused in words when the
       inputs do not size it), never by its base operation's width */
    ML_CHECK("outputs", mojolearn_member_outputs(h->family, h->state, op, flags, rows, cols, 0, &out_rows, &out_cols,
                                                 &out_dtype));
    if (out_dtype < 0) out_dtype = MOJOLEARN_DTYPE_F32;
    void *dst = NULL;
    int64_t dst_dtype = 0;
    SEXP out = ml_result(out_rows, out_cols, out_dtype, &dst_dtype, &dst);
    ML_CHECK("call", mojolearn_member_call(h->family, h->state, op, REAL(X), rows, cols, ML_R_MATRIX, NULL, 0, 0, 0,
                                           NULL, 0, 0, dst, out_rows, out_cols, dst_dtype, flags, NULL));
    UNPROTECT(1);
    return out;
}

/* ---- attributes by name -------------------------------------------------------------------------- */

/* A TEXT attribute (the classes_ of a fit on text labels; capi/mojolearn_core.h "SIZING BY DTYPE"): rows 1 x `bytes`
 * = every value's UTF-8 bytes and its NUL, copied as stored (dst_dtype -1) into one R_alloc'd buffer and split at the
 * NULs into a character vector (UTF-8 marked). Once per attribute read (R/model.R reads classes_ once after a fit). */
static SEXP ml_text_attribute(ml_handle *h, const char *attribute, int64_t bytes) {
    if (bytes <= 0) return Rf_allocVector(STRSXP, 0);
    char *buf = (char *)ml_alloc(bytes, 1);
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, buf, bytes, -1, &rows,
                                                        &cols, &dtype));
    if (buf[bytes - 1] != '\0') Rf_error("mojolearn: the text attribute %s does not end with a NUL", attribute);
    R_xlen_t n = 0;
    for (int64_t i = 0; i < bytes; i++) n += buf[i] == '\0';
    SEXP out = PROTECT(Rf_allocVector(STRSXP, n));
    int64_t start = 0;
    for (R_xlen_t k = 0; k < n; k++) {
        int64_t len = (int64_t)strlen(buf + start);
        SET_STRING_ELT(out, k, Rf_mkCharLenCE(buf + start, (int)len, CE_UTF8));
        start += len + 1;
    }
    UNPROTECT(1);
    return out;
}

/* A BYTE attribute (a Python bool or bool array: one byte 0 / 1 an element, copied as stored only): R's logical, a
 * nonzero byte TRUE (a change of type; the header's rule). A rank-2 one is a logical matrix: the stored bytes are
 * row-major, so element (i, j) is read from i * cols + j into R's column-major slot. Once per attribute read. */
static SEXP ml_byte_attribute(ml_handle *h, const char *attribute, int64_t rank, int64_t rows, int64_t cols) {
    int64_t n = rows * cols;
    SEXP out = PROTECT(rank == 2 ? Rf_allocMatrix(LGLSXP, (int)rows, (int)cols) : Rf_allocVector(LGLSXP, (R_xlen_t)n));
    if (n > 0) {
        unsigned char *buf = (unsigned char *)ml_alloc(n, 1);
        int64_t got = 0;
        ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, buf, n, -1, &rows,
                                                            &cols, &got));
        int *dst = LOGICAL(out);
        int64_t r = rank == 2 ? rows : n, c = rank == 2 ? cols : 1;
        for (int64_t i = 0; i < r; i++) {
            for (int64_t j = 0; j < c; j++) dst[j * r + i] = buf[i * c + j] != 0;
        }
    }
    UNPROTECT(1);
    return out;
}

/* Fitted attribute `name` (the core says where it is and refuses an unknown name), written by the core in R's
 * dtype and layout (ABI 6): a matrix (rank 2) as a column-major double matrix; an integer scalar or vector (int32 /
 * int64: n_features_in_ ...) as an R integer vector; a TEXT one (the classes_ of a fit on text labels) as a
 * character vector; a BYTE one (a bool) as a logical; every other one (float32 / float64 values, the numeric labels
 * of classes_) as a double vector. */
SEXP ml_attribute(SEXP state, SEXP name) {
    ml_handle *h = ml_live(state);
    const char *attribute = ml_string(name, "attribute");
    int64_t rank = 0, adt = 0;
    ML_CHECK("attribute", mojolearn_estimator_attribute_info(h->estimator, attribute, 0, NULL, 0, NULL, &rank, &adt));
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, NULL, 0, -1, &rows, &cols,
                                                        &dtype));
    if (rows < 0 || cols < 0 || rows > INT_MAX || cols > INT_MAX || rows * cols > (int64_t)R_XLEN_T_MAX) {
        Rf_error("mojolearn: attribute %s is %lld x %lld", attribute, (long long)rows, (long long)cols);
    }
    if (dtype == MOJOLEARN_DTYPE_TEXT) return ml_text_attribute(h, attribute, rows * cols);
    if (dtype == MOJOLEARN_DTYPE_U8) return ml_byte_attribute(h, attribute, rank, rows, cols);
    int whole = dtype == MOJOLEARN_DTYPE_I64 || dtype == MOJOLEARN_DTYPE_I32;
    SEXP out;
    void *dst;
    int64_t want, bytes;
    if (rank == 2) {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        dst = (void *)REAL(out);
        want = ML_R_MATRIX;
        bytes = rows * cols * 8;
    } else if (whole) {
        out = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)(rows * cols)));
        dst = (void *)INTEGER(out);
        want = MOJOLEARN_DTYPE_I32;
        bytes = rows * cols * 4;
    } else {
        out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)(rows * cols)));
        dst = (void *)REAL(out);
        want = MOJOLEARN_DTYPE_F64;
        bytes = rows * cols * 8;
    }
    if (rows * cols > 0) {
        ML_CHECK("attribute", mojolearn_estimator_attribute(h->estimator, h->state, attribute, dst, bytes, want, &rows,
                                                            &cols, &dtype));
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
    SEXP ptr = ml_new(estimator, keys, kinds, numbers, integers, bits, texts, tuples, R_NilValue);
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

/* The labels a saved classifier was fitted on (its classes_, read by R/model.R mojolearn_save_state), given back to
 * the restored state (mojolearn_member_labels_restore): numeric labels as R's doubles (no copy), text labels packed
 * once as TEXT (ml_text; ABI 9 amended), in the core's classes_ order as they were read. */
SEXP ml_labels_restore(SEXP state, SEXP labels) {
    ml_handle *h = ml_live(state);
    if ((TYPEOF(labels) != REALSXP && TYPEOF(labels) != STRSXP) || XLENGTH(labels) < 1) {
        Rf_error("mojolearn: the saved labels are a double or character vector");
    }
    if (TYPEOF(labels) == STRSXP) {
        int64_t count = 0;
        const void *text = ml_text(labels, "the saved classes", &count);
        ML_CHECK("labels_restore", mojolearn_member_labels_restore(h->family, h->state, text, count,
                                                                   MOJOLEARN_DTYPE_TEXT));
        return R_NilValue;
    }
    ML_CHECK("labels_restore", mojolearn_member_labels_restore(h->family, h->state, (const void *)REAL(labels),
                                                               (int64_t)XLENGTH(labels), MOJOLEARN_DTYPE_F64));
    return R_NilValue;
}

/* ---- the column and the fitted digest (ABI 7, lane CAPI-DEVICES) ----------------------------------- */

/* The loaded library's column: list(device = "cpu" | "gpu", vendor = "cpu" | "metal" | "cuda" | "hip",
 * numeric_mode = "identical" | "fast") (mojolearn_core_column). The package runs every model there: the library it
 * was installed against (MOJOLEARN_LIB_NAME, r/mojolearn/configure). */
SEXP ml_column(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    ML_CHECK("core_column", mojolearn_core_column(&device, &vendor, &mode));
    static const char *vendors[] = {"cpu", "metal", "cuda", "hip"};
    static const char *names[] = {"device", "vendor", "numeric_mode"};
    SEXP out = PROTECT(ml_named_list(3, names));
    SET_VECTOR_ELT(out, 0, Rf_mkString(device == MOJOLEARN_DEVICE_GPU ? "gpu" : "cpu"));
    SET_VECTOR_ELT(out, 1, Rf_mkString(vendor >= 0 && vendor <= 3 ? vendors[vendor] : "unknown"));
    SET_VECTOR_ELT(out, 2, Rf_mkString(mode == MOJOLEARN_MODE_IDENTICAL ? "identical" : "fast"));
    UNPROTECT(1);
    return out;
}

/* The fitted model's identity digest (mojolearn_member_digest): 64 lowercase hex digits, one string. */
SEXP ml_digest(SEXP state) {
    ml_handle *h = ml_live(state);
    char text[80];
    int64_t length = 0;
    ML_CHECK("member_digest", mojolearn_member_digest(h->family, h->state, text, (int64_t)sizeof text, &length));
    return Rf_mkString(text);
}

/* ABI 10 (lane M-DIGEST): the digest of how the model was trained (mojolearn_member_training_digest): 64 lowercase
 * hex digits over its training records, one string. */
SEXP ml_training_digest(SEXP state) {
    ml_handle *h = ml_live(state);
    char text[80];
    int64_t length = 0;
    ML_CHECK("member_training_digest", mojolearn_member_training_digest(h->family, h->state, text,
                                                                        (int64_t)sizeof text, &length));
    return Rf_mkString(text);
}

/* ABI 10 (lane P3-F9): what the model runs on (mojolearn_member_used): list(numeric_mode = "identical" | "fast",
 * vendor = "cpu" | "metal" | "cuda" | "hip"), Python's numeric_mode_used() / vendor_used(). */
SEXP ml_used(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t vendor = -1, mode = -1;
    ML_CHECK("member_used", mojolearn_member_used(h->family, h->state, NULL, &vendor, &mode));
    static const char *vendors[] = {"cpu", "metal", "cuda", "hip"};
    static const char *names[] = {"numeric_mode", "vendor"};
    SEXP out = PROTECT(ml_named_list(2, names));
    SET_VECTOR_ELT(out, 0, Rf_mkString(mode == MOJOLEARN_MODE_IDENTICAL ? "identical" : "fast"));
    SET_VECTOR_ELT(out, 1, Rf_mkString(vendor >= 0 && vendor <= 3 ? vendors[vendor] : "unknown"));
    UNPROTECT(1);
    return out;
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

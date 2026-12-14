/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_glue.c: THE R ADAPTER'S GENERIC .Call GLUE over the core's flat C API (mojolearn_core.h ABI 10, lane A3-R:
 * the training digest, what a state runs on, model files as bytes, clone, set_params on a fitted state, get_param's
 * elements, a setting-shaped attribute's run-time shape, list attributes, handle-valued attributes as new states, a
 * method's keywords, several outputs and RESULT outputs (mojolearn_member_call_named), methods without X, rank-3 X,
 * sparse X from the Matrix package (mojolearn_sparse, no copy), the INTEGERS and TEXTS value kinds, TEXT and int64
 * arrays and TEXT result fields of the functions; ABI 9: nested estimators as state handles, a search's grid, a fit's
 * warnings as text, the public functions with ranks and RESULT handles, lane P3-W1; ABI 8: array and dict values, a
 * method's query as mojolearn_member_call's flags; written against ABI 7, libmojolearn_core). Nothing here names an estimator, a parameter, a default, a choice, a word position or an
 * attribute's storage: the estimators are made BY NAME from named values (mojolearn_estimator_new_named, the
 * core's defaults, checks and refusal texts and stages), fitted and called by operation (lane behind-c-b, E1: every
 * fit and call ONE mojolearn_member_call_named), and their attributes read BY NAME (mojolearn_estimator_attribute). The R wrappers that call these entry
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
 * THREADS (capi/mojolearn_core.h "THREADS", ABI 10): R calls this glue from its main thread only, one .Call at a time,
 * so every rule the header leaves to the caller holds by construction: one state is used by one thread. The
 * PROCESS-WIDE LOCK is the core's (core/process_lock.mojo): the core takes it itself for every call that names a state
 * of a kind without MOJOLEARN_GIL_FREE, every function call, every load, a meta-estimator's construction and the
 * verify. mojolearn_model_save's sizing and copy calls are made back to back inside one .Call (ml_model_save), the one
 * operation of the state the header asks for. The glue holds no lock and starts no thread; mojolearn_function_describe's
 * *flags are read and not needed. The error text is read on the thread whose call refused (ml_raise_core, at once).
 */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <R.h>
#include <Rinternals.h>

#include "mojolearn_core.h"

/* ABI 13 (wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md A3.3): the BYTES value kind (a list of byte strings that may
 * hold NUL), until the header in use declares it */
#ifndef MOJOLEARN_VALUE_BYTES
#define MOJOLEARN_VALUE_BYTES 15
#endif

#define ML_NAME_CAP 128

/* Plain checked destinations are keyed by op, flags and the admitted input shape. At most ML_FORM_SLOTS per model. */
#define ML_FORM_SLOTS 8
typedef struct {
    int64_t op, flags, rank, extents[8];
    uint64_t own, gen; /* (audit predict-cache: the model's own count and g_ml_form_gen it was asked at) */
    int64_t form[MOJOLEARN_X_FORM_WORDS];
} ml_kept_form;

typedef struct {
    int64_t family;
    int64_t state;
    char estimator[ML_NAME_CAP];
    /* lane predict-cache: its plain calls' presented forms (ml_formed); a new handle (made, adopted, cloned, loaded)
       keeps none. R calls this glue from one thread, one .Call at a time: no lock */
    int n_forms, next_form;
    ml_kept_form forms[ML_FORM_SLOTS];
    /* audit predict-cache: its OWN count of calls that may change its state (a fit, a partial step, any other op, any
       call with a query word, set_params, set_attribute) */
    uint64_t form_own;
} ml_handle;

/* AUDIT predict-cache, THE RULE: a kept form is used while BOTH counts are the ones it was asked at: its model's own
 * (ml_handle.form_own) and this process-wide one, bumped only by a function call (which may fit the models it is
 * given). Nothing else reaches a state through another model: a meta-estimator CLONES the nested models it is given
 * when it is made (capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new
 * states. (Was one process-wide count bumped by every fit of any model. Defined here, before its first use in
 * ml_function_call_body: the lane defined it after that use.) */
static uint64_t g_ml_form_gen = 0;
static void ml_state_may_change(void) { g_ml_form_gen++; }

/* ---- errors ------------------------------------------------------------------------------------ */

/* A RESULT HELD WHILE R ALLOCATES (lane adopt-r-matlab; audit r8-jrlo: `ml_result_list` lost the result handle when an
 * R allocation failed, Rf_allocVector / R_alloc longjmp past the C that would free it). THE PATTERN THIS GLUE USES FOR
 * EVERY HANDLE IT HOLDS (ml_adopt): the handle sits in an external pointer with a C finalizer (R_RegisterCFinalizerEx,
 * onexit TRUE), PROTECTed while the RESULT is read, so a longjmp from any allocation leaves it to the finalizer and the
 * normal path frees it at once (ml_result_release). The address is a malloc'd cell holding the handle; `g_ml_held` is
 * the cell of the RESULT being read (R calls this glue from one thread, one .Call at a time), so a refusal path that
 * frees the result itself (ml_result_drop, ml_raise_core_freeing) zeroes the cell first and the finalizer never frees
 * it twice. Once per RESULT read: one small R object, no core call. */
static int64_t *g_ml_held = NULL;

static void ml_held_finalize(SEXP ptr) {
    int64_t *cell = (int64_t *)R_ExternalPtrAddr(ptr);
    if (cell == NULL) return;
    R_ClearExternalPtr(ptr);
    if (*cell != 0) (void)mojolearn_result_free(*cell);  /* (a finalizer never raises: the code is not read) */
    if (g_ml_held == cell) g_ml_held = NULL;
    free(cell);
}

/* `result` held by a new guard, returned PROTECTed (the caller UNPROTECTs one slot after ml_result_release). */
static SEXP ml_result_hold(int64_t result) {
    SEXP ptr = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, ml_held_finalize, TRUE);
    int64_t *cell = (int64_t *)malloc(sizeof(int64_t));
    if (cell == NULL) {
        (void)mojolearn_result_free(result);
        Rf_error("mojolearn: out of memory for a result guard");
    }
    *cell = result;
    R_SetExternalPtrAddr(ptr, cell);
    g_ml_held = cell;
    return ptr;
}

/* The held result freed now (the normal path), the guard left empty for its finalizer. */
static void ml_result_release(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP) return;  /* (R_NilValue: no result was held) */
    int64_t *cell = (int64_t *)R_ExternalPtrAddr(ptr);
    if (cell == NULL) return;
    if (*cell != 0) (void)mojolearn_result_free(*cell);
    *cell = 0;
    if (g_ml_held == cell) g_ml_held = NULL;
}

/* `result` freed by a refusal path, its guard (if it is the one held) emptied first. */
static void ml_result_drop(int64_t result) {
    if (result == 0) return;
    if (g_ml_held != NULL && *g_ml_held == result) *g_ml_held = 0;
    (void)mojolearn_result_free(result);
}

static SEXP ml_result_list(int64_t result, int how); /* below, with the RESULT fields */

/* A refusal of the core raised as R's condition of its class. `result`: a RESULT handle held when it was met (0: none).
 * Lane adopt-r-matlab (core-forms B8 / B8b): the refusal's PARTS are the core's (mojolearn_core_last_error_result, read
 * FIRST, the header's THREADS: before this thread's next call that may refuse): "kind" (the class word), "message"
 * (the text before its field lines), "text", one field per "@<name>" line and "problems" (TUPLEs name, op, why), read
 * by the one RESULT reader (ml_result_list, the error RESULT held by its guard) and freed; then `result` is freed and
 * R/model.R `.ml_raise` raises them as the condition (class kind, "mojolearn_error"; its fields; e$problems). Nothing
 * here or in R parses the text (deleted: R/frames.R `.ml_condition`'s parse). A refusal met while reading the error
 * RESULT itself (`g_ml_raising`) raises the plain text, as before. */
static int g_ml_raising = 0;
static void ml_raise_core_freeing(const char *what, int64_t rc, int64_t result) {
    int64_t err = 0;
    int64_t erc = g_ml_raising ? 1 : mojolearn_core_last_error_result(&err);
    if (erc != 0 || err == 0) {
        /* (no parts: the plain text, length first; lane thin9-g2's one reader) */
        int64_t len = mojolearn_core_last_error(NULL, 0);
        char *text = len > 0 ? (char *)R_alloc((size_t)len + 1, 1) : NULL;
        if (text != NULL) {
            text[0] = '\0';
            (void)mojolearn_core_last_error(text, len + 1);
        }
        ml_result_drop(result);
        if (err != 0) (void)mojolearn_result_free(err);
        g_ml_raising = 0;
        if (text == NULL) Rf_error("mojolearn core: %s failed (code %lld) with no error text", what, (long long)rc);
        Rf_error("%s", text);
    }
    ml_result_drop(result);
    g_ml_raising = 1;
    SEXP held = ml_result_hold(err);
    SEXP parts = PROTECT(ml_result_list(err, 0));
    ml_result_release(held);
    g_ml_raising = 0;
    SEXP ns = PROTECT(R_FindNamespace(Rf_mkString("mojolearn")));
    SEXP raise = PROTECT(Rf_findFun(Rf_install(".ml_raise"), ns));
    SEXP call = PROTECT(Rf_lang2(raise, parts));
    Rf_eval(call, ns);  /* never returns: `.ml_raise` stops */
    UNPROTECT(5);
    Rf_error("mojolearn core: %s failed (code %lld)", what, (long long)rc);
}

static void ml_raise_core(const char *what, int64_t rc) { ml_raise_core_freeing(what, rc, 0); }

#define ML_CHECK(what, call)                         \
    do {                                             \
        int64_t ml_rc_ = (call);                     \
        if (ml_rc_ != 0) ml_raise_core(what, ml_rc_); \
    } while (0)

/* THE TEXT BUFFER PROTOCOL ("length, then bytes"), written ONCE (lane thin9-g2, py-thin's one reader: it replaces the
 * hand copies in the notices, a function's output names, a state's class, a RESULT's field names, get_param and
 * model_format). `call` is the entry's call written with the buffer ML_TB and its capacity ML_TC. It is made with
 * `first` bytes (0: a NULL buffer, which asks the length), and once more at *length + 1 bytes when the text did not
 * fit (`first` 0: the sizing call succeeded; else *length >= `first`). The text (R_alloc'd: freed at the .Call's end)
 * is left in `text`, the entry's return in `rc`, for the caller's own refusal path. */
#define ML_TEXT_READ(rc, text, length, first, call)                                    \
    do {                                                                               \
        int64_t ML_TC = (first);                                                       \
        char *ML_TB = ML_TC > 0 ? (char *)ml_alloc(ML_TC, 1) : NULL;                   \
        (rc) = (call);                                                                 \
        if (ML_TC == 0 ? (rc) == 0 : (length) >= ML_TC) {                              \
            ML_TC = (length) + 1;                                                      \
            ML_TB = (char *)ml_alloc(ML_TC, 1);                                        \
            (rc) = (call);                                                             \
        }                                                                              \
        (text) = ML_TB;                                                                \
    } while (0)

/* adapters3 (wire6 W6-2, THE PER-CALL NOTICE CHANNEL): a member call made with MOJOLEARN_CALL_NOTICES that answers
 * MOJOLEARN_NOTICED succeeded (its outputs written) and left warnings on the state: `g_ml_noticed` records it and the
 * entry marks its answer with the attribute "ml_noticed" (`ml_mark_noticed`, before its last UNPROTECT), so R/model.R
 * `.ml_noticed` raises them with their Python classes (`.ml_warn_notices`). No C call and no allocation when the call
 * left none. */
static int g_ml_noticed = 0;
/* (Deleted, lane predict-cache: ML_CHECK_N, the raising check of a call made with MOJOLEARN_CALL_NOTICES; its one
   user, ml_member_call, is ml_member_call_rc's answer and one raise, so a kept form's call can be retried) */

/* The answer `out` (protected by the caller) marked "ml_noticed" when the call left warnings; the flag cleared. */
static void ml_mark_noticed(SEXP out) {
    if (!g_ml_noticed) return;
    g_ml_noticed = 0;
    if (out != R_NilValue) Rf_setAttrib(out, Rf_install("ml_noticed"), Rf_ScalarLogical(1));
}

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

/* lane w64-r-int-arrays (box job cpc1-0006, py110 / py111 / p3svm_tanimoto_case_width call 0/1 "fit refused: X must be
 * a double, integer or logical matrix"): a RAW matrix (R's bytes: packed fingerprint rows, Python's uint8 X) passes
 * here as `ml_x` already describes it (MOJOLEARN_DTYPE_U8 by pointer, lane w54-r); the vector and rank-3+ branches of
 * `ml_x` took it, this matrix branch refused it before the core saw it. The core takes or refuses it in its words. */
static void ml_matrix_shape(SEXP X, int64_t *rows, int64_t *cols) {
    if (TYPEOF(X) != REALSXP && TYPEOF(X) != INTSXP && TYPEOF(X) != LGLSXP && TYPEOF(X) != RAWSXP &&
        TYPEOF(X) != CPLXSXP) {
        Rf_error("X must be a double, integer, logical, complex or raw matrix");
    }
    SEXP dim = Rf_getAttrib(X, R_DimSymbol);
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) Rf_error("X must be a matrix");
    *rows = INTEGER(dim)[0];
    *cols = INTEGER(dim)[1];
}

static const char *ml_class0(SEXP x) {
    SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
    return (TYPEOF(cls) == STRSXP && XLENGTH(cls) >= 1) ? CHAR(STRING_ELT(cls, 0)) : "";
}

static SEXP ml_slot(SEXP x, const char *name, int type) {
    SEXP v = R_do_slot(x, Rf_install(name));
    if (TYPEOF(v) != type) Rf_error("mojolearn: the sparse matrix's slot %s is not of the Matrix package's type", name);
    return v;
}

/* A SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`): a matrix of the Matrix package, read
 * IN PLACE from its slots (no copy): dgCMatrix / ngCMatrix as CSC (i = row indices, p = column pointers), dgRMatrix /
 * ngRMatrix as CSR (j = column indices, p = row pointers), dgTMatrix / ngTMatrix as COO (j = columns, i = rows). The
 * slots count from 0 (no MOJOLEARN_SPARSE_ONE_BASED). The C and R forms carry MOJOLEARN_SPARSE_CANONICAL: the Matrix
 * package's validity method refuses a CsparseMatrix / RsparseMatrix whose minor indices are not strictly increasing
 * within each column / row (Matrix's Csparse_validate / Rsparse_validate), so the promise is the package's; a
 * TsparseMatrix may repeat an entry (its duplicates are summed) and is passed without it. A pattern matrix (ng*) has no
 * x slot: data NULL, every stored value 1. `sp` is the caller's (on its stack): the descriptor lives for the call. The
 * core takes it where the method's X may be sparse (MOJOLEARN_INPUT_SPARSE) and refuses it in words elsewhere.
 * ABI 15 (MOJOLEARN_SPARSE_COUNTED): the descriptor carries the lent slots' lengths in three words after the twelve
 * (`ml_sparse_counted`: pointers, indices, data; 0 for a pattern matrix's absent x), so the core refuses a slot shorter
 * than the shape and nnz say before reading it. */
typedef struct {
    mojolearn_sparse s;      /* the twelve words */
    int64_t pointer_count;   /* MOJOLEARN_SPARSE_COUNTED: the element counts of pointers, indices and data */
    int64_t index_count;
    int64_t data_count;
} ml_sparse_counted;

static const void *ml_sparse(SEXP X, ml_sparse_counted *spc, int64_t *rows, int64_t *cols, int64_t *dtype) {
    mojolearn_sparse *sp = &spc->s;
    const char *name = ml_class0(X);
    int64_t layout = 0;
    if (!strcmp(name, "dgCMatrix") || !strcmp(name, "ngCMatrix")) {
        layout = MOJOLEARN_SPARSE_CSC;
    } else if (!strcmp(name, "dgRMatrix") || !strcmp(name, "ngRMatrix")) {
        layout = MOJOLEARN_SPARSE_CSR;
    } else if (!strcmp(name, "dgTMatrix") || !strcmp(name, "ngTMatrix")) {
        layout = MOJOLEARN_SPARSE_COO;
    } else {
        Rf_error("X of class %s: give a numeric matrix, a data frame of numeric columns, or a Matrix package "
                 "dgCMatrix / dgRMatrix / dgTMatrix (or its pattern form ngCMatrix / ngRMatrix / ngTMatrix)", name);
    }
    SEXP dim = ml_slot(X, "Dim", INTSXP);
    if (XLENGTH(dim) != 2) Rf_error("mojolearn: the sparse matrix's Dim slot is not two numbers");
    memset(spc, 0, sizeof *spc);
    sp->layout = layout;
    sp->rows = INTEGER(dim)[0];
    sp->cols = INTEGER(dim)[1];
    sp->index_dtype = MOJOLEARN_DTYPE_I32;
    sp->pointer_dtype = MOJOLEARN_DTYPE_I32;
    sp->data_dtype = MOJOLEARN_DTYPE_F64;
    if (layout == MOJOLEARN_SPARSE_COO) {
        SEXP i = ml_slot(X, "i", INTSXP), j = ml_slot(X, "j", INTSXP);
        sp->nnz = (int64_t)XLENGTH(i);
        sp->indices = (const void *)INTEGER(j);
        sp->pointers = (const void *)INTEGER(i);
        spc->pointer_count = (int64_t)XLENGTH(i);
        spc->index_count = (int64_t)XLENGTH(j);
    } else {
        SEXP minor = ml_slot(X, layout == MOJOLEARN_SPARSE_CSC ? "i" : "j", INTSXP);
        SEXP p = ml_slot(X, "p", INTSXP);
        int64_t majors = layout == MOJOLEARN_SPARSE_CSC ? sp->cols : sp->rows;
        if (XLENGTH(p) != majors + 1) Rf_error("mojolearn: the sparse matrix's p slot does not hold %lld pointers",
                                              (long long)(majors + 1));
        sp->nnz = (int64_t)INTEGER(p)[majors];
        sp->indices = (const void *)INTEGER(minor);
        sp->pointers = (const void *)INTEGER(p);
        sp->flags = MOJOLEARN_SPARSE_CANONICAL;
        spc->pointer_count = (int64_t)XLENGTH(p);
        spc->index_count = (int64_t)XLENGTH(minor);
    }
    sp->flags |= MOJOLEARN_SPARSE_COUNTED;
    /* ABI 14 (lane core-admission row 34; lane adapters2): a matrix R tagged "mojolearn_densify" (R/single_cell.R: an
     * assay, at most that many values) is made dense BY THE CORE for a method that takes dense X only
     * (MOJOLEARN_SPARSE_DENSIFY, the limit in the descriptor's last word); R makes no dense copy */
    SEXP densify = Rf_getAttrib(X, Rf_install("mojolearn_densify"));
    if (TYPEOF(densify) == REALSXP && XLENGTH(densify) == 1) {
        sp->flags |= MOJOLEARN_SPARSE_DENSIFY;
        sp->reserved = (int64_t)REAL(densify)[0];
    }
    if (name[0] == 'd') {
        SEXP x = ml_slot(X, "x", REALSXP);
        if (XLENGTH(x) != sp->nnz) Rf_error("mojolearn: the sparse matrix's x slot does not hold its stored entries");
        sp->data = (const void *)REAL(x);
        spc->data_count = (int64_t)XLENGTH(x);
    }
    *rows = sp->rows;
    *cols = sp->cols;
    *dtype = MOJOLEARN_LAYOUT_SPARSE;
    return (const void *)spc;
}

/* (lane behind-c-b, E2: `ml_step_width`, the sizing ask's per-step width of a rank-3 X, deleted: mojolearn_member_call_form
 * reads X's descriptor as the call does) */

static void *ml_alloc(int64_t count, size_t elem);  /* below */

/* ---- THE TABLE X (lane forms-c, ABI 15; capi/mojolearn_core.h "A TABLE X", plan TABLE_FORM "r") ----------------------
 * A data frame with a character or factor column (R/model.R `.ml_table` marks it "mojolearn_table") is ONE borrowed
 * mojolearn_table of one piece per column, passed where x goes with MOJOLEARN_X_TABLE:
 *   - a double column: a NUMBERS piece, a rank-1 strided descriptor of R's own doubles (no copy);
 *   - an integer or logical column: a NUMBERS piece of R's own int32 (no copy) with MOJOLEARN_STRIDED_INT_NA (lane
 *     old-python-core r3 NA): the core reads NA_integer_ / NA as NaN (R/model.R made a double copy before);
 *   - a factor: a CODES piece, its integer codes by pointer (from 1, NA_integer_ missing: MOJOLEARN_COLUMN_ONE_BASED;
 *     no code shifted here) and its levels as its one category piece (CELLS);
 *   - a character column: a CELLS piece laid out ONCE (`ml_cells_piece`): a uint8 tag per row (CELL_TEXT, or CELL_NONE
 *     for NA_character_), an int64 word per row (0), the values' UTF-8 bytes back to back (translateCharUTF8; a
 *     "bytes"-encoded string as its bytes) and rows + 1 offsets.
 * Nothing is encoded, sorted, hashed or parsed: the core keys the categories (GradientBoosting's cat_features) and
 * refuses in words what it cannot read. Every piece, descriptor and laid-out cell is R_alloc'd for this .Call and the
 * columns are the data frame's, an argument of the .Call: all alive until the C call returns (the core copies what a
 * fitted model keeps). Reached only for a table (one TYPEOF test in `ml_x`). */

/* THE ONE DESCRIBER of R memory (lane thin8-g2, item 3: X of rank 1, 2 (int32) and 3 .. 8, a table's number pieces, a
 * date-time array and an ARRAY / INTEGERS matrix value were each laid out by their own copy of these lines): ONE
 * mojolearn_strided over `data`, `rank` (<= 8) `extents` in the caller's axis order, `item`-byte elements, byte strides
 * column-major (R's own order: axis 0 fastest) when `colmajor`, else C order (the last axis fastest); `flags` its
 * flags word (MOJOLEARN_STRIDED_INT_NA for R's int32). R_alloc'd for this .Call. Small-loop over the axes only. */
static mojolearn_strided *ml_strided(const void *data, int64_t dtype, int64_t flags, int64_t rank,
                                     const int64_t *extents, int64_t item, int colmajor) {
    mojolearn_strided *d = (mojolearn_strided *)ml_alloc(1, sizeof(mojolearn_strided));
    memset(d, 0, sizeof(mojolearn_strided));
    d->data = data;
    d->dtype = dtype;
    d->flags = flags;
    d->rank = rank;
    int64_t *ext = &d->extent0, *str = &d->stride0;  /* words 6 .. 13 and 14 .. 21, axis 0 first */
    int64_t step = item;
    for (int64_t k = 0; k < rank && k < 8; k++) {  /* small-loop(the array's axes) */
        int64_t ax = colmajor ? k : rank - 1 - k;
        ext[ax] = extents[ax];
        str[ax] = step;
        step *= extents[ax] > 0 ? extents[ax] : 1;
    }
    return d;
}

/* A rank-1 strided descriptor of `n` elements of `dtype`, `item` bytes apart (R_alloc'd) */
static const mojolearn_strided *ml_strided1(const void *data, int64_t dtype, int64_t n, int64_t item) {
    return ml_strided(data, dtype, 0, 1, &n, item, 1);
}

/* R's int32 elements (an integer or logical vector / array): MOJOLEARN_DTYPE_I32 with MOJOLEARN_STRIDED_INT_NA, so
 * the core reads NA_integer_ and a logical NA (both INT_MIN) as NaN when it converts them once (lane old-python-core
 * r3 NA; no copy here) */
static const mojolearn_strided *ml_strided1_na(const int *data, int64_t n) {
    return ml_strided((const void *)data, MOJOLEARN_DTYPE_I32, MOJOLEARN_STRIDED_INT_NA, 1, &n, (int64_t)sizeof(int), 1);
}

/* One CELLS piece of R's character vector `s`: one pass for the lengths (each value read in UTF-8 once), one copy */
static void ml_cells_piece(SEXP s, int64_t feature, mojolearn_column *pc) {
    R_xlen_t n = XLENGTH(s);
    int64_t m = n > 0 ? (int64_t)n : 1;
    uint8_t *tags = (uint8_t *)ml_alloc(m, 1);
    int64_t *words = (int64_t *)ml_alloc(m, sizeof(int64_t));
    int64_t *offsets = (int64_t *)ml_alloc((int64_t)n + 1, sizeof(int64_t));
    const char **at = (const char **)ml_alloc(m, sizeof(char *));
    memset(words, 0, (size_t)m * sizeof(int64_t));
    offsets[0] = 0;
    for (R_xlen_t i = 0; i < n; i++) {  /* serial by nature: one R string per cell */
        SEXP e = STRING_ELT(s, i);
        int64_t len = 0;
        if (e == NA_STRING) {
            tags[i] = MOJOLEARN_CELL_NONE;
            at[i] = NULL;
        } else {
            at[i] = Rf_getCharCE(e) == CE_BYTES ? CHAR(e) : translateCharUTF8(e);
            tags[i] = MOJOLEARN_CELL_TEXT;
            len = (int64_t)strlen(at[i]);
        }
        offsets[i + 1] = offsets[i] + len;
    }
    int64_t bytes = offsets[n];
    char *text = (char *)ml_alloc(bytes > 0 ? bytes : 1, 1);
    for (R_xlen_t i = 0; i < n; i++) {
        if (at[i] != NULL) memcpy(text + offsets[i], at[i], (size_t)(offsets[i + 1] - offsets[i]));
    }
    memset(pc, 0, sizeof *pc);
    pc->kind = MOJOLEARN_COLUMN_CELLS;
    pc->feature = feature;
    pc->rows = (int64_t)n;
    pc->data = tags;
    pc->aux = words;
    pc->text = text;
    pc->offsets = offsets;
}

/* lane interchange: whether `col` is a nanoarrow_array (an external pointer to a struct ArrowArray whose tag is a
 * nanoarrow_schema external pointer to its struct ArrowSchema): the Arrow C data interface as R's nanoarrow and arrow
 * packages hand it over (nanoarrow::as_nanoarrow_array). */
static int ml_is_arrow(SEXP col) {
    return TYPEOF(col) == EXTPTRSXP && Rf_inherits(col, "nanoarrow_array") &&
           TYPEOF(R_ExternalPtrTag(col)) == EXTPTRSXP && R_ExternalPtrAddr(col) != NULL &&
           R_ExternalPtrAddr(R_ExternalPtrTag(col)) != NULL;
}

/* A column's rows: a nanoarrow_array's length word (the ArrowArray's first int64), else R's length */
static int64_t ml_arrow_rows(SEXP col) {
    if (ml_is_arrow(col)) return *(const int64_t *)R_ExternalPtrAddr(col);
    return (int64_t)XLENGTH(col);
}

/* The table X of a "mojolearn_table" data frame (above): *rows its rows, *cols its columns, *dtype MOJOLEARN_X_TABLE */
static const void *ml_table(SEXP X, int64_t *rows, int64_t *cols, int64_t *dtype) {
    if (!Rf_inherits(X, "mojolearn_table")) {
        Rf_error("mojolearn: X is a list; give a matrix or a data frame (R/model.R marks a table)");
    }
    R_xlen_t p = XLENGTH(X);
    int64_t n = p > 0 ? ml_arrow_rows(VECTOR_ELT(X, 0)) : 0;
    mojolearn_column *pieces = (mojolearn_column *)ml_alloc(p > 0 ? (int64_t)p : 1, sizeof(mojolearn_column));
    for (R_xlen_t j = 0; j < p; j++) {  /* driver-loop: over the table's columns */
        SEXP col = VECTOR_ELT(X, j);
        mojolearn_column *pc = &pieces[j];
        if (ml_is_arrow(col)) {
            /* lane interchange: a nanoarrow_array column (the Arrow C data interface: its external pointer holds the
             * struct ArrowArray *, its tag the nanoarrow_schema's struct ArrowSchema *), passed through as one ARROW
             * piece; the core reads it (numbers in place where it can, a fixed-size list as a matrix, strings and
             * dictionaries as categories). The array is the caller's R object, alive for the .Call. */
            memset(pc, 0, sizeof *pc);
            pc->kind = MOJOLEARN_COLUMN_ARROW;
            pc->feature = (int64_t)j;
            pc->rows = ml_arrow_rows(col);
            pc->data = R_ExternalPtrAddr(col);
            pc->aux = R_ExternalPtrAddr(R_ExternalPtrTag(col));
        } else if (Rf_isFactor(col)) {
            mojolearn_column *cat = (mojolearn_column *)ml_alloc(1, sizeof(mojolearn_column));
            ml_cells_piece(Rf_getAttrib(col, R_LevelsSymbol), (int64_t)j, cat);
            memset(pc, 0, sizeof *pc);
            pc->kind = MOJOLEARN_COLUMN_CODES;
            pc->feature = (int64_t)j;
            pc->rows = (int64_t)XLENGTH(col);
            pc->flags = MOJOLEARN_COLUMN_ONE_BASED;
            pc->data = ml_strided1((const void *)INTEGER(col), MOJOLEARN_DTYPE_I32, (int64_t)XLENGTH(col),
                                   (int64_t)sizeof(int));
            pc->aux = cat;
            pc->count = 1;
        } else if (TYPEOF(col) == STRSXP) {
            ml_cells_piece(col, (int64_t)j, pc);
        } else if (TYPEOF(col) == REALSXP) {
            memset(pc, 0, sizeof *pc);
            pc->kind = MOJOLEARN_COLUMN_NUMBERS;
            pc->feature = (int64_t)j;
            pc->rows = (int64_t)XLENGTH(col);
            pc->data = ml_strided1((const void *)REAL(col), MOJOLEARN_DTYPE_F64, (int64_t)XLENGTH(col),
                                   (int64_t)sizeof(double));
        } else if (TYPEOF(col) == INTSXP || TYPEOF(col) == LGLSXP) {
            /* R's int32 as it is (a logical's TRUE / FALSE are 1 / 0); NA read as NaN by the core */
            memset(pc, 0, sizeof *pc);
            pc->kind = MOJOLEARN_COLUMN_NUMBERS;
            pc->feature = (int64_t)j;
            pc->rows = (int64_t)XLENGTH(col);
            pc->data = ml_strided1_na(TYPEOF(col) == LGLSXP ? LOGICAL(col) : INTEGER(col), (int64_t)XLENGTH(col));
        } else {
            Rf_error("mojolearn: table column %lld is not double, integer, logical, character or a factor",
                     (long long)j + 1);
        }
    }
    mojolearn_table *t = (mojolearn_table *)ml_alloc(1, sizeof(mojolearn_table));
    memset(t, 0, sizeof *t);
    t->rows = n;
    t->cols = (int64_t)p;
    t->n_pieces = (int64_t)p;
    t->pieces = pieces;
    *rows = n;
    *cols = (int64_t)p;
    *dtype = MOJOLEARN_X_TABLE;
    return (const void *)t;
}

/* X as the core takes it, with no copy: R's column-major double matrix (the core casts it once), a sparse matrix of
 * the Matrix package (ml_sparse), a table (ml_table: a data frame with a character or factor column), or none (NULL:
 * a method without X, rows 0). */
static const void *ml_x(SEXP X, ml_sparse_counted *sp, int64_t *rows, int64_t *cols, int64_t *dtype) {
    *rows = 0;
    *cols = 0;
    *dtype = MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    if (Rf_isNull(X)) return NULL;
    if (TYPEOF(X) == VECSXP) return ml_table(X, rows, cols, dtype);
    if (Rf_isS4(X)) return ml_sparse(X, sp, rows, cols, dtype);
    SEXP dim = Rf_getAttrib(X, R_DimSymbol);
    /* THE ELEMENTS, AS R HOLDS THEM (one choice for every rank below): R's doubles (F64); an integer or logical X, R's
     * own int32 with MOJOLEARN_STRIDED_INT_NA (lane old-python-core r3 NA: the core reads NA as NaN and converts once;
     * R/model.R made a double copy before); a complex X, R's Rcomplex (re, im) pairs as C128 (lane last-g2: no copy;
     * the core takes it for a method of complex X and refuses it for any other in its words, R/model.R `.check_x` no
     * longer refusing it) */
    int ints = TYPEOF(X) == INTSXP || TYPEOF(X) == LGLSXP;
    int cplx = TYPEOF(X) == CPLXSXP;
    /* lane w54-r (run ea51e7676f, py110 / py111 / p3svm_tanimoto: "X must be numeric ...; got storage mode 'raw'"): a
     * RAW X (R's bytes: packed fingerprint bits, Python's uint8 X) is R's uint8, described as MOJOLEARN_DTYPE_U8 by
     * pointer; the core takes it where the method takes byte words (the fingerprint members) and refuses it, in its
     * words, elsewhere. Was refused by R/model.R `.check_x` */
    int bytes = TYPEOF(X) == RAWSXP;
    if (!ints && !cplx && !bytes && TYPEOF(X) != REALSXP) Rf_error("mojolearn: X must be numeric (R/model.R checks it)");
    const void *xd = ints ? (const void *)(TYPEOF(X) == LGLSXP ? LOGICAL(X) : INTEGER(X))
                          : cplx ? (const void *)COMPLEX(X) : bytes ? (const void *)RAW(X) : (const void *)REAL(X);
    /* lane w64-r-int-arrays (box job cpc1-0006, py110 / py111: a jaccard fit on R's logical rows "got an array of kind
     * 'f'"): a LOGICAL X is described as what R holds, MOJOLEARN_DTYPE_BOOL32 (4-byte storage, the y rule's word) with
     * MOJOLEARN_STRIDED_INT_NA, so the core can tell R's bools from R's integers: one-byte bools where the method takes
     * bool words (the fingerprint metrics), else converted as any caller's bool array (audit w64a-admission), NA as NaN
     * where it casts to float (core/admission_array.mojo); an integer X stays I32 */
    int64_t xcode = ints ? (TYPEOF(X) == LGLSXP ? MOJOLEARN_DTYPE_BOOL32 : MOJOLEARN_DTYPE_I32)
                         : cplx ? MOJOLEARN_DTYPE_C128 : bytes ? MOJOLEARN_DTYPE_U8 : MOJOLEARN_DTYPE_F64;
    int64_t xflags = ints ? MOJOLEARN_STRIDED_INT_NA : 0;
    int64_t xitem = ints ? (int64_t)sizeof(int) : cplx ? (int64_t)sizeof(Rcomplex) : bytes ? 1 : (int64_t)sizeof(double);
    if (TYPEOF(dim) == INTSXP && XLENGTH(dim) >= 3) {
        /* AN ARRAY X OF RANK 3 .. 8 (R's column-major array; rank 3 a sequence model's rows x steps x features): ONE
         * strided descriptor of R's own doubles or int32 (ABI 14, capi/mojolearn_core.h "A STRIDED ARRAY"); the core
         * converts it once and takes it in the method's form (a steps method's n x t x f; thin5-g2: an x form's
         * leading rows or values, answered in X's terms by mojolearn_member_call_form), refusing a rank the method does not take in
         * its words (rank > 8 too: the descriptor's rank word says it). *rows and *cols stay the sizing words (cols =
         * the product of the other extents; a rank-3 X's steps travel in MOJOLEARN_X_STEPS). R_alloc'd for this
         * .Call. (Was: rank 3 only; R/model.R `.check_x` refused any higher rank.) */
        int r = (int)XLENGTH(dim);
        int64_t ext[8] = {0, 0, 0, 0, 0, 0, 0, 0}, rest = 1;
        for (int a = 0; a < r && a < 8; a++) {  /* driver-loop: over X's axes (at most 8) */
            ext[a] = INTEGER(dim)[a];
            if (a > 0) rest *= ext[a];
        }
        /* (a rank above 8 keeps its rank word: the core refuses it in its words) */
        mojolearn_strided *d = ml_strided(xd, xcode, xflags, r < 8 ? r : 8, ext, xitem, 1);
        d->rank = r;
        *rows = ext[0];
        *cols = rest;
        *dtype = MOJOLEARN_LAYOUT_STRIDED;
        return (const void *)d;
    }
    if (Rf_isNull(dim)) {
        /* thin4-g2 (thin3-core rows 23, D2): A VECTOR X (R/model.R `.check_x` passes it as R holds it): ONE rank-1
         * strided descriptor of R's own doubles or int32 (MOJOLEARN_STRIDED_INT_NA), no copy; *rows its length and
         * *cols MOJOLEARN_FEATURES_VECTOR, so mojolearn_member_call_form sizes it by the method's vector form and
         * the core refuses it, in its words, for a method that takes none (the call reads the descriptor's shape, not
         * the words). R_alloc'd for this .Call. */
        int64_t n = (int64_t)XLENGTH(X);
        const void *d = (const void *)ml_strided(xd, xcode, xflags, 1, &n, xitem, 1);
        *rows = n;
        *cols = MOJOLEARN_FEATURES_VECTOR;
        *dtype = MOJOLEARN_LAYOUT_STRIDED;
        return d;
    }
    ml_matrix_shape(X, rows, cols);
    /* A MATRIX X: one rank-2 strided descriptor of its elements, column-major; the core takes doubles by pointer with
     * their column-major bit, as the dense pointer went, and casts once. (Deleted, lane last-g2: the dense REAL(X)
     * pointer beside the describer.) */
    int64_t ext[2] = {*rows, *cols};
    *dtype = MOJOLEARN_LAYOUT_STRIDED;
    return (const void *)ml_strided(xd, xcode, xflags, 2, ext, xitem, 1);
}

static void *ml_alloc(int64_t count, size_t elem) {
    if (count <= 0) return NULL;
    if ((uint64_t)count > (uint64_t)(SIZE_MAX / elem)) Rf_error("mojolearn: the data is too large");
    return (void *)R_alloc((size_t)count, (int)elem);
}

/* Sample weights AS R HOLDS THEM: one rank-1 strided descriptor of R's doubles, or of its int32 (an integer or logical
 * vector, MOJOLEARN_STRIDED_INT_NA), no copy; the core takes doubles by pointer and converts any other once, and
 * refuses the length in its words. (Lane last-g2: was R's doubles only, R/model.R `.check_vector` making them double
 * with a copy.) R_alloc'd for this .Call. */
static const void *ml_weights(SEXP v, int64_t *n, int64_t *dtype) {
    *n = 0;
    *dtype = MOJOLEARN_DTYPE_F64;
    if (Rf_isNull(v)) return NULL;
    *n = (int64_t)XLENGTH(v);
    *dtype = MOJOLEARN_LAYOUT_STRIDED;
    int is_int = TYPEOF(v) == INTSXP || TYPEOF(v) == LGLSXP;
    if (!is_int && TYPEOF(v) != REALSXP) Rf_error("mojolearn: sample_weight must be a numeric or logical vector");
    SEXP dim = Rf_getAttrib(v, R_DimSymbol);
    if (!Rf_isNull(dim) && XLENGTH(dim) == 2 && INTEGER(dim)[0] > 1 && INTEGER(dim)[1] > 1) {
        /* lane w37-audit: a MATRIX sample_weight (a sequence estimator's one weight a step) described with its shape,
         * column-major (R's order), so the core reads it as (n_records, max_length) or refuses it naming the shape
         * (capi/mojolearn_core.h NULL RULES); was refused here (R/model.R `.check_vector`, an adapter's own check) */
        int64_t ext[2] = {(int64_t)INTEGER(dim)[0], (int64_t)INTEGER(dim)[1]};
        if (is_int) {
            return (const void *)ml_strided((const void *)(TYPEOF(v) == LGLSXP ? LOGICAL(v) : INTEGER(v)),
                                            MOJOLEARN_DTYPE_I32, MOJOLEARN_STRIDED_INT_NA, 2, ext, (int64_t)sizeof(int), 1);
        }
        return (const void *)ml_strided((const void *)REAL(v), MOJOLEARN_DTYPE_F64, 0, 2, ext, (int64_t)sizeof(double), 1);
    }
    if (is_int) {
        return (const void *)ml_strided1_na(TYPEOF(v) == LGLSXP ? LOGICAL(v) : INTEGER(v), *n);
    }
    return (const void *)ml_strided1((const void *)REAL(v), MOJOLEARN_DTYPE_F64, *n, (int64_t)sizeof(double));
}

/* TEXT LABELS (ABI 9 amended, capi/mojolearn_core.h "THE LABELS RULE"): R's character labels (a character vector; a
 * factor arrives as.character'ed from R/model.R) as ONE buffer of the values' UTF-8 bytes, each followed by a NUL
 * (MOJOLEARN_DTYPE_TEXT): the one copy of the labels this adapter makes, R_alloc'd for this .Call. Each value is read
 * in UTF-8 (translateCharUTF8: enc2utf8's C form; the value's own bytes when it is ASCII or UTF-8 already). Lane
 * thin8-g2 (core9 item 9, capi/mojolearn_core.h MOJOLEARN_TEXT_NA): R's NA is the one byte 0xFF (+ its NUL), the
 * missing label; the core refuses it in scikit-learn's words where it takes labels (deleted: this glue's own NA
 * refusal). Two passes over the n value pointers (the lengths, then the copy); no sort, no lookup: the core encodes.
 * adapters-a-owed (capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED): a y given as an R LIST (`ml_y`; Python's object array)
 * is read value by value: a character value of one element is its text (NA the missing label), NULL or a logical NA
 * the missing label, any other value the byte 0xFE and its R type's name ("double"), which the core refuses in
 * np.unique's words ("'<' not supported between instances of 'double' and 'str'"). *count the values. */
static const char ml_text_na[2] = {(char)MOJOLEARN_TEXT_NA, '\0'};

/* One value of an R list of labels as `ml_text` packs it (R_alloc'd for this .Call when it is the 0xFE word). */
static const char *ml_list_label(SEXP e) {
    if (TYPEOF(e) == STRSXP && XLENGTH(e) == 1)
        return STRING_ELT(e, 0) == NA_STRING ? ml_text_na : translateCharUTF8(STRING_ELT(e, 0));
    if (Rf_isNull(e) || (TYPEOF(e) == LGLSXP && XLENGTH(e) == 1 && LOGICAL(e)[0] == NA_LOGICAL)) return ml_text_na;
    const char *name = Rf_type2char(TYPEOF(e));
    size_t len = strlen(name);
    char *word = (char *)ml_alloc((int64_t)len + 2, 1);
    word[0] = (char)MOJOLEARN_TEXT_MIXED;
    memcpy(word + 1, name, len + 1);  /* with its NUL */
    return word;
}

static const void *ml_text(SEXP v, const char *what, int64_t *count) {
    (void)what;
    R_xlen_t n = XLENGTH(v);
    *count = (int64_t)n;
    const char **at = (const char **)ml_alloc((int64_t)n, sizeof(char *));
    size_t bytes = 0;
    int list = TYPEOF(v) == VECSXP;
    for (R_xlen_t i = 0; i < n; i++) {  /* one label of the caller's: its UTF-8 bytes */
        if (list) {
            at[i] = ml_list_label(VECTOR_ELT(v, i));
        } else {
            SEXP s = STRING_ELT(v, i);
            at[i] = s == NA_STRING ? ml_text_na : translateCharUTF8(s);
        }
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
    if (TYPEOF(y) == STRSXP || TYPEOF(y) == VECSXP) {  /* (a list: value by value, `ml_text`; adapters-a-owed) */
        *dtype = MOJOLEARN_DTYPE_TEXT;
        return ml_text(y, "y", n);
    }
    if (TYPEOF(y) != REALSXP && TYPEOF(y) != LGLSXP && TYPEOF(y) != INTSXP) {
        Rf_error("mojolearn: y must be a double, integer or logical vector or matrix (R/model.R converts it)");
    }
    SEXP dim = Rf_getAttrib(y, R_DimSymbol);
    if (TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2) {
        *n = INTEGER(dim)[0];
        *cols = INTEGER(dim)[1];
    }
    if (TYPEOF(y) == LGLSXP) {
        /* thin5-g2 (thin4-core D2, ABI 15 MOJOLEARN_DTYPE_BOOL32): R's logical AS R HOLDS IT, its 4-byte storage by
         * pointer (no copy): a classifier's labels (classes_ and predict answer BOOL32, an R logical), a regressor's
         * targets (cast once by the core); NA (INT_MIN) or any other word refused by the core in its words */
        *dtype = MOJOLEARN_DTYPE_BOOL32 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        if (*n == 0) {
            static const int ml_no_labels = 0;
            return (const void *)&ml_no_labels;
        }
        return (const void *)LOGICAL(y);
    }
    if (TYPEOF(y) == INTSXP) {
        /* lane w54-r (run ea51e7676f, 54 member cases "a MultinomialNB member reads y as one host int32 or int64
         * column of class codes"): R's integer AS R HOLDS IT, its int32 storage by pointer (no copy), as Python and
         * Julia send an integer y: class codes given with a class count reach the member as int32, labels keep their
         * integer type (classes_ answers integers, refusals print 5 and not 5.0), targets are cast once by the core.
         * Was: R/model.R `.ml_y` copied it to doubles, which a class-code member refuses. An integer y holding NA goes
         * as doubles (`.ml_y`), so the core refuses its NaN in its words; INT_MIN never reaches here as a label */
        *dtype = ML_R_INTEGERS;
        if (*n == 0) {
            static const int ml_no_codes = 0;
            return (const void *)&ml_no_codes;
        }
        return (const void *)INTEGER(y);
    }
    *dtype = ML_R_MATRIX; /* a vector's layout is the same either way */
    /* A GIVEN EMPTY y (numeric(0): Python's y=[]) is passed as a non-NULL pointer with 0 rows, so the core can tell it
     * from no y (NULL) once its missing-y test reads the pointer (audit-a3-r SHARED NEED 1); R does not promise a
     * non-NULL REAL() for a vector of length 0 */
    if (*n == 0) {
        static const double ml_no_rows = 0.0;
        return (const void *)&ml_no_rows;
    }
    return (const void *)REAL(y);
}

static size_t ml_elem(int64_t dtype) {
    /* (thin5-g2: BOOL one byte, as the header states; BOOL32 4. Lane arrow-y: the header's whole width table, so a
     * field read as stored (ml_result_raw) of DATETIME_NS (resample's datetime array), U64, C64 / C128,
     * the 2-byte and the 1-byte dtypes holds all its bytes; it read 4 for each of them) */
    switch (dtype) {
        case MOJOLEARN_DTYPE_C128: return 16;
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_C64: case MOJOLEARN_DTYPE_U64:
        case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_ESTIMATOR: return 8;
        case MOJOLEARN_DTYPE_F16: case MOJOLEARN_DTYPE_BF16: case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16:
            return 2;
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: case MOJOLEARN_DTYPE_I8: return 1;
        default: return 4;  /* F32, I32, U32, BOOL32 */
    }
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
    } else if (dtype == MOJOLEARN_DTYPE_BOOL32) {
        /* thin5-g2 (thin4-core D2): the labels of a fit on R logicals, written by the core as R's 4-byte logical */
        out = PROTECT(Rf_allocMatrix(LGLSXP, (int)rows, (int)cols));
        *dst_dtype = MOJOLEARN_DTYPE_BOOL32 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        *dst = (void *)LOGICAL(out);
    } else {
        out = PROTECT(Rf_allocMatrix(REALSXP, (int)rows, (int)cols));
        *dst_dtype = ML_R_MATRIX;
        *dst = (void *)REAL(out);
    }
    return out;
}

/* lane w22-r: R's float32 / float16 value (R/model.R `.ml_float`) for `n` elements of `dtype` (F32 or F16): a raw
 * vector of their bytes (the core writes them, column-major at every rank) of class c("mojolearn_float32" |
 * "mojolearn_float16", "mojolearn_float"), its extents in attr "ml_dim" from rank 2. PROTECTed: the caller UNPROTECTs. */
static SEXP ml_float_value(int64_t dtype, int64_t rank, const int64_t *shape, int64_t n) {
    if (n < 0 || n > (int64_t)R_XLEN_T_MAX / 4) Rf_error("mojolearn: an output of %lld elements does not fit R", (long long)n);
    SEXP obj = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)(n * (int64_t)ml_elem(dtype))));
    SEXP cls = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_STRING_ELT(cls, 0, Rf_mkChar(dtype == MOJOLEARN_DTYPE_F16 ? "mojolearn_float16" : "mojolearn_float32"));
    SET_STRING_ELT(cls, 1, Rf_mkChar("mojolearn_float"));
    Rf_setAttrib(obj, R_ClassSymbol, cls);
    if (rank >= 2) {
        SEXP dims = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rank));
        for (int64_t a = 0; a < rank; a++) INTEGER(dims)[a] = (int)shape[a];  /* (the extents: at most 8) */
        Rf_setAttrib(obj, Rf_install("ml_dim"), dims);
        UNPROTECT(1); /* dims: held by obj */
    }
    UNPROTECT(1); /* cls: held by obj */
    return obj;
}

/* THE FIRST OUTPUT'S DST, one body for ml_fit, ml_call and ml_call_named (adapters-a-owed; Python's `_dst_shape`,
 * MATLAB's `ml_form_output`): the R result of the presented form, PROTECTed as `ml_result`'s, and its description to
 * the core: *drank 1 for a rank-1 answer of at most one native column (a rank-1 descriptor reads as one column), else
 * 2; extent[] the rows x cols the member writes (form[0], form[1]). `vec`: R shows the answer as a vector (a rank-1
 * answer; an answer in X's terms of rank 0 or 1), its dims dropped. A vector of several native columns (one code per
 * time step) is the core's ONE vector of rows x cols values in its row-major order (core/member_present.mojo
 * `member_present_rank_words`): R's vector of rows x cols elements written in C order (the column-major bit cleared),
 * so its elements read in the core's order with no copy or reorder here. An answer R shows as a matrix stays its
 * column-major rows x cols. (audit cxb's `ml_form_result` sized that vector by form[4], a presented extent, and made
 * it also for an answer in X's terms of rank 2, which R shows as a matrix; `ml_dst_rank` and `ml_flat_dst` folded in.) */
static SEXP ml_form_dst(const int64_t *form, int64_t dtype, int vec, int64_t *dst_dtype, void **dst, int64_t *drank,
                        int64_t *extent) {
    int64_t rows = form[0], cols = form[1];
    *drank = form[3] == 1 && cols <= 1 ? 1 : 2;
    extent[0] = rows;
    extent[1] = cols;
    SEXP out;
    if (vec && cols > 1) {
        if (rows < 0 || rows > INT_MAX || cols > INT_MAX) {
            Rf_error("mojolearn: an output of %lld x %lld does not fit an R vector", (long long)rows, (long long)cols);
        }
        out = ml_result(rows * cols, 1, dtype, dst_dtype, dst);
        *dst_dtype &= ~(int64_t)MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    } else {
        out = ml_result(rows, *drank == 2 ? cols : 1, dtype, dst_dtype, dst);
    }
    if (vec) Rf_setAttrib(out, R_DimSymbol, R_NilValue);
    return out;
}

/* ---- 5. the state handle ------------------------------------------------------------------------- */

/* The two tags, installed once per session and kept (lane adapters-cost: ml_live looked each up in R's symbol table
 * by name on every call; an installed symbol is never collected, so the cached SEXP stays valid). R runs .Call on one
 * thread: no publication race. */
static SEXP ml_tag_state(void) {
    static SEXP tag = NULL;
    if (tag == NULL) tag = Rf_install("mojolearn_state");
    return tag;
}
static SEXP ml_tag_freed(void) {
    static SEXP tag = NULL;
    if (tag == NULL) tag = Rf_install("mojolearn_freed");
    return tag;
}

/* Frees the core state once; safe on a cleared pointer. Never raises (a finalizer must not). */
static void ml_release(SEXP ptr) {
    ml_handle *h = (ml_handle *)R_ExternalPtrAddr(ptr);
    if (h == NULL) return;
    R_ClearExternalPtr(ptr);
    R_SetExternalPtrTag(ptr, ml_tag_freed());
    /* lane del-g2 (core12): the class name stays on the pointer, so a later call raises the core's closed words for
     * that class (ml_live, mojolearn_estimator_closed_text); once per release */
    SEXP cls = PROTECT(Rf_mkString(h->estimator));
    Rf_setAttrib(ptr, Rf_install("mojolearn_class"), cls);
    UNPROTECT(1);
    /* a nonzero return is a handle the store no longer knows: nothing to do about it in a finalizer */
    (void)mojolearn_member_free(h->family, h->state);
    /* (ABI 11: the protected slot, the LENT buffers ml_keep_lent hung there, stays with the pointer until R collects it:
     * a state handed out by this one, ml_result_models, holds this pointer for the buffers it may borrow) */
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
        if (tag == ml_tag_freed()) {
            /* lane del-g2 (core12 mojolearn_estimator_closed_text): the core's words for a closed model of its class
             * (the refusal path only, the text buffer protocol: its length, then its bytes). Deleted: the glue's own
             * "native state was freed; refit the model" */
            SEXP cls = Rf_getAttrib(ptr, Rf_install("mojolearn_class"));
            const char *name = (Rf_isString(cls) && XLENGTH(cls) == 1) ? CHAR(STRING_ELT(cls, 0)) : "";
            /* lane adopt-r-matlab (core-forms B8b): the words asked AS A REFUSAL (buf NULL, cap -1): they become this
             * thread's last refusal, raised from its parts as every refusal is (ml_raise_core: its class word the
             * condition's class, the core's). One call; was the text read in two and parsed in R. */
            int64_t crc = mojolearn_estimator_closed_text(name, NULL, -1, NULL);
            ml_raise_core("estimator_closed_text", crc != 0 ? crc : 1);
        }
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
    /* ABI 11 (decision (q), the header's LENT rule; lane AUDIT-W2-CAPI): with `lending`, the R objects the LENT values
     * point into (one slot per value, R_NilValue for a value not lent), PROTECTed by ml_named_of (`protects` 1): the
     * caller hangs it on the state's external pointer (ml_keep_lent) and drops that protection; R_NilValue and
     * `protects` 0 when no value is lent. */
    SEXP keep;
    int protects;
} ml_named;

static void ml_named_of(SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts, SEXP tuples,
                        int lending, ml_named *out) {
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
    out->keep = R_NilValue;
    out->protects = 0;
    if (lending) {
        /* one pass over the kinds, once per construction / set_params: a keep list only when a value is lent */
        for (R_xlen_t i = 0; i < n && out->protects == 0; i++) {
            if ((INTEGER(kinds)[i] & MOJOLEARN_VALUE_LENT) != 0) {
                out->keep = PROTECT(Rf_allocVector(VECSXP, n));
                out->protects = 1;
            }
        }
    }
    for (R_xlen_t i = 0; i < n; i++) {
        out->keys[i] = CHAR(STRING_ELT(keys, i));
        out->texts[i] = STRING_ELT(texts, i) == NA_STRING ? NULL : CHAR(STRING_ELT(texts, i));
        /* ABI 11 (decision (q)): the kind word goes to the core as given, the LENT flag (R/model.R `.ml_lend`) with it;
         * the value is packed by its kind without the flag (lane AUDIT-W2-CAPI: kind 6 | 256 matched no branch below,
         * so a lent ARRAY reached the core with no elements and was read as an empty array) */
        out->kinds[i] = (int64_t)INTEGER(kinds)[i];
        /* (lane wiring-rows: MOJOLEARN_VALUE_BOOLS 128, or-ed into an INTEGERS mask, goes to the core with the kind and
         * is not part of the kind the value is packed by) */
        int64_t kind = out->kinds[i] & 255 & ~(int64_t)MOJOLEARN_VALUE_BOOLS;
        int lent = (out->kinds[i] & MOJOLEARN_VALUE_LENT) != 0 && out->keep != R_NilValue;
        out->integers[i] = 0;
        out->tuples[i] = NULL;
        out->handles[i] = NULL;
        if ((kind & MOJOLEARN_VALUE_STRIDED) != 0 &&
            ((kind & ~(int64_t)MOJOLEARN_VALUE_STRIDED) == MOJOLEARN_VALUE_ARRAY ||
             (kind & ~(int64_t)MOJOLEARN_VALUE_STRIDED) == MOJOLEARN_VALUE_INTEGERS ||
             (kind & ~(int64_t)MOJOLEARN_VALUE_STRIDED) == MOJOLEARN_VALUE_NUMBERS)) {
            /* lane adopt-r-matlab (core-forms B5): R/model.R `.ml_values` sends EVERY numeric or logical vector / matrix
             * value this way, as NUMBERS | STRIDED | UNTYPED (MOJOLEARN_VALUE_UNTYPED rides in the kind word given to
             * the core): the core chooses ARRAY / NUMBERS / INTEGERS / a BOOLS mask by the parameter's stated type. R's
             * logical is described as MOJOLEARN_DTYPE_BOOL32 (its 4-byte storage), so the core sees a bool array. */
            /* lane thin8-g2 (mrun-g2: R's ARRAY / INTEGERS matrix values were copied row-major by R/model.R): the
             * matrix AS R HOLDS IT, one mojolearn_strided (rank 2, column-major byte strides) of R's doubles, int32
             * (MOJOLEARN_STRIDED_INT_NA: the core reads NA as NaN and refuses it where it takes whole numbers) or
             * bit64::integer64 words (bits[i]); the core admits and converts it once (MOJOLEARN_VALUE_STRIDED). Never
             * LENT (R/model.R `.ml_lend` flags a plain ARRAY only), so the descriptor lives for this .Call. */
            SEXP tv = VECTOR_ELT(tuples, i);
            SEXP dim = Rf_getAttrib(tv, R_DimSymbol);
            /* lane del-g2 (core12: an INTEGERS value given float64 is read element by element as whole numbers): a
             * VECTOR (no dim) is described too, rank 1 (R/model.R's bools_mask positions, R's doubles as they are) */
            /* lane w51-adapters: a 1-d array (R/model.R: `array(x, 1)`, a value of one element) is a vector too */
            int vector = Rf_isNull(dim) || (TYPEOF(dim) == INTSXP && XLENGTH(dim) == 1);
            /* lane w54-r (run ea51e7676f, BatchFeed batches int32[steps, shards, batch, length + 1]: "batches: a
             * numeric parameter is a vector or a matrix, not of 4 dimensions"): an R ARRAY of rank 3 .. 8 is described
             * too, one column-major descriptor of its rank (as ml_x describes an array X); the core takes the rank the
             * parameter's type takes and refuses any other in its words. Was: rank 1 or 2 only, R/model.R refusing more */
            int rank = vector ? 1 : (TYPEOF(dim) == INTSXP ? (int)XLENGTH(dim) : 0);
            if ((TYPEOF(tv) != REALSXP && TYPEOF(tv) != INTSXP && TYPEOF(tv) != LGLSXP) || rank < 1 || rank > 8) {
                Rf_error("mojolearn: %s: a described value is a double, integer or logical vector, matrix or array of "
                         "rank 8 or less", out->keys[i]);
            }
            int ints = TYPEOF(tv) == INTSXP, bools = TYPEOF(tv) == LGLSXP;
            int64_t ext[8] = {vector ? (int64_t)XLENGTH(tv) : INTEGER(dim)[0], 1, 1, 1, 1, 1, 1, 1};
            for (int a = 1; a < rank; a++) ext[a] = INTEGER(dim)[a];  /* driver-loop: over the value's axes (<= 8) */
            mojolearn_strided *d = ml_strided(ints ? (const void *)INTEGER(tv)
                                                   : bools ? (const void *)LOGICAL(tv) : (const void *)REAL(tv),
                                              ints ? MOJOLEARN_DTYPE_I32
                                                   : bools ? MOJOLEARN_DTYPE_BOOL32
                                                   : (LOGICAL(bits)[i] == TRUE ? MOJOLEARN_DTYPE_I64 : MOJOLEARN_DTYPE_F64),
                                              /* audit w64a-admission: a logical value's NA (INT_MIN, the same
                                               * word) is flagged as an integer's is, so the core refuses it where
                                               * whole numbers are read and reads NaN where floats are; unflagged it
                                               * was the integer -2^31 (nonzero: TRUE in a bools mask) */
                                              (ints || bools) ? MOJOLEARN_STRIDED_INT_NA : 0, rank, ext,
                                              (ints || bools) ? (int64_t)sizeof(int) : (int64_t)sizeof(double), 1);
            out->tuples[i] = (const double *)(const void *)d;
            out->integers[i] = (int64_t)XLENGTH(tv);
            continue;
        }
        if (kind == MOJOLEARN_VALUE_NUMBERS || kind == MOJOLEARN_VALUE_ARRAY) {
            /* a tuple of numbers, or (ABI 8) an ARRAY: the R double vector as it is (borrowed for the call; R/model.R
             * hands an array's elements row-major and its column count in numbers[i]), its length in integers */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != REALSXP) Rf_error("mojolearn: %s: a tuple / array value is a double vector", out->keys[i]);
            out->tuples[i] = REAL(tv);
            out->integers[i] = (int64_t)XLENGTH(tv);
            if (lent) SET_VECTOR_ELT(out->keep, i, tv);  /* the core may point into it for the state's life */
            continue;
        }
        if (kind == MOJOLEARN_VALUE_INTEGERS || kind == MOJOLEARN_VALUE_DATETIMES) {
            /* (ABI 11: DATETIMES, int64 nanoseconds, travels in the INTEGERS layout) */
            /* ABI 10 (decision (c)): an EXACT int64 array (R/model.R: an R integer vector or matrix, or a
             * bit64::integer64 one, bits[i] TRUE: its doubles ARE the int64 words, passed as they are, no copy); its
             * columns in numbers[i] (0 a vector), its element count in integers[i]. An R integer one is widened once
             * into an R_alloc'd int64 array (a parameter's list, never data); an integer64 NA is refused. */
            SEXP tv = VECTOR_ELT(tuples, i);
            R_xlen_t m = XLENGTH(tv);
            if (TYPEOF(tv) == REALSXP && LOGICAL(bits)[i] == TRUE) {
                const int64_t *words = (const int64_t *)(const void *)REAL(tv);
                for (R_xlen_t k = 0; k < m; k++) {  /* the NA test of each element of the parameter's list */
                    if (words[k] == INT64_MIN) Rf_error("%s holds NA: give whole numbers", out->keys[i]);
                }
                out->tuples[i] = (const double *)(const void *)words;
                if (lent) SET_VECTOR_ELT(out->keep, i, tv);
            } else if (TYPEOF(tv) == INTSXP) {
                /* a LENT one is widened into an R vector the state keeps (an R_alloc'd buffer goes when the .Call
                 * returns); any other into R_alloc'd words, as before */
                int64_t *words;
                if (lent) {
                    SEXP wide = Rf_allocVector(REALSXP, m);  /* 8-byte words holding the int64 values */
                    SET_VECTOR_ELT(out->keep, i, wide);      /* protected through `keep` from here */
                    words = (int64_t *)(void *)REAL(wide);
                } else {
                    words = (int64_t *)ml_alloc((int64_t)m, sizeof(int64_t));
                }
                const int *tvi = INTEGER(tv);  /* taken once (INTEGER() is a call into R per use: two per element) */
                for (R_xlen_t k = 0; k < m; k++) {  /* one widening of the parameter's list */
                    if (tvi[k] == NA_INTEGER) Rf_error("%s holds NA: give whole numbers", out->keys[i]);
                    words[k] = (int64_t)tvi[k];
                }
                out->tuples[i] = (const double *)(const void *)words;
            } else {
                Rf_error("mojolearn: %s: an integers value is an integer or bit64::integer64 vector", out->keys[i]);
            }
            out->integers[i] = (int64_t)m;
            continue;
        }
        if (kind == MOJOLEARN_VALUE_TEXTS) {
            /* ABI 10 (decision (c)): a LIST OF TEXTS (a character vector of other than one element): its values packed
             * once, NUL-ended, back to back (ml_text, the labels' form; R's NA refused there), their count in
             * integers[i] */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != STRSXP) Rf_error("mojolearn: %s: a texts value is a character vector", out->keys[i]);
            int64_t count = 0;
            out->texts[i] = (const char *)ml_text(tv, out->keys[i], &count);
            out->integers[i] = count;
            continue;
        }
        if (kind == MOJOLEARN_VALUE_TREE) {
            /* ABI 14 (lane adapters2): a NESTED VALUE (R/model.R `.ml_tree`: list(words, numbers, texts)): its 2n
             * structure words as int64 (R holds them as whole doubles), its n numbers as they are, its n texts packed
             * once NUL-ended (ml_text); integers[i] the node count. A nested model's node is laid in by ml_handles_of. */
            SEXP tv = VECTOR_ELT(tuples, i);
            if (TYPEOF(tv) != VECSXP || (XLENGTH(tv) != 3 && XLENGTH(tv) != 4)) {
                Rf_error("mojolearn: %s: a nested value is malformed", out->keys[i]);
            }
            SEXP words = VECTOR_ELT(tv, 0), nums = VECTOR_ELT(tv, 1), txt = VECTOR_ELT(tv, 2);
            /* thin4-g2: a 4th part (digest's tree only, R/model.R `.ml_tree`): its raw BYTES leaves by node (a list,
             * NULL where a node is no bytes; shorter than the nodes when the last ones are none) */
            SEXP raws = XLENGTH(tv) == 4 ? VECTOR_ELT(tv, 3) : R_NilValue;
            R_xlen_t m = XLENGTH(nums);
            if (TYPEOF(words) != REALSXP || TYPEOF(nums) != REALSXP || TYPEOF(txt) != STRSXP || XLENGTH(words) != 2 * m ||
                XLENGTH(txt) != m || (raws != R_NilValue && (TYPEOF(raws) != VECSXP || XLENGTH(raws) > m))) {
                Rf_error("mojolearn: %s: a nested value is malformed", out->keys[i]);
            }
            int64_t *w = (int64_t *)ml_alloc(m > 0 ? 2 * (int64_t)m : 1, sizeof(int64_t));
            const double *wd = REAL(words);
            for (R_xlen_t k = 0; k < 2 * m; k++) w[k] = (int64_t)wd[k];  /* one conversion of the value's structure */
            int64_t count = 0;
            out->handles[i] = w;
            out->tuples[i] = REAL(nums);
            if (raws != R_NilValue) {
                /* thin4-g2 (thin3-core: MOJOLEARN_TREE_BYTES with word 2 = its byte count + 1): the texts packed with
                 * each BYTES node's raw bytes in its place (a NUL among them kept) and its word 2 set; the core writes
                 * the hex (the same digest). One pass over the value's nodes for the size, one for the copy. */
                size_t bytes = 0;
                for (R_xlen_t k = 0; k < m; k++) {  /* driver-loop: over the value's nodes */
                    SEXP r = k < XLENGTH(raws) ? VECTOR_ELT(raws, k) : R_NilValue;
                    if (TYPEOF(r) == RAWSXP) {
                        bytes += (size_t)XLENGTH(r) + 1;
                    } else {
                        SEXP s = STRING_ELT(txt, k);
                        if (s == NA_STRING) Rf_error("mojolearn: %s holds NA: give a value (NULL for None)", out->keys[i]);
                        bytes += strlen(translateCharUTF8(s)) + 1;
                    }
                }
                char *buf = (char *)ml_alloc(bytes > 0 ? (int64_t)bytes : 1, 1);
                size_t off = 0;
                for (R_xlen_t k = 0; k < m; k++) {  /* driver-loop: over the value's nodes */
                    SEXP r = k < XLENGTH(raws) ? VECTOR_ELT(raws, k) : R_NilValue;
                    size_t len;
                    if (TYPEOF(r) == RAWSXP) {
                        len = (size_t)XLENGTH(r);
                        if (len > 0) memcpy(buf + off, RAW(r), len);
                        if ((w[2 * k] & 255) == MOJOLEARN_TREE_BYTES) w[2 * k + 1] = (int64_t)len + 1;
                    } else {
                        const char *s = translateCharUTF8(STRING_ELT(txt, k));
                        len = strlen(s);
                        memcpy(buf + off, s, len);
                        if ((w[2 * k] & 255) == MOJOLEARN_VALUE_TEXT) w[2 * k + 1] = (int64_t)len + 1;
                    }
                    buf[off + len] = '\0';
                    off += len + 1;
                }
                out->texts[i] = buf;
                out->integers[i] = (int64_t)m;
                continue;
            }
            out->texts[i] = (const char *)ml_text(txt, out->keys[i], &count);
            /* thin2-g2 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): a TEXT node's word 2 is its UTF-8 byte
             * length + 1, read off the packed buffer itself (each text there is translateCharUTF8's bytes and a NUL; an
             * R string holds no NUL, so the length is whole). One step per node of the value's structure. */
            const char *at = out->texts[i];
            for (R_xlen_t k = 0; k < m; k++) {  /* driver-loop: over the value's nodes */
                size_t len = strlen(at);
                if ((w[2 * k] & 255) == MOJOLEARN_VALUE_TEXT) w[2 * k + 1] = (int64_t)len + 1;
                at += len + 1;
            }
            out->integers[i] = (int64_t)m;
            continue;
        }
        /* (lane adapters-thin K7 rows 7, 8: the FOLD_PAIRS branch is gone: explicit folds are a TREE, R/model.R) */
        /* (Deleted, lane del2 after core-audit3 C3: the DICT value's packing, 9 lines: R/model.R sends every dict as ONE
         * TREE (`.ml_tree`) since lane core12 / del-g2, and the core decodes a flat one as the DICT; no R value has kind
         * MOJOLEARN_VALUE_DICT) */
        if (kind != MOJOLEARN_VALUE_INT) continue;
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
static SEXP ml_result_field(int64_t result, const char *name); /* below, with the RESULT fields */
static SEXP ml_result_list(int64_t result, int how); /* below, with the RESULT fields */
#define ML_LIST_INTS 1   /* ml_result_list: a container attribute's int items R integers */
#define ML_LIST_DOTTED 2 /* ml_result_list: only the dotted fields (a function's nested outputs' items) */
#define ML_LIST_GIVEN 4  /* ml_result_list: an ESTIMATOR field is a handle the caller gave (ml_result_field_as) */
#define ML_LIST_BYTES 8  /* ml_result_list: a uint8 field of rank 0 / 1 is a byte string, R's raw (ml_result_field_as) */
#define ML_LIST_FLOAT 16 /* lane w22-r: a float32 / float16 field is R's float value (ml_float_value), as stored */

/* THE DIRECTORY OF A RESULT (audit adopt-r-matlab, item 1; lane fields-form: mojolearn_result_read, its form words
 * with it): every public field's name, dtype, rank, extents, stored bytes and their address in ONE call, so a k-field
 * RESULT is read in 1 call (2 past 16 fields) plus one copy call only where the core must convert or reorder
 * (a matrix, rank above 2, complex, another dtype); a field read AS STORED of rank 0 / 1 is copied from its address
 * (memcpy, readable until mojolearn_result_free). Was 1 + 4k: count, then per field its name, shape, size and copy. */
/* Lane fields-form: ONE call, mojolearn_result_read, answers the form words AND the directory (the public fields, then
 * the '@' form fields: "@nesting", "@handles", "@names", "@present", ...), so a RESULT that fits the first capacity is
 * read in ONE call after the call that minted it (two for a larger one), and no form field is read by name. */
typedef struct {
    int64_t count;          /* the public fields */
    int64_t listed;         /* the public fields and the form fields after them */
    const int64_t *words;   /* MOJOLEARN_RESULT_FIELD_WORDS per field, R_alloc'd */
    const char *names;      /* the names NUL-ended back to back, R_alloc'd */
} ml_dir;
#define ML_FW MOJOLEARN_RESULT_FIELD_WORDS
static void ml_result_dir(int64_t result, int64_t *form, ml_dir *d); /* below, with the RESULT fields */
static const char *ml_dir_name(const ml_dir *d, int64_t i);
static int64_t ml_dir_find(const ml_dir *d, const char *name);
static SEXP ml_result_field_at(int64_t result, const ml_dir *d, int64_t i, int how);
static SEXP ml_result_list_of(int64_t result, int how, const int64_t *form, const ml_dir *d);
static void ml_result_form_attrs(SEXP out, int64_t result, const int64_t *form, const ml_dir *d);
static SEXP ml_result_raw_at(int64_t result, const ml_dir *d, int64_t i);
static SEXP ml_adopt(int64_t family, int64_t state, const char *estimator); /* below, with the handle-valued attributes */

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
        if ((v->kinds[i] & 255) == MOJOLEARN_VALUE_TREE) {
            /* a nested value's model nodes (R/model.R `.ml_tree`: the exact word is the model's position in this list):
               their states' handles, one per model node */
            if (TYPEOF(e) != VECSXP) continue;
            int64_t *w = (int64_t *)v->handles[i];
            for (int64_t k = 0; k < v->integers[i]; k++) {  /* driver-loop: over the value's nodes */
                if ((w[2 * k] & 255) != MOJOLEARN_VALUE_ESTIMATOR) continue;
                if (w[2 * k + 1] < 0 || w[2 * k + 1] >= (int64_t)XLENGTH(e)) Rf_error("mojolearn: %s: a nested model is missing", v->keys[i]);
                w[2 * k + 1] = ml_live(VECTOR_ELT(e, (R_xlen_t)w[2 * k + 1]))->state;
            }
        } else if (v->kinds[i] == MOJOLEARN_VALUE_ESTIMATOR) {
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
        } else if (v->kinds[i] == MOJOLEARN_VALUE_TENSORS) {
            /* ABI 13 (wire-core A3.3; lane wire-gen C52): a list of session tensor ids: integers[i] the count,
             * handles[i] the ids (R/model.R hands them as doubles: a session id is far below 2^53) */
            if (TYPEOF(e) != REALSXP && TYPEOF(e) != INTSXP) Rf_error("mojolearn: %s: tensor ids are numbers", v->keys[i]);
            R_xlen_t m = XLENGTH(e);
            int64_t *words = (int64_t *)ml_alloc((int64_t)(m > 0 ? m : 1), sizeof(int64_t));
            for (R_xlen_t k = 0; k < m; k++) {  /* one conversion of the ids */
                words[k] = TYPEOF(e) == REALSXP ? (int64_t)REAL(e)[k] : (int64_t)INTEGER(e)[k];
            }
            v->integers[i] = (int64_t)m;
            v->handles[i] = words;
        } else if (v->kinds[i] == MOJOLEARN_VALUE_BYTES) {
            /* ABI 13 (wire-core A3.3; lm1): a list of byte strings that may hold NUL bytes (an R list of raw vectors):
             * integers[i] the count, texts[i] their bytes back to back, handles[i] the address of the lengths */
            if (TYPEOF(e) != VECSXP) Rf_error("mojolearn: %s: byte strings are a list of raw vectors", v->keys[i]);
            R_xlen_t m = XLENGTH(e);
            int64_t *lengths = (int64_t *)ml_alloc((int64_t)(m > 0 ? m : 1), sizeof(int64_t));
            int64_t total = 0;
            for (R_xlen_t k = 0; k < m; k++) {
                SEXP one = VECTOR_ELT(e, k);
                if (TYPEOF(one) != RAWSXP) Rf_error("mojolearn: %s: item %lld is not a raw vector", v->keys[i],
                                                    (long long)k + 1);
                lengths[k] = (int64_t)XLENGTH(one);
                total += lengths[k];
            }
            char *buf = (char *)ml_alloc(total > 0 ? total : 1, 1);
            int64_t off = 0;
            for (R_xlen_t k = 0; k < m; k++) {  /* one copy of the bytes */
                if (lengths[k] > 0) memcpy(buf + off, RAW(VECTOR_ELT(e, k)), (size_t)lengths[k]);
                off += lengths[k];
            }
            v->integers[i] = (int64_t)m;
            v->texts[i] = buf;
            v->handles[i] = (const int64_t *)(const void *)lengths;
        }
    }
}

/* Whether a nested estimator of `handles` (an ESTIMATOR value's state, an ESTIMATOR_LIST value's states) holds LENT
 * values (its external pointer's protected slot is set): the meta-estimator's clone of it borrows the same buffers
 * (the header's LENT rule). One pass over the nested states, once per construction or set_params. */
static int ml_nested_lends(SEXP handles, const ml_named *v) {
    if (Rf_isNull(handles)) return 0;
    for (int64_t i = 0; i < v->n; i++) {
        SEXP e = VECTOR_ELT(handles, (R_xlen_t)i);
        if (TYPEOF(e) == EXTPTRSXP && R_ExternalPtrProtected(e) != R_NilValue) return 1;
        if (TYPEOF(e) != VECSXP) continue;
        for (R_xlen_t k = 0; k < XLENGTH(e); k++) {
            SEXP one = VECTOR_ELT(e, k);
            if (TYPEOF(one) == EXTPTRSXP && R_ExternalPtrProtected(one) != R_NilValue) return 1;
        }
    }
    return 0;
}

/* ABI 11 (decision (q), the header's LENT rule; GEN's R glue need (c), lane AUDIT-W2-CAPI): the R objects a state's
 * LENT values point into (`v->keep`) and, when a nested estimator lends its own, the nested states themselves
 * (`handles`) are hung on the state's external pointer's protected slot (a pairlist: set_params adds to it, since a
 * value it does not replace stays lent), so they live until the state is freed (ml_release clears it). `adopted`: `ptr`
 * was PROTECTed after `v->keep` (ml_adopt), and stays the one PROTECTed slot left; else `ptr` is the caller's
 * argument. Nothing for a state with no lent value. */
static void ml_keep_lent(SEXP ptr, ml_named *v, SEXP handles, int adopted) {
    int nested = ml_nested_lends(handles, v);
    if (v->keep != R_NilValue || nested) {
        SEXP held = PROTECT(R_ExternalPtrProtected(ptr));
        if (nested) {
            held = Rf_cons(handles, held);
            UNPROTECT(1);
            PROTECT(held);
        }
        if (v->keep != R_NilValue) {
            held = Rf_cons(v->keep, held);
            UNPROTECT(1);
            PROTECT(held);
        }
        R_SetExternalPtrProtected(ptr, held);
        UNPROTECT(1);
    }
    if (v->protects) {
        if (adopted) {
            UNPROTECT(2); /* ptr, then keep (now held by ptr) */
            PROTECT(ptr);
        } else {
            UNPROTECT(1); /* keep (now held by ptr) */
        }
        v->protects = 0;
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
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, 1, &v);
    ml_handles_of(handles, &v);
    int64_t family = -1, state = 0;
    /* ABI 9: one construction call for every estimator (new_named's body with the nested estimators' handles) */
    ML_CHECK("estimator_new", mojolearn_estimator_new_with_handles(name, v.n, v.keys, v.kinds, v.numbers, v.integers,
                                                                   v.texts, v.tuples, v.handles, &family, &state));
    SEXP ptr = ml_adopt(family, state, name);
    ml_keep_lent(ptr, &v, handles, 1);
    return ptr;
}

SEXP ml_new_named(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                  SEXP tuples, SEXP handles) {
    SEXP ptr = ml_new(estimator, keys, kinds, numbers, integers, bits, texts, tuples, handles);
    UNPROTECT(1);
    return ptr;
}

/* ABI 14 (lane core-params row 33; lane adapters2): a state made from another framework's model description
 * (mojolearn_estimator_new_framework: parsnip's model, mode and main arguments by parsnip's names, translated by the
 * core; R/tidymodels.R). Returns list(state = <the adopted state>, estimator = <its class>). */
SEXP ml_new_framework(SEXP framework, SEXP model, SEXP mode, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers,
                      SEXP bits, SEXP texts, SEXP tuples) {
    ml_check_library();
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, 0, &v);
    int64_t family = -1, state = 0;
    ML_CHECK("estimator_new_framework", mojolearn_estimator_new_framework(
        ml_string(framework, "framework"), ml_string(model, "model"), ml_string(mode, "mode"), v.n, v.keys, v.kinds,
        v.numbers, v.integers, v.texts, v.tuples, v.handles, &family, &state));
    SEXP ptr = ml_adopt(family, state, "");
    UNPROTECT(1);
    return ptr;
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
        char *text = NULL;
        int64_t length = 0, category = 0, rc = 0;
        ML_TEXT_READ(rc, text, length, 0,
                     mojolearn_estimator_notice(h->family, h->state, i, ML_TB, ML_TC, &length, &category, NULL));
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

/* ABI 11 (THE ONE LIST row 2): the warnings a RESULT carries (mojolearn_result_notice, read 0, 1, ... until the
 * category answers -1), set on `out` as the attributes "ml_notices" (character) and "ml_notice_categories" (integer:
 * 1 UserWarning, 2 RuntimeWarning, 3 UndefinedMetricWarning); R/model.R raises each as R's warning(). `out` is
 * protected by the caller; nothing is set when the RESULT has no warning. A refusal frees the result first. */
static void ml_result_notices(SEXP out, int64_t result) {
    int64_t n = 0, category = 0, length = 0;
    for (;;) {
        int64_t rc = mojolearn_result_notice(result, n, &category, NULL, 0, &length);
        if (rc != 0) ml_raise_core_freeing("result_notice", rc, result);
        if (category < 0 || n > INT_MAX / 2) break;
        n++;
    }
    if (n == 0) return;
    SEXP texts = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
    SEXP categories = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)n));
    for (int64_t i = 0; i < n; i++) {
        char *buf = NULL;
        int64_t rc = 0;
        ML_TEXT_READ(rc, buf, length, 0, mojolearn_result_notice(result, i, &category, ML_TB, ML_TC, &length));
        if (rc != 0) ml_raise_core_freeing("result_notice", rc, result);
        SET_STRING_ELT(texts, (R_xlen_t)i, Rf_mkCharLenCE(buf, (int)length, CE_UTF8));
        INTEGER(categories)[i] = (int)category;
    }
    Rf_setAttrib(out, Rf_install("ml_notices"), texts);
    Rf_setAttrib(out, Rf_install("ml_notice_categories"), categories);
    UNPROTECT(2);
}

/* ONE CALL of function `id`: the named values (as ml_new_named's) and the arrays, `arrays` a list of
 * list(data, shape, column_major) (R/model.R `.ml_function_array`: data a double or integer vector, shape its
 * extents, column_major TRUE for an R matrix; an array of rank above 2 comes row-major). Returns the visible outputs
 * as a named list: a scalar a number, an array of rank 0-2 an R vector / matrix the core wrote in R's layout, a
 * data-sized output or one of rank above 2 copied from the RESULT (rank above 2: the R array, written column-major by
 * the core, a complex one too: ml_result_field_as); an output absent for these values is NULL. */
/* An ARRAY BLOCK of a call (a function's arrays, a member method's C54 arrays: lane wire-gen, ABI 13), each array as
 * R/model.R `.ml_function_array` hands it, R_alloc'd for this .Call: keys, data, ranks, shapes, dtype words. */
typedef struct {
    int64_t n;
    const char **keys;
    const void **data;
    int64_t *ranks;
    const int64_t **shapes;
    int64_t *dtypes;
    /* lane adapt2 (an INOUT float32 array the model holds, R/model.R form "f32io": an optimizer's params): the R double
     * vectors and their float32 copies, written back once after a successful call (R has no float32 vector) */
    int64_t n_back;
    SEXP *back_data;
    float **back_vals;
    /* lane w22-r: 1 when an array went as R's float32 / float16 value (form "f32" / "f16"): a float32 / float16 output
     * of the call comes back in that value too (ml_float_value) */
    int floats;
} ml_arrays;

static void ml_arrays_of(SEXP array_keys, SEXP arrays, ml_arrays *ab);
static SEXP ml_function_call_body(int64_t id, ml_named *vp, ml_arrays *ab, SEXP raw_fields, SEXP by_key);
static SEXP ml_result_raw(int64_t result, const char *name);

/* (lane wire-gen: `raw_fields` the outputs kept in the RESULT read as raw bytes: a "uint8" output; character(0) none.
 * thin3-g2: a "utf8" / "json" output is the core's TEXT value, read as a field) */
SEXP ml_function_call(SEXP id_, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                      SEXP tuples, SEXP handles, SEXP array_keys, SEXP arrays, SEXP raw_fields, SEXP by_key) {
    int64_t id = (int64_t)Rf_asInteger(id_);
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, 0, &v);
    ml_handles_of(handles, &v);
    ml_arrays ab;
    ml_arrays_of(array_keys, arrays, &ab);
    if (!Rf_isString(raw_fields)) Rf_error("mojolearn: the function's raw fields are malformed");
    /* adapters4 (genfix4 G4-1): the outputs that are one RESULT field per key (the manifest's "fields_by_key") */
    if (!Rf_isString(by_key)) Rf_error("mojolearn: the function's fields-by-key outputs are malformed");
    return ml_function_call_body(id, &v, &ab, raw_fields, by_key);
}

/* ABI 14 (lane core-state row 28; lane adapters2): THE ONE-CALL CONSTRUCTION (mojolearn_estimator_new_with_block): the
 * state of `estimator` from its named values AND its construction's array block (R/model.R `.ml_construct`: the
 * construct_with weights, the held arrays, a dict of arrays, a construct_input's data) and X (a constructor that fits
 * its data), in ONE core call: the core hands the block to every method the schema delivers it to and frees the state
 * on a refusal. Returns the adopted state (its finalizer frees it). */
SEXP ml_new_block(SEXP estimator, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts,
                  SEXP tuples, SEXP handles, SEXP array_keys, SEXP arrays, SEXP X) {
    ml_check_library();
    const char *name = ml_string(estimator, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, 1, &v);
    ml_handles_of(handles, &v);
    ml_arrays ab;
    ml_arrays_of(array_keys, arrays, &ab);
    int64_t rows, cols, x_dtype;
    ml_sparse_counted sp;
    const void *xv = ml_x(X, &sp, &rows, &cols, &x_dtype);
    int64_t family = -1, state = 0;
    ML_CHECK("estimator_new_with_block", mojolearn_estimator_new_with_block(
        name, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples, v.handles, ab.n,
        ab.n > 0 ? ab.keys : NULL, ab.n > 0 ? (const void *const *)ab.data : NULL, ab.n > 0 ? ab.ranks : NULL,
        ab.n > 0 ? ab.shapes : NULL, ab.n > 0 ? ab.dtypes : NULL, xv, rows, cols, x_dtype, &family, &state));
    SEXP ptr = ml_adopt(family, state, name);
    ml_keep_lent(ptr, &v, handles, 1);
    UNPROTECT(1);
    return ptr;
}

/* The arrays of a call (one conversion each, in the form R/model.R tagged; lane adapt2: the form "f32io", a held INOUT
 * double vector narrowed once to float32 and written back; a float32-only array of any other kind goes as R holds it
 * and the core casts it once). */
static void ml_arrays_of(SEXP array_keys, SEXP arrays, ml_arrays *ab) {
    if (!Rf_isString(array_keys) || TYPEOF(arrays) != VECSXP || XLENGTH(array_keys) != XLENGTH(arrays)) {
        Rf_error("mojolearn: the call's arrays are malformed");
    }
    int64_t na = (int64_t)XLENGTH(arrays);
    const char **akeys = (const char **)ml_alloc(na, sizeof(char *));
    const void **adata = (const void **)ml_alloc(na, sizeof(void *));
    int64_t *aranks = (int64_t *)ml_alloc(na, sizeof(int64_t));
    const int64_t **ashapes = (const int64_t **)ml_alloc(na, sizeof(int64_t *));
    int64_t *adtypes = (int64_t *)ml_alloc(na, sizeof(int64_t));
    ab->n_back = 0;
    ab->floats = 0;
    ab->back_data = (SEXP *)ml_alloc(na > 0 ? na : 1, sizeof(SEXP));
    ab->back_vals = (float **)ml_alloc(na > 0 ? na : 1, sizeof(float *));
    for (int64_t i = 0; i < na; i++) {
        SEXP a = VECTOR_ELT(arrays, (R_xlen_t)i);
        if (TYPEOF(a) != VECSXP || (XLENGTH(a) != 3 && XLENGTH(a) != 4)) {
            Rf_error("mojolearn: array %lld is malformed", (long long)i + 1);
        }
        SEXP data = VECTOR_ELT(a, 0), shape = VECTOR_ELT(a, 1);
        /* ABI 10 (decision (c)): the array's form (R/model.R `.ml_function_array`'s 4th word): "text", R's characters
         * (labels of a metric on str labels: MOJOLEARN_DTYPE_TEXT, rank 1, packed once by ml_text); "int64", a
         * bit64::integer64 vector whose doubles ARE the int64 words (MOJOLEARN_DTYPE_I64 exactly, no copy) */
        const char *form = XLENGTH(a) == 4 ? ml_string(VECTOR_ELT(a, 3), "an array's form") : "";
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
        if (!strcmp(form, "none")) {
            /* lane last-g2 (core11 R7): an ARRAY LIST's NULL item, an entry with no data and RANK 0 (core12: the one
             * None form; R/model.R sends shape integer(0)); the core refuses it in the list's words
             * ("none_item_text") or reads it as its spec says */
            adata[i] = NULL;
            adtypes[i] = MOJOLEARN_DTYPE_F64;
        } else if (!strcmp(form, "table")) {
            /* lane forms-c (ABI 15): a data frame given as an array (a fit's eval_set X): the table X's form (ml_table),
             * rank 2, rows x cols, MOJOLEARN_X_TABLE; the core refuses a table given as any other array in words */
            int64_t trows = 0, tcols = 0, tdtype = 0;
            adata[i] = ml_table(data, &trows, &tcols, &tdtype);
            adtypes[i] = tdtype;
        } else if (!strcmp(form, "text")) {
            if (TYPEOF(data) != STRSXP || aranks[i] != 1) Rf_error("mojolearn: %s: a text array is a character vector", akeys[i]);
            int64_t count = 0;
            adata[i] = ml_text(data, akeys[i], &count);
            adtypes[i] = MOJOLEARN_DTYPE_TEXT;
        } else if (!strcmp(form, "int64")) {
            if (TYPEOF(data) != REALSXP) Rf_error("mojolearn: %s: an int64 array is a bit64::integer64 vector", akeys[i]);
            /* (described as R holds it, column-major: lane last-g2, the dense pointer deleted) */
            adata[i] = (const void *)ml_strided((const void *)REAL(data), MOJOLEARN_DTYPE_I64, 0, aranks[i], extents,
                                                (int64_t)sizeof(double), 1);
            adtypes[i] = MOJOLEARN_LAYOUT_STRIDED;
        } else if (form[0] != '\0') {
            /* (lane thin8-g2, capi-root2 g2 #1 / R5: the "i64" form, a ragged X's ids made int64 here, is deleted: the
             * ids go as R holds them, double or int32, below, and the core casts them once in its parallel join) */
            /* ABI 11 (THE ONE dtype table; GEN's R glue need (d), lane AUDIT-W2-CAPI: the forms R/model.R
             * `.ml_function_array` tags reached the double / integer branches below, so a complex or raw array was
             * refused and a date-time went as float64 seconds * 1e9): each converted ONCE into the core's dtype */
            R_xlen_t m = XLENGTH(data);
            if ((!strcmp(form, "c128") || !strcmp(form, "c64")) && TYPEOF(data) == CPLXSXP) {
                /* R's Rcomplex is the (re, im) float64 pair: no copy. adapters3 (design-choices W3): a "c64" array goes
                 * as R holds it too, C128; the core rounds C128 to C64 once (core/function_call.mojo `complex_cast`).
                 * (Deleted: the adapter's float32 narrowing and its range check.) */
                adata[i] = (const void *)COMPLEX(data);
                adtypes[i] = MOJOLEARN_DTYPE_C128 | layout;
            } else if (!strcmp(form, "f32io") && (TYPEOF(data) == REALSXP || TYPEOF(data) == INTSXP)) {
                /* lane adapt2: a held INOUT array the core writes in place as float32 row-major (R has no float32
                 * vector): one narrowing, written back below. (thin6-g2b: the "f32" form of any other float32 array is
                 * gone: R sends its doubles and the core casts once.) */
                float *vals = (float *)ml_alloc((int64_t)(m > 0 ? m : 1), sizeof(float));
                const double *rv = TYPEOF(data) == REALSXP ? REAL(data) : NULL;
                const int *iv = rv == NULL ? INTEGER(data) : NULL;  /* taken once */
                for (R_xlen_t k = 0; k < m; k++) {  /* one narrowing of the array's elements */
                    vals[k] = rv != NULL ? (float)rv[k] : (iv[k] == NA_INTEGER ? NAN : (float)iv[k]);
                }
                adata[i] = vals;
                adtypes[i] = MOJOLEARN_DTYPE_F32 | layout;
                if (!strcmp(form, "f32io") && rv != NULL) {
                    /* lane adapt2: a held INOUT array (a double vector the model's environment holds, never the
                     * caller's): written back after the call */
                    ab->back_data[ab->n_back] = data;
                    ab->back_vals[ab->n_back] = vals;
                    ab->n_back++;
                }
            } else if ((!strcmp(form, "f32") || !strcmp(form, "f16")) && TYPEOF(data) == RAWSXP) {
                /* lane w22-r: R's float32 / float16 value (R/model.R `as_float32`, `as_float16`): its IEEE bytes in R's
                 * column-major order, by pointer, no cast (a float32-only function refuses float64 by design) */
                int64_t code = form[1] == '3' ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F16, count = 1;
                for (int64_t k = 0; k < aranks[i]; k++) count *= extents[k];  /* (the array's axes) */
                if ((int64_t)m != count * (int64_t)ml_elem(code)) {
                    Rf_error("mojolearn: %s: a %s value holds %lld bytes, its extents %lld elements", akeys[i],
                             form[1] == '3' ? "float32" : "float16", (long long)m, (long long)count);
                }
                adata[i] = (const void *)RAW(data);
                adtypes[i] = code | layout;
                ab->floats = 1;
            } else if (!strcmp(form, "u8") && TYPEOF(data) == RAWSXP) {
                adata[i] = (const void *)RAW(data);    /* R's raw bytes are uint8: no copy */
                adtypes[i] = MOJOLEARN_DTYPE_U8 | layout;
            } else if (!strcmp(form, "bool") && TYPEOF(data) == LGLSXP) {
                /* ABI 14 (lane adapters2, row 11): R's logicals (int32 each) as MOJOLEARN_DTYPE_BOOL, one byte each */
                unsigned char *flags = (unsigned char *)ml_alloc((int64_t)(m > 0 ? m : 1), 1);
                const int *lv = LOGICAL(data);  /* taken once */
                for (R_xlen_t k = 0; k < m; k++) {  /* one narrowing, NA refused */
                    if (lv[k] == NA_LOGICAL) Rf_error("mojolearn: %s holds NA: a logical array is TRUE / FALSE", akeys[i]);
                    flags[k] = lv[k] != 0;
                }
                adata[i] = flags;
                adtypes[i] = MOJOLEARN_DTYPE_BOOL | layout;
            } else if ((!strcmp(form, "i8") || !strcmp(form, "u32")) &&
                       (TYPEOF(data) == INTSXP || TYPEOF(data) == REALSXP)) {
                /* adapters3 (design-choices W5): an int8 / uint32 array goes in the dtype R holds it in (int32, or
                 * double), by pointer; the core converts it and checks its range ONCE (THE ONE dtype table) and refuses
                 * a value out of range in its words. (Deleted: the adapter's per-element narrowing and range check.) */
                if (TYPEOF(data) == INTSXP) {
                    adata[i] = (const void *)INTEGER(data);
                    adtypes[i] = MOJOLEARN_DTYPE_I32 | layout;
                } else {
                    adata[i] = (const void *)REAL(data);
                    adtypes[i] = MOJOLEARN_DTYPE_F64 | layout;
                }
            } else if (!strcmp(form, "datetime") && TYPEOF(data) == REALSXP) {
                /* adapters5 (core-asks CA-1): R's POSIXct SECONDS since 1970 by pointer as ONE strided descriptor of
                 * MOJOLEARN_DTYPE_DATETIME_F64, unit 7 ('s'), count 1, in R's column-major order at any rank when
                 * R/model.R says so (its third word), else C order; the core converts once to int64 nanoseconds
                 * (core/admission_array.mojo admission_datetime_f64_ns: whole seconds and the fraction apart, NaN
                 * NaT, outside int64 refused in words). Deleted: this glue's per-element conversion and its buffer.
                 * The descriptor lives in R_alloc memory until the .Call returns (after the call). */
                int colmajor = Rf_asLogical(VECTOR_ELT(a, 2)) == TRUE;
                mojolearn_strided *d = ml_strided((const void *)REAL(data), MOJOLEARN_DTYPE_DATETIME_F64, 0, aranks[i],
                                                  extents, (int64_t)sizeof(double), colmajor);
                d->unit = 7;
                d->count = 1;
                adata[i] = (const void *)d;
                adtypes[i] = MOJOLEARN_LAYOUT_STRIDED;
            } else {
                Rf_error("mojolearn: %s: an array of form '%s' does not hold that R type", akeys[i], form);
            }
            if (strcmp(form, "datetime") != 0 && strcmp(form, "f32io") != 0) {
                /* lane thin8-g2 (mrun-g2's R gap): a complex / raw / logical / int8 / uint32 array AS R HOLDS IT,
                 * column-major: its element pointer above, described once (`ml_strided`); R/model.R's row-major aperm
                 * copy is deleted. Lane last-g2 (core11 py-thin R3: a block entry is admitted from its descriptor):
                 * every rank, the dense pointer of rank 1 and 2 beside it deleted. ("f32io" stays a dense float32
                 * buffer: the core writes it in place.) Lane w22-r: the element's bytes from the header's one width table
                 * (ml_elem; a float16 value is 2), not a table of its own. */
                int64_t code = adtypes[i] & 255;
                adata[i] = (const void *)ml_strided(adata[i], code, 0, aranks[i], extents, (int64_t)ml_elem(code), 1);
                adtypes[i] = MOJOLEARN_LAYOUT_STRIDED;
            }
        } else if (TYPEOF(data) == REALSXP || TYPEOF(data) == INTSXP) {
            /* lane thin8-g2 (mrun-g2's R gap): an array AS R HOLDS IT, column-major: one strided descriptor of R's
             * doubles or int32 (`ml_strided`), the core takes a dense one by pointer and converts any other once.
             * (Deleted: R/model.R `.ml_function_array`'s row-major aperm copy; lane last-g2, core11 py-thin R3: the
             * dense pointer of rank 1 and 2 beside the describer.) */
            int ints = TYPEOF(data) == INTSXP;
            adata[i] = (const void *)ml_strided(ints ? (const void *)INTEGER(data) : (const void *)REAL(data),
                                                ints ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64, 0, aranks[i], extents,
                                                ints ? (int64_t)sizeof(int) : (int64_t)sizeof(double), 1);
            adtypes[i] = MOJOLEARN_LAYOUT_STRIDED;
        } else {
            Rf_error("mojolearn: %s: an array is a double or integer vector", akeys[i]);
        }
    }
    ab->n = na;
    ab->keys = akeys;
    ab->data = adata;
    ab->ranks = aranks;
    ab->shapes = ashapes;
    ab->dtypes = adtypes;
}

static SEXP ml_function_call_body(int64_t id, ml_named *vp, ml_arrays *ab, SEXP raw_fields, SEXP by_key) {
    ml_named v = *vp;
    int64_t na = ab->n;
    const char **akeys = ab->keys;
    const void **adata = ab->data;
    int64_t *aranks = ab->ranks;
    const int64_t **ashapes = ab->shapes;
    int64_t *adtypes = ab->dtypes;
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
        /* THE TEXT BUFFER PROTOCOL (ABI 9 amended; ML_TEXT_READ): a name that does not fit ML_NAME_CAP is asked again
         * at its length (one call for every name that fits, the common case) */
        int64_t dtype = 0, rank = 0, length = 0, rc = 0;
        ML_TEXT_READ(rc, oname[k], length, ML_NAME_CAP,
                     mojolearn_function_output(id, k, ML_TB, ML_TC, &length, &okind[k], &dtype, &rank));
        if (rc != 0) ml_raise_core("function_output", rc);
    }
    /* lane behind-c-b (E4, mojolearn_function_call_form): every output sized AND formed for these values and arrays in
     * one call (its dtype following an input array's where it does): MOJOLEARN_CALL_FORM_DST a dst to allocate,
     * _RESULT read from the RESULT, _NONE absent for these values, _SCALAR a number in `values`. (Deleted: the
     * mojolearn_function_outputs call, the kind / dtype -1 / rank -1 / unknown-extent dst rule, and the RESULT's
     * "@present" read after the call: two C calls.) */
    int64_t *sforms = (int64_t *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(int64_t));
    ML_CHECK("function_call_form", mojolearn_function_call_form(id, v.n, v.keys, v.kinds, v.numbers, v.integers,
                                                                v.texts, v.tuples, v.handles, na, akeys, aranks,
                                                                ashapes, adtypes, sranks, sshapes, sdtypes, sforms));
    /* an output the core forms DST of rank 0-2 is written by the core into its R object (R's layout, converted once);
     * one R holds no array of (rank above 2, text, bytes, complex, state handles) and every other output is kept in the
     * RESULT and copied out after */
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
        /* a TEXT or BYTE output stays in the RESULT too: it is copied as stored (ml_result_field) */
        /* (ABI 11: a complex output too: read from the RESULT as R complex) */
        /* (wave 2, box job cpc1-0080: an int8 / int16 / uint16 / uint32 output, quantize_int8's codes, is written by
         * the core into a dst of its own dtype only ("its dst is of that dtype only, not float64"), which R has no
         * vector of: kept in the RESULT and read from it as R's numbers, as a uint8 one is) */
        if (sforms[k] != MOJOLEARN_CALL_FORM_DST || sranks[k] > 2 || sdtypes[k] == MOJOLEARN_DTYPE_TEXT ||
            sdtypes[k] == MOJOLEARN_DTYPE_U8 || sdtypes[k] == MOJOLEARN_DTYPE_C64 || sdtypes[k] == MOJOLEARN_DTYPE_C128 ||
            sdtypes[k] == MOJOLEARN_DTYPE_I8 || sdtypes[k] == MOJOLEARN_DTYPE_I16 || sdtypes[k] == MOJOLEARN_DTYPE_U16 ||
            sdtypes[k] == MOJOLEARN_DTYPE_U32 ||
            /* (wave 17, r.log linalg.to_bf16: a bfloat16 output, its uint16 words, is written into a dst of its own
             * dtype only, as int8 / uint32 are: kept in the RESULT and read from it) */
            sdtypes[k] == MOJOLEARN_DTYPE_BF16 ||
            sdtypes[k] == MOJOLEARN_DTYPE_ESTIMATOR) {  /* ABI 11: a NEW state handle, adopted (ml_result_states) */
            continue;
        }
        int64_t rows = sranks[k] >= 1 ? s[0] : 1, cols = sranks[k] == 2 ? s[1] : 1;
        void *dst = NULL;
        int64_t dst_dtype = 0;
        SEXP obj;
        if (ab->floats && (sdtypes[k] == MOJOLEARN_DTYPE_F32 || sdtypes[k] == MOJOLEARN_DTYPE_F16)) {
            /* lane w22-r: a call given a float32 / float16 value answers its float32 / float16 output in one, written
             * by the core in its own dtype, column-major (ml_float_value) */
            obj = ml_float_value(sdtypes[k], sranks[k], s, rows * cols);
            dst_dtype = sdtypes[k] | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
            dst = (void *)RAW(obj);
        } else {
            obj = ml_result(rows, cols, sdtypes[k] == MOJOLEARN_DTYPE_I32 ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64,
                            &dst_dtype, &dst);
            if (sranks[k] < 2) Rf_setAttrib(obj, R_DimSymbol, R_NilValue); /* a vector (or one number) */
        }
        SET_VECTOR_ELT(out, (R_xlen_t)k, obj);
        UNPROTECT(1); /* obj: held by `out` */
        dsts[k] = dst;
        dranks[k] = sranks[k];
        dshapes[k] = s;
        ddtypes[k] = dst_dtype;
    }
    double *values = (double *)ml_alloc(n_out > 0 ? n_out : 1, sizeof(double));
    int64_t result = 0;
    /* lane predict-cache: a function may fit or change the models it is given: the kept forms go stale (ml_formed; R
       runs one .Call at a time, so marking them before the call is the same as after) */
    ml_state_may_change();
    ML_CHECK("function_call", mojolearn_function_call(id, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                      v.tuples, v.handles, na, akeys, adata, aranks, ashapes, adtypes,
                                                      n_out,
                                                      (void *const *)dsts, dranks, dshapes, ddtypes, values, n_out,
                                                      &result));
    /* (lane adopt-r-matlab, audit r8-jrlo: the result held by its guard while R allocates the outputs read from it) */
    SEXP held = result != 0 ? ml_result_hold(result) : PROTECT(R_NilValue);
    /* an output absent for these values stays NULL: its scalar's NaN and its dst's bytes are not read. Absent BEFORE the
     * call: MOJOLEARN_CALL_FORM_NONE (lane behind-c-b, E4). Absent only AFTER it (a "none_when_result" scalar:
     * CatBoost's learning_rate when has_rate is 0; an "entry_omits" array: lfilter's zf without zi): the RESULT's uint8
     * "@present", one byte per visible output, kept by the core only when one is absent (audit of lane behind-c-b:
     * restored; a SCALAR keeps its slot whether it exists or not). A RESULT without the field has every output. Lane
     * fields-form: the RESULT's form words and directory in ONE call (mojolearn_result_read), made once per call that
     * kept a RESULT; "@present" is a form field of it, copied from its stored bytes (was a shape probe and a get, then
     * the form call, then the directory call). */
    unsigned char *present = NULL;
    int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    ml_dir d = {0, 0, NULL, NULL};
    if (result != 0) {
        ml_result_dir(result, form, &d);
        int64_t pk = -1;
        for (int64_t i = d.count; i < d.listed; i++) {
            const char *field = ml_dir_name(&d, i);
            if (!strcmp(field, "@present")) pk = i;
            else if (!strncmp(field, "@given.", 7)) {
                /* Keep the core's parameter name in the slot. R resolves the
                 * original object before adopting any newly owned handle. */
                const int64_t *w = d.words + ML_FW * i;
                for (int64_t k = 0; k < n_out; k++) {
                    if (!strcmp(oname[k], field + 7)) {
                        SET_VECTOR_ELT(out, k, Rf_mkString((const char *)(intptr_t)w[12]));
                        break;
                    }
                }
            }
        }
        if (pk >= 0) {
            const int64_t *pw = d.words + ML_FW * pk;
            int64_t pn = pw[11] < n_out ? pw[11] : n_out;
            present = (unsigned char *)ml_alloc(n_out > 0 ? n_out : 1, 1);
            memset(present, 1, (size_t)(n_out > 0 ? n_out : 1));
            if (pn > 0 && pw[12] != 0) memcpy(present, (const void *)(intptr_t)pw[12], (size_t)pn);
        }
    }
    int64_t scalar = 0;
    int any_keyed = 0, n_protect = 3;
    /* lane w22-r: given a float value, every float32 / float16 field read below is one too (ml_result_field_w) */
    int fl = ab->floats ? ML_LIST_FLOAT : 0;
    for (int64_t k = 0; k < n_out; k++) {
        if (sforms[k] == MOJOLEARN_CALL_FORM_NONE || (present != NULL && present[k] == 0)) {
            if (okind[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) scalar++;
            SET_VECTOR_ELT(out, (R_xlen_t)k, R_NilValue);  /* absent for these values: NULL */
            continue;
        }
        if (okind[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            double x = values[scalar++];
            if (TYPEOF(VECTOR_ELT(out, k)) == STRSXP) continue;  /* caller's model */
            /* thin6-g2 (thin6-core M3): a scalar flag output is answered as MOJOLEARN_DTYPE_BOOL, value word 0 / 1: R's
             * logical by that dtype word (model.R's "bools" map of the manifest's list is deleted) */
            if (sdtypes[k] == MOJOLEARN_DTYPE_BOOL) SET_VECTOR_ELT(out, (R_xlen_t)k, Rf_ScalarLogical(x != 0.0));
            else if (sdtypes[k] >= 0) SET_VECTOR_ELT(out, (R_xlen_t)k, Rf_ScalarReal(x)); /* absent: NULL */
            continue;
        }
        int keyed = 0;
        for (R_xlen_t j = 0; j < XLENGTH(by_key); j++) keyed |= !strcmp(CHAR(STRING_ELT(by_key, j)), oname[k]);
        any_keyed |= keyed;
        if (keyed && result != 0) {
            /* adapters4 (genfix4 G4-1): one field per key, named by the key, each in its own dtype and rank: every
             * RESULT field no output of the function names, as a named list in the RESULT's order (audit adopt-r-matlab:
             * from the directory, read once per call; was the count, then a name call and four per field) */
            int64_t n_keyed = 0;
            int64_t *fat = (int64_t *)ml_alloc(d.count > 0 ? d.count : 1, sizeof(int64_t));
            for (int64_t i = 0; i < d.count; i++) {
                const char *name = ml_dir_name(&d, i);
                int named = 0;  /* (ABI 15: the core's public names only; no '@' / notices filter here) */
                for (int64_t q = 0; q < n_out && !named; q++) named = !strcmp(name, oname[q]);
                if (!named) fat[n_keyed++] = i;
            }
            SEXP fields = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_keyed));
            SEXP fields_names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n_keyed));
            for (int64_t i = 0; i < n_keyed; i++) {
                SET_STRING_ELT(fields_names, (R_xlen_t)i, Rf_mkCharCE(ml_dir_name(&d, fat[i]), CE_UTF8));
                SET_VECTOR_ELT(fields, (R_xlen_t)i, ml_result_field_at(result, &d, fat[i], fl));
            }
            Rf_setAttrib(fields, R_NamesSymbol, fields_names);
            SET_VECTOR_ELT(out, (R_xlen_t)k, fields);
            UNPROTECT(2);
            continue;
        }
        /* (an ENTRY-TYPED output, "dtype": "entry" (accuracy_score's score, the confusion matrices), exists and is read
         * from the RESULT below; an absent one is NONE above: lane behind-c-b, E4, the sizing's "rank 0, dtype -1"
         * test of absence deleted) */
        if (dsts[k] != NULL || result == 0) continue;
        /* (lane adapters-thin K3: an output with no field of its own name, a nested output read from "ml_tree" below
         * or a sizes output the core left out, stays NULL here; audit adopt-r-matlab: looked up in the directory, no
         * shape call) */
        int64_t at = -1;
        for (int64_t i = 0; i < d.count && at < 0; i++) {  /* (the RESULT's few names) */
            if (!strcmp(ml_dir_name(&d, i), oname[k])) at = i;
        }
        if (at < 0) continue;
        /* kept in the RESULT: one copy in R's dtype and layout (ml_result_field: a TEXT field, get_feature_names_out's
         * names, as a character vector, ABI 10 decision (a); rank above 2 the R array, column-major) */
        int raw = 0;
        for (R_xlen_t j = 0; j < XLENGTH(raw_fields); j++) raw |= !strcmp(CHAR(STRING_ELT(raw_fields, j)), oname[k]);
        SET_VECTOR_ELT(out, (R_xlen_t)k, raw ? ml_result_raw_at(result, &d, at) : ml_result_field_at(result, &d, at, fl));
    }
    if (result != 0 && !any_keyed) {
        /* (wave 2, the reader rule of the Go, Rust, Lean and Mojo adapters' every_field) every public RESULT field no
         * output names, and no dotted part of a nested one, is one more output of its own name (lowbit.pack / unpack's
         * w and b beside 'weights', deeponet_backward's branch_weights_0: 'no output named w'). From the directory read
         * once per call; a fields-by-key output already answers those fields, so none is added then. */
        int64_t n_extra = 0;
        int64_t *extra = (int64_t *)ml_alloc(d.count > 0 ? d.count : 1, sizeof(int64_t));
        for (int64_t i = 0; i < d.count; i++) {  /* (the RESULT's few names) */
            const char *name = ml_dir_name(&d, i);
            if (strchr(name, '.') != NULL) continue;
            int named = 0;
            for (int64_t q = 0; q < n_out && !named; q++) named = !strcmp(name, oname[q]);
            if (!named) extra[n_extra++] = i;
        }
        if (n_extra > 0) {
            SEXP out2 = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)(n_out + n_extra)));
            SEXP names2 = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)(n_out + n_extra)));
            n_protect += 2;
            for (int64_t k = 0; k < n_out; k++) {
                SET_VECTOR_ELT(out2, (R_xlen_t)k, VECTOR_ELT(out, (R_xlen_t)k));
                SET_STRING_ELT(names2, (R_xlen_t)k, STRING_ELT(out_names, (R_xlen_t)k));
            }
            for (int64_t e = 0; e < n_extra; e++) {
                SET_STRING_ELT(names2, (R_xlen_t)(n_out + e), Rf_mkCharCE(ml_dir_name(&d, extra[e]), CE_UTF8));
                SET_VECTOR_ELT(out2, (R_xlen_t)(n_out + e), ml_result_field_at(result, &d, extra[e], fl));
            }
            out = out2;
            out_names = names2;
        }
    }
    if (result != 0) {
        /* ABI 15 (lane adapters-thin K3): a NESTED result (a cut output's "<out>.<j>", a list output's "<out>.<i>")
         * rides whole on attr "ml_tree" (ml_result_list: its fields and form); R/model.R reads each nested output by
         * its name with `.ml_result_read` (no cut, no "<list>_<name>_<i>" parsing). Its form from the one read above.
         * (wave 5, r.log neighbors_graph / spatial_neighbors / shared_neighbors_graph: an output kept only as dotted
         * fields, a CSR output's .indptr / .indices / .data / .shape, rides too though the form names no nesting: the
         * tree was never attached and R/model.R answered 'no output named distances.indptr'. One scan of the
         * RESULT's few names, only when the form names none.) */
        int dotted = form[2] != 0;
        for (int64_t i = 0; i < d.count && !dotted; i++) dotted = strchr(ml_dir_name(&d, i), '.') != NULL;
        if (dotted) {
            SEXP tree = PROTECT(ml_result_list_of(result, ML_LIST_DOTTED | fl, form, &d));
            Rf_setAttrib(out, Rf_install("ml_tree"), tree);
            UNPROTECT(1);
        }
        ml_result_notices(out, result);
    }
    ml_result_release(held);
    Rf_setAttrib(out, R_NamesSymbol, out_names);
    UNPROTECT(n_protect);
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

/* FIT the state on X (and y as R holds it: the core encodes a classifier's labels, text or numbers). fit_output 0:
 * returns NULL; else the operation whose output for the training rows the fit also writes, SIZED BY THE CORE (ABI 9
 * amended, the two-call protocol: asked of this UNFITTED state with the fit's own arguments, lane behind-c-b E2
 * `ml_call_form`; the member answers from its constructor words, KMeans' n_clusters, or refuses in its words),
 * allocated here as that R matrix and written by the core. keywords: NULL, or the fit method's keywords as named
 * values (list(keys, kinds, numbers, integers, bits, texts, tuples): R/model.R `.ml_values`), checked by the core
 * at their stages (ABI 6). ABI 10 (lane A3-R): X is R's matrix, a sparse matrix of the Matrix package (ml_sparse, no
 * copy) or NULL (a fit without X: a forecaster's series, a label transformer's labels); `flags` (a double: it may
 * carry bit 16 and above) is 0 for FIT or MOJOLEARN_OP_PARTIAL_FIT (partial_fit: one more batch over the SAME state),
 * plus MOJOLEARN_X_STEPS(t) for a rank-3 X (R/model.R `.ml_x3`). Lane behind-c-b (E1): ONE mojolearn_member_call_named
 * (was mojolearn_member_fit, or call_named for an output in a RESULT). */
static SEXP ml_result_fields(int64_t result); /* below, with the RESULT fields */
static SEXP ml_result_fields_as(int64_t result, int ints); /* below, with the RESULT fields */

/* ABI 14 (lane adapters2, rows 5, 7): an output the core presents in a RESULT (CALL_FORM_RESULT: the TEXT labels of a
 * classifier fitted on text; ABI 15, lane adapters-thin K2: CALL_FORM_LIST, one array per output of a fit of several)
 * as the RESULT's fields with its form (ml_result_fields: attr "ml_form"), the RESULT freed; R/model.R
 * `.ml_form_answer` reads it with the one nested reader (VALUE the one field, a LIST the list of arrays). */
#define ML_RESULT_FORMED(f) ((f) == MOJOLEARN_CALL_FORM_RESULT || (f) == MOJOLEARN_CALL_FORM_LIST)
static SEXP ml_first_field(int64_t result) {
    return ml_result_fields(result);
}

/* lane behind-c-b (E2): THE FORM OF THE COMING CALL (mojolearn_member_call_form), asked with the call's OWN op, flags,
 * X, y (its dtype word as the call passes it) and keyword count: form[0 .. 7] the member's rows, cols, dtype, rank,
 * extents and call form (a call given keywords that size its answer is formed MOJOLEARN_CALL_FORM_RESULT by the core),
 * form[8 .. 16] the answer's rank and extents in X's terms. A fit output's ask is op FIT with the output in the flags'
 * query field. One call, as the ask it replaces. (Deleted: the output_form and output_form_x entries chosen here
 * by the method data's `xform`, MOJOLEARN_SIZE_FIT_OUTPUT, `ml_step_width`, the X-less rows rule, the targets word, the
 * KEYWORDS rule.) */
static void ml_call_form(ml_handle *h, int64_t op, int64_t flags, const void *xv, int64_t rows, int64_t cols,
                         int64_t x_dtype, const void *yv, int64_t ny, int64_t ycols, int64_t y_dtype, int64_t n_kw,
                         int64_t *form) {
    ML_CHECK("call_form", mojolearn_member_call_form(h->family, h->state, op, flags, xv, rows, cols, x_dtype, yv, ny,
                                                     ycols, y_dtype, n_kw, form));
}

/* thin5-g2 (R's presentation of an answer in X's terms, a method stating an x form: the generated method data's
 * `xform = TRUE`): 1 when the answer is one R dst of form[0] x form[1] read column-major as R holds it (a vector: rank 0
 * or 1 of one row or one column; a matrix at the member's own rows x cols), 0 when it is read from the call's RESULT,
 * which the core lays out in X's terms and R reads at any rank (an array of rank 3 .. 8; a matrix of another shape; a
 * RESULT form). Nothing reshaped here; no core call (lane behind-c-b: the ask is `ml_call_form`'s). */
/* (wave 32: every call given a described X is presented in X's terms, as Python's `_empty(form[9:...])` and Julia's
 * `_form_x_array` present it; the method data's `xform` that limited it to the methods stating an x form no longer
 * reaches the glue. A rank-1 answer of rows x cols values, the core's one vector in row-major order (one code per time
 * step), is that vector dst as before, never a RESULT read: the third test, one compare.) */
static int ml_x_terms_dst(const int64_t *form) {
    if (ML_RESULT_FORMED(form[7])) return 0;
    if (form[8] <= 1) return form[0] <= 1 || form[1] <= 1 || (form[8] == 1 && form[9] == form[0] * form[1]);
    return form[8] == 2 && form[9] == form[0] && form[10] == form[1];
}

/* A y's dtype word with MOJOLEARN_LAYOUT_Y_MATRIX when R holds it as a matrix (ABI 14: a dense y of rank 2 is a matrix
 * even of one column; the core keeps the rank with the fit). */
static int64_t ml_y_word(SEXP y, int64_t y_dtype) {
    if (Rf_isNull(y)) return -1;
    SEXP dim = Rf_getAttrib(y, R_DimSymbol);
    return (TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2) ? (y_dtype | MOJOLEARN_LAYOUT_Y_MATRIX) : y_dtype;
}

/* THE ONE MEMBER CALL (lane adopt-r-matlab; behind-c-b AUDIT (6): R's call side repeated the 37-argument call, its
 * input packing and its check at seven call sites in ml_fit, ml_call, ml_call_named and ml_call_rich). A call's inputs
 * (ml_inputs_of: X as R holds it, y with its matrix word for a fit, the weights) and its keywords (ml_keywords_of) are
 * packed once each, then ml_member_call makes the ONE mojolearn_member_call_named, asks for the call's warnings
 * (MOJOLEARN_CALL_NOTICES) and raises a refusal (ml_member_call_rc's answer). The four .Call entries keep only what differs: what the
 * call answers (a dst sized by the core, a RESULT, a score) and how R wraps it. C calls per operation unchanged. */
typedef struct {
    ml_sparse_counted sp; /* (a sparse X's descriptor: `x` may point into it) */
    const void *x;
    int64_t rows, cols, x_dtype;
    const void *y;
    int64_t ny, ycols, y_dtype;
    const void *w;
    int64_t nw, w_dtype;
} ml_inputs;

static void ml_inputs_of(int64_t op, SEXP X, SEXP y, SEXP weights, ml_inputs *in) {
    in->x = ml_x(X, &in->sp, &in->rows, &in->cols, &in->x_dtype);
    in->ny = 0;
    in->ycols = 0;
    in->y_dtype = MOJOLEARN_DTYPE_F32;
    in->y = ml_y(y, &in->ny, &in->ycols, &in->y_dtype);
    /* ABI 14 (row 4) / ABI 15 (lane forms-c item 2a): a FIT's y R holds as a matrix carries MOJOLEARN_LAYOUT_Y_MATRIX
       (the core keeps the rank with the fit; an (n, 1) matrix for a vector-y method raises its DataConversionWarning) */
    if (in->y != NULL && (op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT)) in->y_dtype = ml_y_word(y, in->y_dtype);
    in->nw = 0;
    in->w_dtype = 0;
    in->w = ml_weights(weights, &in->nw, &in->w_dtype);
}

/* A call's keywords (NULL: none) as R/model.R `.ml_values` sorts them: `parts` 7 (a fit's: no nested models) or 8
 * (their states too, laid in by ml_handles_of). */
static void ml_keywords_of(SEXP keywords, R_xlen_t parts, ml_named *kw) {
    ml_named none = {0, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    *kw = none;
    if (Rf_isNull(keywords)) return;
    if (TYPEOF(keywords) != VECSXP || XLENGTH(keywords) != parts) Rf_error("mojolearn: the call's keywords are malformed");
    ml_named_of(VECTOR_ELT(keywords, 0), VECTOR_ELT(keywords, 1), VECTOR_ELT(keywords, 2), VECTOR_ELT(keywords, 3),
                VECTOR_ELT(keywords, 4), VECTOR_ELT(keywords, 5), VECTOR_ELT(keywords, 6), 0, kw);
    if (parts == 8) ml_handles_of(VECTOR_ELT(keywords, 7), kw);
}

/* A PLAIN call (lane predict-cache): an op that changes no state (predict, predict_proba, decision, score, transform,
 * inverse_transform, predict_std, score_samples, names) with no query word. Every method that changes its state outside
 * a fit carries a query word (a decode session's step / decode / forward / sync_state / close, a layer verb:
 * the JSON files of core/schema/), so a plain call never changes its own form. Two compares. */
static int ml_plain_call(int64_t op, int64_t flags) {
    if ((flags & (int64_t)MOJOLEARN_QUERY_MASK) != 0) return 0;
    return op == MOJOLEARN_OP_PREDICT || op == MOJOLEARN_OP_PREDICT_PROBA || op == MOJOLEARN_OP_DECISION ||
           op == MOJOLEARN_OP_SCORE || op == MOJOLEARN_OP_TRANSFORM || op == MOJOLEARN_OP_INVERSE_TRANSFORM ||
           op == MOJOLEARN_OP_PREDICT_STD || op == MOJOLEARN_OP_SCORE_SAMPLES || op == MOJOLEARN_OP_NAMES;
}

/* The ONE mojolearn_member_call_named, its answer returned (MOJOLEARN_NOTICED recorded in g_ml_noticed and answered 0;
 * any other nonzero answer is the refusal, raised by the caller: ml_member_call, or a kept form's retry, ml_call). */
static int64_t ml_member_call_rc(ml_handle *h, int64_t op, const ml_inputs *in, const ml_named *kw,
                                 const ml_arrays *ab, int64_t n_dst, void *const *dsts, const int64_t *dranks,
                                 const int64_t *const *dshapes, const int64_t *ddtypes, int64_t flags, double *value,
                                 int64_t *result) {
    int arrays = ab != NULL && ab->n > 0;
    int64_t rc = mojolearn_member_call_named(
        h->family, h->state, op, in->x, in->rows, in->cols, in->x_dtype, in->y, in->ny, in->ycols, in->y_dtype, in->w,
        in->nw, in->w_dtype, kw->n, kw->n > 0 ? kw->keys : NULL, kw->kinds, kw->numbers, kw->integers, kw->texts,
        kw->tuples, kw->handles, arrays ? ab->n : 0, arrays ? ab->keys : NULL,
        arrays ? (const void *const *)ab->data : NULL, arrays ? ab->ranks : NULL, arrays ? ab->shapes : NULL,
        arrays ? ab->dtypes : NULL, n_dst, n_dst > 0 ? dsts : NULL, n_dst > 0 ? dranks : NULL,
        n_dst > 0 ? dshapes : NULL, n_dst > 0 ? ddtypes : NULL, flags | MOJOLEARN_CALL_NOTICES, value, result);
    /* lane predict-cache: a call that may change its state marks its kept forms stale (two compares for a plain one;
       audit predict-cache: its own count, not every model's) */
    if (!ml_plain_call(op, flags)) h->form_own++;
    if (rc == MOJOLEARN_NOTICED) {
        g_ml_noticed = 1;
        return 0;
    }
    return rc;
}

static void ml_member_call(ml_handle *h, int64_t op, const ml_inputs *in, const ml_named *kw, const ml_arrays *ab,
                           int64_t n_dst, void *const *dsts, const int64_t *dranks, const int64_t *const *dshapes,
                           const int64_t *ddtypes, int64_t flags, double *value, int64_t *result) {
    int64_t rc = ml_member_call_rc(h, op, in, kw, ab, n_dst, dsts, dranks, dshapes, ddtypes, flags, value, result);
    if (rc != 0) ml_raise_core("member_call_named", rc);
}

/* Compare the admitted shape in place. Only a cache miss copies extents into a slot. */
static int ml_formed(ml_handle *h, int64_t op, int64_t flags, const ml_inputs *in, int64_t n_kw, int64_t *form) {
    int keyed = n_kw == 0 && ml_plain_call(op, flags) && in->x != NULL && in->y == NULL && in->x_dtype == MOJOLEARN_LAYOUT_STRIDED;
    const mojolearn_strided *x_desc = keyed ? (const mojolearn_strided *)in->x : NULL;
    keyed = keyed && x_desc->rank >= 0 && x_desc->rank <= 8;
    int slot = -1;
    size_t bytes = keyed ? (size_t)x_desc->rank * sizeof(int64_t) : 0;
    uint64_t gen = g_ml_form_gen;
    if (keyed) {
        for (int i = 0; i < h->n_forms; i++) {
            ml_kept_form *f = &h->forms[i];
            if (f->op != op || f->flags != flags || f->rank != x_desc->rank ||
                memcmp(f->extents, &x_desc->extent0, bytes) != 0) continue;
            if (f->gen == gen && f->own == h->form_own) {
                memcpy(form, f->form, sizeof f->form);
                return 1;
            }
            slot = i;
            break;
        }
    }
    int64_t ask = keyed ? flags | MOJOLEARN_CALL_KEEP_FORM : flags;
    ml_call_form(h, op, ask, in->x, in->rows, in->cols, in->x_dtype, in->y, in->ny, in->ycols, in->y_dtype, n_kw, form);
    if (keyed && form[16] < 0) {
        if (slot < 0 && h->n_forms < ML_FORM_SLOTS) slot = h->n_forms++;
        if (slot < 0) {
            slot = h->next_form;
            h->next_form = (h->next_form + 1) % ML_FORM_SLOTS;
        }
        ml_kept_form *f = &h->forms[slot];
        f->op = op;
        f->flags = flags;
        f->rank = x_desc->rank;
        memcpy(f->extents, &x_desc->extent0, bytes);
        f->own = h->form_own;
        f->gen = gen;
        memcpy(f->form, form, sizeof f->form);
    }
    return 0;
}

static void ml_forget_forms(ml_handle *h) {
    h->n_forms = 0;
    h->next_form = 0;
}

SEXP ml_fit(SEXP state, SEXP X, SEXP y, SEXP weights, SEXP fit_output, SEXP keywords, SEXP flags_) {
    ml_handle *h = ml_live(state);
    int64_t flags = (int64_t)Rf_asReal(flags_);
    int64_t op = (int64_t)Rf_asInteger(fit_output);
    /* adapters3 (wire6 W6-2): a partial step asks for its warnings; ABI 15 (lane old-python-core r2): a WHOLE fit too
       (an (n, 1) matrix y for a vector-y method: its DataConversionWarning). R/model.R reads a fit's notices after every
       fit (`.ml_warn_notices`), so MOJOLEARN_NOTICED is success here and needs no mark */
    g_ml_noticed = 0;
    /* lane behind-c-b (E1): the fit is ONE mojolearn_member_call_named: op FIT, or PARTIAL_FIT when the caller's flags
       say so; the flags' query field carries the fit output (0: none) */
    int64_t fop = (flags & (int64_t)MOJOLEARN_QUERY_MASK) == MOJOLEARN_OP_PARTIAL_FIT ? MOJOLEARN_OP_PARTIAL_FIT
                                                                                      : MOJOLEARN_OP_FIT;
    flags = (flags & ~(int64_t)MOJOLEARN_QUERY_MASK) | op | MOJOLEARN_CALL_NOTICES;
    /* ABI 14 (row 4): y AS R HOLDS IT, its rank stated (MOJOLEARN_LAYOUT_Y_MATRIX for a matrix); the core routes it by
       the method's schema (labels, targets, as given): ml_inputs_of */
    ml_inputs in;
    ml_inputs_of(fop, X, y, weights, &in);
    ml_named kw;
    ml_keywords_of(keywords, 7, &kw);
    SEXP out = R_NilValue;
    void *dst = NULL;
    int64_t dst_dtype = 0, drank = 2;
    int64_t extent[2] = {0, 0};
    const int64_t *dshape = extent;
    double value = 0.0;
    if (op != 0) {
        /* ASK the PRESENTED FORM (lane behind-c-b, E2: mojolearn_member_call_form, op FIT with the output in the query
           field, from the settings, THIS X and y), ALLOCATE in its dtype, then the fit writes it */
        int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
        ml_call_form(h, fop, flags, in.x, in.rows, in.cols, in.x_dtype, in.y, in.ny, in.ycols, in.y_dtype, kw.n, form);
        if (ML_RESULT_FORMED(form[7])) {
            /* the output is the core's RESULT field (text labels; a list of outputs) */
            int64_t result = 0;
            ml_member_call(h, fop, &in, &kw, NULL, 0, NULL, NULL, NULL, NULL, flags, &value, &result);
            g_ml_noticed = 0;  /* (a fit's notices: read after every fit by R/model.R) */
            return ml_first_field(result);
        }
        out = ml_form_dst(form, form[2], form[3] == 1, &dst_dtype, &dst, &drank, extent);  /* (rank 1: a vector) */
    }
    /* lane behind-c-b (E1; was mojolearn_member_fit with its classes word): the fit and its output's one dst */
    int64_t n_dst = op != 0 ? 1 : 0;
    ml_member_call(h, fop, &in, &kw, NULL, n_dst, (void *const *)&dst, &drank, &dshape, &dst_dtype, flags, &value, NULL);
    g_ml_noticed = 0;  /* (a fit's notices: read after every fit by R/model.R) */
    if (op == 0) return R_NilValue;
    UNPROTECT(1);
    return out;
}

/* One operation over a fitted state: an out_rows x out_cols R matrix (mojolearn_member_outputs: the two-call
 * protocol, asked with this call's flags and rows) written by the core, or (SCORE) one double. y only for SCORE: the
 * labels in the form the fit took them (text: one TEXT buffer; numbers: doubles), or a regressor's targets. A
 * classifier fitted on text labels answers PREDICT with the class INDEX (int32): R/model.R maps it through classes_.
 * ABI 10 (lane A3-R): X dense or sparse (ml_x, no copy); y also for TRANSFORM (a label transformer's labels, text or
 * numbers: header ABI 10); `steps` MOJOLEARN_X_STEPS' t for a rank-3 X (0 a matrix), or-ed into the flags. */
SEXP ml_call(SEXP state, SEXP op_, SEXP X, SEXP y, SEXP query_, SEXP weights, SEXP steps_) {
    ml_handle *h = ml_live(state);
    int64_t op = (int64_t)Rf_asInteger(op_);
    /* ABI 8: the method's query (ml_method's 7th word; -1 none) travels as mojolearn_member_call's flags = query + 1 */
    int64_t query = (int64_t)Rf_asInteger(query_);
    int64_t flags = (query >= 0 ? query + 1 : 0) | MOJOLEARN_X_STEPS((int64_t)Rf_asInteger(steps_));
    /* ABI 8 (lane PASS2-WIRE): sample_weight only for SCORE (R/model.R passes NULL otherwise), cast once by the core */
    ml_inputs in;
    ml_inputs_of(op, X, y, weights, &in);
    ml_named kw;
    ml_keywords_of(R_NilValue, 7, &kw);
    g_ml_noticed = 0;  /* (adapters3, wire6 W6-2: the calls below ask for their warnings, MOJOLEARN_CALL_NOTICES) */
    if (op == MOJOLEARN_OP_SCORE) {
        double value = 0.0;
        /* lane behind-c-b (E1): through mojolearn_member_call_named (was mojolearn_member_call) */
        ml_member_call(h, op, &in, &kw, NULL, 0, NULL, NULL, NULL, NULL, flags, &value, NULL);
        SEXP score = PROTECT(Rf_ScalarReal(value));
        ml_mark_noticed(score);
        UNPROTECT(1);
        return score;
    }
    /* ABI 9 amended (lane P3-W1B): the call's flags size a query method by its own rule (refused in words when the
       inputs do not size it), never by its base operation's width. ABI 14 (lane adapters2, rows 5, 7): the PRESENTED
       form: the labels in the fit's y dtype, or the TEXT labels in a RESULT field (CALL_FORM_RESULT). Lane behind-c-b
       (E2): asked with this call's own arguments (`ml_call_form`; a method without X is sized by y by the core) */
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
    /* lane predict-cache: a plain call's form kept on the model (ml_formed: 1 kept, its call made with CHECK_DST) */
    int kept = ml_formed(h, op, flags, &in, 0, form);
    /* the answer of a described X in X's terms (`ml_x_terms_dst`; lane last-g2: a matrix X is described like every X; a
       sparse or table X as before). Wave 32: for every method (was a method stating an x form only, the `xform`
       argument, so InverseRealSHT's (nlat, nlon) answer was the member's 1 x nlat*nlon, box job cpc1-0097 fn42) */
    int xform = in.x != NULL && (in.x_dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;
    for (;;) {  /* (at most twice: a kept form refused, then the form asked again; lane predict-cache) */
        int to_dst = xform ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7]);
        if (!to_dst) {
            double value = 0.0;
            int64_t result = 0;
            ml_member_call(h, op, &in, &kw, NULL, 0, NULL, NULL, NULL, NULL, flags, &value, &result);
            SEXP first = PROTECT(ml_first_field(result));
            ml_mark_noticed(first);
            UNPROTECT(1);
            return first;
        }
        void *dst = NULL;
        int64_t dst_dtype = 0, drank = 2;
        int64_t extent[2] = {0, 0};
        /* the core's rank: a vector (an answer in X's terms of rank 0 or 1 too: R's number is a vector of one) */
        SEXP out = ml_form_dst(form, form[2], xform ? form[8] <= 1 : form[3] == 1, &dst_dtype, &dst, &drank, extent);
        const int64_t *dshape = extent;
        /* lane behind-c-b (E1): the call and its one dst through mojolearn_member_call_named (was mojolearn_member_call:
           a call with no keyword, one dst and no RESULT runs its body at its cost) */
        if (kept) {
            /* lane predict-cache: a kept form's call; refused, the model's kept forms are dropped and the form asked
               again (its refusal raised, as the uncached call's), then the call made again (its refusal raised) */
            int64_t rc = ml_member_call_rc(h, op, &in, &kw, NULL, 1, (void *const *)&dst, &drank, &dshape, &dst_dtype,
                                           flags | -form[16], NULL, NULL);
            if (rc != 0) {
                if (rc != MOJOLEARN_FORM_STALE) ml_raise_core("member_call_named", rc);
                UNPROTECT(1);
                ml_forget_forms(h);
                kept = ml_formed(h, op, flags, &in, 0, form);
                continue;
            }
        } else {
            ml_member_call(h, op, &in, &kw, NULL, 1, (void *const *)&dst, &drank, &dshape, &dst_dtype, flags, NULL, NULL);
        }
        ml_mark_noticed(out);
        UNPROTECT(1);
        return out;
    }
}

/* ---- RESULT fields (mojolearn_result_*; a method's or a function's outputs kept by the core) ---------------- */

/* NUL-ended UTF-8 values back to back (`bytes` long, every value's NUL included) as a character vector (UTF-8 marked):
 * the split of a TEXT attribute or a TEXT result field, once per read. */
static SEXP ml_split_text(const char *buf, int64_t bytes) {
    if (bytes <= 0) return Rf_allocVector(STRSXP, 0);
    if (buf[bytes - 1] != '\0') Rf_error("mojolearn: a text value does not end with a NUL");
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

/* Bytes 0 / 1 (a Python bool array, stored row-major) as an R logical vector, or matrix when `rank` is 2: a change
 * of type, not a computation (the header's rule for a FLAG attribute, MOJOLEARN_DTYPE_BOOL). */
static SEXP ml_bytes_logical(const unsigned char *buf, int64_t rank, int64_t rows, int64_t cols) {
    int64_t n = rows * cols;
    SEXP out = PROTECT(rank == 2 ? Rf_allocMatrix(LGLSXP, (int)rows, (int)cols) : Rf_allocVector(LGLSXP, (R_xlen_t)n));
    int *dst = LOGICAL(out);
    int64_t r = rank == 2 ? rows : n, c = rank == 2 ? cols : 1;
    for (int64_t i = 0; i < r; i++) {
        for (int64_t j = 0; j < c; j++) dst[j * r + i] = buf[i * c + j] != 0;
    }
    UNPROTECT(1);
    return out;
}

/* ABI 11 (decision (s); AUDIT-W2-GEN R5): a field of NEW state handles (MOJOLEARN_DTYPE_ESTIMATOR: a function that
 * answers an estimator, pharmacometrics.from_nmtran, model_selection.check_cv / get_scorer): each handle the caller's,
 * adopted at once under its class (mojolearn_estimator_class) and family (mojolearn_estimator_describe of that class):
 * one handle its external pointer, several a list of them. A refusal frees the result first; the handles adopted
 * before it are freed by their finalizers. Returned unprotected. */
static SEXP ml_result_states(int64_t result, const char *name, int64_t n) {
    if (n < 0 || n > INT_MAX) {
        ml_result_drop(result);
        Rf_error("mojolearn: the result field %s holds %lld states", name, (long long)n);
    }
    int64_t *handles = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
    int64_t rows = 0, cols = 0, dtype = 0;
    if (n > 0) {
        int64_t rc = mojolearn_result_get(result, name, handles, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    }
    SEXP out = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n));
    for (int64_t i = 0; i < n; i++) {  /* each handle adopted at once (its finalizer frees it) */
        int64_t length = 0, family = -1, kind = -1, params = 0, rc = 0;
        char *cls = NULL;
        ML_TEXT_READ(rc, cls, length, 0, mojolearn_estimator_class(handles[i], ML_TB, ML_TC, &length));
        if (rc == 0) rc = mojolearn_estimator_describe(cls, &family, &kind, &params);
        if (rc != 0) ml_raise_core_freeing("estimator_class", rc, result);
        SET_VECTOR_ELT(out, (R_xlen_t)i, ml_adopt(family, handles[i], cls));
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return n == 1 ? VECTOR_ELT(out, 0) : out;
}

/* Field `name` of RESULT `result` as R holds it, copied once by the core in R's dtype and layout: a TEXT field (names)
 * a character vector; a BYTE field a logical; an int32 field an integer vector / matrix; every other (float32 / float64
 * values, int64 indices and counts: exact below 2^53) a double vector / matrix; rank 0 one number; rank above 2 an R
 * array the core writes column-major (thin4-g2; a complex one too, as two planes: lane adopt-r-matlab, B6 / B7). A
 * refusal frees the result first (ml_raise_core_freeing). Returned unprotected. */
static SEXP ml_result_field_as(int64_t result, const char *name, int how);
static SEXP ml_result_field(int64_t result, const char *name) { return ml_result_field_as(result, name, 0); }

/* Field i's name in a directory (field 0's starts at 0, each later one where the one before ended). */
static const char *ml_dir_name(const ml_dir *d, int64_t i) {
    return d->names + (i == 0 ? 0 : d->words[ML_FW * (i - 1)]);
}

/* The index of field `name` in a directory (a public or a form field), -1 when the read does not list it. */
static int64_t ml_dir_find(const ml_dir *d, const char *name) {
    for (int64_t i = 0; i < d->listed; i++) {  /* (the RESULT's few names) */
        if (!strcmp(ml_dir_name(d, i), name)) return i;
    }
    return -1;
}

/* The form words and the directory of `result` in ONE mojolearn_result_read call (lane fields-form; was
 * mojolearn_result_form, then mojolearn_result_fields), a second only for a RESULT of more than 16 fields or 1024 name
 * bytes (the first answers the sizes). `form` (MOJOLEARN_RESULT_READ_WORDS, may be NULL) receives the form words.
 * R_alloc'd: freed when the .Call returns. A refusal frees the result first. */
#define ML_READ_FIELDS 16   /* the first read's capacity: fields */
#define ML_READ_NAMES 1024  /* and name bytes */
static void ml_dir_finish(int64_t result, int64_t *form, int64_t *words, char *names, ml_dir *d);

static void ml_result_dir(int64_t result, int64_t *form, ml_dir *d) {
    int64_t f[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (form == NULL) form = f;
    int64_t *words = (int64_t *)R_alloc((size_t)ML_READ_FIELDS * ML_FW, sizeof(int64_t));
    char *names = (char *)R_alloc((size_t)ML_READ_NAMES, 1);
    int64_t rc = mojolearn_result_read(result, form, words, ML_READ_FIELDS, names, ML_READ_NAMES);
    if (rc != 0) ml_raise_core_freeing("result_read", rc, result);
    ml_dir_finish(result, form, words, names, d);
}

/* The directory from a first read already made (`form`, `words` of ML_READ_FIELDS fields, `names` of ML_READ_NAMES
 * bytes: ml_result_dir's, or mojolearn_estimator_present_read's / _get_params_read's, the answer and its read in one
 * call): the second read only when the capacity was short. A refusal frees the result first. */
static void ml_dir_finish(int64_t result, int64_t *form, int64_t *words, char *names, ml_dir *d) {
    int64_t rc = 0, cap = 0, bytes = 0;
    if (form[6] == 0) {
        /* (the capacity was short: the sizes the core answered, then the whole read) */
        cap = form[1] + form[4];
        bytes = form[5];
        if (cap < 0 || cap > INT_MAX || bytes < 0 || bytes > INT_MAX) {
            ml_result_drop(result);
            Rf_error("mojolearn: the result answered %lld fields of %lld name bytes", (long long)cap, (long long)bytes);
        }
        words = (int64_t *)R_alloc((size_t)(cap > 0 ? cap : 1) * ML_FW, sizeof(int64_t));
        names = (char *)R_alloc((size_t)(bytes > 0 ? bytes : 1), 1);
        rc = mojolearn_result_read(result, form, words, cap, names, bytes > 0 ? bytes : 1);
        if (rc != 0) ml_raise_core_freeing("result_read", rc, result);
        if (form[6] == 0) {
            ml_result_drop(result);
            Rf_error("mojolearn: the result answered no directory");
        }
    }
    d->count = form[1];
    d->listed = form[1] + form[4];
    d->words = words;
    d->names = names;
}

/* *rows / *cols of a listed field as mojolearn_result_get answers them, from its directory words: rank 0 its element
 * count (the stored bytes over the element's; a handle field one), rank 1 a vector, rank 2 rows x cols (a zero-width
 * field MOJOLEARN_COLS_ZERO_WIDTH), rank above 2 the row-major flat view; a TEXT field its values and its bytes. */
static void ml_w_rows_cols(const int64_t *w, int64_t *rows, int64_t *cols) {
    int64_t dtype = w[1], rank = w[2];
    const int64_t *e = w + 3;
    *cols = 0;
    if (w[13]) {
        *rows = e[0];
        *cols = MOJOLEARN_COLS_ZERO_WIDTH;
    } else if (dtype == MOJOLEARN_DTYPE_TEXT) {
        *rows = rank == 0 ? 1 : e[0];
        *cols = w[11];
    } else if (rank == 0) {
        *rows = dtype == MOJOLEARN_DTYPE_NONE ? 0 : dtype == MOJOLEARN_DTYPE_ESTIMATOR ? 1
                                                                                    : w[11] / (int64_t)ml_elem(dtype);
    } else {
        *rows = e[0];
        if (rank >= 2) {
            int64_t c = 1;
            for (int64_t a = 1; a < rank; a++) c *= e[a];  /* (the field's axes: at most 8) */
            *cols = c;
        }
    }
}

/* The body of every field read: field `name` described by `w` (the directory's MOJOLEARN_RESULT_FIELD_WORDS, or a
 * probe's: ml_result_field_as), `rows` x `cols` as a get answers them. Below. */
static SEXP ml_result_field_w(int64_t result, const char *name, const int64_t *w, int64_t rows, int64_t cols, int how);

/* Field i of a directory read as ml_result_field_as reads it: no name, shape or sizing call (the directory has them). */
static SEXP ml_result_field_at(int64_t result, const ml_dir *d, int64_t i, int how) {
    const int64_t *w = d->words + ML_FW * i;
    int64_t rows = 0, cols = 0;
    ml_w_rows_cols(w, &rows, &cols);
    return ml_result_field_w(result, ml_dir_name(d, i), w, rows, cols, how);
}

/* The stored bytes of a listed field (directory word 12; NULL for a probed field, read with mojolearn_result_get):
 * row-major as stored, readable until mojolearn_result_free. Used only for a read AS STORED of rank 0 / 1, where
 * row-major and R's column-major are the same order. */
static const void *ml_w_stored(const int64_t *w) { return w[12] != 0 ? (const void *)(intptr_t)w[12] : NULL; }

/* An int64 field (`n` elements of rank 0 .. 2) of an attribute's or a parameter's answer (lane adopt-r-matlab, B1 /
 * B4: get_params' ints were an R integer, or a bit64::integer64 beyond R's integers, `.ml_param_value`'s rule): copied
 * once by the core as int64, then an R integer vector when every element fits one (one change of type, as the BOOL
 * field's), else a double vector carrying the exact words in attr "ml_int64" (R/model.R `.ml_result_read` makes a
 * bit64::integer64 of them when bit64 is installed). A refusal frees the result first. Returned unprotected. */
static SEXP ml_result_int64(int64_t result, const char *name, int64_t rank, const int64_t *shape, int64_t n,
                            const void *stored) {
    int64_t *words = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
    int64_t rows = 0, cols = 0, dtype = 0;
    if (n > 0 && stored != NULL && rank <= 1) {
        memcpy(words, stored, (size_t)n * sizeof(int64_t));  /* (audit adopt-r-matlab: as stored, from the directory) */
    } else if (n > 0) {
        int64_t rc = mojolearn_result_get(result, name, words, n * 8, MOJOLEARN_DTYPE_I64 |
                                          (rank == 2 ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0), &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    }
    int fits = 1;
    for (int64_t i = 0; i < n && fits; i++) fits = words[i] > INT_MIN && words[i] <= INT_MAX;  /* (INT_MIN is R's NA) */
    SEXP obj = PROTECT(Rf_allocVector(fits ? INTSXP : REALSXP, (R_xlen_t)n));
    if (fits) {
        int *dst = INTEGER(obj);  /* taken once */
        for (int64_t i = 0; i < n; i++) dst[i] = (int)words[i];
    } else {
        double *dst = REAL(obj);
        for (int64_t i = 0; i < n; i++) dst[i] = (double)words[i];
        SEXP bits = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
        if (n > 0) memcpy(REAL(bits), words, (size_t)n * sizeof(int64_t));
        Rf_setAttrib(obj, Rf_install("ml_int64"), bits);
        UNPROTECT(1); /* bits: held by obj */
    }
    if (rank == 2) {
        SEXP dims = PROTECT(Rf_allocVector(INTSXP, 2));
        INTEGER(dims)[0] = (int)shape[0];
        INTEGER(dims)[1] = (int)shape[1];
        Rf_setAttrib(obj, R_DimSymbol, dims);
        UNPROTECT(1); /* dims: held by obj */
    }
    UNPROTECT(1);
    return obj;
}

/* `how` (ml_result_list's words): ML_LIST_INTS (a container attribute's items, thin-g2 audit; lane adopt-r-matlab: every
 * answer of mojolearn_estimator_present / _get_params): an int64 field of rank 0 .. 2 is an R integer, as every plain
 * attribute read of an int64 is (ml_attribute_value) and as R's `.ml_contain` made a container's "int" items before
 * (as.integer), a bit64 one where it does not fit (ml_result_int64); without it (a method's or a function's RESULT) an
 * int64 field is a double, as before. ML_LIST_GIVEN (lane adopt-r-matlab, core-forms B1 / B3 / B4 and the AUDIT ADDENDA:
 * a MOJOLEARN_DTYPE_ESTIMATOR field of present, get_params or a grid candidate is the handle the caller GAVE, never a
 * new state): its handle words as doubles of class "mojolearn_given_handle", which R/model.R `.ml_given` answers as the
 * R model they came from; never adopted (adopting a given handle would free the caller's state twice). */
static SEXP ml_result_field_as(int64_t result, const char *name, int how) {
    /* (a field read by name without a directory, an '@' form field: its words probed, two calls, no address) */
    int64_t w[ML_FW], rows = 0, cols = 0, dtype = 0, rank = 0;
    memset(w, 0, sizeof w);
    int64_t rc = mojolearn_result_shape(result, name, &rank, w + 3);
    if (rc == 0) rc = mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    w[1] = dtype;
    w[2] = rank;
    w[13] = cols == MOJOLEARN_COLS_ZERO_WIDTH;
    return ml_result_field_w(result, name, w, rows, cols, how);
}

static SEXP ml_result_field_w(int64_t result, const char *name, const int64_t *w, int64_t rows, int64_t cols, int how) {
    int64_t rank = w[2], dtype = w[1], shape[MOJOLEARN_FUNCTION_RANK_MAX];
    memcpy(shape, w + 3, sizeof shape);
    const void *stored = ml_w_stored(w);  /* (audit adopt-r-matlab: a listed field's bytes as stored, else NULL) */
    int64_t rc = 0;
    int ints = (how & ML_LIST_INTS) != 0;
    if (cols == MOJOLEARN_COLS_ZERO_WIDTH && rows >= 0 && rows <= INT_MAX) {
        /* parity-api (2026-12-09): a ZERO-WIDTH field (scikit-learn's (n, 0)): an R matrix of rows x 0, nothing to copy
         * (cols 0 alone is a vector) */
        void *none = NULL;
        int64_t none_dtype = 0;
        SEXP empty = ml_result(rows, 0, dtype == MOJOLEARN_DTYPE_I32 ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64,
                               &none_dtype, &none);
        UNPROTECT(1);
        return empty;
    }
    if (rows < 0 || cols < 0 || rows > INT_MAX || cols > INT_MAX) {
        ml_result_drop(result);
        Rf_error("mojolearn: the result field %s is %lld x %lld", name, (long long)rows, (long long)cols);
    }
    if (dtype == MOJOLEARN_DTYPE_NONE) return R_NilValue; /* ABI 11: Python's None (GEN's R glue need (b)) */
    if (dtype == MOJOLEARN_DTYPE_ESTIMATOR && (how & ML_LIST_GIVEN)) {
        /* (the handles the caller gave: their words, never adopted; R/model.R `.ml_given`) */
        int64_t n = rows * (cols > 0 ? cols : 1);
        int64_t *words = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
        if (n > 0) rc = mojolearn_result_get(result, name, words, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        SEXP given = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
        for (int64_t i = 0; i < n; i++) REAL(given)[i] = (double)words[i];  /* (a handful of handles) */
        Rf_setAttrib(given, R_ClassSymbol, Rf_mkString("mojolearn_given_handle"));
        UNPROTECT(1);
        return given;
    }
    if (dtype == MOJOLEARN_DTYPE_ESTIMATOR) return ml_result_states(result, name, rows * (cols > 0 ? cols : 1));
    if (dtype == MOJOLEARN_DTYPE_I64 && ints && rank <= 2) {
        return ml_result_int64(result, name, rank, shape, rows * (cols > 0 ? cols : 1), stored);
    }
    if (dtype == MOJOLEARN_DTYPE_U8 && ((how & ML_LIST_BYTES) || w[14] == MOJOLEARN_FIELD_BYTES) && rank <= 1) {
        /* (lane adopt-r-matlab, B1: an attribute's bytes, a byte string of a "ragged" list or a "uint8" text, as R's raw
         * vector, as ml_attribute_raw read them: copied as stored; audit adopt-r-matlab: from the directory's address.
         * Lane w15-audit (w14-core item 3): a field the core marks ONE BYTE STRING (directory word 14
         * MOJOLEARN_FIELD_BYTES: a BYTES value's items, get_params of TrainedBpeVocabulary's tokens, and a ragged list's
         * items) is R's raw by that word, whatever read asked; was R's integer vector outside a present read) */
        if (stored == NULL || w[11] < 0 || w[11] > (int64_t)R_XLEN_T_MAX) return ml_result_raw(result, name);
        SEXP rv = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)w[11]));
        if (w[11] > 0) memcpy(RAW(rv), stored, (size_t)w[11]);
        UNPROTECT(1);
        return rv;
    }
    if (dtype == MOJOLEARN_DTYPE_DATETIME_NS && ints && rank <= 1) {
        /* (lane adopt-r-matlab, B4: a DATETIMES parameter's answer, R's POSIXct as get_param_times gave it: whole
         * seconds since 1970, floored as numpy's astype, NaT NA; one change of unit of the value's few elements) */
        int64_t n = rows * (cols > 0 ? cols : 1);
        int64_t *ns = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
        if (n > 0 && stored != NULL) memcpy(ns, stored, (size_t)n * sizeof(int64_t));  /* (as stored: the directory's) */
        else if (n > 0) rc = mojolearn_result_get(result, name, ns, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        SEXP when = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
        double *wd = REAL(when);  /* taken once */
        for (int64_t i = 0; i < n; i++) {
            int64_t s = ns[i] / 1000000000LL;
            if (ns[i] % 1000000000LL < 0) s -= 1;  /* (floored) */
            wd[i] = ns[i] == INT64_MIN ? NA_REAL : (double)s;
        }
        SEXP cls = PROTECT(Rf_allocVector(STRSXP, 2));
        SET_STRING_ELT(cls, 0, Rf_mkChar("POSIXct"));
        SET_STRING_ELT(cls, 1, Rf_mkChar("POSIXt"));
        Rf_setAttrib(when, R_ClassSymbol, cls);
        SEXP tz_symbol = Rf_install("tzone");
        SEXP tz = PROTECT(Rf_mkString("UTC"));
        Rf_setAttrib(when, tz_symbol, tz);
        UNPROTECT(3);
        return when;
    }
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        /* rows values, cols their bytes (every NUL included): copied as stored, split at the NULs */
        char *buf = (char *)ml_alloc(cols > 0 ? cols : 1, 1);
        if (cols > 0 && stored != NULL) memcpy(buf, stored, (size_t)cols);  /* (as stored: the directory's address) */
        else if (cols > 0) rc = mojolearn_result_get(result, name, buf, cols, -1, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return ml_split_text(buf, cols);
    }
    int64_t width = cols > 0 ? cols : 1;
    /* (audit doors-data I: a BOOL field, resample's rows of a logical column taken as given, is R's logical too.
     * thin5-g2 (thin4-core: "@read_dtype" and the item fields state U8 4 and BOOL 16 apart): only a BOOL field is R's
     * logical; a U8 field is R's integer (the core widens it into the int32 dst, below; was logical too) */
    if (dtype == MOJOLEARN_DTYPE_BOOL) {
        /* thin6-g2b: the core writes a BOOL field of any rank in COLUMN-MAJOR order in its own dtype
         * (core/result_store.mojo `_result_copy_column_major_nd`, as MATLAB's gateway reads it): R's logical is each
         * byte made 0 / 1, its dim the field's shape. (Deleted here: the row-major read and ml_bytes_logical's
         * transpose; a byte ATTRIBUTE keeps it, FOR thin7-core R1.) */
        int64_t n = rows * width;
        unsigned char *buf = (unsigned char *)ml_alloc(n > 0 ? n : 1, 1);
        if (n > 0 && stored != NULL && rank <= 1) {
            memcpy(buf, stored, (size_t)n);  /* (a vector or one flag as stored: the same order; the directory's) */
        } else if (n > 0) {
            rc = mojolearn_result_get(result, name, buf, n, MOJOLEARN_DTYPE_BOOL | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows,
                                      &cols, &dtype);
        }
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        SEXP lg = PROTECT(Rf_allocVector(LGLSXP, (R_xlen_t)n));
        int *dst = LOGICAL(lg);  /* taken once */
        for (int64_t i = 0; i < n; i++) dst[i] = buf[i] != 0;  /* one change of type of the field's bytes */
        if (rank >= 2) {
            SEXP dims = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rank));
            for (int64_t a = 0; a < rank; a++) INTEGER(dims)[a] = (int)shape[a];
            Rf_setAttrib(lg, R_DimSymbol, dims);
            UNPROTECT(1); /* dims: held by lg */
        }
        UNPROTECT(1);
        return lg;
    }
    if ((how & ML_LIST_FLOAT) && (dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_F16)) {
        /* lane w22-r: a float32 / float16 field of a call given a float value, as R's float value of the same dtype: its
         * bytes as stored (rank 0 / 1, the directory's address) or copied by the core column-major in its own dtype */
        int64_t n = rows * width, got = 0;
        SEXP fv = ml_float_value(dtype, rank, shape, n);
        size_t bytes = (size_t)n * ml_elem(dtype);
        if (n > 0 && stored != NULL && rank <= 1) {
            memcpy(RAW(fv), stored, bytes);
        } else if (n > 0) {
            rc = mojolearn_result_get(result, name, RAW(fv), (int64_t)bytes, dtype | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows,
                                      &cols, &got);
        }
        UNPROTECT(1);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return fv;
    }
    SEXP obj;
    if (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) {
        /* ABI 11 (THE ONE dtype table): a COMPLEX field into an R complex vector / array, one copy by the core. Lane
         * adopt-r-matlab (core-forms B6 / B7): at ANY rank in R's COLUMN-MAJOR order, the R vector described as TWO
         * PLANES of one strided descriptor (MOJOLEARN_STRIDED_IMAG_PLANE: Rcomplex is (re, im) doubles, so the real
         * plane is the vector, the imaginary plane 8 bytes on, every byte stride a multiple of 16), its dim set here.
         * (Deleted: the row-major (re, im) read with "ml_row_major_dims" and R/model.R's aperm of it.) */
        obj = PROTECT(Rf_allocVector(CPLXSXP, (R_xlen_t)(rows * width)));
        if (rows * width > 0) {
            mojolearn_strided *planes = ml_strided(COMPLEX(obj), MOJOLEARN_DTYPE_C128, MOJOLEARN_STRIDED_IMAG_PLANE,
                                                   rank, shape, 16, 1);
            planes->count = (int64_t)(intptr_t)((char *)COMPLEX(obj) + sizeof(double));
            rc = mojolearn_result_get(result, name, planes, 0, MOJOLEARN_DTYPE_C128 | MOJOLEARN_LAYOUT_STRIDED, &rows,
                                      &cols, &dtype);
        }
        if (rank >= 2) {
            SEXP dims = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rank));
            for (int64_t a = 0; a < rank; a++) INTEGER(dims)[a] = (int)shape[a];
            Rf_setAttrib(obj, R_DimSymbol, dims);
            UNPROTECT(1); /* dims: held by obj */
        }
    } else if (rank > 2) {
        /* thin4-g2 (thin2-core row 37, thin3-core): a field of rank above 2 written by the core in COLUMN-MAJOR order
         * (float64) straight into the R array, its dim set here. (Deleted: the row-major read with
         * "ml_row_major_dims" and R/model.R's aperm of it.) */
        obj = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)(rows * width)));
        if (rows * width > 0) {
            rc = mojolearn_result_get(result, name, REAL(obj), rows * width * 8,
                                      MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype);
        }
        SEXP dims = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)rank));
        for (int64_t a = 0; a < rank; a++) INTEGER(dims)[a] = (int)shape[a];
        Rf_setAttrib(obj, R_DimSymbol, dims);
        UNPROTECT(1); /* dims: held by obj */
    } else {
        void *dst = NULL;
        int64_t dst_dtype = 0;
        int whole = dtype == MOJOLEARN_DTYPE_I32 || dtype == MOJOLEARN_DTYPE_U8 || (ints && dtype == MOJOLEARN_DTYPE_I64);
        /* (thin5-g2: a BOOL32 field, classes_ of a fit on R logicals, is R's logical, read in its own 4 bytes) */
        obj = ml_result(rows, width, dtype == MOJOLEARN_DTYPE_BOOL32 ? MOJOLEARN_DTYPE_BOOL32
                                     : whole ? MOJOLEARN_DTYPE_I32 : MOJOLEARN_DTYPE_F64, &dst_dtype, &dst);
        if (rank < 2) Rf_setAttrib(obj, R_DimSymbol, R_NilValue); /* a vector (or one number) */
        if (rows * width > 0 && stored != NULL && rank <= 1 && (dst_dtype & 255) == dtype) {
            /* (audit adopt-r-matlab: a number or a vector R holds in its stored dtype, float64 / int32 / bool32: its
             * bytes from the directory's address, no copy call) */
            memcpy(dst, stored, (size_t)(rows * width) * ml_elem(dtype));
        } else if (rows * width > 0) {
            rc = mojolearn_result_get(result, name, dst, rows * width * (int64_t)ml_elem(dst_dtype & 255), dst_dtype,
                                      &rows, &cols, &dtype);
        }
    }
    UNPROTECT(1);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    return obj;
}

/* (Deleted, audit adopt-r-matlab: ml_result_name_at, a field's name by index through mojolearn_result_name: every
 * reader takes the names from the directory, ml_dir_name.) */

/* EVERY PUBLIC field of a result as a named list (ml_result_field each; ABI 15, lane adapters-thin K1: the core leaves
 * out the '@' fields and the notices, no name is filtered here) with THE FORM the core answers (mojolearn_result_form)
 * as attr "ml_form" = c(form, nested), and, for a NESTED result, its "@nesting" / "@nesting_forms" / "@nesting_counts"
 * read by name as attrs "ml_nesting", "ml_nesting_forms", "ml_nesting_counts" (R/model.R `.ml_result_read` builds the
 * value: VALUE the one field, FIELDS a named list nested by the dotted names, CSR the sparse record). Not freed here.
 * Returned unprotected. Once per call; the fields are few. `how`: ML_LIST_INTS (a container attribute's int items R
 * integers, ml_result_field_as), ML_LIST_DOTTED (only the dotted fields, the nested outputs' items: a function's
 * whole-RESULT reading for its nested outputs, thin-g2 audit; reading every field there read an ESTIMATOR field a
 * second time, adopting its NEW states twice, two finalizers freeing each), ML_LIST_GIVEN (an attribute's or the
 * parameters' answer: an ESTIMATOR field the handle the caller gave). */
static SEXP ml_result_list_formed(int64_t result, int how) {
    /* lane fields-form: the form words and the directory in ONE call (mojolearn_result_read), then each field copied
     * from its listed words (audit adopt-r-matlab: was form, then fields; before it count, form, and per field its name,
     * shape, size and copy) */
    int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    ml_dir d;
    ml_result_dir(result, form, &d);
    return ml_result_list_of(result, how, form, &d);
}

/* ml_result_list_formed's list from the form and the directory already read (a function call reads them once for its
 * outputs and its nested tree). Returned unprotected. */
static SEXP ml_result_list_of(int64_t result, int how, const int64_t *form, const ml_dir *d) {
    int64_t *all = (int64_t *)ml_alloc(d->count > 0 ? d->count : 1, sizeof(int64_t));
    int64_t kept = 0;
    /* (wave 27, box job cpc1-0097, trim_propensity's band read NA NA: a TUPLE OUTPUT OF SCALARS is ONE field of its own
     * name, "band" (two float64 values), whose "@nesting" path is "band" (a leaf: its elements are the items). The
     * dotted-only list dropped that field, so R/model.R `.ml_nesting` met the path with no field and made two empty
     * items, which replaced the output. A field that is itself a nesting path is kept too: its paths read once, only
     * for a nested RESULT.) */
    SEXP paths = R_NilValue;
    int n_paths_protect = 0;
    if ((how & ML_LIST_DOTTED) && form[2] != 0) {
        int64_t pat = ml_dir_find(d, "@nesting");
        if (pat >= 0) {
            paths = PROTECT(ml_result_field_at(result, d, pat, 0));
            n_paths_protect = 1;
        }
    }
    for (int64_t k = 0; k < d->count; k++) {
        const char *name = ml_dir_name(d, k);
        if ((how & ML_LIST_DOTTED) && strchr(name, '.') == NULL) {
            int is_path = 0;
            if (TYPEOF(paths) == STRSXP) {
                for (R_xlen_t p = 0; p < XLENGTH(paths) && !is_path; p++) {  /* (the RESULT's few nesting paths) */
                    is_path = !strcmp(CHAR(STRING_ELT(paths, p)), name);
                }
            }
            if (!is_path) continue;
        }
        all[kept++] = k;
    }
    if (n_paths_protect) UNPROTECT(1);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)kept));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)kept));
    if (form[0] == MOJOLEARN_RESULT_FORM_SHARED_TABLE && kept > 0) {
        SEXP table = PROTECT(ml_result_field_at(result, d, all[0], how));
        for (int64_t k = 0; k < kept; k++) {
            SET_STRING_ELT(names, k, Rf_mkCharCE(ml_dir_name(d, all[k]), CE_UTF8));
            SET_VECTOR_ELT(out, k, table);
        }
        UNPROTECT(1);
    } else {
        for (int64_t k = 0; k < kept; k++) {
            SET_STRING_ELT(names, (R_xlen_t)k, Rf_mkCharCE(ml_dir_name(d, all[k]), CE_UTF8));
            SET_VECTOR_ELT(out, (R_xlen_t)k, ml_result_field_at(result, d, all[k], how));
        }
    }
    Rf_setAttrib(out, R_NamesSymbol, names);
    ml_result_form_attrs(out, result, form, d);
    UNPROTECT(2);
    return out;
}

/* THE FORM of a RESULT on the R list of its fields `out` (ml_result_list_of's, and ml_call_rich's): attr "ml_form" =
 * c(form, nested) and, for a NESTED result, its "@nesting" / "@nesting_forms" / "@nesting_counts" as attrs "ml_nesting",
 * "ml_nesting_forms", "ml_nesting_counts" (R/model.R `.ml_result_read`). `form` and `d` from the one read already made
 * (no call for a flat result; three field copies for a nested one). The result must still be held. */
static void ml_result_form_attrs(SEXP out, int64_t result, const int64_t *form, const ml_dir *d) {
    SEXP fw = PROTECT(Rf_allocVector(INTSXP, 2));
    INTEGER(fw)[0] = (int)form[0];
    INTEGER(fw)[1] = (int)form[2];
    Rf_setAttrib(out, Rf_install("ml_form"), fw);
    UNPROTECT(1);
    if (form[2] != 0) {
        static const char *nesting[3] = {"@nesting", "@nesting_forms", "@nesting_counts"};
        static const char *attrs[3] = {"ml_nesting", "ml_nesting_forms", "ml_nesting_counts"};
        for (int a = 0; a < 3; a++) {  /* the three form fields, from the directory (lane fields-form: no call) */
            int64_t at = ml_dir_find(d, nesting[a]);
            SEXP f = PROTECT(at >= 0 ? ml_result_field_at(result, d, at, 0) : ml_result_field(result, nesting[a]));
            Rf_setAttrib(out, Rf_install(attrs[a]), f);
            UNPROTECT(1);
        }
    }
}

static SEXP ml_result_list(int64_t result, int how) { return ml_result_list_formed(result, how); }

/* EVERY field of a result (ml_result_list), then the result freed: a method whose outputs are a RESULT
 * (get_feature_names_out's names, a splitter's train / test, radius_neighbors' rows, a fit's data-sized outputs, a list
 * answer, a container attribute). */
static SEXP ml_result_fields(int64_t result) { return ml_result_fields_as(result, 0); }

/* As ml_result_fields; `ints` 1 for a container attribute's RESULT (ml_result_field_as). */
static SEXP ml_result_fields_as(int64_t result, int ints) {
    /* (lane adopt-r-matlab, audit r8-jrlo: the result held by its guard while R allocates the fields) */
    SEXP held = ml_result_hold(result);
    SEXP out = PROTECT(ml_result_list(result, ints));
    /* ABI 11 (THE ONE LIST row 2; AUDIT-W2-GEN R3): the method's warnings ride on the list (attr "ml_notices"), as a
     * function call's do (R/model.R `.ml_warn_result` raises them); before, the RESULT was freed with them unread */
    ml_result_notices(out, result);
    ml_result_release(held);
    UNPROTECT(2);
    return out;
}

/* ---- ABI 9 / 10: a method with KEYWORDS, SEVERAL OUTPUTS or a RESULT (mojolearn_member_call_named) --------- */

/* One method over a state through mojolearn_member_call_named (R/model.R `.ml_call_named`): `op` and `flags` (a
 * double: the method's query + 1, MOJOLEARN_X_STEPS(t), or, for a FIT method whose outputs are a RESULT (op FIT), its
 * fit_output) as the core's words; X dense, sparse or NULL (a method without X); y labels (text or numbers) or
 * targets; weights; `keywords` NULL (none) or list(keys, kinds, numbers, integers, bits, texts, tuples, handles) as
 * R/model.R `.ml_values` sorts them (an unknown keyword is the core's refusal in Python's words). The outputs:
 *   - n_dst 1 or 2: the method's outputs of rows, SIZED BY THE CORE (mojolearn_member_outputs with these flags and
 *     rows: the two-call protocol; refused in its words where the inputs do not size it), each allocated as the R
 *     object it becomes (dst_dtypes[k]: the method's output dtype, -1 the core's answer; dst_ranks[k] 1 a vector, 2 a
 *     matrix) and written by the core in R's dtype and layout; the second output has the first's shape (the template
 *     offers a second one only when the manifest gives it the first's shape rule);
 *   - want_result TRUE: the outputs the method keeps in a RESULT, every field copied out (ml_result_fields) and the
 *     result freed;
 *   - always: the call's *value (a score-like method's number).
 * Returns list(outputs = list(...), value = <double>, fields = <named list or NULL>). */
SEXP ml_call_named(SEXP state, SEXP op_, SEXP X, SEXP y, SEXP weights, SEXP keywords, SEXP flags_, SEXP n_dst_,
                   SEXP dst_dtypes, SEXP dst_ranks, SEXP want_result) {
    ml_handle *h = ml_live(state);
    int64_t op = (int64_t)Rf_asInteger(op_);
    int64_t flags = (int64_t)Rf_asReal(flags_);
    int64_t n_dst = (int64_t)Rf_asInteger(n_dst_);
    if (n_dst < 0 || n_dst > 2 || TYPEOF(dst_dtypes) != INTSXP || TYPEOF(dst_ranks) != INTSXP ||
        XLENGTH(dst_dtypes) < n_dst || XLENGTH(dst_ranks) < n_dst) {
        Rf_error("mojolearn: the method's outputs are malformed");
    }
    /* (a FIT's y R holds as a matrix carries MOJOLEARN_LAYOUT_Y_MATRIX here too, the fit that keeps X's names, a RESULT
       fit: ml_inputs_of) */
    ml_inputs in;
    ml_inputs_of(op, X, y, weights, &in);
    ml_named kw;
    ml_keywords_of(keywords, 8, &kw);
    /* want_result: 1 keeps the call's RESULT (wave 32: 2, the `xform` mark, deleted: a described X is always presented
       in X's terms); lane adopt-r-matlab (core-forms B3): 4 or-ed in, a grid candidate's
       values (the method data's `grid_candidates`): its ESTIMATOR fields are the handles the caller gave, read as their
       words (ML_LIST_GIVEN), never adopted, its ints R integers (ML_LIST_INTS) */
    int wr = Rf_asInteger(want_result);
    int want = (wr & 1) != 0;
    int given = (wr & 4) != 0;
    int xform = in.x != NULL && (in.x_dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
    int64_t asked_dst = n_dst;  /* (lane predict-cache: the caller's dst count, again for a kept form's retry) */
    int asked_want = want;
    int kept = 0;  /* lane predict-cache: the form kept on the model (ml_formed), its call made with CHECK_DST */
  formed:
    n_dst = asked_dst;
    want = asked_want;
    if (n_dst > 0) {
        /* ABI 14 (lane adapters2): the PRESENTED form; an output the core presents in a RESULT field (TEXT labels; an
           answer this call's keywords size) is read from the RESULT, no dst. Lane behind-c-b (E2): asked with this
           call's own arguments and keyword count (`ml_call_form`; lane predict-cache: kept for a plain call,
           `ml_formed`). thin5-g2: a method stating an x form given a vector or an array, an answer no R dst holds as
           written read from the RESULT (laid out by the core in X's terms) */
        if (asked_dst > 1) {
            /* audit predict-cache: a call of TWO outputs is never sized from a kept form: the core's dst check
               (MOJOLEARN_CALL_CHECK_DST) compares output 0 only, and the second is sized here from the first's form */
            ml_call_form(h, op, flags, in.x, in.rows, in.cols, in.x_dtype, in.y, in.ny, in.ycols, in.y_dtype, kw.n,
                         form);
            kept = 0;
        } else {
            kept = ml_formed(h, op, flags, &in, kw.n, form);
        }
        int to_dst = xform ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7]);
        if (!to_dst) {
            n_dst = 0;
            want = 1;
            kept = 0;  /* (a RESULT call writes no dst: nothing to check) */
        }
    }
    static const char *names[] = {"outputs", "value", "fields"};
    SEXP out = PROTECT(ml_named_list(3, names));
    SEXP outputs = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_dst));
    SET_VECTOR_ELT(out, 0, outputs);
    UNPROTECT(1); /* outputs: held by out */
    void *dsts[2] = {NULL, NULL};
    int64_t dranks[2] = {0, 0}, ddtypes[2] = {0, 0};
    int64_t extents[2][2] = {{0, 0}, {0, 0}};
    const int64_t *dshapes[2] = {extents[0], extents[1]};
    if (n_dst > 0) {
        int64_t orows = form[0], ocols = form[1], odt = form[2];
        for (int64_t k = 0; k < n_dst; k++) {
            int64_t dt = (int64_t)INTEGER(dst_dtypes)[k];
            if (dt < 0) dt = odt;
            SEXP obj;
            if (k == 0) {
                /* the first output: the core's presented form, described as fit's and call's (`ml_form_dst`; thin5-g2:
                   an answer in X's terms of rank 0 or 1 is R's vector) */
                obj = ml_form_dst(form, dt, xform ? form[8] <= 1 : form[3] == 1, &ddtypes[0], &dsts[0], &dranks[0],
                                  extents[0]);
            } else {
                /* a second one at the caller's rank */
                int64_t rank = (int64_t)INTEGER(dst_ranks)[k] == 2 ? 2 : 1;
                obj = ml_result(orows, rank == 2 ? ocols : 1, dt, &ddtypes[k], &dsts[k]);
                if (rank < 2) Rf_setAttrib(obj, R_DimSymbol, R_NilValue);
                dranks[k] = rank;
                extents[k][0] = orows;
                extents[k][1] = ocols;
            }
            SET_VECTOR_ELT(outputs, (R_xlen_t)k, obj);
            UNPROTECT(1); /* obj: held by outputs */
        }
    }
    double value = 0.0;
    int64_t result = 0;
    g_ml_noticed = 0;  /* (adapters3, wire6 W6-2: the call asks for its warnings, MOJOLEARN_CALL_NOTICES) */
    if (kept) {
        /* lane predict-cache: a kept form's call; refused, the model's kept forms are dropped and the form asked again
           (its refusal raised, as the uncached call's), then the call made again (its refusal raised). A RESULT it
           kept before its refusal is freed first */
        int64_t rc = ml_member_call_rc(h, op, &in, &kw, NULL, n_dst, (void *const *)dsts, dranks, dshapes, ddtypes,
                                       flags | -form[16], &value, want ? &result : NULL);
        if (rc != 0) {
            if (rc != MOJOLEARN_FORM_STALE) ml_raise_core_freeing("member_call_named", rc, result);
            ml_result_drop(result);
            UNPROTECT(1);
            ml_forget_forms(h);
            goto formed;
        }
    } else {
        ml_member_call(h, op, &in, &kw, NULL, n_dst, (void *const *)dsts, dranks, dshapes, ddtypes, flags, &value,
                       want ? &result : NULL);
    }
    if (result != 0) SET_VECTOR_ELT(out, 2, ml_result_fields_as(result, given ? (ML_LIST_INTS | ML_LIST_GIVEN) : 0));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(value));
    ml_mark_noticed(out);
    UNPROTECT(1);
    return out;
}

/* ---- ABI 13 (lane wire-gen; docs/plans/WIRE_WAVE1_CONTRACT.md A3, G2): a method with an ARRAY BLOCK, outputs of the
 * C55 kinds (tensor / int / state in a dst, tensors / data in a RESULT) or a typed core admission (C59 "admit") ----- */

/* A RESULT field's bytes AS STORED, as an R raw vector (a U8 text an R runtime decodes: "utf8" / "json" / "uint8").
 * Returned unprotected; a refusal frees the result first. */
static SEXP ml_result_raw(int64_t result, const char *name) {
    int64_t frows = 0, fcols = 0, fdtype = 0;
    int64_t rc = mojolearn_result_get(result, name, NULL, 0, -1, &frows, &fcols, &fdtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    int64_t bytes = fdtype == MOJOLEARN_DTYPE_TEXT ? fcols : frows * (fcols > 0 ? fcols : 1) * (int64_t)ml_elem(fdtype);
    if (bytes < 0 || bytes > (int64_t)R_XLEN_T_MAX) {
        ml_result_drop(result);
        Rf_error("mojolearn: the result field %s holds %lld bytes", name, (long long)bytes);
    }
    SEXP rv = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)bytes));
    if (bytes > 0) rc = mojolearn_result_get(result, name, RAW(rv), bytes, -1, &frows, &fcols, &fdtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    UNPROTECT(1);
    return rv;
}

/* Field i of a directory AS STORED, as ml_result_raw reads it by name: its stored bytes (word 11) from their address
 * (word 12), no call (audit adopt-r-matlab, item 1). Returned unprotected. */
static SEXP ml_result_raw_at(int64_t result, const ml_dir *d, int64_t i) {
    const int64_t *w = d->words + ML_FW * i;
    const void *stored = ml_w_stored(w);
    if ((stored == NULL && w[11] > 0) || w[11] < 0 || w[11] > (int64_t)R_XLEN_T_MAX) {
        return ml_result_raw(result, ml_dir_name(d, i));
    }
    SEXP rv = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)w[11]));
    if (w[11] > 0) memcpy(RAW(rv), stored, (size_t)w[11]);
    UNPROTECT(1);
    return rv;
}

/* An X the caller tagged as ids (R/model.R: attr "mojolearn_dtype" "I64": token ids of a method whose x_dtype is I64):
 * the vector as R holds it, by pointer, with its own dtype (double: F64, integer: I32); NULL when not tagged so. Lane
 * thin9-g2 (core10 item 4): the core casts float64 / int32 ids to int64 once (core/member_call_forms.mojo
 * `member_call_ids_x`, refusing a non-whole id or R's NA in words). (Deleted: the int64 copy loop here, and R's
 * as.double copy of an integer vector.) */
static const void *ml_ids_tagged(SEXP v, int64_t *dtype) {
    SEXP tag = Rf_getAttrib(v, Rf_install("mojolearn_dtype"));
    if (!Rf_isString(tag) || XLENGTH(tag) != 1 || strcmp(CHAR(STRING_ELT(tag, 0)), "I64") != 0) return NULL;
    if (TYPEOF(v) == REALSXP) {
        *dtype = MOJOLEARN_DTYPE_F64;
        return (const void *)REAL(v);
    }
    if (TYPEOF(v) != INTSXP) Rf_error("mojolearn: ids are a numeric vector");
    *dtype = MOJOLEARN_DTYPE_I32;
    return (const void *)INTEGER(v);
}

/* One method through mojolearn_member_call_named with every ABI 13 block (R/model.R `.ml_call_rich`):
 *   X: NULL, a raw vector (x_dtype U8: 1 x n bytes, as given), an int64-tagged vector (x_dtype I64: 1 x n), or what
 *      ml_x takes (dense, sparse); y: NULL or ml_y's (a ragged X's items are array-block entries named "X");
 *   keywords: NULL or the 8-part named values (tensor ids as TENSORS, byte strings as BYTES: ml_handles_of);
 *   array_keys / arrays: the method's array block (ml_arrays_of), names in the declared order (a variadic list's key
 *      repeats; "arrays_named": the caller's names);
 *   out_kinds: per output 0 (not a dst: kept in the RESULT, the call's value, or nothing), 1 (one int64: a tensor id or
 *      an int), 3 (two int64: a new state's family and handle, adopted at once under out_classes[k]);
 *   want_result: keep the RESULT (tensors / data outputs); raw_fields: its U8 fields read as raw bytes (a text an R
 *      runtime decodes: "utf8" / "json"), every other field as ml_result_field reads it.
 * Returns list(dsts = list(...), value = <double>, fields = <named list or NULL>). */
SEXP ml_call_rich(SEXP state, SEXP op_, SEXP X, SEXP y, SEXP weights, SEXP keywords, SEXP flags_, SEXP array_keys,
                  SEXP arrays, SEXP out_kinds, SEXP out_classes, SEXP want_result, SEXP raw_fields) {
    ml_handle *h = ml_live(state);
    int64_t op = (int64_t)Rf_asInteger(op_);
    int64_t flags = (int64_t)Rf_asReal(flags_);
    if (TYPEOF(out_kinds) != INTSXP || !Rf_isString(out_classes) || XLENGTH(out_classes) != XLENGTH(out_kinds) ||
        !Rf_isString(raw_fields)) {
        Rf_error("mojolearn: the method's outputs are malformed");
    }
    /* X, y (a fit's matrix y as ml_fit's) and the weights as every call packs them (ml_inputs_of); then an X of ids or
       of R's raw bytes in their own form */
    int64_t ids_dtype = 0;
    const void *xi = Rf_isNull(X) ? NULL : ml_ids_tagged(X, &ids_dtype);
    int x_own = xi != NULL || (!Rf_isNull(X) && TYPEOF(X) == RAWSXP);
    ml_inputs in;
    ml_inputs_of(op, x_own ? R_NilValue : X, y, weights, &in);
    if (xi != NULL) {
        in.x = xi;
        in.rows = 1;
        in.cols = (int64_t)XLENGTH(X);
        in.x_dtype = ids_dtype;
    } else if (x_own) {
        in.x = (const void *)RAW(X);  /* R's raw bytes are uint8 as given: no copy */
        in.rows = 1;
        in.cols = (int64_t)XLENGTH(X);
        in.x_dtype = MOJOLEARN_DTYPE_U8;
    }
    /* (thin4-g2: the int64-tagged y, a ragged X's lengths, is gone: the core takes the items as an array list) */
    ml_named kw;
    ml_keywords_of(keywords, 8, &kw);
    ml_arrays ab;
    ml_arrays_of(array_keys, arrays, &ab);
    int64_t n_dst = (int64_t)XLENGTH(out_kinds);
    void **dsts = (void **)ml_alloc(n_dst > 0 ? n_dst : 1, sizeof(void *));
    int64_t *dranks = (int64_t *)ml_alloc(n_dst > 0 ? n_dst : 1, sizeof(int64_t));
    const int64_t **dshapes = (const int64_t **)ml_alloc(n_dst > 0 ? n_dst : 1, sizeof(int64_t *));
    int64_t *ddtypes = (int64_t *)ml_alloc(n_dst > 0 ? n_dst : 1, sizeof(int64_t));
    int64_t *words = (int64_t *)ml_alloc(2 * (n_dst > 0 ? n_dst : 1), sizeof(int64_t));
    static const int64_t two[1] = {2};
    int any_dst = 0;
    for (int64_t k = 0; k < n_dst; k++) {
        int kind = INTEGER(out_kinds)[k];
        words[2 * k] = 0;
        words[2 * k + 1] = 0;
        dsts[k] = (kind == 1 || kind == 3) ? (void *)&words[2 * k] : NULL;  /* (NULL: output k not written here) */
        dranks[k] = kind == 3 ? 1 : 0;
        dshapes[k] = kind == 3 ? two : NULL;
        ddtypes[k] = MOJOLEARN_DTYPE_I64;
        any_dst |= dsts[k] != NULL;
    }
    double value = 0.0;
    int64_t result = 0;
    int want = Rf_asLogical(want_result) == TRUE;
    g_ml_noticed = 0;  /* (adapters3, wire6 W6-2: the call asks for its warnings, MOJOLEARN_CALL_NOTICES) */
    ml_member_call(h, op, &in, &kw, &ab, any_dst ? n_dst : 0, (void *const *)dsts, dranks, dshapes, ddtypes, flags,
                   &value, want ? &result : NULL);
    /* (lane adopt-r-matlab, audit r8-jrlo: the result held by its guard while R allocates the answer) */
    SEXP held = result != 0 ? ml_result_hold(result) : PROTECT(R_NilValue);
    /* lane adapt2: the held INOUT arrays the core wrote, back into their double vectors (one widening each) */
    for (int64_t b = 0; b < ab.n_back; b++) {  /* driver-loop: over the held arrays (a model's params) */
        double *dst = REAL(ab.back_data[b]);
        const float *src = ab.back_vals[b];
        R_xlen_t m = XLENGTH(ab.back_data[b]);
        for (R_xlen_t k = 0; k < m; k++) dst[k] = (double)src[k];
    }
    static const char *names[] = {"dsts", "value", "fields"};
    SEXP out = PROTECT(ml_named_list(3, names));
    SEXP outs = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n_dst));
    SET_VECTOR_ELT(out, 0, outs);
    UNPROTECT(1); /* outs: held by out */
    for (int64_t k = 0; k < n_dst; k++) {
        int kind = INTEGER(out_kinds)[k];
        if (kind == 1) {
            SET_VECTOR_ELT(outs, (R_xlen_t)k, Rf_ScalarReal((double)words[2 * k]));
        } else if (kind == 3 && words[2 * k + 1] != 0) {
            /* a NEW state the caller owns: adopted at once (freed by its finalizer whatever happens next) */
            SEXP ptr = ml_adopt(words[2 * k], words[2 * k + 1], CHAR(STRING_ELT(out_classes, (R_xlen_t)k)));
            SET_VECTOR_ELT(outs, (R_xlen_t)k, ptr);
            UNPROTECT(1); /* ptr: held by outs */
        }
    }
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(value));
    if (result != 0) {
        /* (lane fields-form: form and directory, ONE call; audit adopt-r-matlab: two; before, the count, then a name call
         * and four per field) */
        /* lane w64-r-misc-core (box job cpc1-0006, conv_b.p3nn1b_control_case_load_control call 10: Program.run "the call
         * answers no output"): the form is read with the directory (same one call) and set on the fields
         * (ml_result_form_attrs), so R/model.R `.ml_call_rich` sees a NESTED answer (run's per-output list "outputs.0" ..,
         * core/member_result.mojo member_result_per_output_list) and reads it with the one nested reader. Was: form NULL,
         * no "ml_form" on the fields, so the nested branch never ran and `fields[["outputs"]]` was NULL */
        int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
        ml_dir d;
        ml_result_dir(result, form, &d);
        int64_t count = d.count;
        SEXP fields = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)count));
        SEXP fnames = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)count));
        for (int64_t k = 0; k < count; k++) {
            const char *name = ml_dir_name(&d, k);
            SET_STRING_ELT(fnames, (R_xlen_t)k, Rf_mkCharCE(name, CE_UTF8));
            int raw = 0;
            for (R_xlen_t j = 0; j < XLENGTH(raw_fields); j++) raw |= !strcmp(CHAR(STRING_ELT(raw_fields, j)), name);
            if (raw) {
                SET_VECTOR_ELT(fields, (R_xlen_t)k, ml_result_raw_at(result, &d, k));
            } else {
                SET_VECTOR_ELT(fields, (R_xlen_t)k, ml_result_field_at(result, &d, k, 0));
            }
        }
        ml_result_notices(fields, result);
        ml_result_form_attrs(fields, result, form, &d);  /* (while the result is held) */
        ml_result_release(held);
        Rf_setAttrib(fields, R_NamesSymbol, fnames);
        SET_VECTOR_ELT(out, 2, fields);
        UNPROTECT(2);
    }
    ml_mark_noticed(out);
    UNPROTECT(2); /* out, held */
    return out;
}

/* c(n_outputs, then per output: dtype, rank) of `method` of `estimator` (mojolearn_estimator_method_output), and
 * their names as the attribute "names": R/model.R `.ml_method` reads it ONCE per (estimator, method) per session. */
SEXP ml_method_outputs(SEXP estimator, SEXP method) {
    const char *est = ml_string(estimator, "estimator"), *m = ml_string(method, "method");
    int64_t n = 0;
    ML_CHECK("method_output", mojolearn_estimator_method_output(est, m, -1, NULL, 0, &n, NULL, NULL));
    if (n < 0 || n > 64) Rf_error("mojolearn: %s.%s answered %lld outputs", est, m, (long long)n);
    SEXP v = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)(1 + 2 * n)));
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, (R_xlen_t)n));
    INTEGER(v)[0] = (int)n;
    for (int64_t k = 0; k < n; k++) {
        char name[ML_NAME_CAP];
        name[0] = '\0';
        int64_t dtype = 0, rank = 0;
        ML_CHECK("method_output", mojolearn_estimator_method_output(est, m, k, name, ML_NAME_CAP, NULL, &dtype, &rank));
        INTEGER(v)[1 + 2 * k] = (int)dtype;
        INTEGER(v)[2 + 2 * k] = (int)rank;
        SET_STRING_ELT(nm, (R_xlen_t)k, Rf_mkChar(name));
    }
    Rf_setAttrib(v, Rf_install("output_names"), nm);
    UNPROTECT(2);
    return v;
}

/* ---- attributes by name -------------------------------------------------------------------------- */

/* A TEXT attribute (the classes_ of a fit on text labels; capi/mojolearn_core.h "SIZING BY DTYPE"): rows 1 x `bytes`
 * = every value's UTF-8 bytes and its NUL, copied as stored (dst_dtype -1) into one R_alloc'd buffer and split at the
 * NULs into a character vector (UTF-8 marked). Once per attribute read (R/model.R reads classes_ once after a fit). */
/* (item < 0: the whole attribute; else item `item` of a LIST attribute: mojolearn_estimator_attribute_item, read as the
 * whole one is) */
static int64_t ml_attr_read(ml_handle *h, const char *attribute, int64_t item, void *dst, int64_t bytes, int64_t want,
                            int64_t *rows, int64_t *cols, int64_t *dtype) {
    if (item < 0) return mojolearn_estimator_attribute(h->estimator, h->state, attribute, dst, bytes, want, rows, cols,
                                                       dtype);
    return mojolearn_estimator_attribute_item(h->estimator, h->state, attribute, item, dst, bytes, want, rows, cols,
                                              dtype);
}

static SEXP ml_text_attribute(ml_handle *h, const char *attribute, int64_t item, int64_t bytes) {
    if (bytes <= 0) return Rf_allocVector(STRSXP, 0);
    char *buf = (char *)ml_alloc(bytes, 1);
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", ml_attr_read(h, attribute, item, buf, bytes, -1, &rows, &cols, &dtype));
    return ml_split_text(buf, bytes);
}

/* A FLAG attribute (MOJOLEARN_DTYPE_BOOL: a Python bool or bool array, one byte 0 / 1 an element, copied as stored only): R's logical, a
 * nonzero byte TRUE (a change of type; the header's rule). A rank-2 one is a logical matrix: the stored bytes are
 * row-major, so element (i, j) is read from i * cols + j into R's column-major slot. Once per attribute read. */
static SEXP ml_byte_attribute(ml_handle *h, const char *attribute, int64_t item, int64_t rank, int64_t rows,
                              int64_t cols) {
    int64_t n = rows * cols;
    if (n <= 0) return rank == 2 ? Rf_allocMatrix(LGLSXP, (int)rows, (int)cols) : Rf_allocVector(LGLSXP, 0);
    unsigned char *buf = (unsigned char *)ml_alloc(n, 1);
    int64_t got = 0;
    ML_CHECK("attribute", ml_attr_read(h, attribute, item, buf, n, -1, &rows, &cols, &got));
    return ml_bytes_logical(buf, rank, rows, cols);
}

/* A U8 attribute (numbers: a byte string's bytes, never flags; lane w22-tools): R's raw vector, or a raw matrix of
 * rank 2 (the stored bytes row-major, element (i, j) from i * cols + j into R's column-major slot). Copied as stored
 * once (dst_dtype -1). Once per attribute read. */
static SEXP ml_raw_attribute(ml_handle *h, const char *attribute, int64_t item, int64_t rank, int64_t rows,
                             int64_t cols) {
    int64_t n = rows * cols;
    SEXP out = PROTECT(rank == 2 ? Rf_allocMatrix(RAWSXP, (int)rows, (int)cols) : Rf_allocVector(RAWSXP, (R_xlen_t)n));
    if (n > 0) {
        unsigned char *buf = (unsigned char *)ml_alloc(n, 1);
        int64_t got = 0;
        ML_CHECK("attribute", ml_attr_read(h, attribute, item, buf, n, -1, &rows, &cols, &got));
        Rbyte *dst = RAW(out);
        if (rank == 2) {
            for (int64_t i = 0; i < rows; i++) {  /* small-loop(the attribute's bytes, once per read) */
                for (int64_t j = 0; j < cols; j++) dst[i + j * rows] = buf[i * cols + j];
            }
        } else {
            memcpy(dst, buf, (size_t)n);
        }
    }
    UNPROTECT(1);
    return out;
}

/* One attribute value (the whole attribute, item < 0, or one item of a list attribute) of `rank` (the schema's; 3: a
 * rank-3 attribute whose extents[0 .. 2] the state gave), written by the core in R's dtype and layout. */
/* `presented` is the form's dtype (mojolearn_estimator_attribute_form word 5). Lane w52-core (R test-random_forest.R:56,
 * job 0105): classes_ of a fit on R logicals is PRESENTED as MOJOLEARN_DTYPE_BOOL32 (core/member_present.mojo, the
 * labels' dtype) while the raw read answers the class table's stored int64 words, so the type was chosen from the stored
 * dtype and came back 0L / 1L; it is read in the presented dtype (the core converts once), as Go's and Julia's
 * attribute reads take the form's dtype. One compare per read. */
static SEXP ml_attribute_value(ml_handle *h, const char *attribute, int64_t item, int64_t rank, const int64_t *extents,
                               int64_t presented) {
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", ml_attr_read(h, attribute, item, NULL, 0, -1, &rows, &cols, &dtype));
    if ((presented & 255) == MOJOLEARN_DTYPE_BOOL32) dtype = MOJOLEARN_DTYPE_BOOL32;
    if (rows < 0 || cols < 0 || rows > INT_MAX || cols > INT_MAX || rows * cols > (int64_t)R_XLEN_T_MAX) {
        Rf_error("mojolearn: attribute %s is %lld x %lld", attribute, (long long)rows, (long long)cols);
    }
    /* ABI 11 (audit-p3-n-rand N-1; GEN's R glue need (b)): an attribute whose value is Python's None is R's NULL */
    if (dtype == MOJOLEARN_DTYPE_NONE) return R_NilValue;
    if (dtype == MOJOLEARN_DTYPE_TEXT) return ml_text_attribute(h, attribute, item, rows * cols);
    /* lane w22-tools: a FLAG attribute is MOJOLEARN_DTYPE_BOOL (the core answers every one so: header
     * mojolearn_estimator_attribute) and is R's logical; a U8 one is NUMBERS (a byte string's bytes), R's raw. It was
     * the reverse: U8 read as logical, and a BOOL attribute fell to the float64 conversion below */
    if (dtype == MOJOLEARN_DTYPE_BOOL) return ml_byte_attribute(h, attribute, item, rank, rows, cols);
    if (dtype == MOJOLEARN_DTYPE_U8) return ml_raw_attribute(h, attribute, item, rank, rows, cols);
    if (item >= 0 && rows > 1 && cols > 1) rank = 2;  /* a list item of rows x cols (an MLP layer's weights) */
    int whole = dtype == MOJOLEARN_DTYPE_I64 || dtype == MOJOLEARN_DTYPE_I32;
    SEXP out;
    void *dst;
    int64_t want, bytes;
    if (rank == 3) {
        /* ABI 10 (decision (f)): a rank-3 attribute (GaussianMixture's covariances_ by covariance_type) as the R array
         * of its extents. Lane adopt-r-matlab (core-forms B6: MOJOLEARN_LAYOUT_COLUMN_MAJOR at any rank): written by
         * the core in R's column-major order straight into it, its dim set here. (Deleted: the row-major read with
         * "ml_row_major_dims" and R/model.R's aperm copy of it.) */
        out = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)(rows * cols)));
        dst = (void *)REAL(out);
        want = MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        bytes = rows * cols * 8;
        SEXP dims = PROTECT(Rf_allocVector(INTSXP, 3));
        for (int a = 0; a < 3; a++) INTEGER(dims)[a] = (int)extents[a];
        Rf_setAttrib(out, R_DimSymbol, dims);
        UNPROTECT(1); /* dims: held by out */
    } else if (dtype == MOJOLEARN_DTYPE_BOOL32) {
        /* thin5-g2 (thin4-core D2): classes_ of a fit on R logicals, BOOL32: R's logical, written in its 4 bytes */
        out = PROTECT(rank == 2 ? Rf_allocMatrix(LGLSXP, (int)rows, (int)cols)
                                : Rf_allocVector(LGLSXP, (R_xlen_t)(rows * cols)));
        dst = (void *)LOGICAL(out);
        want = MOJOLEARN_DTYPE_BOOL32 | (rank == 2 ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0);
        bytes = rows * cols * 4;
    } else if (rank == 2) {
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
        ML_CHECK("attribute", ml_attr_read(h, attribute, item, dst, bytes, want, &rows, &cols, &dtype));
    }
    UNPROTECT(1);
    return out;
}

/* Fitted attribute `name` (the core says where it is and refuses an unknown name), written by the core in R's
 * dtype and layout (ABI 6): a matrix (rank 2) as a column-major double matrix; an integer scalar or vector (int32 /
 * int64: n_features_in_ ...) as an R integer vector; a TEXT one (the classes_ of a fit on text labels) as a
 * character vector; a BYTE one (a bool) as a logical; every other one (float32 / float64 values, the numeric labels
 * of classes_) as a double vector. ABI 10 (lane A3-R): an attribute whose rank a setting decides (attribute_info's rank
 * -2) at the state's own rank (mojolearn_estimator_attribute_shape; rank 3 the R array, R/model.R); `is_list` TRUE
 * (the manifest's "list": MLPClassifier's coefs_, CategoricalNB's category_count_): an R list of its items
 * (mojolearn_estimator_attribute_items / _item), each as above. */
/* ABI 14 (lane adapters2, rows 7, 8): the attribute's PRESENTED FORM is the core's (mojolearn_estimator_attribute_form:
 * kind, rank, extents, dtype in one call; no schema rank, no state-shape ask, no manifest "list" in R): a LIST is an R
 * list of its items; an OPTIONAL one an R list whose None items (read as MOJOLEARN_DTYPE_NONE, by item) are NULL; NONE
 * is NULL; every other kind is read as before at the core's rank and extents. */
/* ASSIGN A FITTED ATTRIBUTE (lane thin9-g2; api-fix "FOR THE LANGUAGE LANES": every attribute the core declares
 * assignable): ONE mojolearn_estimator_set_attribute of `value` as R holds it, by pointer: a double or integer matrix
 * column-major (MOJOLEARN_LAYOUT_COLUMN_MAJOR), a vector the core's 1 x n row. The core refuses an attribute it does not
 * declare assignable, a shape or a dtype in Python's words, converts once and copies (`value` is not kept). R/model.R
 * `attribute<-`. */
SEXP ml_set_attribute(SEXP state, SEXP name, SEXP value) {
    ml_handle *h = ml_live(state);
    const char *attribute = ml_string(name, "attribute");
    if (TYPEOF(value) != REALSXP && TYPEOF(value) != INTSXP) Rf_error("%s: the value is a numeric vector or matrix", attribute);
    SEXP dim = Rf_getAttrib(value, R_DimSymbol);
    int64_t dtype = TYPEOF(value) == REALSXP ? MOJOLEARN_DTYPE_F64 : MOJOLEARN_DTYPE_I32;
    int64_t rows = 1, cols = (int64_t)XLENGTH(value);
    if (!Rf_isNull(dim)) {
        if (XLENGTH(dim) != 2) Rf_error("%s: the value is a vector or a matrix", attribute);
        rows = (int64_t)INTEGER(dim)[0];
        cols = (int64_t)INTEGER(dim)[1];
        dtype |= MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    }
    const void *src = TYPEOF(value) == REALSXP ? (const void *)REAL(value) : (const void *)INTEGER(value);
    h->form_own++;  /* (lane predict-cache: its kept forms go stale, ml_formed) */
    ML_CHECK("estimator_set_attribute",
             mojolearn_estimator_set_attribute(h->estimator, h->state, attribute, src, rows, cols, dtype));
    return R_NilValue;
}

/* lane adopt-r-matlab (core-forms B1): the NEW states an attribute's answer holds (MOJOLEARN_RESULT_FORM_STATE / _STATES
 * / _NAMED_STATES: "@handles" names the handle field, "family" their families, "@names" the field of each state's name):
 * list(states, families, handles, names), every state adopted at once (its finalizer frees it) and holding `parent`
 * (the header's LENT rule: a handed-out estimator may borrow its parent's LENT buffers), attr "list" TRUE unless one
 * STATE. The families are read before the handles: once the handles are read every state is the caller's (read as
 * ml_attribute_states read mojolearn_estimator_result's, which this replaces). Returned unprotected. */
static SEXP ml_result_models(int64_t result, int64_t form, SEXP parent, const ml_dir *d) {
    /* lane fields-form: "@handles" / "@names", the names field and both word fields from the RESULT's one read `d` (no
     * call; was two calls per form word and field, a sizing and a get for each word field); a field the read does not
     * list read by name as before */
    int64_t at = ml_dir_find(d, "@handles");
    SEXP hf = PROTECT(at >= 0 ? ml_result_field_at(result, d, at, 0) : ml_result_field(result, "@handles"));
    if (TYPEOF(hf) != STRSXP || XLENGTH(hf) != 1) {
        ml_result_drop(result);
        Rf_error("mojolearn: an answer of states names no handle field");
    }
    const char *hname = CHAR(STRING_ELT(hf, 0));
    SEXP names = R_NilValue;
    if (form == MOJOLEARN_RESULT_FORM_NAMED_STATES) {
        at = ml_dir_find(d, "@names");
        SEXP nf = PROTECT(at >= 0 ? ml_result_field_at(result, d, at, 0) : ml_result_field(result, "@names"));
        if (TYPEOF(nf) != STRSXP || XLENGTH(nf) != 1) {
            ml_result_drop(result);
            Rf_error("mojolearn: an answer of named states names no names field");
        }
        at = ml_dir_find(d, CHAR(STRING_ELT(nf, 0)));
        names = at >= 0 ? ml_result_field_at(result, d, at, 0) : ml_result_field(result, CHAR(STRING_ELT(nf, 0)));
        UNPROTECT(1);
    }
    PROTECT(names);
    int64_t rows = 0, cols = 0, dtype = 0, frows = 0, fcols = 0, fdtype = 0;
    const int64_t hk = ml_dir_find(d, hname), fk = ml_dir_find(d, "family");
    int64_t rc = 0;
    if (hk >= 0) ml_w_rows_cols(d->words + ML_FW * hk, &rows, &cols);
    else rc = mojolearn_result_get(result, hname, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc == 0 && fk >= 0) ml_w_rows_cols(d->words + ML_FW * fk, &frows, &fcols);
    else if (rc == 0) rc = mojolearn_result_get(result, "family", NULL, 0, -1, &frows, &fcols, &fdtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    int64_t n = rows * (cols > 0 ? cols : 1);
    if (n < 0 || n > INT_MAX || frows * (fcols > 0 ? fcols : 1) != n) {
        ml_result_drop(result);
        Rf_error("mojolearn: an attribute answered %lld states", (long long)n);
    }
    int64_t *handles = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
    int64_t *families = (int64_t *)ml_alloc(n > 0 ? n : 1, sizeof(int64_t));
    static const char *list_names[] = {"states", "families", "handles", "names"};
    SEXP out = PROTECT(ml_named_list(4, list_names));
    SEXP states = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)n));
    SEXP fams = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t)n));
    SEXP hs = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)n));
    SET_VECTOR_ELT(out, 0, states);
    SET_VECTOR_ELT(out, 1, fams);
    SET_VECTOR_ELT(out, 2, hs);
    SET_VECTOR_ELT(out, 3, names);
    Rf_setAttrib(out, Rf_install("list"), Rf_ScalarLogical(form != MOJOLEARN_RESULT_FORM_STATE));
    if (n > 0) {
        /* (each word field as stored when int64 of n words, from the one read; else converted by the core by name) */
        const int64_t *fw = fk >= 0 ? d->words + ML_FW * fk : NULL, *hw = hk >= 0 ? d->words + ML_FW * hk : NULL;
        if (fw != NULL && fw[1] == MOJOLEARN_DTYPE_I64 && fw[11] == n * 8 && ml_w_stored(fw) != NULL) {
            memcpy(families, ml_w_stored(fw), (size_t)n * 8);
        } else {
            rc = mojolearn_result_get(result, "family", families, n * 8, MOJOLEARN_DTYPE_I64, &frows, &fcols, &fdtype);
        }
        if (rc == 0 && hw != NULL && hw[1] == MOJOLEARN_DTYPE_I64 && hw[11] == n * 8 && ml_w_stored(hw) != NULL) {
            memcpy(handles, ml_w_stored(hw), (size_t)n * 8);
        } else if (rc == 0) {
            rc = mojolearn_result_get(result, hname, handles, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        }
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    }
    /* (every R object the answer needs exists before the handles are read: from here only the adoptions allocate) */
    for (int64_t i = 0; i < n; i++) {  /* each handle adopted at once (its finalizer frees it) */
        REAL(hs)[i] = (double)handles[i];
        INTEGER(fams)[i] = (int)families[i];
        SEXP one = ml_adopt(families[i], handles[i], "");
        R_SetExternalPtrProtected(one, parent);
        SET_VECTOR_ELT(states, (R_xlen_t)i, one);
        UNPROTECT(1);
    }
    UNPROTECT(6); /* hs, fams, states, out, names, hf */
    return out;
}

/* lane adopt-r-matlab (core-forms B1): EVERY ATTRIBUTE ANSWER THE CORE ASSEMBLES (mojolearn_estimator_present: a class
 * constant, the construction's value, a composed object such as monitor_, keyed states, a U8 text, a list of byte
 * strings, a container / meta-estimator / handle-valued attribute): ONE core call, its RESULT read by the one nested
 * reader (ML_LIST_INTS: int items R integers), or, for an answer of states, the adopted states (ml_result_models).
 * `mode` (R/model.R `attribute` knows which answer it asked for): 1 the construction's value, whose nested estimator is
 * the handle the caller GAVE (ML_LIST_GIVEN; any other answer's ESTIMATOR field is a NEW state, adopted as before), 2 a
 * byte text or a list of byte strings, its uint8 fields R's raw (ML_LIST_BYTES). (Replaces: the manifest dispatch of
 * R/model.R `attribute`, `.ml_compose`, and this glue's ml_attribute_result, ml_attribute_states, ml_attribute_raw;
 * `.ml_text_value` stays: a "json" text parsed by jsonlite is R's presentation, and function outputs use it too.) */
SEXP ml_present(SEXP state, SEXP name, SEXP mode_) {
    ml_handle *h = ml_live(state);
    const char *attribute = ml_string(name, "attribute");
    int mode = Rf_asInteger(mode_);
    /* (audit adopt-r-matlab, item 4, THE OWNERSHIP RULE: a MOJOLEARN_DTYPE_ESTIMATOR field of ANY present answer is a
     * handle the caller GAVE, never a new state: the construction's value, and a composed object's params too
     * (`_present_param`, mode 0), which this read as a NEW state and adopted: two owners of the caller's state, a double
     * free. A present answer's NEW states are int64 beside "family", an answer of states read by ml_result_models.) */
    int how = ML_LIST_INTS | ML_LIST_GIVEN | ((mode & 2) ? ML_LIST_BYTES : 0);
    /* (lane fields-form: the answer, its form words and its directory in ONE call, mojolearn_estimator_present_read;
     * was present, then form, then fields: a param or text attribute is one C call, as get_param / the bytes read was) */
    int64_t result = 0;
    int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t *words = (int64_t *)R_alloc((size_t)ML_READ_FIELDS * ML_FW, sizeof(int64_t));
    char *dnames = (char *)R_alloc((size_t)ML_READ_NAMES, 1);
    int64_t prc = mojolearn_estimator_present_read(h->state, attribute, &result, form, words, ML_READ_FIELDS, dnames,
                                                   ML_READ_NAMES);
    if (prc != 0) ml_raise_core_freeing("estimator_present", prc, result);  /* (a result written is freed first) */
    SEXP held = ml_result_hold(result);
    ml_dir d;
    ml_dir_finish(result, form, words, dnames, &d);
    int states = form[0] == MOJOLEARN_RESULT_FORM_STATE || form[0] == MOJOLEARN_RESULT_FORM_STATES ||
                 form[0] == MOJOLEARN_RESULT_FORM_NAMED_STATES;
    SEXP out = PROTECT(states ? ml_result_models(result, form[0], state, &d)
                              : ml_result_list_of(result, how, form, &d));
    ml_result_release(held);
    UNPROTECT(2);
    return out;
}

/* lane adopt-r-matlab (core-forms B4): scikit-learn's get_params(deep) WHOLE (mojolearn_estimator_get_params): ONE core
 * call, one field per key in the core's order, read by the one nested reader (a nested estimator the handle given).
 * R/model.R `get_params`. (Replaces R/model.R's one ml_get_param per key, `.ml_param_values`.) */
SEXP ml_get_params(SEXP state, SEXP deep) {
    ml_handle *h = ml_live(state);
    /* (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read; was get_params, form,
     * fields: get_params of one or two parameters is one C call, at or below the per-key get_param it replaced) */
    int64_t result = 0;
    int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t *words = (int64_t *)R_alloc((size_t)ML_READ_FIELDS * ML_FW, sizeof(int64_t));
    char *dnames = (char *)R_alloc((size_t)ML_READ_NAMES, 1);
    int64_t prc = mojolearn_estimator_get_params_read(h->state, Rf_asLogical(deep) == TRUE ? 1 : 0, &result, form,
                                                      words, ML_READ_FIELDS, dnames, ML_READ_NAMES);
    if (prc != 0) ml_raise_core_freeing("estimator_get_params", prc, result);  /* (a result written is freed first) */
    SEXP held = ml_result_hold(result);
    ml_dir d;
    ml_dir_finish(result, form, words, dnames, &d);
    SEXP out = PROTECT(ml_result_list_of(result, ML_LIST_INTS | ML_LIST_GIVEN, form, &d));
    ml_result_release(held);
    UNPROTECT(2);
    return out;
}

SEXP ml_attribute(SEXP state, SEXP name) {
    ml_handle *h = ml_live(state);
    const char *attribute = ml_string(name, "attribute");
    int64_t form[6] = {0, 0, 0, 0, 0, 0};
    ML_CHECK("attribute_form", mojolearn_estimator_attribute_form(h->estimator, h->state, attribute, form));
    int64_t kind = form[0], rank = form[1];
    int64_t extents[3] = {form[2], form[3], form[4]};
    if (kind == MOJOLEARN_PRESENT_NONE) return R_NilValue;
    if (kind == MOJOLEARN_PRESENT_RESULT) {
        /* ABI 15 (lane adapters-thin K4): a CONTAINER attribute (tuple / list / csr) is the core's nested RESULT
         * (mojolearn_estimator_result): its fields and form (ml_result_fields), read by R/model.R `.ml_result_read` */
        int64_t result = 0;
        ML_CHECK("estimator_result", mojolearn_estimator_result(h->state, attribute, &result));
        return ml_result_fields_as(result, 1);  /* (an int item an R integer, as `.ml_contain`'s as.integer was) */
    }
    if (kind == MOJOLEARN_PRESENT_LIST || kind == MOJOLEARN_PRESENT_OPTIONAL) {
        /* (an OPTIONAL one by item too: an item the core reads as MOJOLEARN_DTYPE_NONE is NULL, ml_attribute_value) */
        int64_t items = -1;
        ML_CHECK("attribute_items", mojolearn_estimator_attribute_items(h->estimator, h->state, attribute, &items));
        if (items < 0 || items > INT_MAX) Rf_error("mojolearn: attribute %s has %lld items", attribute, (long long)items);
        SEXP out = PROTECT(Rf_allocVector(VECSXP, (R_xlen_t)items));
        for (int64_t i = 0; i < items; i++) {  /* one read per item of the core's list */
            SET_VECTOR_ELT(out, (R_xlen_t)i, ml_attribute_value(h, attribute, i, rank > 2 ? 2 : rank, extents,
                                                                form[5]));
        }
        UNPROTECT(1);
        return out;
    }
    return ml_attribute_value(h, attribute, -1, rank, extents, form[5]);
}

/* (Deleted, lane adopt-r-matlab (core-forms B1): ml_attribute_result, a "result" attribute's RESULT read with its own
 * form refusal: R/model.R `attribute()` reads it with ml_present, which also reads an answer of states.) */

/* (thin3-g2: ml_attribute_flat, a "container_rows" attribute's flat read, is deleted: such an attribute is the core's
 * nested RESULT, read by ml_attribute's MOJOLEARN_PRESENT_RESULT branch; the same R value, R/model.R) */

/* (Deleted, lane adopt-r-matlab (core-forms B1): ml_attribute_raw and its ml_raw_item, a "text" / "ragged_lengths"
 * attribute's bytes read item by item: the core answers both whole (mojolearn_estimator_present: one TEXT, or a LIST of
 * U8 fields the glue reads as raw vectors, ml_result_field_as), R/model.R `attribute()`'s ml_present.) */

/* ---- ABI 10: handle-valued attributes, clone, set_params, get_param, model files ---------------------------- */

/* A NEW R state around a core handle the caller owns now (an attribute's estimator, a clone, a loaded model):
 * wrapped at once in an external pointer with its finalizer (so it is freed exactly once whatever happens next).
 * `estimator` the class name its attribute reads use ("" when not known yet: R/model.R names it, ml_name_state).
 * PROTECTed: the caller UNPROTECTs one slot. */
static SEXP ml_adopt(int64_t family, int64_t state, const char *estimator) {
    ml_handle *h = (ml_handle *)malloc(sizeof(ml_handle));
    if (h == NULL) {
        (void)mojolearn_member_free(family, state);
        Rf_error("mojolearn: out of memory for a model handle");
    }
    h->family = family;
    h->state = state;
    h->n_forms = 0;  /* (lane predict-cache: no kept form yet, ml_formed) */
    h->next_form = 0;
    h->form_own = 0;
    /* lane wiring-core (no adapter shifts an index): R counts from 1; the library adds the base to this state's position
     * outputs (attributes, method outputs, get_params). Every model R holds is adopted here, once. */
    (void)mojolearn_estimator_index_base(state, 1);
    size_t n = strlen(estimator);
    if (n >= ML_NAME_CAP) n = ML_NAME_CAP - 1;
    memcpy(h->estimator, estimator, n);
    h->estimator[n] = '\0';
    SEXP ptr = PROTECT(R_MakeExternalPtr(h, ml_tag_state(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, ml_finalize, TRUE);
    return ptr;
}

/* lane wire-gen (ABI 13, A3.5): a NEW state a function answered as a "state" output (its family and handle: two
 * int64 words, read as doubles by R/model.R), adopted under `estimator` (its class). */
SEXP ml_adopt_state(SEXP family, SEXP state, SEXP estimator) {
    SEXP ptr = ml_adopt((int64_t)Rf_asReal(family), (int64_t)Rf_asReal(state), ml_string(estimator, "estimator"));
    UNPROTECT(1);
    return ptr;
}

/* Lane wiring-core (parity-main G18 W4): a live model's core handle as a double (handles are below 2^53), so R/model.R
 * can tell whether a function answered the very state the caller gave (check_cv's cv, get_scorer's scoring). */
SEXP ml_state_word(SEXP state) {
    return Rf_ScalarReal((double)ml_live(state)->state);
}

/* The estimator name of a state adopted without one (a handle-valued attribute's: the core's RESULT gives its family,
 * not its class; R/model.R reads the class the core answers, `.ml_state_class`, and sets it here). */
SEXP ml_name_state(SEXP state, SEXP estimator) {
    ml_handle *h = ml_live(state);
    const char *name = ml_string(estimator, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    memcpy(h->estimator, name, strlen(name) + 1);
    return R_NilValue;
}

/* (Deleted, lane adopt-r-matlab (core-forms B1): ml_attribute_states, a handle-valued attribute's NEW states read from
 * mojolearn_estimator_result, then a mojolearn_estimator_attribute_form call for one state or a list: ml_present answers
 * both in one RESULT, its "@form" saying which, read by ml_result_models.) */

/* ABI 10 (decision (e)): scikit-learn's clone (mojolearn_estimator_clone): a NEW UNFITTED state with the state's
 * parameters, nested estimators as the core cloned them; what R/model.R refits a fitted model's settings on (no named
 * values re-sorted, no nested state remade, no grid re-sent). */
SEXP ml_clone(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t family = -1, clone = 0;
    ML_CHECK("estimator_clone", mojolearn_estimator_clone(h->state, &family, &clone));
    SEXP ptr = ml_adopt(family, clone, h->estimator);
    /* ABI 11 (the header's LENT rule): a clone borrows the same LENT buffers, so it holds what the state holds */
    R_SetExternalPtrProtected(ptr, R_ExternalPtrProtected(state));
    UNPROTECT(1);
    return ptr;
}

/* ABI 11 (decision (m)): the Python class name of a state (mojolearn_estimator_class: made by name, loaded, cloned or
 * handed out by a handle-valued attribute), THE TEXT BUFFER PROTOCOL: the length first, then the name. R/model.R names
 * a handed-out or loaded model's class by it (`.ml_state_class`: C_ml_class; lane AUDIT-W2-CAPI: pass3-b2's R runtime
 * called C_ml_estimator_class, which lane AUDIT-W2-GEN changed to C_ml_class: one name, this one). */
SEXP ml_class(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t length = 0, rc = 0;
    char *buf = NULL;
    ML_TEXT_READ(rc, buf, length, 0, mojolearn_estimator_class(h->state, ML_TB, ML_TC, &length));
    if (rc != 0) ml_raise_core("estimator_class", rc);
    return Rf_ScalarString(Rf_mkCharLenCE(buf, (int)length, CE_UTF8));
}

/* (thin6-g2b: ml_estimator_model_format, the model file format a class saves, is deleted: no R caller since thin6-g2
 * deleted `.ml_model_file`; the core refuses the save or load of a class without model files in its words) */

/* scikit-learn's set_params on THIS state (mojolearn_estimator_set_params; ABI 10: a fitted state keeps its fit where
 * the member takes the carry, else refused in words and the state left as it was). R/model.R calls it on a copy it
 * owns (R values are not shared). */
SEXP ml_set_params(SEXP state, SEXP keys, SEXP kinds, SEXP numbers, SEXP integers, SEXP bits, SEXP texts, SEXP tuples,
                   SEXP handles) {
    ml_handle *h = ml_live(state);
    ml_named v;
    ml_named_of(keys, kinds, numbers, integers, bits, texts, tuples, 1, &v);
    ml_handles_of(handles, &v);
    h->form_own++;  /* (lane predict-cache: its kept forms go stale, ml_formed) */
    ML_CHECK("estimator_set_params", mojolearn_estimator_set_params(h->state, v.n, v.keys, v.kinds, v.numbers,
                                                                    v.integers, v.texts, v.tuples, v.handles));
    ml_keep_lent(state, &v, handles, 0); /* ABI 11: the new LENT values join the ones the state already holds */
    return R_NilValue;
}

/* scikit-learn's get_params()[key] of the state as mojolearn_estimator_get_param answers it (the member-case runner's
 * get_param word, tests/testthat/helper-member_cases.R `mc_get_param`): list(kind, number, integer, bits, text,
 * handle): `integer` the INT's value as a double, `bits` its exact int64 words, `text` a TEXT's (the text buffer
 * protocol). One core call (two for a text longer than ML_NAME_CAP). */
SEXP ml_get_param(SEXP state, SEXP key_) {
    ml_handle *h = ml_live(state);
    const char *key = ml_string(key_, "key");
    int64_t kind = -1, integer = 0, length = 0, handle = 0;
    double number = 0.0;
    char *text = NULL;
    int64_t rc = 0;
    ML_TEXT_READ(rc, text, length, ML_NAME_CAP,
                 mojolearn_estimator_get_param(h->state, key, &kind, &number, &integer, ML_TB, ML_TC, &length,
                                               &handle));
    if (rc != 0) ml_raise_core("estimator_get_param", rc);
    static const char *names[] = {"kind", "number", "integer", "bits", "text", "handle"};
    SEXP out = PROTECT(ml_named_list(6, names));
    SET_VECTOR_ELT(out, 0, Rf_ScalarInteger((int)kind));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(number));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal((double)integer));
    SEXP bits = PROTECT(Rf_allocVector(REALSXP, 1));
    memcpy(REAL(bits), &integer, sizeof integer);
    SET_VECTOR_ELT(out, 3, bits);
    UNPROTECT(1);
    /* the TEXT (its *text_length bytes; 0 for every other kind: "") */
    SET_VECTOR_ELT(out, 4, Rf_ScalarString(Rf_mkCharLenCE(text, kind == MOJOLEARN_VALUE_TEXT ? (int)length : 0, CE_UTF8)));
    SET_VECTOR_ELT(out, 5, Rf_ScalarReal((double)handle));
    /* (Deleted, lane adopt-r-matlab (core-forms B4): the value's elements, numbers / integers / texts, read by
     * mojolearn_estimator_get_param_times, _get_param_tree or _get_param_sizes + _get_param_items, for R/model.R's
     * per-key get_params decoding: get_params() reads the core's whole answer, `.ml_get_params`; the member-case
     * runner's get_param word reads the kind, number, integer, handle and text only.) */
    UNPROTECT(1);
    return out;
}

/* MODEL FILES (ABI 10, lane P3-S1): the BYTES of the Python package's model file for a fitted state made by name
 * (mojolearn_model_save: the size asked, then the copy, back to back inside this one .Call: the state's one operation),
 * as an R raw vector. */
SEXP ml_model_save(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t length = 0;
    ML_CHECK("model_save", mojolearn_model_save(h->family, h->state, NULL, 0, &length));
    if (length < 0 || (uint64_t)length > (uint64_t)R_XLEN_T_MAX) Rf_error("mojolearn: a model file of %lld bytes", (long long)length);
    SEXP out = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)length));
    ML_CHECK("model_save", mojolearn_model_save(h->family, h->state, RAW(out), length, &length));
    UNPROTECT(1);
    return out;
}

/* A FITTED state from a model file's bytes, as the R state of `estimator` (the Python class whose load reads it, as
 * Python's `Class.load(path)`). ABI 14 (core-state row 21): mojolearn_model_load_as, the core refuses a file of
 * another class in its words. */
SEXP ml_model_load(SEXP bytes, SEXP estimator, SEXP device) {
    ml_check_library();
    if (TYPEOF(bytes) != RAWSXP) Rf_error("mojolearn: the model file's bytes are a raw vector");
    const char *name = ml_string(estimator, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    /* adapters3 (item 4, the device word in R; core-admission row 22): `device` NULL (the library's own column) or its
     * text, as the core's device word (mojolearn_device_word refuses any other text in the constructor's words; a
     * value that is not one text goes as its deparsed text, is_text 0) */
    int64_t word = MOJOLEARN_DEVICE_DEFAULT;
    if (Rf_isNull(device)) {
        ML_CHECK("device_word", mojolearn_device_word(NULL, 1, &word));
    } else if (Rf_isString(device) && XLENGTH(device) == 1 && STRING_ELT(device, 0) != NA_STRING) {
        ML_CHECK("device_word", mojolearn_device_word(CHAR(STRING_ELT(device, 0)), 1, &word));
    } else {
        ML_CHECK("device_word", mojolearn_device_word(Rf_isString(device) ? "NA" : "<not a text>", 0, &word));
    }
    int64_t family = -1, state = 0;
    ML_CHECK("model_load", mojolearn_model_load_as(XLENGTH(bytes) > 0 ? (const void *)RAW(bytes) : NULL,
                                                   (int64_t)XLENGTH(bytes), word, name, &family, &state));
    SEXP ptr = ml_adopt(family, state, name);
    UNPROTECT(1);
    return ptr;
}

/* The format tag of a model file's bytes, without loading it (mojolearn_model_format). */
SEXP ml_model_format(SEXP bytes) {
    if (TYPEOF(bytes) != RAWSXP) Rf_error("mojolearn: the model file's bytes are a raw vector");
    const void *b = XLENGTH(bytes) > 0 ? (const void *)RAW(bytes) : NULL;
    int64_t len = 0, rc = 0;
    char *buf = NULL;
    ML_TEXT_READ(rc, buf, len, 0, mojolearn_model_format(b, (int64_t)XLENGTH(bytes), ML_TB, ML_TC, &len));
    if (rc != 0) ml_raise_core("model_format", rc);
    return Rf_ScalarString(Rf_mkCharLenCE(buf, (int)len, CE_UTF8));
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

/* ---- save / restore: THE STATE BLOB (ABI 14, core-state row 15: mojolearn_state_save / _load) ---------------- */

static SEXP ml_named_list(int n, const char **names) {
    SEXP out = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP nm = PROTECT(Rf_allocVector(STRSXP, n));
    for (int i = 0; i < n; i++) SET_STRING_ELT(nm, i, Rf_mkChar(names[i]));
    Rf_setAttrib(out, R_NamesSymbol, nm);
    UNPROTECT(2);
    return out;
}

/* The state's blob as a raw vector (the two-call protocol; fitted or not). The core refuses what it cannot save, in
 * its words. (Deleted: the export walk, the block list, the labels' own restore.) */
SEXP ml_save(SEXP state) {
    ml_handle *h = ml_live(state);
    int64_t len = 0;
    ML_CHECK("state_save", mojolearn_state_save(h->family, h->state, NULL, 0, &len));
    SEXP raw = PROTECT(Rf_allocVector(RAWSXP, (R_xlen_t)len));
    if (len > 0) ML_CHECK("state_save", mojolearn_state_save(h->family, h->state, RAW(raw), len, &len));
    UNPROTECT(1);
    return raw;
}

/* lane adopt-r-matlab (core-forms R15): the class a state blob holds (mojolearn_state_class: the blob carries it; THE
 * TEXT BUFFER PROTOCOL), one string. */
SEXP ml_state_class(SEXP blob) {
    ml_check_library();
    if (TYPEOF(blob) != RAWSXP) Rf_error("mojolearn: a saved state's blob is a raw vector");
    const void *bytes = XLENGTH(blob) > 0 ? (const void *)RAW(blob) : NULL;
    int64_t length = 0, rc = 0;
    char *buf = NULL;
    ML_TEXT_READ(rc, buf, length, ML_NAME_CAP, mojolearn_state_class(bytes, (int64_t)XLENGTH(blob), ML_TB, ML_TC,
                                                                      &length));
    if (rc != 0) ml_raise_core("state_class", rc);
    return Rf_ScalarString(Rf_mkCharLenCE(buf, (int)length, CE_UTF8));
}

/* The state a blob holds, as the R state of `estimator` (mojolearn_state_load, that class expected: another class or
 * another library build refused in the core's words). Lane adopt-r-matlab (core-forms R15): `estimator` NULL expects
 * no class: the state is the blob's own class (mojolearn_state_class), the name its handle carries. */
SEXP ml_restore(SEXP estimator, SEXP blob) {
    ml_check_library();
    if (TYPEOF(blob) != RAWSXP) Rf_error("mojolearn: a saved state's blob is a raw vector");
    SEXP own = PROTECT(Rf_isNull(estimator) ? ml_state_class(blob) : estimator);
    const char *name = ml_string(own, "estimator");
    if (strlen(name) >= ML_NAME_CAP) Rf_error("mojolearn: estimator name too long");
    int64_t family = -1, state = 0;
    ML_CHECK("state_load", mojolearn_state_load(XLENGTH(blob) > 0 ? (const void *)RAW(blob) : NULL,
                                                (int64_t)XLENGTH(blob), MOJOLEARN_DEVICE_DEFAULT,
                                                Rf_isNull(estimator) ? NULL : name, &family, &state));
    SEXP ptr = ml_adopt(family, state, name);
    UNPROTECT(2);
    return ptr;
}

/* lane adopt-r-matlab (core-forms R13; the member-case runner's items_refuse word, a test probe as ml_text_protocol is):
 * a LIST attribute's item count asked with MOJOLEARN_ITEMS_REFUSE, so an attribute that is no list is refused in the
 * core's one text. */
SEXP ml_attribute_items(SEXP state, SEXP name) {
    ml_handle *h = ml_live(state);
    int64_t items = MOJOLEARN_ITEMS_REFUSE;
    ML_CHECK("attribute_items", mojolearn_estimator_attribute_items(h->estimator, h->state,
                                                                    ml_string(name, "attribute"), &items));
    return Rf_ScalarReal((double)items);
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

/* ABI 12 (lane CORE-VERIFY): THE CORE VERIFY. `coverage` FALSE: mojolearn_verify_run over every lane with `flags`
 * (0, or MOJOLEARN_VERIFY_FLAG_TAMPER); TRUE: mojolearn_verify_coverage. The RESULT's every field as a named list
 * (ml_result_fields: TEXT a character vector, int64 a double vector; the result freed). R/estimators_generated.R
 * `verify()` makes the data frame of the manifest's columns. The core compares and hashes; this reads. */
SEXP ml_verify(SEXP coverage, SEXP flags) {
    int64_t result = 0;
    if (Rf_asLogical(coverage) == TRUE) {
        ML_CHECK("verify_coverage", mojolearn_verify_coverage(&result));
    } else {
        ML_CHECK("verify_run", mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, (int64_t)Rf_asInteger(flags), &result));
    }
    return ml_result_fields(result);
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

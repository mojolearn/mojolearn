/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
 *
 * mojolearn_lean.c: THE LEAN 4 ADAPTER'S ONE C FILE over the core's flat C API (capi/mojolearn_core.h, interface
 * version 14; lane lean4, 2026-12-07). The Lean side (lean/Mojolearn/Runtime.lean) declares every
 * function below with @[extern]; the wrappers in lean/Mojolearn/Generated/ are written from capi/mojolearn_api.json by
 * tools/ops/adapter_templates/lean_template.py. Nothing here names an estimator, a parameter, a default, a choice or
 * where an attribute is stored: an estimator is made BY NAME from named values (mojolearn_estimator_new_with_block: the
 * core's defaults, checks, refusal texts and stages), fitted and called by the operation words the core gives for each
 * method (resolved ONCE per generated slot), its outputs sized by the core's presented form
 * (mojolearn_member_call_form), its attributes read in the form the core presents (mojolearn_estimator_attribute_form).
 *
 * THE RUNTIME'S FIVE DUTIES (capi/README.md "ADDING A LANGUAGE"):
 *   1. load and check: the core library of the column is opened ONCE (dlopen, after its two Mojo runtime libraries by
 *      full path, as the MATLAB, Julia and ctypes adapters do), every C entry resolved ONCE into a pointer typed by the
 *      header's own prototype (`ml_*`), the library's interface version and schema hash compared with this header's and
 *      with the hash the generated Lean files were written from (`ml_lean_expect_schema`, `Mojolearn.load`; never from an
 *      `initialize`, which Lean runs in its interpreter at build time).
 *   2. values: a Lean `Mojolearn.Value` is laid out as one named value of the header (`ml_pack_value`), once per call.
 *   3. arrays: an `NDArray` is a ByteArray (or, for float64, a FloatArray: both unboxed Lean scalar arrays) with a dtype
 *      and a shape. X, y and sample weights go to the core as a `mojolearn_strided` descriptor POINTING INTO the Lean
 *      array (no copy: the core takes an accepted dtype in C order by pointer and converts anything else once); a TEXT y
 *      is the NUL-separated bytes themselves. Every array VALUE of any rank and dtype goes as a strided descriptor
 *      pointing into it (lane thin9-g3; LENT to a construction: the estimator object keeps the Lean array alive).
 *      Every output the core sizes before the call is allocated HERE as the Lean array it becomes
 *      (a ByteArray, or a FloatArray for float64) and written by the core in place: no copy after the call. What is
 *      copied, once per call and never per element of the model's work: an `Array Int64` value into one int64 buffer
 *      (Lean boxes each element), an `Array String` into one NUL-separated buffer (the header's TEXTS form), a nested
 *      value into its TREE nodes, and a RESULT field into its Lean array (the RESULT is the core's and is freed here).
 *   4. errors: a nonzero return becomes an `IO.userError` holding the core's full text (it begins with the Python
 *      exception class: "ValueError: ..."), read at once on the calling thread; this file's own refusals begin with
 *      "mojolearn (Lean 4 adapter): ". Warnings (a call's MOJOLEARN_NOTICED, a fit's notices, a RESULT's notices) are
 *      written to stderr as "mojolearn: <Category>: <text>" (Lean has no warning system).
 *   5. lifetime: the core owns a state; a Lean `Estimator` is an external object whose finalizer frees it exactly once
 *      (mojolearn_member_free) and drops the Lean arrays it lent to the core. The core library is never closed.
 *
 * THREADS (capi/mojolearn_core.h "THREADS"): Lean tasks may call from several threads. Each estimator object holds a
 * mutex taken for every call that names its state (one state, one thread at a time). THE CORE takes the process-wide
 * lock itself (core/process_lock.mojo: a kind without MOJOLEARN_GIL_FREE, a meta construction, a load, a function call,
 * the verify); this file takes none and decides nothing about it (lane thin6-g3, decided item 5: deleted g_core_lock,
 * its init and its eleven take / give sites). A save's sizing and copy calls are made back to back under the state's
 * mutex.
 *
 * CARE (AGENTS.md "No refactor adds cost on a hot path"): a generated method passes its slot number; the slot's core
 * words (op, query, fit output, inputs, output form, output count) are resolved by name ONCE and kept; a function's id
 * and output table likewise. Per call: the argument layout (one pass over the named values), the presented-form ask
 * (one core call: the output's size), the call. Nothing loops over the data here.
 *
 * LANE LEAN4B (2026-12-07: every form the other adapters serve): the rich call of the neural surface
 * (ml_lean_call_rich: an array block, tensor / int / state dsts, data / tensors RESULT fields, ragged / byte / id X),
 * the whole one-call construction (a block, kept arrays, param groups as one nested value whose arrays are the block's,
 * "lent" params, named constructors by their entry's name), sparse NDArrays (a mojolearn_sparse descriptor pointing into
 * the parts; MOJOLEARN_SPARSE_DENSIFY asked on every member X, the core applies it), tensors as values (INT / TENSORS), get_param of a nested
 * estimator (the value given, kept by the object), and the structure encoder of the digest-of-any-value functions
 * (ml_lean_function_filled). (Lane thin4-g3: the copies this note listed are gone: a ragged X's items go as block
 * entries the core joins, and the core writes a digest value's structure text.)
 *
 * LANE ADAPTERS-THIN (2026-12-09, ABI 15; capi/mojolearn_core.h "lane adapters-thin"): THE CORE DECIDES. One nested
 * RESULT reader (ml_result_value; lane fields-form: over the RESULT's one mojolearn_result_read, its form, public
 * names and "@nesting" form fields) answers every RESULT: a list form
 * method answer, a container attribute (MOJOLEARN_PRESENT_RESULT), a function output the core cut or listed, a CSR. Every
 * construction ARRAY is LENT (no size rule), explicit folds and every dict (lane del2) are TREE values, digest(value) is
 * ONE TREE (no structure encoder), a rank-3 X is its strided descriptor (no X_STEPS), a named estimator list goes with
 * the names given. Deleted: ml_lean_split, the structure encoder, the folds words, ml_reserved_field, the lent names.
 *
 * LANE FORMS-B (2026-12-08, ABI 15): explicit cross-validation folds (now a TREE: lane adapters-thin); a float32 value of an NN block state's construction LENT as a COPY this file owns and
 * the object keeps (the core writes such a state in place; a Lean value may be shared, so the caller's buffer is never
 * written: one copy, the one the core made before); a rank-4+ attribute at its full shape
 * (mojolearn_estimator_attribute_shape_n); a DATETIMES get_param as an NDArray of datetimeNs written by the core
 * (mojolearn_estimator_get_param_times). The containers are Runtime.lean's (layout of the answers, in Lean).
 *
 * PLATFORMS: Linux and macOS (dlopen).
 *
 * THE LEAN OBJECT LAYOUTS this file reads and builds (lean/Mojolearn/Runtime.lean; compile risks of the RESULT): an
 * inductive's constructor index is lean_obj_tag; object fields first, in declaration order, then scalar fields (an
 * enumeration as one uint8, Int64 / UInt64 / Float as 8 bytes) at byte offset (object fields x sizeof(void *)); a
 * nullary constructor of an inductive with fields is lean_box(index); `Option` is none = lean_box(0), some = tag 1;
 * `Prod` tag 0 with two objects; a structure of ONE field is that field itself.
 */
#include <lean/lean.h>

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "mojolearn_core.h"
/* the manifest's words (ml_vendor_word, ml_device_name, ml_mode_name, ml_category_name), its state-keeping operations
 * (ml_op_keeps_state) and ML_ENTRIES, the core functions this file calls (generated: tools/ops/gen_adapters.py --lang
 * lean) */
#include "mojolearn_lean_words.h"

#if defined(_WIN32)
#error "mojolearn_lean.c loads the core library with dlopen: Linux and macOS only"
#endif

#if defined(__APPLE__)
#define ML_EXT ".dylib"
#else
#define ML_EXT ".so"
#endif

#define ML_PATH_CAP 4096
#define ML_ERR_CAP 4096
#define ML_NO_SLOT 0xFFFFFFFFu
/* audit w481a: a generated slot whose method keeps a sparse X's form (the manifest's method "sparse" "output" "same" /
 * "csr": transform and fit_transform of Log1pTransformer, TotalCountNormalizer, HighlyVariableGenes, ...) carries
 * this bit in the slot number lean_template.py emits; slots stay far below it (ML_SLOT_CHUNKS * ML_SLOT_CHUNK) */
#define ML_SLOT_SPARSE_SAME 0x80000000u
#define ML_ADAPTER "mojolearn (Lean 4 adapter): "

_Static_assert(sizeof(mojolearn_strided) == MOJOLEARN_STRIDED_WORDS * 8, "mojolearn_strided is 22 words");

/* ---- 1. the C entries: one typed pointer each, resolved ONCE at load. The list, ML_ENTRIES, is GENERATED into
 * mojolearn_lean_words.h from the core functions this file calls (`ml_<name>(`: tools/ops/adapter_templates/r_glue.py
 * `adapter_entries`); a new call here is listed by rerunning python3 tools/ops/gen_adapters.py --lang lean (its --check
 * fails until then) --------------------------------------------------------------------------------------------- */

#define ML_DECLARE(name) static __typeof__(&mojolearn_##name) ml_##name = NULL;
ML_ENTRIES(ML_DECLARE)
#undef ML_DECLARE

static void *g_lib = NULL;                 /* the core library, never closed */
static char g_lib_path[ML_PATH_CAP];
static int64_t g_expected_hash = 0;        /* the generated Lean files' schema hash (0: not stated yet) */
static pthread_mutex_t g_load_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_slot_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static lean_external_class *g_est_class = NULL;

/* this thread's adapter refusal text (an entry formats it, then turns it into an IO error) */
static __thread char t_err[ML_ERR_CAP];
/* what this file's own last refusal is (an identifier of core/error_identifiers.mojo: the memory, the library, or the argument it was
 * given), its words in t_err;
 * NULL while the thread's last refusal is the core's (ml_core_text). Read by ml_lean_last_refusal */
static __thread const char *t_own = NULL;

static const char *ml_fail(const char *fmt, ...) {
    va_list ap;
    t_own = strstr(fmt, "out of memory") != NULL ? "OUT_OF_MEMORY" : "INVALID_ARGUMENT";  /* (of this file's words, no value's) */
    size_t n = strlen(ML_ADAPTER);
    memcpy(t_err, ML_ADAPTER, n);
    va_start(ap, fmt);
    vsnprintf(t_err + n, sizeof t_err - n, fmt, ap);
    va_end(ap);
    return t_err;
}

/* ---- 4. errors -------------------------------------------------------------------------------------------------- */

static lean_obj_res ml_io_error_text(const char *text) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(text)));
}

/* The calling thread's core refusal, read at once (before this thread's next call that may refuse). It is written
 * INTO t_err and t_err is returned: never copy it into t_err again (snprintf(t_err, .., "%s", ml_core_text(..)) has
 * overlapping source and destination, undefined behaviour that glibc answers with an empty text: the Lean runner's
 * "refused with got: (empty)" lines of 2026-12-11). */
static const char *ml_core_text(const char *what, int64_t rc) {
    t_own = NULL;
    int64_t len = ml_core_last_error(NULL, 0);
    if (len <= 0) {
        snprintf(t_err, sizeof t_err, "mojolearn core: %s failed (code %lld) with no error text", what, (long long)rc);
        return t_err;
    }
    if (len >= (int64_t)sizeof t_err) len = (int64_t)sizeof t_err - 1;
    (void)ml_core_last_error(t_err, len + 1);
    return t_err;
}

/* THE TEXT BUFFER PROTOCOL, ONCE (lane thin9-g3, py-thin's `_text_answer`; was a copy in each reader: a RESULT field's
 * name (twice), get_params' keys, a model file's format, a function output's name): `entry(ctx, NULL, 0, &len)` answers
 * the text's byte count, then `entry(ctx, buf, len + 1, &len)` writes it NUL-ended into a buffer allocated here, which
 * the caller frees. NULL on a refusal or no memory (t_err says why, naming the entry `what`). Once per text read; the
 * `ml_tx_*` functions below are the entries in this one form (`ml_text_ctx` their arguments). */
typedef struct ml_text_ctx {
    int64_t a, b;       /* the entry's two leading words (a state, a RESULT, an id; a field / output index, a flag) */
    const void *p;      /* bytes the entry reads (a model file's) */
    int64_t *outs;      /* the entry's other answers (get_params' count; a function output's kind, dtype, rank) */
} ml_text_ctx;

typedef int64_t (*ml_text_entry)(const ml_text_ctx *ctx, char *buf, int64_t cap, int64_t *len);

static char *ml_text_read(ml_text_entry entry, const ml_text_ctx *ctx, const char *what, int64_t *length) {
    int64_t len = 0;
    int64_t rc = entry(ctx, NULL, 0, &len);
    int64_t cap = len;
    char *buf = (rc == 0 && len >= 0) ? (char *)malloc((size_t)len + 1) : NULL;
    if (buf != NULL) rc = entry(ctx, buf, cap + 1, &len);
    if (buf == NULL || rc != 0) {
        free(buf);
        if (rc != 0) (void)ml_core_text(what, rc);  /* (in t_err) */
        else (void)ml_fail("out of memory reading the text of %s", what);
        return NULL;
    }
    if (len > cap || len < 0) len = cap;
    buf[len] = '\0';
    if (length != NULL) *length = len;
    return buf;
}

static int64_t ml_tx_param_names(const ml_text_ctx *c, char *buf, int64_t cap, int64_t *len) {
    return ml_estimator_param_names(c->a, c->b, buf, cap, len, &c->outs[0]);
}

static int64_t ml_tx_model_format(const ml_text_ctx *c, char *buf, int64_t cap, int64_t *len) {
    return ml_model_format(c->p, c->a, buf, cap, len);
}

static int64_t ml_tx_function_output(const ml_text_ctx *c, char *buf, int64_t cap, int64_t *len) {
    return ml_function_output(c->a, c->b, buf, cap, len, &c->outs[0], &c->outs[1], &c->outs[2]);
}

/* (Deleted: ML_CATEGORY and ml_category, a hand copy of the core's warning classes (src/core/member_notice_text.mojo
 * `member_notice_category_name`): ml_category_name, generated from the manifest's notice_categories, which
 * tools/ops/gen_member_schema.py reads from the core's own lines; "Warning" for a code it does not name, as before) */

/* ---- 5. the estimator object ------------------------------------------------------------------------------------ */

/* Plain checked destinations are keyed by op, flags and the admitted input shape. At most ML_FORM_SLOTS per estimator. */
#define ML_FORM_SLOTS 8
typedef struct ml_kept_form {
    int64_t op, flags, rank, extents[8];
    uint64_t gen;
    int64_t form[MOJOLEARN_X_FORM_WORDS];
} ml_kept_form;

typedef struct ml_est {
    int64_t family, state, mask;
    pthread_mutex_t lock;
    char *cls;                      /* the Python class name the core answers for the state, read once, whole
                                       (held after the struct, in its one allocation; "" when it answers none) */
    lean_object **kept;             /* Lean arrays LENT to the core (MOJOLEARN_VALUE_LENT): alive while the state is */
    size_t nkept, capkept;
    /* lane lean4b: the named values the model was made with (and set_params gave since), an Array (String x Value):
     * get_param of a nested estimator or a nested value answers the value given (the core answers the caller's own
     * handle), as every other adapter does; NULL for a loaded state */
    lean_object *given;
    /* lane lean4b: the arrays the construction KEPT (an optimizer's params: the manifest's "held_arrays"), an Array
     * NDArray in the declared order: a method's "held" array block entries are these (the core writes them in place) */
    lean_object *held;
    /* lane predict-cache: its plain calls' presented forms (`ml_formed`), read and written under `lock`; a new object
     * (made, loaded, restored, cloned) keeps none (calloc) */
    int n_forms, next_form;
    ml_kept_form forms[ML_FORM_SLOTS];
} ml_est;

static void ml_est_finalize(void *p) {
    ml_est *e = (ml_est *)p;
    /* construction and free may run on any thread at once (the header's THREADS): no lock */
    if (e->state != 0 && g_lib != NULL) (void)ml_member_free(e->family, e->state);
    for (size_t i = 0; i < e->nkept; i++) lean_dec(e->kept[i]);
    free(e->kept);
    if (e->given != NULL) lean_dec(e->given);
    if (e->held != NULL) lean_dec(e->held);
    pthread_mutex_destroy(&e->lock);
    free(e);  /* (the class name lives in the same allocation, after the struct) */
}

static void ml_visit(b_lean_obj_arg f, lean_object *o) {
    lean_inc(f);
    lean_inc(o);
    lean_dec(lean_apply_1(f, o));
}

/* the Lean objects the external object holds (marking for tasks and persistence reaches them) */
static void ml_est_foreach(void *p, b_lean_obj_arg f) {
    ml_est *e = (ml_est *)p;
    for (size_t i = 0; i < e->nkept; i++) ml_visit(f, e->kept[i]);
    if (e->given != NULL) ml_visit(f, e->given);
    if (e->held != NULL) ml_visit(f, e->held);
}

/* the model's named values and kept arrays (owned references; replaces what it held) */
static void ml_est_hold(lean_object *est, lean_object *given, lean_object *held) {
    ml_est *e = (ml_est *)lean_get_external_data(est);
    if (e->given != NULL) lean_dec(e->given);
    if (e->held != NULL) lean_dec(e->held);
    e->given = given;
    e->held = held;
}

static void ml_dlpack_finalize(void *p);
static void ml_dlpack_foreach(void *p, b_lean_obj_arg f);
static lean_external_class *g_dlpack_class;

static void ml_once(void) {
    g_est_class = lean_register_external_class(ml_est_finalize, ml_est_foreach);
    g_dlpack_class = lean_register_external_class(ml_dlpack_finalize, ml_dlpack_foreach);  /* lane w687 */
}

static int ml_keep(ml_est *e, lean_object *o) {
    if (e->nkept == e->capkept) {
        size_t cap = e->capkept ? 2 * e->capkept : 4;
        lean_object **k = (lean_object **)realloc(e->kept, cap * sizeof(lean_object *));
        if (k == NULL) return 0;
        e->kept = k;
        e->capkept = cap;
    }
    lean_inc(o);
    e->kept[e->nkept++] = o;
    return 1;
}

/* A new Lean Estimator for a state the caller now owns: its capability mask and class read once. On a failure the
 * state is freed and NULL answered (t_err says why). */
static lean_object *ml_est_wrap(int64_t family, int64_t state, lean_object *const *lent, size_t nlent) {
    /* the class: THE TEXT BUFFER PROTOCOL into a first buffer (one call for every class name that fits, as before the
     * cap went), asked again at the length the core answers past it: no cap of the adapter's own. The name is held in
     * the object's own allocation (one calloc, as before); "" when the core answers none */
    char first[256];
    char *longer = NULL;
    const char *name = "";
    int64_t len = 0;
    if (ml_estimator_class(state, first, (int64_t)sizeof first, &len) == 0 && len >= 0) {
        name = first;
    } else if (len >= (int64_t)sizeof first) {
        longer = (char *)malloc((size_t)len + 1);
        if (longer != NULL && ml_estimator_class(state, longer, len + 1, &len) == 0) name = longer;
    }
    size_t n = name[0] != '\0' ? strlen(name) : 0;
    ml_est *e = (ml_est *)calloc(1, sizeof(ml_est) + n + 1);
    if (e == NULL) {
        free(longer);
        (void)ml_member_free(family, state);
        ml_fail("out of memory for an estimator object");
        return NULL;
    }
    e->cls = (char *)(e + 1);
    memcpy(e->cls, name, n);
    e->cls[n] = '\0';
    free(longer);
    e->family = family;
    e->state = state;
    pthread_mutex_init(&e->lock, NULL);
    if (ml_member_capabilities(family, state, &e->mask, NULL, NULL) != 0) e->mask = 0;
    for (size_t i = 0; i < nlent; i++) {
        if (!ml_keep(e, lent[i])) {
            ml_est_finalize(e);
            ml_fail("out of memory keeping a lent array");
            return NULL;
        }
    }
    return lean_alloc_external(g_est_class, e);
}

static ml_est *ml_est_of(b_lean_obj_arg o) { return (ml_est *)lean_get_external_data(o); }

/* the lock a call naming the state takes: its own mutex (one state, one thread); the core takes the process lock */
/* lane adopt-jl-lean (core-forms B1 / B3 / B4): the model whose call is being read on this thread, so a RESULT field of
 * MOJOLEARN_DTYPE_ESTIMATOR (a handle the caller GAVE: a grid candidate's model, a get_params model, a param answer)
 * is answered as the caller's own Estimator (`ml_given_field`); set while the model's lock is held */
static __thread ml_est *t_given_owner = NULL;

static void ml_enter(ml_est *e) {
    pthread_mutex_lock(&e->lock);
    t_given_owner = e;
}

static void ml_leave(ml_est *e) {
    if (t_given_owner == e) t_given_owner = NULL;
    pthread_mutex_unlock(&e->lock);
}

/* ---- 1. load and check ------------------------------------------------------------------------------------------ */

static int ml_file(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static const char *ml_load_error(const char *why) {
    return ml_fail("%s. The library is opened from MOJOLEARN_LIB_DIR when set, else from " MOJOLEARN_LEAN_LIB_DIR
                   " (found when the package was built: build again after moving the library); MOJOLEARN_RUNTIME_LIB_DIR "
                   "names the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings when not beside it, and "
                   "MOJOLEARN_LIB_NAME (mojolearn_core_<target>_<identical|fast>) another column; see the README", why);
}

/* (the library-name pattern `ml_valid_name` and its 256-byte cap are deleted: the selector refuses a name that is no
 * installed library, naming the installed ones, adapters/select/mojolearn_select.c `sel_choose` rule 1) */

/* THE LOAD (once per process, under g_load_lock): the two Mojo runtime libraries first by full path, then the core
 * library of the column, every entry resolved, the interface version and both schema hashes compared. NULL on success,
 * else the refusal text. A failed load is tried again by the next call (the environment may have been fixed). */
static const char *ml_load_locked(void) {
    if (g_lib != NULL) return NULL;
    const char *explicit_name = getenv("MOJOLEARN_LIB_NAME");
    const char *libdir = getenv("MOJOLEARN_LIB_DIR");
    if (libdir == NULL || libdir[0] == '\0') libdir = MOJOLEARN_LEAN_LIB_DIR; /* found at build: lean/lakefile.lean */
    /* WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
     * MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU
     * library; else an error), through libmojolearn_select in the library directory */
    static char chosen[4096];
    const char *name = (explicit_name && explicit_name[0]) ? explicit_name : "mojolearn_core";
    {
        char spath[ML_PATH_CAP];
        snprintf(spath, sizeof spath, "%s/libmojolearn_select%s", libdir, ML_EXT);
        if (ml_file(spath)) {
            void *sel = dlopen(spath, RTLD_NOW | RTLD_LOCAL);
            int64_t (*fn)(const char *, const char *, char *, int64_t) =
                sel ? (int64_t (*)(const char *, const char *, char *, int64_t))dlsym(sel, "mojolearn_select_library")
                    : NULL;
            if (fn == NULL) return ml_load_error("libmojolearn_select cannot be opened or has no mojolearn_select_library");
            if (fn(libdir, explicit_name ? explicit_name : "", chosen, (int64_t)sizeof chosen) != 0)
                return ml_fail("%s", chosen);
            name = chosen;
            /* the message of a fall-back to the CPU library (a Mac whose Metal cannot run the installed Metal library),
             * said as every warning is (`ml_notices`) */
            int64_t (*note)(char *, int64_t) = (int64_t (*)(char *, int64_t))dlsym(sel, "mojolearn_select_note");
            char said[4096];
            if (note != NULL && note(said, (int64_t)sizeof said) != 0) fprintf(stderr, "%s\n", said);
        }
    }
    const char *rtdir = getenv("MOJOLEARN_RUNTIME_LIB_DIR");
    int rt_required = rtdir != NULL && rtdir[0] != '\0';
    if (!rt_required) rtdir = libdir;
    static const char *const runtime[] = {"libKGENCompilerRTShared", "libAsyncRTMojoBindings"};
    char path[ML_PATH_CAP];
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "%s/%s%s", rtdir, runtime[i], ML_EXT);
        if (ml_file(path)) {
            /* RTLD_LOCAL, the flags of the known-good loaders of the same libraries (MATLAB, Julia, ctypes) */
            if (dlopen(path, RTLD_NOW | RTLD_LOCAL) == NULL) {
                char why[ML_PATH_CAP + 512];
                const char *de = dlerror();
                snprintf(why, sizeof why, "cannot open %s: %s", path, de ? de : "unknown error");
                return ml_load_error(why);
            }
        } else if (rt_required) {
            char why[ML_PATH_CAP + 64];
            snprintf(why, sizeof why, "no %s%s in %s", runtime[i], ML_EXT, rtdir);
            return ml_load_error(why);
        }
    }
    snprintf(path, sizeof path, "%s/lib%s%s", libdir, name, ML_EXT);
    if (!ml_file(path)) {
        char why[ML_PATH_CAP + 64];
        snprintf(why, sizeof why, "no lib%s%s in %s", name, ML_EXT, libdir);
        return ml_load_error(why);
    }
    /* RTLD_LOCAL: the core's symbols are reached through this handle only */
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        char why[ML_PATH_CAP + 512];
        const char *de = dlerror();
        snprintf(why, sizeof why, "cannot open %s: %s", path, de ? de : "unknown error");
        return ml_load_error(why);
    }
#define ML_RESOLVE(sym)                                                                                       \
    *(void **)(&ml_##sym) = dlsym(lib, "mojolearn_" #sym);                                                    \
    if (ml_##sym == NULL) {                                                                                   \
        return ml_fail("%s has no mojolearn_" #sym ": it is not a C interface version %d library", path,      \
                       MOJOLEARN_CORE_ABI_VERSION);                                                           \
    }
    ML_ENTRIES(ML_RESOLVE)
#undef ML_RESOLVE
    int64_t abi = ml_core_abi_version();
    if (abi != MOJOLEARN_CORE_ABI_VERSION) {
        return ml_fail("%s has C interface version %lld but the Lean 4 adapter was built against version %d: rebuild "
                       "it (lake build) against the header of the library it loads", path, (long long)abi,
                       MOJOLEARN_CORE_ABI_VERSION);
    }
    int64_t hash = ml_core_schema_hash();
    if (hash != (int64_t)MOJOLEARN_SCHEMA_HASH) {
        return ml_fail("%s was built from estimator schema %lld but the adapter's header from schema %lld: build the "
                       "library and the Lean package from one checkout", path, (long long)hash,
                       (long long)MOJOLEARN_SCHEMA_HASH);
    }
    if (g_expected_hash != 0 && hash != g_expected_hash) {
        return ml_fail("%s was built from estimator schema %lld but the generated Lean files from schema %lld: run "
                       "python3 tools/ops/gen_adapters.py --lang lean and rebuild", path, (long long)hash,
                       (long long)g_expected_hash);
    }
    snprintf(g_lib_path, sizeof g_lib_path, "%s", path);
    g_lib = lib;
    return NULL;
}

static const char *ml_load(void) {
    pthread_once(&g_once, ml_once);
    if (__atomic_load_n(&g_lib, __ATOMIC_ACQUIRE) != NULL) return NULL;
    pthread_mutex_lock(&g_load_lock);
    const char *why = ml_load_locked();
    pthread_mutex_unlock(&g_load_lock);
    return why;
}

#define ML_ENSURE()                                  \
    do {                                             \
        const char *ml_why_ = ml_load();             \
        if (ml_why_ != NULL) {                       \
            t_own = "LIBRARY_NOT_FOUND";             \
            return ml_io_error_text(ml_why_);        \
        }                                            \
    } while (0)

/* ---- lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; ABI 17): A DLPACK TENSOR'S OWNER
 * (Runtime.lean `DLPackTensor`): an external object over {the DLManagedTensor's address, its flags word
 * (MOJOLEARN_DLPACK_VERSIONED or 0)} whose finalizer calls the core's mojolearn_dlpack_free (the producer's deleter)
 * EXACTLY ONCE, unless `DLPackTensor.free` did it first or `release` handed the tensor to another consumer (the address
 * is cleared either way). Lean has no GPU array type: the raw address is the form (an `UInt64` a C producer gave).
 * Lifetime plumbing only: the core reads the tensor (the direct form, `ml_block_entry`'s dlpack case). */
typedef struct ml_dlpack {
    void *managed;
    int64_t flags;
    /* lane w691: a LENT tensor's NDArray (`DLPackTensor.lend`, an owned reference: its buffer is the memory the core's
     * tensor points at), released after the deleter; NULL for a producer's tensor */
    lean_object *keep;
} ml_dlpack;

static void ml_dlpack_finalize(void *p) {
    ml_dlpack *d = (ml_dlpack *)p;
    if (d->managed != NULL && __atomic_load_n(&g_lib, __ATOMIC_ACQUIRE) != NULL) ml_dlpack_free(d->managed, d->flags);
    if (d->keep != NULL) lean_dec(d->keep);
    free(d);
}

static void ml_dlpack_foreach(void *p, b_lean_obj_arg f) {
    ml_dlpack *d = (ml_dlpack *)p;
    if (d->keep != NULL) ml_visit(f, d->keep);  /* (lane w691: a lent tensor's NDArray) */
}

static lean_external_class *g_dlpack_class = NULL;

/* The owner of `managed` (a new Lean object, or NULL when out of memory). */
static lean_object *ml_dlpack_owner(void *managed, int64_t flags) {
    ml_dlpack *d = (ml_dlpack *)malloc(sizeof *d);
    if (d == NULL) return NULL;
    d->managed = managed;
    d->flags = flags;
    d->keep = NULL;
    return lean_alloc_external(g_dlpack_class, d);
}

LEAN_EXPORT lean_obj_res ml_lean_dlpack_own(uint64_t address, uint8_t versioned, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    if (address == 0) return ml_io_error_text(ml_fail("DLPackTensor.own: the tensor's address is 0"));
    lean_object *t = ml_dlpack_owner((void *)(uintptr_t)address, versioned ? MOJOLEARN_DLPACK_VERSIONED : 0);
    if (t == NULL) return ml_io_error_text(ml_fail("out of memory"));
    return lean_io_result_mk_ok(t);
}

LEAN_EXPORT lean_obj_res ml_lean_dlpack_free(b_lean_obj_arg t, lean_obj_arg world) {
    (void)world;
    ml_dlpack *d = (ml_dlpack *)lean_get_external_data(t);
    void *managed = d->managed;
    d->managed = NULL;
    if (managed != NULL) ml_dlpack_free(managed, d->flags);
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res ml_lean_dlpack_release(b_lean_obj_arg t, lean_obj_arg world) {
    (void)world;
    ml_dlpack *d = (ml_dlpack *)lean_get_external_data(t);
    uint64_t address = (uint64_t)(uintptr_t)d->managed;
    d->managed = NULL;
    return lean_io_result_mk_ok(lean_box_uint64(address));
}

LEAN_EXPORT uint64_t ml_lean_dlpack_address(b_lean_obj_arg t) {
    return (uint64_t)(uintptr_t)((ml_dlpack *)lean_get_external_data(t))->managed;
}

/* ---- scratch memory of one call (freed when the call returns) --------------------------------------------------- */

typedef struct ml_scratch {
    void **p;
    size_t n, cap;
} ml_scratch;

static void *ml_salloc(ml_scratch *s, size_t bytes) {
    if (s->n == s->cap) {
        size_t cap = s->cap ? 2 * s->cap : 16;
        void **q = (void **)realloc(s->p, cap * sizeof(void *));
        if (q == NULL) return NULL;
        s->p = q;
        s->cap = cap;
    }
    void *m = calloc(1, bytes ? bytes : 1);
    if (m != NULL) s->p[s->n++] = m;
    return m;
}

static void ml_sfree(ml_scratch *s) {
    for (size_t i = 0; i < s->n; i++) free(s->p[i]);
    free(s->p);
    s->p = NULL;
    s->n = s->cap = 0;
}

/* ---- 3. arrays: the NDArray structure (lean/Mojolearn/Runtime.lean) --------------------------------------------- */

/* DType's constructor index -> the header's dtype code and element size (Runtime.lean declares them in this order) */
static const int64_t ML_DTYPE_CODE[] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_I32,
                                        MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_U8, MOJOLEARN_DTYPE_TEXT,
                                        MOJOLEARN_DTYPE_F16, MOJOLEARN_DTYPE_BF16, MOJOLEARN_DTYPE_U32,
                                        MOJOLEARN_DTYPE_I8, MOJOLEARN_DTYPE_C64, MOJOLEARN_DTYPE_C128,
                                        MOJOLEARN_DTYPE_BOOL, MOJOLEARN_DTYPE_I16, MOJOLEARN_DTYPE_U16,
                                        MOJOLEARN_DTYPE_U64, MOJOLEARN_DTYPE_DATETIME_NS,
                                        /* lane w20-forms: int64 ticks of a unit (a resample's fields) */
                                        MOJOLEARN_DTYPE_DATETIME, MOJOLEARN_DTYPE_TIMEDELTA};
static const int64_t ML_DTYPE_SIZE[] = {4, 8, 4, 8, 1, 1, 2, 2, 4, 1, 8, 16, 1, 2, 2, 8, 8, 8, 8};
#define ML_NDTYPES ((int)(sizeof ML_DTYPE_CODE / sizeof ML_DTYPE_CODE[0]))

/* NDArray's layout (Runtime.lean: buffer, shape, dtype : DType, unit : Int64): two object fields, then the scalars
 * by size, the 8-byte `unit` (the time unit word of a DATETIME / TIMEDELTA array, -1 otherwise) before the dtype's one
 * byte, so 9 scalar bytes (lane w22-tools: the unit was dropped, the ticks answered without it) */
#define ML_ND_UNIT_AT (2 * sizeof(void *))
#define ML_ND_TAG_AT (2 * sizeof(void *) + 8)
#define ML_ND_SCALARS 9

static int ml_tag_of_code(int64_t code) {
    for (int t = 0; t < ML_NDTYPES; t++) {
        if (ML_DTYPE_CODE[t] == code) return t;
    }
    return -1;
}

typedef struct ml_nd {
    void *data;
    int64_t dtype;         /* the header's code */
    int rank;
    int64_t ext[8];
    int64_t count;         /* elements (TEXT: values) */
    int64_t esize;
    int64_t unit;          /* NDArray.unit: the time unit word of a DATETIME / TIMEDELTA array (-1 otherwise) */
    int64_t nbytes;        /* the buffer's bytes */
    lean_object *store;    /* the ByteArray / FloatArray (borrowed) */
    /* lane lean4b: a SPARSE NDArray (Buffer.sparse): `sp` is its borrowed descriptor (capi/mojolearn_core.h
     * mojolearn_sparse), pointing INTO the Lean arrays of its parts; `data` is then NULL */
    int sparse;
    mojolearn_sparse sp;
    /* ABI 15 (MOJOLEARN_SPARSE_COUNTED, lane forms-c): the parts' element counts (pointers, indices, data), right
     * after the twelve words, so `&sp` is the fifteen-word descriptor */
    int64_t sp_counts[3];
    /* lane forms-c: a TABLE NDArray (Buffer.table, Runtime.lean `Table.toNDArray`): its columns (an Array Buffer of
     * Buffer.column, borrowed); laid out as a mojolearn_table by `ml_table_build`; `data` NULL */
    int table;
    lean_object *columns;
    /* lane w687 (ABI 17): a DLPACK NDArray (Buffer.dlpack, Runtime.lean `NDArray.ofDLPack`): `data` is the managed
     * tensor's address and `dlpack_word` its dtype word (MOJOLEARN_LAYOUT_DLPACK | flags | INOUT): the direct form */
    int dlpack;
    int64_t dlpack_word;
} ml_nd;
_Static_assert(offsetof(ml_nd, sp_counts) == offsetof(ml_nd, sp) + sizeof(mojolearn_sparse),
               "the counts follow the twelve words of the sparse descriptor");

/* Buffer's constructor indices (Runtime.lean declares them in this order: bytes, floats, sparse, table, column) */
enum { ML_BUFFER_BYTES = 0, ML_BUFFER_FLOATS, ML_BUFFER_SPARSE, ML_BUFFER_TABLE, ML_BUFFER_COLUMN,
       /* lane w687: Buffer.dlpack (tensor : DLPackTensor) (out : Bool): one object field, then one byte */
       ML_BUFFER_DLPACK,
       /* lane w885: Buffer.session, a session's tensor: no array (ML_SESSION_GIVEN) */
       ML_BUFFER_SESSION,
       /* lane w1325: Buffer.held, an object where a function takes its array: no array (ML_HELD_GIVEN) */
       ML_BUFFER_HELD };

/* The refusal of an object where an array is read. Runtime.function (Runtime.lean) reads "[@held]" in it and gives the call
 * the object's array and what goes with it; every other call answers it. */
#define ML_HELD_GIVEN "%s: an object was given where an array is read: give the array it holds [@held]"

/* The refusal of a session's tensor where an array or a function's value is read. Runtime.function (Runtime.lean) reads
 * "[@session]" in it and makes the call in the session; every other call answers it. */
#define ML_SESSION_GIVEN "%s: a tensor of a Session was given where a value is read: give its values (Session.numpy) [@session]"

/* The scalar array of a dense Buffer (bytes / floats), or NULL for a sparse one */
static lean_object *ml_buf_store(b_lean_obj_arg buf) { return lean_obj_tag(buf) <= 1 ? lean_ctor_get(buf, 0) : NULL; }

/* Buffer.sparse (data : Option Buffer) (indices pointers : Buffer) (layout flags : UInt8) (indexType pointerType :
 * DType): three object fields, then four one-byte scalars in declaration order. The descriptor points into the parts
 * (no copy); the core checks every bound and converts once. */
static const char *ml_sparse_read(b_lean_obj_arg buf, ml_nd *a, unsigned dtag, const char *what) {
    lean_object *dopt = lean_ctor_get(buf, 0);
    lean_object *ind = ml_buf_store(lean_ctor_get(buf, 1));
    lean_object *ptr = ml_buf_store(lean_ctor_get(buf, 2));
    size_t off = 3 * sizeof(void *);
    unsigned layout = lean_ctor_get_uint8(buf, off), flags = lean_ctor_get_uint8(buf, off + 1);
    unsigned itag = lean_ctor_get_uint8(buf, off + 2), ptag = lean_ctor_get_uint8(buf, off + 3);
    if (a->rank != 2) return ml_fail("%s: a sparse NDArray has shape #[rows, cols]", what);
    if (ind == NULL || ptr == NULL || itag >= (unsigned)ML_NDTYPES || ptag >= (unsigned)ML_NDTYPES) {
        return ml_fail("%s: a sparse NDArray's indices and pointers are dense integer buffers", what);
    }
    a->sparse = 1;
    a->sp.layout = (int64_t)layout;
    a->sp.rows = a->ext[0];
    a->sp.cols = a->ext[1];
    a->sp.index_dtype = ML_DTYPE_CODE[itag];
    a->sp.pointer_dtype = ML_DTYPE_CODE[ptag];
    a->sp.indices = lean_sarray_cptr(ind);
    a->sp.pointers = lean_sarray_cptr(ptr);
    a->sp.nnz = (int64_t)(lean_sarray_size(ind) * lean_sarray_elem_size(ind)) / ML_DTYPE_SIZE[itag];
    a->sp.flags = (int64_t)flags;
    a->sp.data = NULL;
    a->sp.data_dtype = ML_DTYPE_CODE[dtag];
    /* ABI 15 (MOJOLEARN_SPARSE_COUNTED): the parts' own lengths, which a Lean array carries; the core refuses a part
     * shorter than the shape and nnz say, in words, before reading it */
    a->sp.flags |= MOJOLEARN_SPARSE_COUNTED;
    a->sp_counts[0] = (int64_t)(lean_sarray_size(ptr) * lean_sarray_elem_size(ptr)) / ML_DTYPE_SIZE[ptag];
    a->sp_counts[1] = a->sp.nnz;
    a->sp_counts[2] = 0;
    if (!lean_is_scalar(dopt)) {
        lean_object *dstore = ml_buf_store(lean_ctor_get(dopt, 0));
        if (dstore == NULL) return ml_fail("%s: a sparse NDArray's values are a dense buffer", what);
        a->sp.data = lean_sarray_cptr(dstore);
        a->sp_counts[2] = (int64_t)(lean_sarray_size(dstore) * lean_sarray_elem_size(dstore)) / ML_DTYPE_SIZE[dtag];
    }
    return NULL;
}

/* Reads an NDArray (borrowed): its buffer is the Lean scalar array itself (no copy). NULL, or the refusal text. A TABLE
 * NDArray (lane forms-c) is refused here: only X and an array block's entry take one (`ml_nd_read_as`). */
static const char *ml_nd_read_as(b_lean_obj_arg nd, ml_nd *a, const char *what, int allow_table);

static const char *ml_nd_read(b_lean_obj_arg nd, ml_nd *a, const char *what) { return ml_nd_read_as(nd, a, what, 0); }

static const char *ml_nd_read_as(b_lean_obj_arg nd, ml_nd *a, const char *what, int allow_table) {
    lean_object *buf = lean_ctor_get(nd, 0);
    lean_object *shape = lean_ctor_get(nd, 1);
    unsigned tag = lean_ctor_get_uint8(nd, ML_ND_TAG_AT);
    lean_object *store = ml_buf_store(buf);
    memset(a, 0, sizeof *a);
    if (tag >= (unsigned)ML_NDTYPES) return ml_fail("%s: an NDArray of an unknown dtype (%u)", what, tag);
    size_t rank = lean_array_size(shape);
    if (rank > 8) return ml_fail("%s: rank %zu, above the core's 8", what, rank);
    a->rank = (int)rank;
    a->count = 1;
    for (size_t k = 0; k < rank; k++) {
        lean_object *d = lean_array_get_core(shape, k);
        if (!lean_is_scalar(d)) return ml_fail("%s: extent %zu does not fit an int64", what, k);
        size_t ext = lean_unbox(d);
        if (ext > (size_t)INT64_MAX) return ml_fail("%s: extent %zu does not fit an int64", what, k);
        a->ext[k] = (int64_t)ext;
        if (a->ext[k] != 0 && a->count > INT64_MAX / a->ext[k]) {
            return ml_fail("%s: its shape holds more than 2^63 elements", what);
        }
        a->count *= a->ext[k];
    }
    a->dtype = ML_DTYPE_CODE[tag];
    a->esize = ML_DTYPE_SIZE[tag];
    a->unit = (int64_t)lean_ctor_get_uint64(nd, ML_ND_UNIT_AT);  /* (wave 32: sent with a time array, ml_strided_of) */
    if (store == NULL && lean_obj_tag(buf) == ML_BUFFER_DLPACK) {
        /* lane w687 (L4; ABI 17): THE DIRECT FORM: the owner's managed tensor, read by the core (its dtype and shape;
         * this NDArray's own are not read). One tag compare per array, on the non-dense path only */
        if (!allow_table) {
            return ml_fail("%s: a DLPack tensor is taken as X or as an array of a call, a function's array included (a "
                           "named value takes host data)", what);
        }
        ml_dlpack *d = (ml_dlpack *)lean_get_external_data(lean_ctor_get(buf, 0));
        if (d->managed == NULL) return ml_fail("%s: a DLPack tensor that was freed or released", what);
        a->dlpack = 1;
        a->data = d->managed;
        a->rank = 0;
        a->count = 1;
        a->dlpack_word = MOJOLEARN_LAYOUT_DLPACK | d->flags |
                         (lean_ctor_get_uint8(buf, sizeof(void *)) ? MOJOLEARN_ARRAY_INOUT : 0);
        return NULL;
    }
    if (store == NULL && lean_obj_tag(buf) == ML_BUFFER_TABLE) {
        /* lane forms-c: THE TABLE X, shape #[rows, cols] (Table.toNDArray); laid out by `ml_table_build` */
        if (!allow_table) return ml_fail("%s: a Table is taken as X (and as a fit's eval_set X) only", what);
        if (rank != 2) return ml_fail("%s: a table NDArray has shape #[rows, cols]", what);
        a->table = 1;
        a->columns = lean_ctor_get(buf, 0);
        return NULL;
    }
    if (store == NULL && lean_obj_tag(buf) == ML_BUFFER_SESSION) return ml_fail(ML_SESSION_GIVEN, what);
    if (store == NULL && lean_obj_tag(buf) == ML_BUFFER_HELD) return ml_fail(ML_HELD_GIVEN, what);
    if (store == NULL && lean_obj_tag(buf) != ML_BUFFER_SPARSE) return ml_fail("%s: a table column is not an NDArray", what);
    if (store == NULL) return ml_sparse_read(buf, a, tag, what);
    a->store = store;
    a->data = lean_sarray_cptr(store);
    size_t nb = lean_sarray_size(store) * lean_sarray_elem_size(store);
    a->nbytes = (int64_t)nb;
    if (a->dtype == MOJOLEARN_DTYPE_TEXT) {
        /* the header's TEXT form: `count` values, each followed by a NUL, back to back; every call describes them with
         * their byte count (`ml_strided_of`), by which the core holds the bytes to the count (lane w712; deleted: the
         * count of the NULs here, one pass per read of the array, and this file's words for it) */
        return NULL;
    }
    if ((uint64_t)a->count > (uint64_t)INT64_MAX / (uint64_t)a->esize ||
        (int64_t)nb < a->count * a->esize) {
        return ml_fail("%s: its buffer holds %zu bytes, its shape and dtype need %lld", what, nb,
                       (long long)(a->count * a->esize));
    }
    return NULL;
}

/* The NDArray of an `Option NDArray` argument, or 0 (none). -1: refused (t_err). */
static int ml_opt_nd(b_lean_obj_arg o, ml_nd *a, const char *what) {
    if (lean_is_scalar(o)) return 0;
    return ml_nd_read(lean_ctor_get(o, 0), a, what) == NULL ? 1 : -1;
}

/* lane forms-c: X's `Option NDArray`, which may be a Table (THE TABLE X) */
static int ml_opt_nd_x(b_lean_obj_arg o, ml_nd *a) {
    if (lean_is_scalar(o)) return 0;
    return ml_nd_read_as(lean_ctor_get(o, 0), a, "X", 1) == NULL ? 1 : -1;
}

/* The strided descriptor of a dense row-major NDArray: the core reads the Lean buffer in place. A DATETIME / TIMEDELTA
 * array's ticks carry their unit (wave 32: NDArray.unit, the RESULT's unit word, low 8 bits numpy's unit number into
 * the descriptor's `unit`, the multiplier above them into `count`; was dropped, so ticks the core answered in seconds
 * went back to it with no unit). */
static void ml_strided_of(const ml_nd *a, mojolearn_strided *s) {
    memset(s, 0, sizeof *s);
    s->data = a->data;
    s->dtype = a->dtype;
    s->rank = a->rank;
    if ((a->dtype == MOJOLEARN_DTYPE_DATETIME || a->dtype == MOJOLEARN_DTYPE_TIMEDELTA) && a->unit >= 0) {
        s->unit = a->unit & 255;
        s->count = a->unit >> 8;
    }
    if (a->dtype == MOJOLEARN_DTYPE_TEXT) s->count = a->nbytes;  /* ("DESCRIBED TEXTS": its strides are not read) */
    int64_t *w = (int64_t *)s;
    int64_t step = a->esize;
    for (int k = a->rank - 1; k >= 0; k--) {
        w[6 + k] = a->ext[k];
        w[14 + k] = step;
        step *= a->ext[k];
    }
}

/* lane w691 (ABI 17; capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE", OUT): DLPackTensor.lend: a CPU
 * DLPack tensor over a dense NDArray's own buffer (its row-major descriptor, `ml_strided_of`), made by the CORE
 * (mojolearn_dlpack_lend: no copy, the tensor's layout written by the core), as an owner whose finalizer or `free` calls
 * the deleter EXACTLY ONCE and which holds the NDArray (an owned reference) while the tensor lives. Lifetime plumbing
 * only; no release callback. A sparse, table or DLPack NDArray is refused here, a dtype the core does not lend in its
 * words. */
LEAN_EXPORT lean_obj_res ml_lean_dlpack_lend(b_lean_obj_arg nd, uint8_t versioned, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_nd a;
    const char *why = ml_nd_read(nd, &a, "DLPackTensor.lend");
    if (why) return ml_io_error_text(why);
    if (a.sparse || a.table || a.dlpack || a.data == NULL) {
        return ml_io_error_text(ml_fail("DLPackTensor.lend: a dense NDArray with elements is lent"));
    }
    mojolearn_strided s;
    ml_strided_of(&a, &s);
    int64_t flags = versioned ? MOJOLEARN_DLPACK_VERSIONED : 0;
    int64_t managed = 0;
    /* (lane w701a: read-only, as a Lean value may be shared and is never changed in place: the core refuses to write
     * the tensor) */
    int64_t rc = ml_dlpack_lend(&s, flags | MOJOLEARN_DLPACK_READ_ONLY, NULL, NULL, &managed);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_dlpack_lend", rc));
    lean_object *t = ml_dlpack_owner((void *)(uintptr_t)managed, flags);
    if (t == NULL) {
        ml_dlpack_free((void *)(uintptr_t)managed, flags);
        return ml_io_error_text(ml_fail("out of memory"));
    }
    lean_inc((lean_object *)nd);
    ((ml_dlpack *)lean_get_external_data(t))->keep = (lean_object *)nd;
    return lean_io_result_mk_ok(t);
}

/* ---- lane forms-c: THE TABLE X (capi/mojolearn_core.h "A TABLE X"; Runtime.lean `Table`, `Column`). A Table is the
 * X NDArray of Buffer.table, its columns each a Buffer.column (data : Buffer) (texts : Array (Option String)) (kind
 * flags : UInt8) (dtype : DType): two object fields, then three one-byte scalars in declaration order. Laid out ONCE
 * per call into scratch (freed when the call returns; the Lean objects are borrowed for it): kind 1 a NUMBERS piece (the
 * column's own buffer by pointer, a rank-1 strided descriptor in its dtype), kind 2 a CELLS piece (the texts laid out:
 * a tag per row, TEXT or NONE, an int64 word per row, the UTF-8 bytes back to back, rows + 1 offsets), kind 5 a CODES
 * piece (the codes' buffer by pointer, `flags` MOJOLEARN_COLUMN_ONE_BASED or 0, its categories one CELLS piece). Nothing
 * is encoded, sorted, hashed or parsed here: the core keys the categories (GradientBoosting's cat_features) and refuses
 * in words what it cannot read. Taken only for a Table: every other X costs one tag test (`ml_nd_read_as`). */

/* the CELLS piece of `texts` (an Array (Option String), borrowed): NULL, or the refusal text */
static const char *ml_cells_build(b_lean_obj_arg texts, int64_t feature, mojolearn_column *p, ml_scratch *sc) {
    size_t n = lean_array_size(texts), total = 0;
    for (size_t r = 0; r < n; r++) {  /* the texts' lengths (the one pass that sizes the buffer) */
        lean_object *o = lean_array_get_core(texts, r);
        if (!lean_is_scalar(o)) total += lean_string_size(lean_ctor_get(o, 0)) - 1;
    }
    uint8_t *tags = (uint8_t *)ml_salloc(sc, n ? n : 1);
    int64_t *words = (int64_t *)ml_salloc(sc, (n ? n : 1) * sizeof(int64_t));
    int64_t *offsets = (int64_t *)ml_salloc(sc, (n + 1) * sizeof(int64_t));
    char *text = (char *)ml_salloc(sc, total ? total : 1);
    if (tags == NULL || words == NULL || offsets == NULL || text == NULL) return ml_fail("out of memory");
    size_t at = 0;
    offsets[0] = 0;
    for (size_t r = 0; r < n; r++) {  /* one cell: its tag and its UTF-8 bytes, copied once (words stay 0) */
        lean_object *o = lean_array_get_core(texts, r);
        tags[r] = MOJOLEARN_CELL_NONE;
        if (!lean_is_scalar(o)) {
            lean_object *s = lean_ctor_get(o, 0);
            size_t len = lean_string_size(s) - 1;
            if (len) memcpy(text + at, lean_string_cstr(s), len);
            at += len;
            tags[r] = MOJOLEARN_CELL_TEXT;
        }
        offsets[r + 1] = (int64_t)at;
    }
    memset(p, 0, sizeof *p);
    p->kind = MOJOLEARN_COLUMN_CELLS;
    p->feature = feature;
    p->rows = (int64_t)n;
    p->data = tags;
    p->aux = words;
    p->text = text;
    p->offsets = offsets;
    return NULL;
}

/* the rank-1 strided descriptor of a column's dense buffer of `rows` elements of DType tag `dtag` */
static const char *ml_column_strided(b_lean_obj_arg data, unsigned dtag, int64_t rows, int64_t feature,
                                     mojolearn_strided **out, ml_scratch *sc) {
    lean_object *store = ml_buf_store(data);
    if (store == NULL || dtag >= (unsigned)ML_NDTYPES || ML_DTYPE_CODE[dtag] == MOJOLEARN_DTYPE_TEXT) {
        return ml_fail("X column %lld: a table column's values are a dense NDArray of numbers", (long long)feature);
    }
    size_t nb = lean_sarray_size(store) * lean_sarray_elem_size(store);
    if ((int64_t)(nb / (size_t)ML_DTYPE_SIZE[dtag]) != rows) {
        return ml_fail("X column %lld holds %lld values; the table has %lld rows", (long long)feature,
                       (long long)(nb / (size_t)ML_DTYPE_SIZE[dtag]), (long long)rows);
    }
    mojolearn_strided *s = (mojolearn_strided *)ml_salloc(sc, sizeof *s);
    if (s == NULL) return ml_fail("out of memory");
    s->data = lean_sarray_cptr(store);
    s->dtype = ML_DTYPE_CODE[dtag];
    s->rank = 1;
    s->extent0 = rows;
    s->stride0 = ML_DTYPE_SIZE[dtag];
    *out = s;
    return NULL;
}

/* THE TABLE X of a table NDArray `a` (`ml_nd_read_as`) into scratch: *out the mojolearn_table. NULL, or the refusal */
static const char *ml_table_build(const ml_nd *a, ml_scratch *sc, mojolearn_table **out) {
    size_t n = lean_array_size(a->columns);
    int64_t rows = a->ext[0];
    if ((int64_t)n != a->ext[1]) return ml_fail("X: a table NDArray of %zu columns has shape #[rows, %lld]", n,
                                                (long long)a->ext[1]);
    mojolearn_column *pieces = (mojolearn_column *)ml_salloc(sc, (n ? n : 1) * sizeof(mojolearn_column));
    mojolearn_table *tb = (mojolearn_table *)ml_salloc(sc, sizeof *tb);
    if (pieces == NULL || tb == NULL) return ml_fail("out of memory");
    for (size_t j = 0; j < n; j++) {  /* driver-loop: over the table's columns */
        lean_object *c = lean_array_get_core(a->columns, j);
        if (lean_obj_tag(c) != ML_BUFFER_COLUMN) return ml_fail("X column %zu is not a table column", j);
        lean_object *data = lean_ctor_get(c, 0), *texts = lean_ctor_get(c, 1);
        size_t off = 2 * sizeof(void *);
        unsigned kind = lean_ctor_get_uint8(c, off), flags = lean_ctor_get_uint8(c, off + 1);
        unsigned dtag = lean_ctor_get_uint8(c, off + 2);
        mojolearn_column *p = &pieces[j];
        const char *why = NULL;
        if (kind == MOJOLEARN_COLUMN_CELLS) {
            if ((int64_t)lean_array_size(texts) != rows) {
                return ml_fail("X column %zu holds %zu values; the table has %lld rows", j, lean_array_size(texts),
                               (long long)rows);
            }
            if ((why = ml_cells_build(texts, (int64_t)j, p, sc)) != NULL) return why;
            continue;
        }
        if (kind != MOJOLEARN_COLUMN_NUMBERS && kind != MOJOLEARN_COLUMN_CODES) {
            return ml_fail("X column %zu: a table column of an unknown kind (%u)", j, kind);
        }
        mojolearn_strided *s = NULL;
        if ((why = ml_column_strided(data, dtag, rows, (int64_t)j, &s, sc)) != NULL) return why;
        memset(p, 0, sizeof *p);
        p->feature = (int64_t)j;
        p->rows = rows;
        p->data = s;
        if (kind == MOJOLEARN_COLUMN_CODES) {
            mojolearn_column *cats = (mojolearn_column *)ml_salloc(sc, sizeof *cats);
            if (cats == NULL) return ml_fail("out of memory");
            if ((why = ml_cells_build(texts, (int64_t)j, cats, sc)) != NULL) return why;
            p->kind = MOJOLEARN_COLUMN_CODES;
            p->flags = (int64_t)flags;
            p->aux = cats;
            p->count = 1;
        } else {
            p->kind = MOJOLEARN_COLUMN_NUMBERS;
        }
    }
    memset(tb, 0, sizeof *tb);
    tb->rows = rows;
    tb->cols = (int64_t)n;
    tb->n_pieces = (int64_t)n;
    tb->pieces = pieces;
    *out = tb;
    return NULL;
}

/* ---- the ARRAY BLOCK of one call (mojolearn_estimator_new_with_block / mojolearn_member_call_named /
 * mojolearn_function_call): keys, pointers, ranks, extents, dtypes. A dense array goes by pointer in its own dtype (the
 * core converts another once); a sparse one as its descriptor with MOJOLEARN_LAYOUT_SPARSE. `objs` are the NDArray
 * objects (borrowed for the call; a construction keeps those it holds). ------------------------------------------ */

typedef struct ml_block {
    size_t n, cap;
    const char **keys;
    const void **ptrs;
    int64_t *ranks, *dtypes, *words;   /* words: 8 extents per entry */
    const int64_t **shapes;            /* filled by ml_block_seal */
    lean_object **objs;
    int named;                         /* a key is not "" */
} ml_block;

static int ml_block_grow(ml_block *b) {
    if (b->n < b->cap) return 1;
    size_t cap = b->cap ? 2 * b->cap : 8;
#define ML_GROW(f, T)                                                \
    do {                                                             \
        T *q_ = (T *)realloc((void *)b->f, cap * sizeof(T));         \
        if (q_ == NULL) return 0;                                    \
        b->f = q_;                                                   \
    } while (0)
    ML_GROW(keys, const char *);
    ML_GROW(ptrs, const void *);
    ML_GROW(ranks, int64_t);
    ML_GROW(dtypes, int64_t);
    ML_GROW(shapes, const int64_t *);
    ML_GROW(objs, lean_object *);
#undef ML_GROW
    int64_t *w = (int64_t *)realloc(b->words, cap * 8 * sizeof(int64_t));
    if (w == NULL) return 0;
    b->words = w;
    b->cap = cap;
    return 1;
}

static void ml_block_free(ml_block *b) {
    free((void *)b->keys);
    free((void *)b->ptrs);
    free(b->ranks);
    free(b->dtypes);
    free(b->words);
    free((void *)b->shapes);
    free(b->objs);
    memset(b, 0, sizeof *b);
}

/* one entry: `key` (borrowed for the call), the NDArray `nd` (borrowed). NULL, or the refusal text. */
static const char *ml_block_push(ml_block *b, ml_scratch *sc, const char *key, b_lean_obj_arg nd) {
    ml_nd a;
    /* (lane forms-c: a Table is taken here: a fit's eval_set X; the core refuses it as any other array in words) */
    const char *why = ml_nd_read_as(nd, &a, key[0] ? key : "array", 1);
    if (why) return why;
    if (!ml_block_grow(b)) return ml_fail("out of memory");
    size_t i = b->n++;
    b->keys[i] = key;
    b->objs[i] = (lean_object *)nd;
    if (key[0]) b->named = 1;
    memset(b->words + 8 * i, 0, 8 * sizeof(int64_t));
    if (a.table) {
        /* THE TABLE X in the block: MOJOLEARN_X_TABLE, rank 2, shape the table's rows and cols */
        mojolearn_table *tb = NULL;
        if ((why = ml_table_build(&a, sc, &tb)) != NULL) return why;
        b->ptrs[i] = tb;
        b->ranks[i] = 2;
        b->words[8 * i] = a.ext[0];
        b->words[8 * i + 1] = a.ext[1];
        b->dtypes[i] = MOJOLEARN_X_TABLE;
        return NULL;
    }
    if (a.dlpack) {
        /* lane w687 (L4; ABI 17): THE DIRECT FORM: the managed tensor's address, MOJOLEARN_LAYOUT_DLPACK, rank 0 (the
         * core describes the tensor) */
        b->ptrs[i] = a.data;
        b->ranks[i] = 0;
        b->dtypes[i] = a.dlpack_word;
        return NULL;
    }
    if (a.sparse) {
        /* (the fifteen words: the descriptor and its counts, MOJOLEARN_SPARSE_COUNTED) */
        void *s = ml_salloc(sc, sizeof a.sp + sizeof a.sp_counts);
        if (s == NULL) return ml_fail("out of memory");
        memcpy(s, &a.sp, sizeof a.sp + sizeof a.sp_counts);
        b->ptrs[i] = s;
        b->ranks[i] = 2;
        b->words[8 * i] = a.ext[0];
        b->words[8 * i + 1] = a.ext[1];
        b->dtypes[i] = MOJOLEARN_LAYOUT_SPARSE;
        return NULL;
    }
    b->ptrs[i] = a.data;
    b->ranks[i] = a.rank;
    for (int k = 0; k < a.rank; k++) b->words[8 * i + k] = a.ext[k];
    b->dtypes[i] = a.dtype;
    if (a.dtype == MOJOLEARN_DTYPE_DATETIME || a.dtype == MOJOLEARN_DTYPE_TIMEDELTA || a.dtype == MOJOLEARN_DTYPE_TEXT) {
        /* (wave 32) a time array's unit has no word in a dense entry: it goes as its strided descriptor (one per such
         * entry, in the call's scratch), the unit and multiplier in it (`ml_strided_of`); texts too, their byte count
         * in it (lane w712) */
        mojolearn_strided *s = (mojolearn_strided *)ml_salloc(sc, sizeof *s);
        if (s == NULL) return ml_fail("out of memory");
        ml_strided_of(&a, s);
        b->ptrs[i] = s;
        b->dtypes[i] = a.dtype | MOJOLEARN_LAYOUT_STRIDED;
    }
    return NULL;
}

/* every entry of an Array (String x NDArray) */
static const char *ml_block_pairs(ml_block *b, ml_scratch *sc, b_lean_obj_arg pairs) {
    for (size_t j = 0; j < lean_array_size(pairs); j++) {
        lean_object *p = lean_array_get_core(pairs, j);
        lean_object *k = lean_ctor_get(p, 0);
        if (!(strlen(lean_string_cstr(k)) + 1 == lean_string_size(k))) return ml_fail("an array key holding a NUL byte");
        const char *why = ml_block_push(b, sc, lean_string_cstr(k), lean_ctor_get(p, 1));
        if (why) return why;
    }
    return NULL;
}

/* every entry of an Array (String x Option NDArray): a function's arrays (lane last-g3: was ml_function_body's own
 * second describer of the same block). A none entry goes with NULL data, rank 0 (a list item None: the core refuses it
 * in the list's words, core11 R7 `none_item_text`; an optional array left out: the core's default). */
static const char *ml_block_opt_pairs(ml_block *b, ml_scratch *sc, b_lean_obj_arg pairs) {
    for (size_t j = 0; j < lean_array_size(pairs); j++) {
        lean_object *p = lean_array_get_core(pairs, j);
        lean_object *k = lean_ctor_get(p, 0), *o = lean_ctor_get(p, 1);
        if (!(strlen(lean_string_cstr(k)) + 1 == lean_string_size(k))) return ml_fail("an array key holding a NUL byte");
        if (!lean_is_scalar(o)) {
            const char *why = ml_block_push(b, sc, lean_string_cstr(k), lean_ctor_get(o, 0));
            if (why) return why;
            continue;
        }
        if (!ml_block_grow(b)) return ml_fail("out of memory");
        size_t i = b->n++;
        b->keys[i] = lean_string_cstr(k);
        b->objs[i] = NULL;
        if (b->keys[i][0]) b->named = 1;
        memset(b->words + 8 * i, 0, 8 * sizeof(int64_t));
        b->ptrs[i] = NULL;
        b->ranks[i] = 0;
        b->dtypes[i] = MOJOLEARN_DTYPE_F32;
    }
    return NULL;
}

/* the extents' addresses (after the last push: `words` may have moved while it grew) */
static int ml_block_seal(ml_block *b) {
    if (b->n == 0) return 1;
    for (size_t i = 0; i < b->n; i++) b->shapes[i] = b->words + 8 * i;
    return 1;
}

/* ---- building Lean values (Runtime.lean's constructor order) ---------------------------------------------------- */

enum {
    V_NONE = 0, V_INT, V_FLOAT, V_BOOL, V_TEXT, V_NUMBERS, V_INTEGERS, V_TEXTS, V_ARRAY, V_MAP, V_ESTIMATOR,
    V_ESTIMATORS, V_TREE, V_BYTES, V_LIST, V_TUPLE, V_FIELDS, V_TENSOR, V_RECORD,
    /* Value.bigint: an integer outside Int64, its digits (the header's one form; was Value.folds, now a list of tuples) */
    V_BIGINT
};

/* Value.tensor (session : Estimator) (id : Int64): one object field, then the id at byte offset sizeof(void *) */
static int64_t ml_tensor_id(b_lean_obj_arg v) { return (int64_t)lean_ctor_get_uint64(v, sizeof(void *)); }

static lean_object *ml_v_tensor(b_lean_obj_arg session, int64_t id) {
    lean_object *o = lean_alloc_ctor(V_TENSOR, 1, 8);
    lean_inc(session);
    lean_ctor_set(o, 0, session);
    lean_ctor_set_uint64(o, sizeof(void *), (uint64_t)id);
    return o;
}

static lean_object *ml_v_none(void) { return lean_box(V_NONE); }

static lean_object *ml_v_int(int64_t v) {
    lean_object *o = lean_alloc_ctor(V_INT, 0, 8);
    lean_ctor_set_uint64(o, 0, (uint64_t)v);
    return o;
}

static lean_object *ml_v_float(double v) {
    lean_object *o = lean_alloc_ctor(V_FLOAT, 0, 8);
    lean_ctor_set_float(o, 0, v);
    return o;
}

static lean_object *ml_v_bool(int v) {
    lean_object *o = lean_alloc_ctor(V_BOOL, 0, 1);
    lean_ctor_set_uint8(o, 0, v ? 1 : 0);
    return o;
}

static lean_object *ml_v_obj(unsigned tag, lean_object *x) {
    lean_object *o = lean_alloc_ctor(tag, 1, 0);
    lean_ctor_set(o, 0, x);
    return o;
}

static lean_object *ml_pair(lean_object *a, lean_object *b) {
    lean_object *o = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(o, 0, a);
    lean_ctor_set(o, 1, b);
    return o;
}

static lean_object *ml_empty_array(void) { return lean_mk_empty_array(); }

/* THE ONE TEXT-LIST READER: an Array String of the values in buf[0 .. nbytes), each ended by its NUL (a TEXT field's
 * values, the parameters' names; a last value without its NUL kept). (Lane w712a: the split at the unit separator is
 * deleted: the core joins no text.) */
static lean_object *ml_texts_of(const char *buf, int64_t nbytes) {
    lean_object *arr = ml_empty_array();
    int64_t start = 0;
    for (int64_t i = 0; i <= nbytes; i++) {  /* small-loop(one answer's text bytes, once per read) */
        int end = i == nbytes ? start < nbytes : buf[i] == '\0';
        if (end) {
            arr = lean_array_push(arr, lean_mk_string_from_bytes(buf + start, (size_t)(i - start)));
            start = i + 1;
        }
    }
    return arr;
}

/* A new NDArray of `code` and the extents, its buffer allocated here for the core to write (a FloatArray for float64,
 * else a ByteArray). *data receives the buffer; NULL on a dtype Lean has no tag for (t_err). */
static lean_object *ml_nd_alloc(int64_t code, int rank, const int64_t *ext, void **data, int64_t *bytes) {
    int tag = ml_tag_of_code(code);
    if (tag < 0) {
        ml_fail("an output of dtype %lld, which the Lean NDArray has no tag for", (long long)code);
        return NULL;
    }
    int64_t count = 1;
    for (int k = 0; k < rank; k++) {
        if (ext[k] < 0) {
            ml_fail("an output whose extent %d is unknown (%lld)", k, (long long)ext[k]);
            return NULL;
        }
        count *= ext[k];
    }
    lean_object *store, *buf;
    if (code == MOJOLEARN_DTYPE_F64) {
        store = lean_alloc_sarray(sizeof(double), (size_t)count, (size_t)count);
        buf = ml_v_obj(1, store);   /* Buffer.floats */
    } else {
        size_t nb = (size_t)(count * ML_DTYPE_SIZE[tag]);
        store = lean_alloc_sarray(1, nb, nb);
        buf = ml_v_obj(0, store);   /* Buffer.bytes */
    }
    lean_object *shape = lean_alloc_array((size_t)rank, (size_t)rank);
    for (int k = 0; k < rank; k++) lean_array_set_core(shape, (size_t)k, lean_usize_to_nat((size_t)ext[k]));
    lean_object *nd = lean_alloc_ctor(0, 2, ML_ND_SCALARS);
    lean_ctor_set(nd, 0, buf);
    lean_ctor_set(nd, 1, shape);
    lean_ctor_set_uint64(nd, ML_ND_UNIT_AT, (uint64_t)(int64_t)-1);  /* (a time field's reader sets its unit) */
    lean_ctor_set_uint8(nd, ML_ND_TAG_AT, (uint8_t)tag);
    *data = lean_sarray_cptr(store);
    *bytes = count * ML_DTYPE_SIZE[tag];
    return nd;
}

/* One element of a rank-0 read as a Lean scalar value (a float32 widens exactly; an integer as Int64) */
static lean_object *ml_scalar_value(int64_t code, const void *p) {
    switch (code) {
        case MOJOLEARN_DTYPE_F32: return ml_v_float((double)*(const float *)p);
        case MOJOLEARN_DTYPE_F64: return ml_v_float(*(const double *)p);
        case MOJOLEARN_DTYPE_I32: return ml_v_int(*(const int32_t *)p);
        case MOJOLEARN_DTYPE_I64: return ml_v_int(*(const int64_t *)p);
        case MOJOLEARN_DTYPE_U32: return ml_v_int(*(const uint32_t *)p);
        case MOJOLEARN_DTYPE_I8: return ml_v_int(*(const int8_t *)p);
        /* (lane w20-forms: the narrow and tick integers, as Int64; a uint64 above 2^63 wraps, as ml_lean_nd_int) */
        case MOJOLEARN_DTYPE_I16: return ml_v_int(*(const int16_t *)p);
        case MOJOLEARN_DTYPE_U16: return ml_v_int(*(const uint16_t *)p);
        case MOJOLEARN_DTYPE_U64:
        case MOJOLEARN_DTYPE_DATETIME:
        case MOJOLEARN_DTYPE_TIMEDELTA: return ml_v_int(*(const int64_t *)p);
        /* U8 is numbers, BOOL a flag (header mojolearn_estimator_attribute; lane w22-tools: a U8 was made a Bool) */
        case MOJOLEARN_DTYPE_U8: return ml_v_int(*(const uint8_t *)p);
        case MOJOLEARN_DTYPE_BOOL: return ml_v_bool(*(const uint8_t *)p != 0);
        default: return NULL;
    }
}

/* lane thin9-g3 (mrun2-g3: "Lean answers a rank-0 output as a number, its stored dtype and bytes are lost"): set by
 * Runtime.answerRankZero, so a rank-0 answer is a rank-0 NDArray (shape #[]) of its STORED dtype and bytes instead of
 * the Lean number; off by default (the public answer is the number, as Python's). One relaxed load per rank-0 answer. */
static int g_rank0_arrays = 0;

LEAN_EXPORT lean_obj_res ml_lean_answer_rank_zero(uint8_t as_array, lean_obj_arg world) {
    (void)world;
    __atomic_store_n(&g_rank0_arrays, as_array ? 1 : 0, __ATOMIC_RELAXED);
    return lean_io_result_mk_ok(lean_box(0));
}

/* A rank-0 ANSWER (a RESULT field, a dst, an attribute of rank 0) at `p`: the Lean scalar (ml_scalar_value), or, with
 * Runtime.answerRankZero on, a rank-0 NDArray holding its stored element. NULL for a dtype of no scalar (the caller
 * answers its array). */
static lean_object *ml_rank0_value(int64_t code, const void *p) {
    if (__atomic_load_n(&g_rank0_arrays, __ATOMIC_RELAXED)) {
        void *data = NULL;
        int64_t bytes = 0;
        lean_object *nd = ml_nd_alloc(code, 0, NULL, &data, &bytes);
        if (nd != NULL) {
            memcpy(data, p, (size_t)bytes);
            return ml_v_obj(V_ARRAY, nd);
        }
    }
    return ml_scalar_value(code, p);
}

/* ---- 2. values: one named value per (key, Value) --------------------------------------------------------------- */

typedef struct ml_pack {
    int64_t n;
    const char **keys;
    int64_t *kinds;
    double *numbers;
    int64_t *integers;
    const char **texts;
    const double **tuples;
    const int64_t **handles;
    int needs_handles;            /* a value only the `handles` entries carry (an estimator, a list, a tree, bytes) */
    lean_object **lent;           /* Lean arrays lent to a construction (kept by the estimator object) */
    size_t nlent;
    /* lane forms-b (ABI 15, PW-4: the NN blocks' in-place float32 state): the ByteArrays this pack made, one copy of a
     * float32 value each, LENT to the construction (MOJOLEARN_VALUE_LENT | _STRIDED). The core writes such a state in
     * place, and a Lean array is a value another binding may share, so the caller's own buffer is never lent: the copy
     * is the state's, kept by the estimator object for the state's life (`ml_pack_fresh_done`; the core decides view
     * or copy, so the object keeps it whatever the family). Owned references. */
    lean_object **fresh;
    size_t nfresh;
} ml_pack;

/* lane forms-b: after a construction or set_params of `e` (NULL: refused), the pack's float32 copies kept by the object
 * (they were LENT: the core decides view or copy, so the object keeps them for the state's life whatever the family;
 * lane thin6-g3, decided item 1: deleted the test of e->family == MOJOLEARN_FAMILY_NN_BLOCK, a choice by estimator
 * family), then the pack's own references released. A copy a failed keep could not record stays allocated (never freed
 * under a state that may read it). */
static void ml_pack_fresh_done(ml_pack *pk, ml_est *e) {
    for (size_t i = 0; i < pk->nfresh; i++) {  /* the pack's float32 copies (a state's pieces: a few) */
        if (e != NULL && !ml_keep(e, pk->fresh[i])) continue;
        lean_dec(pk->fresh[i]);
    }
    pk->nfresh = 0;
}

/* lane del-g3 (core12 last-g3 4, capi/mojolearn_core.h: mojolearn_member_call_named's reserved INT keyword
 * "__classes__"): a fit with handles or of a RESULT form given y as class CODES 0 .. count-1 passes their count as that
 * keyword, appended once to the pack (its arrays laid out again with one more slot; once per such fit, n pointers).
 * (Deleted: this file's refusal of a classes count on mojolearn_member_call_named.) NULL, or the refusal text. */
static const char *ml_pack_classes(ml_pack *pk, int64_t count, ml_scratch *sc) {
    size_t n = (size_t)pk->n, m = n + 1;
    const char **keys = (const char **)ml_salloc(sc, m * sizeof(char *));
    int64_t *kinds = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
    double *numbers = (double *)ml_salloc(sc, m * sizeof(double));
    int64_t *integers = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
    const char **texts = (const char **)ml_salloc(sc, m * sizeof(char *));
    const double **tuples = (const double **)ml_salloc(sc, m * sizeof(double *));
    const int64_t **handles = (const int64_t **)ml_salloc(sc, m * sizeof(int64_t *));
    if (!keys || !kinds || !numbers || !integers || !texts || !tuples || !handles) return ml_fail("out of memory");
    if (n > 0) {
        memcpy(keys, pk->keys, n * sizeof(char *));
        memcpy(kinds, pk->kinds, n * sizeof(int64_t));
        memcpy(numbers, pk->numbers, n * sizeof(double));
        memcpy(integers, pk->integers, n * sizeof(int64_t));
        memcpy(texts, pk->texts, n * sizeof(char *));
        memcpy(tuples, pk->tuples, n * sizeof(double *));
        memcpy(handles, pk->handles, n * sizeof(int64_t *));
    }
    keys[n] = "__classes__";
    kinds[n] = MOJOLEARN_VALUE_INT;
    integers[n] = count;
    numbers[n] = (double)count;
    texts[n] = NULL;
    tuples[n] = NULL;
    handles[n] = NULL;
    pk->keys = keys;
    pk->kinds = kinds;
    pk->numbers = numbers;
    pk->integers = integers;
    pk->texts = texts;
    pk->tuples = tuples;
    pk->handles = handles;
    pk->n = (int64_t)m;
    return NULL;
}

static int ml_text_ok(b_lean_obj_arg s) { return strlen(lean_string_cstr(s)) + 1 == lean_string_size(s); }

/* a growable buffer of the TREE walk */
typedef struct ml_tree {
    int64_t n, cap;
    int64_t *words;
    double *nums;
    char *text;
    size_t tlen, tcap;
    /* lane lean4b: the call's array block, where an array inside the value goes (a TREE_ARRAY node's word is its
     * position); NULL: the call takes no block and such an array is refused */
    ml_block *blk;
    ml_scratch *sc;
    /* lane adapters-thin (K5, digest(value) as ONE TREE): `items` 1 when the call's "items" array list carries the
     * arrays inside the value (an ARRAY node's word is its item index, in this walk's pre-order: Runtime.lean
     * `Runtime.treeItems` lists them in the same order), and every value has a leaf (MOJOLEARN_TREE_BYTES / _RECORD /
     * _OTHER); `next` the next item index */
    int items;
    int64_t next;
} ml_tree;

static int ml_tree_grow(ml_tree *t) {
    if (t->n < t->cap) return 1;
    int64_t cap = t->cap ? 2 * t->cap : 32;
    int64_t *w = (int64_t *)realloc(t->words, (size_t)cap * 2 * sizeof(int64_t));
    if (w == NULL) return 0;
    t->words = w;
    double *d = (double *)realloc(t->nums, (size_t)cap * sizeof(double));
    if (d == NULL) return 0;
    t->nums = d;
    t->cap = cap;
    return 1;
}

static int ml_tree_text(ml_tree *t, const char *s, size_t len) {
    if (t->tlen + len + 1 > t->tcap) {
        size_t cap = t->tcap ? 2 * t->tcap : 256;
        while (cap < t->tlen + len + 1) cap *= 2;
        char *q = (char *)realloc(t->text, cap);
        if (q == NULL) return 0;
        t->text = q;
        t->tcap = cap;
    }
    memcpy(t->text + t->tlen, s, len);
    t->text[t->tlen + len] = '\0';
    t->tlen += len + 1;
    return 1;
}

/* one node: kind | (children << 8), its int64 word, its double, its text ("" for any other kind). A TEXT node's word is
 * its UTF-8 byte length + 1 (lane thin2-g3; capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): the core reads
 * exactly `slen` bytes, so a text holding NUL reaches it whole (copied by length here, never strlen) */
static int ml_tree_node(ml_tree *t, int64_t kind, int64_t children, int64_t word, double num, const char *s,
                        size_t slen) {
    if (!ml_tree_grow(t)) return 0;
    t->words[2 * t->n] = kind | (children << 8);
    t->words[2 * t->n + 1] = kind == MOJOLEARN_VALUE_TEXT ? (int64_t)slen + 1 : word;
    t->nums[t->n] = num;
    t->n++;
    return ml_tree_text(t, s ? s : "", s ? slen : 0);
}

/* A Lean Value as TREE nodes, pre-order. NULL, or the refusal text. */
static const char *ml_tree_walk(ml_tree *t, b_lean_obj_arg v, const char *key) {
    unsigned tag = lean_obj_tag(v);
    switch (tag) {
        case V_NONE: return ml_tree_node(t, MOJOLEARN_VALUE_NONE, 0, 0, 0.0, NULL, 0) ? NULL : ml_fail("out of memory");
        case V_INT: {
            int64_t i = (int64_t)lean_ctor_get_uint64(v, 0);
            return ml_tree_node(t, MOJOLEARN_VALUE_INT, 0, i, (double)i, NULL, 0) ? NULL : ml_fail("out of memory");
        }
        case V_FLOAT:
            return ml_tree_node(t, MOJOLEARN_VALUE_FLOAT, 0, 0, lean_ctor_get_float(v, 0), NULL, 0)
                       ? NULL : ml_fail("out of memory");
        case V_BOOL:
            return ml_tree_node(t, MOJOLEARN_VALUE_BOOL, 0, 0, lean_ctor_get_uint8(v, 0) ? 1.0 : 0.0, NULL, 0)
                       ? NULL : ml_fail("out of memory");
        case V_TEXT: {
            lean_object *s = lean_ctor_get(v, 0);  /* (a NUL byte inside is sent: the node carries its length) */
            return ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, lean_string_cstr(s), lean_string_size(s) - 1)
                       ? NULL : ml_fail("out of memory");
        }
        case V_ESTIMATOR: {
            if (t->items) {  /* (a digest of a model: any other value, its type's name; the core refuses it in words) */
                return ml_tree_node(t, MOJOLEARN_TREE_OTHER, 0, 0, 0.0, "Estimator", 9) ? NULL : ml_fail("out of memory");
            }
            ml_est *e = ml_est_of(lean_ctor_get(v, 0));
            return ml_tree_node(t, MOJOLEARN_VALUE_ESTIMATOR, 0, e->state, 0.0, NULL, 0) ? NULL : ml_fail("out of memory");
        }
        case V_NUMBERS: {
            lean_object *f = lean_ctor_get(v, 0);
            size_t n = lean_sarray_size(f);
            const double *d = lean_float_array_cptr(f);
            if (!ml_tree_node(t, MOJOLEARN_TREE_LIST, (int64_t)n, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t i = 0; i < n; i++) {
                if (!ml_tree_node(t, MOJOLEARN_VALUE_FLOAT, 0, 0, d[i], NULL, 0)) return ml_fail("out of memory");
            }
            return NULL;
        }
        case V_INTEGERS: {
            lean_object *a = lean_ctor_get(v, 0);
            size_t n = lean_array_size(a);
            if (!ml_tree_node(t, MOJOLEARN_TREE_LIST, (int64_t)n, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t i = 0; i < n; i++) {
                int64_t x = (int64_t)lean_unbox_uint64(lean_array_get_core(a, i));
                if (!ml_tree_node(t, MOJOLEARN_VALUE_INT, 0, x, (double)x, NULL, 0)) return ml_fail("out of memory");
            }
            return NULL;
        }
        case V_TEXTS: {
            lean_object *a = lean_ctor_get(v, 0);
            size_t n = lean_array_size(a);
            if (!ml_tree_node(t, MOJOLEARN_TREE_LIST, (int64_t)n, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t i = 0; i < n; i++) {
                lean_object *s = lean_array_get_core(a, i);
                if (!ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, lean_string_cstr(s), lean_string_size(s) - 1)) {
                    return ml_fail("out of memory");
                }
            }
            return NULL;
        }
        case V_LIST:
        case V_TUPLE: {
            lean_object *a = lean_ctor_get(v, 0);
            size_t n = lean_array_size(a);
            if (!ml_tree_node(t, tag == V_LIST ? MOJOLEARN_TREE_LIST : MOJOLEARN_TREE_TUPLE, (int64_t)n, 0, 0.0, NULL, 0)) {
                return ml_fail("out of memory");
            }
            for (size_t i = 0; i < n; i++) {
                const char *why = ml_tree_walk(t, lean_array_get_core(a, i), key);
                if (why) return why;
            }
            return NULL;
        }
        case V_MAP: {
            lean_object *a = lean_ctor_get(v, 0);
            size_t n = lean_array_size(a);
            if (!ml_tree_node(t, MOJOLEARN_TREE_DICT, (int64_t)n, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t i = 0; i < n; i++) {
                lean_object *p = lean_array_get_core(a, i);
                const char *why = ml_tree_walk(t, lean_ctor_get(p, 0), key);
                if (why) return why;
                why = ml_tree_walk(t, lean_ctor_get(p, 1), key);
                if (why) return why;
            }
            return NULL;
        }
        case V_TREE: return ml_tree_walk(t, lean_ctor_get(v, 0), key);
        case V_TENSOR:
            if (t->items) {
                return ml_tree_node(t, MOJOLEARN_TREE_OTHER, 0, 0, 0.0, "Tensor", 6) ? NULL : ml_fail("out of memory");
            }
            /* (lane w885) told from a number: a session function's argument, load_weights' pairs */
            return ml_tree_node(t, MOJOLEARN_TREE_TENSOR, 0, ml_tensor_id(v), 0.0, NULL, 0)
                       ? NULL : ml_fail("out of memory");
        case V_BIGINT: {  /* an integer outside Int64: a BIGINT node of its digits (explicit folds are a LIST now) */
            lean_object *s = lean_ctor_get(v, 0);
            return ml_tree_node(t, MOJOLEARN_TREE_BIGINT, 0, 0, 0.0, lean_string_cstr(s), lean_string_size(s) - 1)
                       ? NULL : ml_fail("out of memory");
        }
        case V_BYTES: {
            /* lane adapters-thin (K5): bytes as MOJOLEARN_TREE_BYTES; several a LIST. Lane thin4-g3 (thin3-core NEEDS 1,
             * capi/mojolearn_core.h): the RAW bytes with word 2 = their count + 1 (a NUL among them kept: copied by
             * length); the core writes the hex. (Deleted: this file's hex writer and its buffer per value.) Lane
             * last-g3: outside a digest too (was refused here); the core refuses a BYTES node where its reader takes
             * none, in its words (capi/mojolearn_core.h, the TREE leaves). */
            lean_object *a = lean_ctor_get(v, 0);
            size_t m = lean_array_size(a);
            if (m != 1 && !ml_tree_node(t, MOJOLEARN_TREE_LIST, (int64_t)m, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t j = 0; j < m; j++) {  /* small-loop(the value's byte strings) */
                lean_object *b = lean_array_get_core(a, j);
                size_t len = lean_sarray_size(b);
                if (!ml_tree_node(t, MOJOLEARN_TREE_BYTES, 0, (int64_t)len + 1, 0.0, (const char *)lean_sarray_cptr(b),
                                  len)) {
                    return ml_fail("out of memory");
                }
            }
            return NULL;
        }
        case V_FIELDS:
        case V_RECORD: {
            /* lane adapters-thin (K5): a result's fields as a DICT of text keys; a record as MOJOLEARN_TREE_RECORD (its
             * class name; ENTRIES as a DICT's: every field). Lane last-g3: outside a digest too (was refused here); the
             * core refuses a RECORD node where its reader takes none, in its words. */
            lean_object *fs = lean_ctor_get(v, tag == V_RECORD ? 1 : 0);
            size_t m = lean_array_size(fs);
            int ok = 1;
            if (tag == V_RECORD) {
                lean_object *cls = lean_ctor_get(v, 0);
                ok = ml_tree_node(t, MOJOLEARN_TREE_RECORD, (int64_t)m, 0, 0.0, lean_string_cstr(cls),
                                  lean_string_size(cls) - 1);
            } else {
                ok = ml_tree_node(t, MOJOLEARN_TREE_DICT, (int64_t)m, 0, 0.0, NULL, 0);
            }
            if (!ok) return ml_fail("out of memory");
            for (size_t j = 0; j < m; j++) {
                lean_object *p = lean_array_get_core(fs, j);
                lean_object *k = lean_ctor_get(p, 0);
                if (!ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, lean_string_cstr(k), lean_string_size(k) - 1)) {
                    return ml_fail("out of memory");
                }
                const char *why = ml_tree_walk(t, lean_ctor_get(p, 1), key);
                if (why) return why;
            }
            return NULL;
        }
        case V_ARRAY: {
            if (t->items) {
                /* lane adapters-thin (K5): item k of the call's "items" array list (Runtime.treeItems, same order) */
                int64_t k = t->next++;
                return ml_tree_node(t, MOJOLEARN_TREE_ARRAY, 0, k, 0.0, NULL, 0) ? NULL : ml_fail("out of memory");
            }
            /* an array inside the value: the call's array block takes it, the node names its position */
            if (t->blk == NULL) {
                return ml_fail("%s: an array inside a nested value is taken by a construction or a function call (this "
                               "call has no array block)", key);
            }
            int64_t pos = (int64_t)t->blk->n;
            const char *why = ml_block_push(t->blk, t->sc, "", lean_ctor_get(v, 0));
            if (why) return why;
            return ml_tree_node(t, MOJOLEARN_TREE_ARRAY, 0, pos, 0.0, NULL, 0) ? NULL : ml_fail("out of memory");
        }
        case V_ESTIMATORS: {
            if (t->items) {  /* (a digest: its type's name, refused by the core in words, as before) */
                return ml_tree_node(t, MOJOLEARN_TREE_OTHER, 0, 0, 0.0, "Estimator", 9) ? NULL : ml_fail("out of memory");
            }
            /* lane last-g3: an estimator list inside a nested value (a param_grid's candidates, a step list in a
             * dict) as Python holds it: a LIST of (name, estimator) TUPLEs ("drop" / "passthrough" their texts; a
             * name past the items with a None), or of the estimators alone when no name is given; the core reads it as
             * it reads Python's and refuses what its reader does not take, in its words (was refused here: "not passed
             * from Lean") */
            lean_object *names = lean_ctor_get(v, 0), *items = lean_ctor_get(v, 1);
            size_t m = lean_array_size(items), nn = lean_array_size(names);
            size_t nw = nn > m ? nn : m;
            if (!ml_tree_node(t, MOJOLEARN_TREE_LIST, (int64_t)nw, 0, 0.0, NULL, 0)) return ml_fail("out of memory");
            for (size_t j = 0; j < nw; j++) {  /* small-loop(the list's estimators) */
                if (nn) {
                    lean_object *s = j < nn ? lean_array_get_core(names, j) : NULL;
                    if (!ml_tree_node(t, MOJOLEARN_TREE_TUPLE, 2, 0, 0.0, NULL, 0) ||
                        !ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, s ? lean_string_cstr(s) : "",
                                      s ? lean_string_size(s) - 1 : 0)) {
                        return ml_fail("out of memory");
                    }
                }
                int ok;
                if (j >= m) {
                    ok = ml_tree_node(t, MOJOLEARN_VALUE_NONE, 0, 0, 0.0, NULL, 0);
                } else {
                    lean_object *it = lean_array_get_core(items, j);
                    unsigned it_tag = lean_obj_tag(it);
                    ok = it_tag == 0 ? ml_tree_node(t, MOJOLEARN_VALUE_ESTIMATOR, 0, ml_est_of(lean_ctor_get(it, 0))->state,
                                                    0.0, NULL, 0)
                         : it_tag == 1 ? ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, "drop", 4)
                                       : ml_tree_node(t, MOJOLEARN_VALUE_TEXT, 0, 0, 0.0, "passthrough", 11);
                }
                if (!ok) return ml_fail("out of memory");
            }
            return NULL;
        }
        default: {
            /* any other value: its type's name as an OTHER leaf, refused by the core in its words where it is reached
             * (lane last-g3: outside a digest too; was refused here) */
            const char *what = "Value";
            return ml_tree_node(t, MOJOLEARN_TREE_OTHER, 0, 0, 0.0, what, strlen(what)) ? NULL : ml_fail("out of memory");
        }
    }
}

/* (Deleted, lane del2 after core-audit3 C3: ml_pack_dict, 70 lines, the DICT encoding of a Value.map of scalar keys
 * and values; every map goes as one TREE and the core decodes it.) */

/* a non-empty Value.list / .tuple of tensors only (TENSORS) */
static int ml_all_tensors(b_lean_obj_arg v) {
    unsigned tag = lean_obj_tag(v);
    if (tag != V_LIST && tag != V_TUPLE) return 0;
    lean_object *a = lean_ctor_get(v, 0);
    size_t n = lean_array_size(a);
    if (n == 0) return 0;
    for (size_t j = 0; j < n; j++) {
        lean_object *x = lean_array_get_core(a, j);
        if (lean_is_scalar(x) || lean_obj_tag(x) != V_TENSOR) return 0;
    }
    return 1;
}

/* Lays (key, value) pairs out as the header's named values. `construction` (a construction or set_params): EVERY ARRAY
 * value is LENT (MOJOLEARN_VALUE_LENT; lane adapters-thin, row 9: the core alone decides view or copy, no size test
 * here) and its Lean buffer recorded in pk->lent for the estimator object to keep. `blk`: the call's array block, where
 * an array inside a nested value goes (NULL: refused); `tree_items` (lane adapters-thin, K5: digest(value)): an array
 * inside a nested value is item k of the call's "items" list instead (ML_METHOD_CALL: a method's call, whose tensors are
 * its session's own and none a function's misplaced one, lane w897); `first_end`, when not NULL, receives the block's size
 * after the FIRST value. NULL, or the refusal text. */
enum { ML_METHOD_CALL = 2 };
static const char *ml_pack_values(ml_pack *pk, b_lean_obj_arg pairs, int construction, int tree_items,
                                  ml_block *blk, size_t *first_end, ml_scratch *sc) {
    size_t n = lean_array_size(pairs);
    memset(pk, 0, sizeof *pk);
    pk->n = (int64_t)n;
    if (n == 0) return NULL;
    /* (no count limit of the adapter's own: the core refuses more than its 16777216 named values in its words,
     * src/capi/mojolearn_core_capi.mojo `_NAMED_MAX`) */
    pk->keys = (const char **)ml_salloc(sc, n * sizeof(char *));
    pk->kinds = (int64_t *)ml_salloc(sc, n * sizeof(int64_t));
    pk->numbers = (double *)ml_salloc(sc, n * sizeof(double));
    pk->integers = (int64_t *)ml_salloc(sc, n * sizeof(int64_t));
    pk->texts = (const char **)ml_salloc(sc, n * sizeof(char *));
    pk->tuples = (const double **)ml_salloc(sc, n * sizeof(double *));
    pk->handles = (const int64_t **)ml_salloc(sc, n * sizeof(int64_t *));
    pk->lent = (lean_object **)ml_salloc(sc, n * sizeof(lean_object *));
    pk->fresh = (lean_object **)ml_salloc(sc, n * sizeof(lean_object *));
    if (!pk->keys || !pk->kinds || !pk->numbers || !pk->integers || !pk->texts || !pk->tuples || !pk->handles ||
        !pk->lent || !pk->fresh) {
        return ml_fail("out of memory");
    }
    for (size_t i = 0; i < n; i++) {
        lean_object *p = lean_array_get_core(pairs, i);
        lean_object *k = lean_ctor_get(p, 0);
        lean_object *v = lean_ctor_get(p, 1);
        if (!ml_text_ok(k)) return ml_fail("a parameter name holding a NUL byte");
        const char *key = lean_string_cstr(k);
        pk->keys[i] = key;
        unsigned tag = lean_obj_tag(v);
        switch (tag) {
            case V_NONE: pk->kinds[i] = MOJOLEARN_VALUE_NONE; break;
            case V_INT:
                pk->kinds[i] = MOJOLEARN_VALUE_INT;
                pk->integers[i] = (int64_t)lean_ctor_get_uint64(v, 0);
                pk->numbers[i] = (double)pk->integers[i];
                break;
            case V_FLOAT:
                pk->kinds[i] = MOJOLEARN_VALUE_FLOAT;
                pk->numbers[i] = lean_ctor_get_float(v, 0);
                break;
            case V_BOOL:
                pk->kinds[i] = MOJOLEARN_VALUE_BOOL;
                pk->numbers[i] = lean_ctor_get_uint8(v, 0) ? 1.0 : 0.0;
                break;
            case V_TEXT:
            case V_BIGINT: {  /* (a bigint: the header's one form, UNTYPED | INT with its digits as texts[i]) */
                lean_object *s = lean_ctor_get(v, 0);
                /* a TEXT value ends at its NUL: a text holding one travels as a TREE of one TEXT leaf with its length
                 * (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python sends it; the core takes it where
                 * it can (a tokenizer's text) and refuses it in its own words elsewhere */
                if (tag == V_TEXT && !ml_text_ok(s)) goto as_tree;
                if (!ml_text_ok(s)) return ml_fail("%s: a big integer's digits holding a NUL byte cannot be passed", key);
                pk->kinds[i] = tag == V_BIGINT ? MOJOLEARN_VALUE_INT | MOJOLEARN_VALUE_UNTYPED : MOJOLEARN_VALUE_TEXT;
                pk->texts[i] = lean_string_cstr(s);
                break;
            }
            case V_NUMBERS: {
                lean_object *f = lean_ctor_get(v, 0);
                pk->kinds[i] = MOJOLEARN_VALUE_NUMBERS;
                pk->integers[i] = (int64_t)lean_sarray_size(f);
                pk->tuples[i] = lean_float_array_cptr(f);   /* the FloatArray itself: no copy */
                break;
            }
            case V_INTEGERS: {
                /* Lean boxes each Int64 of an Array: laid out once into one int64 buffer (an NDArray of dtype i64 is
                 * passed without this copy) */
                lean_object *a = lean_ctor_get(v, 0);
                size_t m = lean_array_size(a);
                int64_t *w = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
                if (w == NULL) return ml_fail("out of memory");
                for (size_t j = 0; j < m; j++) w[j] = (int64_t)lean_unbox_uint64(lean_array_get_core(a, j));
                pk->kinds[i] = MOJOLEARN_VALUE_INTEGERS;
                pk->integers[i] = (int64_t)m;
                pk->tuples[i] = (const double *)(const void *)w;
                break;
            }
            case V_TEXTS: {
                /* ABI 16 (lane w663, task L2): an Array String as ONE TEXT COLUMN (capi/mojolearn_core.h
                 * MOJOLEARN_VALUE_TEXT_COLUMN): texts[i] the strings' UTF-8 bytes back to back (a Lean String's bytes,
                 * its size less its terminating NUL; a NUL inside one an ordinary byte), tuples[i] their m + 1 int64
                 * offsets, numbers[i] the width 8. Two passes: the ends, then one copy of each (was: each NUL-ended,
                 * and a list holding a NUL sent as a TREE) */
                lean_object *a = lean_ctor_get(v, 0);
                size_t m = lean_array_size(a);
                int64_t *ends = (int64_t *)ml_salloc(sc, (m + 1) * sizeof(int64_t));
                if (ends == NULL) return ml_fail("out of memory");
                ends[0] = 0;
                for (size_t j = 0; j < m; j++) {  /* one string's byte count: its end offset */
                    ends[j + 1] = ends[j] + (int64_t)(lean_string_size(lean_array_get_core(a, j)) - 1);
                }
                char *t = (char *)ml_salloc(sc, ends[m] > 0 ? (size_t)ends[m] : 1);
                if (t == NULL) return ml_fail("out of memory");
                for (size_t j = 0; j < m; j++) {  /* one copy of each string's bytes, at its offset */
                    memcpy(t + ends[j], lean_string_cstr(lean_array_get_core(a, j)), (size_t)(ends[j + 1] - ends[j]));
                }
                pk->kinds[i] = MOJOLEARN_VALUE_TEXT_COLUMN;
                pk->integers[i] = (int64_t)m;
                pk->numbers[i] = 8.0;
                pk->texts[i] = t;
                pk->tuples[i] = (const double *)(const void *)ends;
                break;
            }
            case V_ARRAY: {
                ml_nd a;
                const char *why = ml_nd_read(lean_ctor_get(v, 0), &a, key);
                if (why) return why;
                if (a.sparse) {
                    return ml_fail("%s: a sparse matrix is taken as X, an array block entry or a function array, not "
                                   "as a named value", key);
                }
                if (a.dtype == MOJOLEARN_DTYPE_TEXT) {
                    /* the NUL-ended values themselves, described with their byte count (lane w712) */
                    mojolearn_strided *s = (mojolearn_strided *)ml_salloc(sc, sizeof *s);
                    if (s == NULL) return ml_fail("out of memory");
                    ml_strided_of(&a, s);
                    pk->kinds[i] = MOJOLEARN_VALUE_TEXTS | MOJOLEARN_VALUE_STRIDED;
                    pk->tuples[i] = (const double *)s;
                } else {
                    /* THE ONE ARRAY VALUE (lane thin9-g3, py-thin's `_array_value`, core10 M3 / M4: was three branches,
                     * a float64 / int64 rank 1-2 by bare pointer, a bool mask and the rest described): every array value
                     * of any rank is its strided descriptor (MOJOLEARN_VALUE_STRIDED) pointing into the Lean buffer,
                     * its kind by its dtype (an integer dtype INTEGERS, a boolean one INTEGERS | MOJOLEARN_VALUE_BOOLS,
                     * date-times DATETIMES, any other ARRAY); the core admits it in the param's kind, takes a dense
                     * accepted dtype by pointer and converts anything else once. (Deleted: this file's "an array value
                     * has rank 1 or 2" refusal: the core refuses a rank its param does not take, in its words.) */
                    mojolearn_strided *s = (mojolearn_strided *)ml_salloc(sc, sizeof *s);
                    if (s == NULL) return ml_fail("out of memory");
                    int lend_f32 = construction && a.dtype == MOJOLEARN_DTYPE_F32;
                    if (lend_f32) {
                        /* ABI 15 (lane forms-b; PW-4, the NN blocks' in-place float32 state): ONE copy of the float32
                         * elements into a ByteArray this pack owns (`fresh`), LENT to the construction as a dense
                         * C-order float32 view (MOJOLEARN_VALUE_LENT | _STRIDED): a state that writes its pieces in
                         * place writes the copy, never the caller's shared Lean value; the object keeps the copy for
                         * the state's life (`ml_pack_fresh_done`), whatever the family.
                         * (lane adapters-thin, row 9: at any size; the core decides view or copy) */
                        size_t nb = (size_t)(a.count * a.esize);
                        lean_object *copy = lean_alloc_sarray(1, nb, nb);
                        memcpy(lean_sarray_cptr(copy), a.data, nb);
                        pk->fresh[pk->nfresh++] = copy;
                        a.data = lean_sarray_cptr(copy);
                    }
                    ml_strided_of(&a, s);
                    int mask = a.dtype == MOJOLEARN_DTYPE_BOOL;
                    pk->kinds[i] = (mask ? (MOJOLEARN_VALUE_INTEGERS | MOJOLEARN_VALUE_BOOLS)
                                    : (a.dtype == MOJOLEARN_DTYPE_I64 || a.dtype == MOJOLEARN_DTYPE_I32 ||
                                       a.dtype == MOJOLEARN_DTYPE_U32 || a.dtype == MOJOLEARN_DTYPE_I16 ||
                                       a.dtype == MOJOLEARN_DTYPE_U16 || a.dtype == MOJOLEARN_DTYPE_I8 ||
                                       a.dtype == MOJOLEARN_DTYPE_U8 || a.dtype == MOJOLEARN_DTYPE_U64)
                                        ? MOJOLEARN_VALUE_INTEGERS
                                        : a.dtype == MOJOLEARN_DTYPE_DATETIME_NS ? MOJOLEARN_VALUE_DATETIMES
                                                                                 : MOJOLEARN_VALUE_ARRAY) |
                                    MOJOLEARN_VALUE_STRIDED;
                    /* (row 9: every construction array LENT, the float32 one the pack's copy; a boolean mask is read
                     * during the call only, not LENT, as before and as Python) */
                    if (construction && !mask) {
                        pk->kinds[i] |= MOJOLEARN_VALUE_LENT;
                        if (!lend_f32) pk->lent[pk->nlent++] = a.store;
                    }
                    pk->integers[i] = a.count;
                    pk->numbers[i] = a.rank == 2 ? (double)a.ext[1]
                                     : (a.rank > 2 && a.ext[0] > 0) ? (double)(a.count / a.ext[0]) : 0.0;
                    pk->tuples[i] = (const double *)(const void *)s;
                }
                break;
            }
            /* a map goes as ONE TREE like any nested value: the core decodes a flat dict of numbers / true / false
             * under all-text or all-number keys as the DICT, and a text-valued one where a param reads a DICT (lane
             * core-audit3 C3; deleted, lane del2: this file's ml_pack_dict, the DICT-or-TREE choice) */
            case V_MAP:
            case V_TREE:
            /* (explicit folds are a LIST of tuples now, Value.folds is gone: they take the V_LIST case below) */
            /* a record (a TREE_RECORD node) and a result's fields (a DICT of its fields) go as ONE TREE too, as they do
             * inside a nested value: the core refuses a record outside digest's value in its words
             * (src/capi/mojolearn_core_capi.mojo `_c_named_into`, the TREE leaf check). (Deleted: this file's own
             * refusals "a record is a value of the digest functions only" and "a result's fields are not a value the
             * core takes".) */
            case V_RECORD:
            case V_FIELDS:
            case V_LIST:
            case V_TUPLE: {
                if (ml_all_tensors(v)) {  /* (a LIST / TUPLE only) */
                    /* a list of session tensors: TENSORS, the count and the ids (ABI 13) */
                    lean_object *a = lean_ctor_get(v, 0);
                    size_t m = lean_array_size(a);
                    int64_t *ids = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
                    if (ids == NULL) return ml_fail("out of memory");
                    for (size_t j = 0; j < m; j++) ids[j] = ml_tensor_id(lean_array_get_core(a, j));
                    pk->kinds[i] = MOJOLEARN_VALUE_TENSORS;
                    pk->integers[i] = (int64_t)m;
                    pk->handles[i] = ids;
                    pk->needs_handles = 1;
                    break;
                }
            as_tree:;  /* (also a TEXT or TEXTS value holding a NUL byte, above: walked as its TEXT leaves) */
                ml_tree t;
                memset(&t, 0, sizeof t);
                t.blk = blk;
                t.sc = sc;
                t.items = tree_items == 1;
                const char *why = ml_tree_walk(&t, tag == V_TREE ? lean_ctor_get(v, 0) : v, key);
                int64_t *w = NULL;
                double *d = NULL;
                char *tx = NULL;
                if (why == NULL) {
                    w = (int64_t *)ml_salloc(sc, (size_t)t.n * 2 * sizeof(int64_t));
                    d = (double *)ml_salloc(sc, (size_t)t.n * sizeof(double));
                    tx = (char *)ml_salloc(sc, t.tlen + 1);
                    if (w == NULL || d == NULL || tx == NULL) why = ml_fail("out of memory");
                }
                if (why == NULL) {
                    memcpy(w, t.words, (size_t)t.n * 2 * sizeof(int64_t));
                    memcpy(d, t.nums, (size_t)t.n * sizeof(double));
                    memcpy(tx, t.text, t.tlen);
                }
                free(t.words);
                free(t.nums);
                free(t.text);
                if (why) return why;
                pk->kinds[i] = MOJOLEARN_VALUE_TREE;
                pk->integers[i] = t.n;
                pk->handles[i] = w;
                pk->tuples[i] = d;
                pk->texts[i] = tx;
                pk->needs_handles = 1;
                break;
            }
            case V_ESTIMATOR:
                pk->kinds[i] = MOJOLEARN_VALUE_ESTIMATOR;
                pk->integers[i] = ml_est_of(lean_ctor_get(v, 0))->state;
                pk->needs_handles = 1;
                break;
            case V_ESTIMATORS: {
                lean_object *names = lean_ctor_get(v, 0), *items = lean_ctor_get(v, 1);
                /* (lane adapters-thin, row 36: the names as given, "" for an item past them; the core decides
                   all-or-none in its words) */
                size_t m = lean_array_size(items), nn = lean_array_size(names);
                int64_t *h = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
                if (h == NULL) return ml_fail("out of memory");
                size_t bytes = 0;
                for (size_t j = 0; j < m; j++) {
                    lean_object *it = lean_array_get_core(items, j);
                    unsigned it_tag = lean_obj_tag(it);
                    h[j] = it_tag == 0 ? ml_est_of(lean_ctor_get(it, 0))->state
                                       : it_tag == 1 ? MOJOLEARN_HANDLE_DROP : MOJOLEARN_HANDLE_PASSTHROUGH;
                }
                size_t nw = nn > m ? nn : m;  /* (more names than items: sent as given; the core refuses in words) */
                pk->kinds[i] = MOJOLEARN_VALUE_ESTIMATOR_LIST;
                if (nn) {
                    /* lane w712: the names NUL-ended (a Lean String's own bytes) and DESCRIBED with their byte count: any
                     * character but NUL may be in a name, and the core refuses a NUL (deleted: the join at a separator
                     * and this file's refusal of a NUL) */
                    for (size_t j = 0; j < nw; j++) bytes += j < nn ? lean_string_size(lean_array_get_core(names, j)) : 1;
                    char *t = (char *)ml_salloc(sc, bytes);
                    mojolearn_strided *d = (mojolearn_strided *)ml_salloc(sc, sizeof *d);
                    if (t == NULL || d == NULL) return ml_fail("out of memory");
                    size_t off = 0;
                    for (size_t j = 0; j < nw; j++) {
                        if (j >= nn) {
                            t[off++] = '\0';  /* "" for an unnamed item */
                            continue;
                        }
                        lean_object *s = lean_array_get_core(names, j);
                        memcpy(t + off, lean_string_cstr(s), lean_string_size(s));
                        off += lean_string_size(s);
                    }
                    memset(d, 0, sizeof *d);
                    d->data = t;
                    d->dtype = MOJOLEARN_DTYPE_TEXT;
                    d->rank = 1;
                    d->count = (int64_t)bytes;
                    d->extent0 = (int64_t)nw;
                    pk->tuples[i] = (const double *)d;
                    pk->kinds[i] |= MOJOLEARN_VALUE_STRIDED;
                }
                pk->integers[i] = (int64_t)m;
                pk->handles[i] = h;
                pk->needs_handles = 1;
                break;
            }
            case V_BYTES: {
                lean_object *a = lean_ctor_get(v, 0);
                size_t m = lean_array_size(a), bytes = 1;
                for (size_t j = 0; j < m; j++) bytes += lean_sarray_size(lean_array_get_core(a, j));
                char *t = (char *)ml_salloc(sc, bytes);
                int64_t *lens = (int64_t *)ml_salloc(sc, m * sizeof(int64_t));
                if (t == NULL || lens == NULL) return ml_fail("out of memory");
                size_t off = 0;
                for (size_t j = 0; j < m; j++) {
                    lean_object *b = lean_array_get_core(a, j);
                    size_t len = lean_sarray_size(b);
                    memcpy(t + off, lean_sarray_cptr(b), len);
                    off += len;
                    lens[j] = (int64_t)len;
                }
                pk->kinds[i] = MOJOLEARN_VALUE_BYTES;
                pk->integers[i] = (int64_t)m;
                pk->texts[i] = t;
                pk->handles[i] = lens;
                pk->needs_handles = 1;
                break;
            }
            case V_TENSOR:
                /* (lane w885: a function's value, the one call with a block that constructs nothing: never its id read as
                 * a number) */
                if (blk != NULL && !construction && tree_items != ML_METHOD_CALL) {
                    return ml_fail(ML_SESSION_GIVEN, key);
                }
                /* a session tensor is its id, an INT (C52) */
                pk->kinds[i] = MOJOLEARN_VALUE_INT;
                pk->integers[i] = ml_tensor_id(v);
                pk->numbers[i] = (double)pk->integers[i];
                break;
            default:  /* (no Value constructor reaches here: every tag is a case above) */
                return ml_fail("%s: a Value of constructor %u this file does not know", key, tag);
        }
        if (i == 0 && first_end != NULL) *first_end = blk ? blk->n : 0;
    }
    return NULL;
}

/* ---- RESULT handles: fields read into Lean values --------------------------------------------------------------- */

/* THE ONE WARNING LOOP (lane thin9-g3, py-thin's `_warn`: was two, a RESULT's and a state's): every warning of RESULT
 * `result` (mojolearn_result_notice; `e` NULL) or of state `e` (a fit's notices, a call's MOJOLEARN_NOTICED, a load's:
 * mojolearn_estimator_notice) written to stderr as "mojolearn: <Category>: <text>" (Lean has no warning system). Each
 * text read by THE TEXT BUFFER PROTOCOL (its length, then its bytes). A handful per call that warns. */
static void ml_notices(const ml_est *e, int64_t result) {
    int64_t count = INT64_MAX;
    if (e != NULL && ml_estimator_notice(e->family, e->state, -1, NULL, 0, NULL, NULL, &count) != 0) return;
    for (int64_t k = 0; k < count; k++) {  /* small-loop(the call's warnings) */
        int64_t cat = -1, len = 0;
        int64_t rc = e != NULL ? ml_estimator_notice(e->family, e->state, k, NULL, 0, &len, &cat, NULL)
                               : ml_result_notice(result, k, &cat, NULL, 0, &len);
        if (rc != 0) {
            if (e != NULL) continue;
            return;
        }
        if (cat < 0 && e == NULL) return;  /* (a RESULT answers category -1 past its last warning) */
        char *t = (char *)malloc((size_t)len + 1);
        if (t == NULL) return;
        rc = e != NULL ? ml_estimator_notice(e->family, e->state, k, t, len + 1, &len, &cat, NULL)
                       : ml_result_notice(result, k, &cat, t, len + 1, &len);
        if (rc == 0) fprintf(stderr, "mojolearn: %s: %s\n", ml_category_name(cat), t);
        free(t);
    }
}

/* ---- THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): the form words and the
 * directory of the RESULT being read (its public fields, then its '@' form fields: "@nesting", "@handles", "@names",
 * "@present", ...), read in ONE call when a reader starts on it (`ml_dir_load`) and kept for this thread until that
 * RESULT is freed (`ml_result_release`) or another is read: every reader below (names, has, field, ints, form) answers
 * from it with no C call, and reads by name only a field it does not list or one the core must convert. Was
 * mojolearn_result_form, a count call, two name calls per field, a shape probe per `has` and two to three reads per
 * field. */
typedef struct {
    int64_t result;          /* the RESULT the directory is of (0: none) */
    int64_t form[MOJOLEARN_RESULT_READ_WORDS];
    int64_t listed;          /* public fields, then form fields */
    int64_t *words;          /* MOJOLEARN_RESULT_FIELD_WORDS per field (owned) */
    char *names;             /* the names NUL-ended back to back (owned) */
} ml_rdir;
static __thread ml_rdir t_dir = {0, {0}, 0, NULL, NULL};
#define ML_READ_FIELDS 16
#define ML_READ_NAMES 1024
/* The small directory borrows thread-local storage for the duration of a read. */
static __thread int64_t t_dir_words[MOJOLEARN_RESULT_FIELD_WORDS * ML_READ_FIELDS];
static __thread char t_dir_names[ML_READ_NAMES];

static void ml_dir_drop(void) {
    if (t_dir.words != t_dir_words) free(t_dir.words);
    if (t_dir.names != t_dir_names) free(t_dir.names);
    memset(&t_dir, 0, sizeof t_dir);
}

/* The directory of `result` on this thread: kept when it is the one read last, else read (one call, two for a RESULT of
 * more than 16 fields or 1024 name bytes). 0, or -1 with t_err. */
static int ml_dir_take(int64_t result, int64_t rc);

static int ml_dir_load(int64_t result) {
    if (result != 0 && t_dir.result == result) return 0;
    ml_dir_drop();
    int64_t rc = ml_result_read(result, t_dir.form, t_dir_words, ML_READ_FIELDS, t_dir_names, ML_READ_NAMES);
    return ml_dir_take(result, rc);
}

/* Keep a completed first read. Allocate overflow storage only when the caller's
 * thread-local buffers were too small. */
static int ml_dir_take(int64_t result, int64_t rc) {
    int64_t *words = t_dir_words;
    char *names = t_dir_names;
    int64_t cap = 0, bytes = 0;
    if (rc == 0 && t_dir.form[6] == 0) {
        /* (the capacity was short: the sizes the core answered, then the whole read) */
        cap = t_dir.form[1] + t_dir.form[4];
        bytes = t_dir.form[5] > 0 ? t_dir.form[5] : 1;
        words = (int64_t *)malloc(sizeof(int64_t) * MOJOLEARN_RESULT_FIELD_WORDS * (size_t)(cap > 0 ? cap : 1));
        names = (char *)malloc((size_t)bytes);
        if (words == NULL || names == NULL) return (free(words), free(names), ml_fail("out of memory"), -1);
        rc = ml_result_read(result, t_dir.form, words, cap, names, bytes);
        if (rc == 0 && t_dir.form[6] == 0) rc = -1;
    }
    if (rc != 0) {
        if (words != t_dir_words) free(words);
        if (names != t_dir_names) free(names);
        memset(&t_dir, 0, sizeof t_dir);
        (void)ml_core_text("mojolearn_result_read", rc);
        return -1;
    }
    t_dir.result = result;
    t_dir.listed = t_dir.form[1] + t_dir.form[4];
    t_dir.words = words;
    t_dir.names = names;
    return 0;
}

static const char *ml_dir_name(int64_t i) {
    return t_dir.names + (i == 0 ? 0 : t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * (i - 1)]);
}

/* Field `name`'s index in `result`'s directory (loaded here if need be), -1 when it lists none or cannot be read. */
static int64_t ml_dir_find(int64_t result, const char *name) {
    if (ml_dir_load(result) != 0) return -1;
    for (int64_t i = 0; i < t_dir.listed; i++) {  /* (the RESULT's few names) */
        if (!strcmp(ml_dir_name(i), name)) return i;
    }
    return -1;
}

/* Field i's stored bytes (its directory words 11, 12), readable until the RESULT is freed. */
static const void *ml_dir_bytes(int64_t i, int64_t *n) {
    const int64_t *w = t_dir.words + MOJOLEARN_RESULT_FIELD_WORDS * i;
    *n = w[11];
    return w[12] != 0 ? (const void *)(intptr_t)w[12] : NULL;
}

/* The RESULT freed (every reader's last use of it): its directory forgotten first, so a later RESULT given the same
 * handle is read afresh. */
static void ml_result_release(int64_t result) {
    if (result == 0) return;
    if (t_dir.result == result) ml_dir_drop();
    (void)ml_result_free(result);
}

static int ml_result_has(int64_t result, const char *name) {
    /* (lane fields-form: the RESULT's one read lists every public and form field: no shape probe) */
    if (ml_dir_load(result) == 0) return ml_dir_find(result, name) >= 0;
    int64_t rank = 0, shape[8];
    return ml_result_shape(result, name, &rank, shape) == 0;
}

static lean_object *ml_wrap_states(int64_t result, const char *field, int as_list);
static lean_object *ml_find_state(b_lean_obj_arg v, int64_t h);

/* lane adopt-jl-lean (core-forms B1 / B3 / B4; audit ADDENDA "ESTIMATOR fields"): a MOJOLEARN_DTYPE_ESTIMATOR field
 * holds handles the caller GAVE (never new states: the core writes NEW states as int64 beside "family", read by
 * `ml_wrap_states`). Each is answered as the Estimator the model on this thread was given holding it
 * (`t_given_owner`'s named values, `ml_find_state`), else as its handle, as get_param answered a model this model was
 * not given; rank 0 one value, else a list. Was: wrapped as NEW states, a second owner of the caller's state. */
static lean_object *ml_given_field(int64_t result, const char *name, int64_t rank, int64_t n) {
    int64_t *h = (int64_t *)calloc((size_t)(n > 0 ? n : 1), sizeof(int64_t));
    if (h == NULL) return (ml_fail("out of memory"), NULL);
    int64_t rows = 0, cols = 0, dtype = -1, rc = 0;
    /* (lane fields-form: the handles' int64 words as stored, from the RESULT's one read: no call) */
    int64_t at = n > 0 ? ml_dir_find(result, name) : -1, nstored = 0;
    const void *stored = at >= 0 ? ml_dir_bytes(at, &nstored) : NULL;
    if (stored != NULL && nstored == n * 8) memcpy(h, stored, (size_t)n * 8);
    else if (n > 0) rc = ml_result_get(result, name, h, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
    if (rc != 0) {
        free(h);
        (void)ml_core_text("mojolearn_result_get", rc);
        return NULL;
    }
    lean_object *arr = ml_empty_array();
    for (int64_t j = 0; j < n; j++) {  /* small-loop(a value's given handles: a few) */
        lean_object *found = NULL;
        ml_est *o = t_given_owner;
        for (size_t g = 0; o != NULL && o->given != NULL && found == NULL && g < lean_array_size(o->given); g++) {
            found = ml_find_state(lean_ctor_get(lean_array_get_core(o->given, g), 1), h[j]);
        }
        arr = lean_array_push(arr, found != NULL ? found : ml_v_int(h[j]));
    }
    free(h);
    if (rank == 0 && lean_array_size(arr) == 1) {
        lean_object *one = lean_array_get_core(arr, 0);
        lean_inc(one);
        lean_dec(arr);
        return one;
    }
    return ml_v_obj(V_LIST, arr);
}

/* Field `name` of a RESULT as a Lean value: a TEXT field its texts (one text alone at rank 0), an ESTIMATOR field the
 * caller's own models (`ml_given_field`), a NONE field none, a rank-0 number its scalar, else an NDArray the field is
 * copied into once (the RESULT is the core's). NULL on a refusal (t_err). */
static lean_object *ml_result_field(int64_t result, const char *name) {
    int64_t rank = 0, shape[8] = {0}, rows = 0, cols = 0, dtype = -1;
    int64_t rc = 0;
    /* (lane fields-form: a listed field's dtype, rank, extents and stored bytes from the RESULT's one read: no shape or
     * sizing call, and its bytes copied from the read's address where they are read as stored) */
    const void *stored = NULL;
    int64_t nstored = 0, unit_word = -1;
    int64_t at = ml_dir_find(result, name);
    if (at >= 0) {
        const int64_t *w = t_dir.words + MOJOLEARN_RESULT_FIELD_WORDS * at;
        dtype = w[1];
        unit_word = w[14];
        rank = w[2];
        for (int a = 0; a < 8; a++) shape[a] = w[3 + a];
        stored = ml_dir_bytes(at, &nstored);
        rows = rank == 0 ? 1 : shape[0];
        cols = dtype == MOJOLEARN_DTYPE_TEXT ? nstored : rank >= 2 ? shape[1] : 0;
    } else {
        rc = ml_result_shape(result, name, &rank, shape);
        if (rc == 0) rc = ml_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    }
    if (rc != 0) {
        (void)ml_core_text("mojolearn_result_get", rc);
        return NULL;
    }
    if (dtype >= 0 && (dtype & MOJOLEARN_LAYOUT_DEVICE) != 0) {
        /* lane w687 (L4; ABI 17): a field on the device (a run on CUDA / ROCm tensors given no output arrays): the
         * core's DLPack export, owned by a DLPackTensor in an NDArray of Buffer.dlpack (its shape and dtype are the
         * tensor's: `#[]` and f32 here, not read). One bit test per field, once per RESULT */
        int64_t managed = 0;
        rc = ml_result_dlpack(result, name, 0, &managed);
        if (rc != 0) {
            (void)ml_core_text("mojolearn_result_dlpack", rc);
            return NULL;
        }
        lean_object *t = ml_dlpack_owner((void *)(intptr_t)managed, 0);
        if (t == NULL) {
            ml_dlpack_free((void *)(intptr_t)managed, 0);
            return (ml_fail("out of memory"), NULL);
        }
        lean_object *buf = lean_alloc_ctor(ML_BUFFER_DLPACK, 1, 1);
        lean_ctor_set(buf, 0, t);
        lean_ctor_set_uint8(buf, sizeof(void *), 0);
        lean_object *dev = lean_alloc_ctor(0, 2, ML_ND_SCALARS);
        lean_ctor_set(dev, 0, buf);
        lean_ctor_set(dev, 1, lean_alloc_array(0, 0));
        lean_ctor_set_uint64(dev, ML_ND_UNIT_AT, (uint64_t)(int64_t)-1);
        lean_ctor_set_uint8(dev, ML_ND_TAG_AT, 0);
        return ml_v_obj(V_ARRAY, dev);
    }
    if (dtype == MOJOLEARN_DTYPE_NONE) return ml_v_none();
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        char *buf = (char *)malloc((size_t)cols + 1);
        if (buf == NULL) return (ml_fail("out of memory"), NULL);
        if (at >= 0) {
            if (cols > 0 && stored != NULL) memcpy(buf, stored, (size_t)cols);
            rc = 0;
        } else {
            rc = ml_result_get(result, name, buf, cols, -1, &rows, &cols, &dtype);
        }
        if (rc != 0) {
            free(buf);
            (void)ml_core_text("mojolearn_result_get", rc);
            return NULL;
        }
        if (rank == 0 && cols > 0) {
            /* ONE text: its bytes less the one NUL that ends it, a NUL inside kept (decode's text may hold one; the
             * split at NULs gave its pieces as a list) */
            size_t n = (size_t)cols - (buf[cols - 1] == '\0' ? 1 : 0);
            lean_object *one = lean_mk_string_from_bytes(buf, n);
            free(buf);
            return ml_v_obj(V_TEXT, one);
        }
        int64_t nvalues = 0;
        if (rank == 2) for (int64_t i = 0; i < cols; i++) nvalues += buf[i] == '\0';
        if (rank == 2 && nvalues > 0 && nvalues == shape[0] * shape[1]) {
            /* the labels of several outputs (a recurrent classifier's one label a step): a text NDArray of shape
             * #[rows, outputs], its bytes as the core wrote them, row by row */
            void *data = NULL;
            int64_t bytes = 0;
            lean_object *nd = ml_nd_alloc(MOJOLEARN_DTYPE_TEXT, 1, &cols, &data, &bytes);
            if (nd != NULL) {
                memcpy(data, buf, (size_t)cols);
                lean_object *extents = lean_alloc_array(2, 2);
                for (size_t k = 0; k < 2; k++) lean_array_set_core(extents, k, lean_usize_to_nat((size_t)shape[k]));
                lean_dec(lean_ctor_get(nd, 1));
                lean_ctor_set(nd, 1, extents);
            }
            free(buf);
            return nd == NULL ? NULL : ml_v_obj(V_ARRAY, nd);
        }
        lean_object *texts = ml_texts_of(buf, cols);
        free(buf);
        if (rank == 0 && lean_array_size(texts) == 1) {
            lean_object *one = lean_array_get_core(texts, 0);
            lean_inc(one);
            lean_dec(texts);
            return ml_v_obj(V_TEXT, one);
        }
        return ml_v_obj(V_TEXTS, texts);
    }
    if (dtype == MOJOLEARN_DTYPE_ESTIMATOR) {
        int64_t n = 1;
        for (int64_t a = 0; a < rank && a < 8; a++) n *= shape[a];
        return ml_given_field(result, name, rank, n);
    }
    if (rank < 0 || rank > 8) {
        rank = cols ? 2 : 1;
        shape[0] = rows;
        shape[1] = cols;
    }
    void *data = NULL;
    int64_t bytes = 0;
    lean_object *nd = ml_nd_alloc(dtype, (int)rank, shape, &data, &bytes);
    if (nd == NULL) return NULL;
    if (at >= 0 && bytes == nstored) {
        if (bytes > 0 && stored != NULL) memcpy(data, stored, (size_t)bytes);  /* (as stored, row-major: no call) */
        rc = 0;
    } else {
        rc = ml_result_get(result, name, data, bytes, -1, &rows, &cols, &dtype);
    }
    if (rc != 0) {
        lean_dec(nd);
        (void)ml_core_text("mojolearn_result_get", rc);
        return NULL;
    }
    if (dtype == MOJOLEARN_DTYPE_DATETIME || dtype == MOJOLEARN_DTYPE_TIMEDELTA) {
        /* lane w22-tools: the ticks keep THE TIME UNIT WORD (the directory's word 14, header mojolearn_result_fields) as
         * NDArray.unit, a rank-0 one too (it stays an array: a bare Int64 would drop the unit); was the ticks alone */
        lean_ctor_set_uint64(nd, ML_ND_UNIT_AT, (uint64_t)unit_word);
        return ml_v_obj(V_ARRAY, nd);
    }
    if (rank == 0) {
        lean_object *s = ml_rank0_value(dtype, data);
        if (s != NULL) {
            lean_dec(nd);
            return s;
        }
    }
    return ml_v_obj(V_ARRAY, nd);
}

/* The NEW states of field `field` (int64 handles; their families in the field "family"), adopted as Estimator objects:
 * one Value.estimator, or (as_list) a Value.list of them. NULL on a refusal (every handle not yet adopted is freed). */
static lean_object *ml_wrap_states(int64_t result, const char *field, int as_list) {
    int64_t rows = 0, cols = 0, dtype = -1, rc = 0;
    /* (lane fields-form: both word fields' sizes and int64 words from the RESULT's one read: no call; a field not
     * listed, or not stored as int64, read by name and converted by the core as before) */
    int64_t hk = ml_dir_find(result, field), fk = ml_dir_find(result, "family");
    if (hk >= 0) {
        const int64_t *w = t_dir.words + MOJOLEARN_RESULT_FIELD_WORDS * hk;
        rows = w[2] == 0 ? 1 : w[3];
        cols = w[2] >= 2 ? w[4] : 0;
    } else {
        rc = ml_result_get(result, field, NULL, 0, -1, &rows, &cols, &dtype);
    }
    if (rc != 0) {
        (void)ml_core_text("mojolearn_result_get", rc);
        return NULL;
    }
    int64_t n = rows * (cols ? cols : 1);
    if (n <= 0) n = as_list ? 0 : 1;
    int64_t *h = (int64_t *)calloc((size_t)(n ? n : 1), sizeof(int64_t));
    int64_t *fam = (int64_t *)calloc((size_t)(n ? n : 1), sizeof(int64_t));
    if (h == NULL || fam == NULL) {
        free(h);
        free(fam);
        return (ml_fail("out of memory"), NULL);
    }
    int64_t nh = 0, nf = 0;
    const void *hs = hk >= 0 ? ml_dir_bytes(hk, &nh) : NULL;
    const void *fs = fk >= 0 ? ml_dir_bytes(fk, &nf) : NULL;
    if (hs != NULL && nh == n * 8 && t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * hk + 1] == MOJOLEARN_DTYPE_I64) {
        memcpy(h, hs, (size_t)n * 8);
    } else if (n > 0) {
        rc = ml_result_get(result, field, h, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
    }
    if (rc == 0 && fs != NULL && nf == n * 8 && t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * fk + 1] == MOJOLEARN_DTYPE_I64) {
        memcpy(fam, fs, (size_t)n * 8);
    } else if (rc == 0 && n > 0 && ml_result_has(result, "family")) {
        rc = ml_result_get(result, "family", fam, n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
    }
    if (rc != 0) {
        (void)ml_core_text("mojolearn_result_get", rc);
        free(h);
        free(fam);
        return NULL;
    }
    lean_object *arr = ml_empty_array();
    for (int64_t j = 0; j < n; j++) {
        if (h[j] == 0) {
            arr = lean_array_push(arr, ml_v_none());
            continue;
        }
        lean_object *e = ml_est_wrap(fam[j], h[j], NULL, 0);
        if (e == NULL) {
            for (int64_t r = j + 1; r < n; r++) {
                if (h[r] != 0) (void)ml_member_free(fam[r], h[r]);
            }
            lean_dec(arr);
            free(h);
            free(fam);
            return NULL;
        }
        arr = lean_array_push(arr, ml_v_obj(V_ESTIMATOR, e));
    }
    free(h);
    free(fam);
    if (!as_list && lean_array_size(arr) == 1) {
        lean_object *one = lean_array_get_core(arr, 0);
        lean_inc(one);
        lean_dec(arr);
        return one;
    }
    return ml_v_obj(V_LIST, arr);
}

/* ---- THE ONE NESTED RESULT READER (lane adapters-thin, contract K1; capi/mojolearn_core.h mojolearn_result_form and
 * MOJOLEARN_NESTING_LIST; the grammar is core/result_store.mojo THE NESTING OF A DOTTED RESULT). Every RESULT this file
 * reads (a method's, an attribute's, a function's, the verify's) goes through it: the core answers the form, the
 * public field names (no '@' form field, no notice field: nothing is filtered here) and the nesting; this file only
 * builds Lean values from them. A field's name is its path ("a.b"); every prefix is a mapping (Value.fields) unless
 * "@nesting" lists it as a LIST / TUPLE (Value.list / .tuple of its items "<path>.0" ..; an item with no field is an
 * empty mapping) or, for a rank-1 leaf, as a list / tuple of its numbers. A RESULT's few names are read once per read
 * (no copy of data); nothing loops over the data. -------------------------------------------------------------- */

typedef struct ml_nest {
    int64_t result;
    int64_t n;               /* the public fields (mojolearn_result_count) */
    char **names;            /* their names (owned) */
    int64_t np;              /* the "@nesting" paths */
    char **paths;            /* (owned; NULL when the RESULT is not nested) */
    int64_t *forms, *counts; /* MOJOLEARN_NESTING_LIST / _TUPLE, and each path's item count (owned) */
} ml_nest;

static char *ml_nest_join(const char *path, const char *seg, size_t slen);

static void ml_nest_close(ml_nest *t) {
    for (int64_t k = 0; t->names != NULL && k < t->n; k++) free(t->names[k]);
    for (int64_t k = 0; t->paths != NULL && k < t->np; k++) free(t->paths[k]);
    free(t->names);
    free(t->paths);
    free(t->forms);
    free(t->counts);
    memset(t, 0, sizeof *t);
}

/* field `k`'s name, malloc'ed (THE TEXT BUFFER PROTOCOL: *length first), or NULL (t_err) */
static char *ml_result_name_dup(int64_t result, int64_t k) {
    /* (lane fields-form: from the RESULT's one read, no call; was two mojolearn_result_name calls) */
    if (ml_dir_load(result) != 0) return NULL;
    if (k < 0 || k >= t_dir.listed) return (ml_fail("a RESULT has no field %lld", (long long)k), NULL);
    const char *name = ml_dir_name(k);
    size_t len = strlen(name);
    char *s = (char *)malloc(len + 1);
    if (s == NULL) return (ml_fail("out of memory"), NULL);
    memcpy(s, name, len + 1);
    return s;
}

/* an int64 field read whole into a malloc'ed buffer of *n values, or NULL (t_err); lane fields-form: its stored words
 * from the RESULT's one read when stored as int64 (no call), else converted by the core by name */
static int64_t *ml_result_ints(int64_t result, const char *name, int64_t *n) {
    int64_t at = ml_dir_find(result, name);
    if (at >= 0 && t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * at + 1] == MOJOLEARN_DTYPE_I64) {
        int64_t nb = 0;
        const void *stored = ml_dir_bytes(at, &nb);
        *n = nb / 8;
        int64_t *w = (int64_t *)calloc((size_t)(*n > 0 ? *n : 1), sizeof(int64_t));
        if (w == NULL) return (ml_fail("out of memory"), NULL);
        if (*n > 0 && stored != NULL) memcpy(w, stored, (size_t)*n * 8);
        return w;
    }
    int64_t rows = 0, cols = 0, dtype = -1;
    int64_t rc = ml_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    *n = rc == 0 ? rows * (cols ? cols : 1) : 0;
    int64_t *w = rc == 0 ? (int64_t *)calloc((size_t)(*n > 0 ? *n : 1), sizeof(int64_t)) : NULL;
    if (w != NULL && *n > 0) rc = ml_result_get(result, name, w, *n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
    if (w == NULL || rc != 0) {
        free(w);
        if (rc != 0) (void)ml_core_text("mojolearn_result_get", rc);
        else (void)ml_fail("out of memory");
        return NULL;
    }
    return w;
}

/* Opens a RESULT for the nested reader: its public names, and (`nested`) its three nesting fields by name. 0 / -1. */
static int ml_nest_open(ml_nest *t, int64_t result, int nested) {
    memset(t, 0, sizeof *t);
    t->result = result;
    /* (lane fields-form: the public count, names and "@nesting" from the RESULT's one read: no call) */
    if (ml_dir_load(result) != 0) return -1;
    t->n = t_dir.form[1];
    int64_t rc = 0;
    t->names = (char **)calloc((size_t)(t->n > 0 ? t->n : 1), sizeof(char *));
    if (t->names == NULL) return (ml_fail("out of memory"), -1);
    for (int64_t k = 0; k < t->n; k++) {  /* driver-loop: over the RESULT's field names (a handful) */
        if ((t->names[k] = ml_result_name_dup(result, k)) == NULL) return (ml_nest_close(t), -1);
        /* (lane adopt-jl-lean: no dtype probe per field: an ESTIMATOR field is a handle given, read alone by
         * `ml_given_field`, never with a "family" field; was one mojolearn_result_get per name to find one) */
    }
    if (!nested) return 0;
    int64_t rows = 0, cols = 0, dtype = -1, nf = 0, nc = 0;
    int64_t at = ml_dir_find(result, "@nesting");
    const void *stored = at >= 0 ? ml_dir_bytes(at, &cols) : NULL;
    if (at < 0) rc = ml_result_get(result, "@nesting", NULL, 0, -1, &rows, &cols, &dtype);
    char *buf = rc == 0 ? (char *)malloc((size_t)cols + 1) : NULL;
    if (buf != NULL && at >= 0) {
        if (cols > 0 && stored != NULL) memcpy(buf, stored, (size_t)cols);
    } else if (buf != NULL) {
        rc = ml_result_get(result, "@nesting", buf, cols, -1, &rows, &cols, &dtype);
    }
    if (buf == NULL || rc != 0) {
        free(buf);
        if (rc != 0) (void)ml_core_text("mojolearn_result_get", rc);
        else (void)ml_fail("out of memory");
        return (ml_nest_close(t), -1);
    }
    /* the paths: NUL-ended values (the root "" an empty one) */
    int64_t np = 0;
    for (int64_t i = 0; i < cols; i++) np += buf[i] == '\0';
    t->paths = (char **)calloc((size_t)(np > 0 ? np : 1), sizeof(char *));
    if (t->paths == NULL) return (free(buf), ml_fail("out of memory"), ml_nest_close(t), -1);
    for (int64_t i = 0, start = 0; i < cols; i++) {
        if (buf[i] != '\0') continue;
        if ((t->paths[t->np] = ml_nest_join("", buf + start, strlen(buf + start))) == NULL) {
            return (free(buf), ml_fail("out of memory"), ml_nest_close(t), -1);
        }
        t->np++;
        start = i + 1;
    }
    free(buf);
    if ((t->forms = ml_result_ints(result, "@nesting_forms", &nf)) == NULL ||
        (t->counts = ml_result_ints(result, "@nesting_counts", &nc)) == NULL) {
        return (ml_nest_close(t), -1);
    }
    if (nf < t->np || nc < t->np) {
        ml_fail("a nested RESULT lists %lld paths with %lld forms and %lld counts", (long long)t->np, (long long)nf,
                (long long)nc);
        return (ml_nest_close(t), -1);
    }
    return 0;
}

/* `name` is `path` or below it */
static int ml_nest_under(const char *name, const char *path, size_t plen) {
    if (plen == 0) return 1;
    return strncmp(name, path, plen) == 0 && (name[plen] == '\0' || name[plen] == '.');
}

static int ml_nest_has(const ml_nest *t, const char *path) {
    size_t plen = strlen(path);
    for (int64_t k = 0; k < t->n; k++) {
        if (ml_nest_under(t->names[k], path, plen)) return 1;
    }
    return 0;
}

/* a path joined with one segment (malloc'ed) */
static char *ml_nest_join(const char *path, const char *seg, size_t slen) {
    size_t plen = strlen(path);
    char *c = (char *)malloc(plen + slen + 2);
    if (c == NULL) return NULL;
    if (plen) {
        memcpy(c, path, plen);
        c[plen] = '.';
        memcpy(c + plen + 1, seg, slen);
        c[plen + 1 + slen] = '\0';
    } else {
        memcpy(c, seg, slen);
        c[slen] = '\0';
    }
    return c;
}

/* A rank-1 leaf listed as a list / tuple: its elements as Lean numbers (takes ownership of v) */
static lean_object *ml_nest_leaf_items(lean_object *v, int64_t form) {
    lean_object *arr = ml_empty_array();
    if (!lean_is_scalar(v) && lean_obj_tag(v) == V_ARRAY) {
        ml_nd a;
        if (ml_nd_read(lean_ctor_get(v, 0), &a, "a nested RESULT leaf") == NULL && !a.sparse && a.data != NULL) {
            for (int64_t i = 0; i < a.count; i++) {  /* small-loop(a listed leaf's few numbers: betas, params) */
                lean_object *x = ml_scalar_value(a.dtype, (const char *)a.data + i * a.esize);
                arr = lean_array_push(arr, x != NULL ? x : ml_v_float(NAN));
            }
        }
        lean_dec(v);
    } else {
        arr = lean_array_push(arr, v);
    }
    return ml_v_obj(form == MOJOLEARN_NESTING_TUPLE ? V_TUPLE : V_LIST, arr);
}

/* THE KEY SEGMENTS: a path segment the core wrote from a caller's key, decoded BY THE CORE (mojolearn_result_key: the
 * key's text, "True" / "False" / "None" for a mark) into a malloc'ed text, the key a Value.fields entry names. NULL:
 * out of memory or refused (the caller keeps the segment). Once per mapping key; one malloc, as before. */
static char *ml_seg_decode(const char *seg, size_t slen, size_t *len) {
    char *out = (char *)malloc(slen + 4);
    int64_t n = 0;
    if (out != NULL && ml_result_key(seg, (int64_t)slen, NULL, NULL, out, (int64_t)slen + 4, &n) != 0) {
        free(out);
        out = NULL;
    }
    *len = (size_t)n;
    return out;
}

/* the key of a mapping entry, a Lean String of the decoded segment (`ml_seg_decode`) */
static lean_object *ml_seg_key(const char *seg, size_t slen) {
    size_t n = 0;
    char *d = ml_seg_decode(seg, slen, &n);
    lean_object *s = d != NULL ? lean_mk_string_from_bytes(d, n) : lean_mk_string_from_bytes(seg, slen);
    free(d);
    return s;
}

/* a (key, value) pair whose key is the decoded segment */
static int ml_pair_key_is(lean_object *pair, const char *seg, size_t slen) {
    size_t n = 0;
    char *d = ml_seg_decode(seg, slen, &n);
    lean_object *key = lean_ctor_get(pair, 0);
    int same = d != NULL ? (lean_string_size(key) - 1 == n && !memcmp(lean_string_cstr(key), d, n))
                         : (lean_string_size(key) - 1 == slen && !memcmp(lean_string_cstr(key), seg, slen));
    free(d);
    return same;
}

/* The value at `path` (pre-order, by the grammar). NULL on a refusal (t_err). */
static lean_object *ml_nest_node(const ml_nest *t, const char *path) {
    size_t plen = strlen(path);
    int64_t li = -1;
    for (int64_t k = 0; k < t->np; k++) {
        if (!strcmp(t->paths[k], path)) li = k;
    }
    for (int64_t k = 0; k < t->n; k++) {
        if (strcmp(t->names[k], path) != 0) continue;
        lean_object *v = ml_result_field(t->result, path);
        if (v == NULL || li < 0) return v;
        return ml_nest_leaf_items(v, t->forms[li]);
    }
    /* audit core-forms (EMPTY MAPPING): MOJOLEARN_NESTING_MAPPING (count 0) is an empty mapping at that path */
    if (li >= 0 && t->forms[li] == MOJOLEARN_NESTING_MAPPING) return ml_v_obj(V_FIELDS, ml_empty_array());
    if (li >= 0) {
        lean_object *arr = ml_empty_array();
        for (int64_t i = 0; i < t->counts[li]; i++) {  /* driver-loop: over a nested list's items */
            char seg[24];
            int slen = snprintf(seg, sizeof seg, "%lld", (long long)i);
            char *child = ml_nest_join(path, seg, (size_t)slen);
            if (child == NULL) return (lean_dec(arr), ml_fail("out of memory"), NULL);
            lean_object *v = ml_nest_has(t, child) ? ml_nest_node(t, child) : ml_v_obj(V_FIELDS, ml_empty_array());
            free(child);
            if (v == NULL) return (lean_dec(arr), NULL);
            arr = lean_array_push(arr, v);
        }
        return ml_v_obj(t->forms[li] == MOJOLEARN_NESTING_TUPLE ? V_TUPLE : V_LIST, arr);
    }
    /* a mapping: its keys the next segments, in the order the fields first name them */
    lean_object *fields = ml_empty_array();
    for (int64_t k = 0; k < t->n; k++) {  /* driver-loop: over the RESULT's field names */
        const char *name = t->names[k];
        if (!ml_nest_under(name, path, plen) || !strcmp(name, path)) continue;
        const char *seg = name + (plen ? plen + 1 : 0);
        const char *dot = strchr(seg, '.');
        size_t slen = dot ? (size_t)(dot - seg) : strlen(seg);
        int seen = 0;
        for (size_t j = 0; j < lean_array_size(fields) && !seen; j++) {
            seen = ml_pair_key_is(lean_array_get_core(fields, j), seg, slen);
        }
        if (seen) continue;
        char *child = ml_nest_join(path, seg, slen);
        if (child == NULL) return (lean_dec(fields), ml_fail("out of memory"), NULL);
        lean_object *v = ml_nest_node(t, child);
        free(child);
        if (v == NULL) return (lean_dec(fields), NULL);
        fields = lean_array_push(fields, ml_pair(ml_seg_key(seg, slen), v));
    }
    /* audit core-forms: a listed path directly below with no field of its own (an empty mapping, an empty list) is
     * this mapping's key too (was left out: no field names it) */
    for (int64_t k = 0; k < t->np; k++) {  /* driver-loop: over the RESULT's nesting paths (a handful) */
        const char *p = t->paths[k];
        if (!ml_nest_under(p, path, plen) || !strcmp(p, path) || ml_nest_has(t, p)) continue;
        const char *seg = p + (plen ? plen + 1 : 0);
        if (strchr(seg, '.') != NULL) continue;  /* (deeper: its own parent lists it) */
        size_t slen = strlen(seg);
        int seen = 0;
        for (size_t j = 0; j < lean_array_size(fields) && !seen; j++) {
            seen = ml_pair_key_is(lean_array_get_core(fields, j), seg, slen);
        }
        if (seen) continue;
        lean_object *v = ml_nest_node(t, p);
        if (v == NULL) return (lean_dec(fields), NULL);
        fields = lean_array_push(fields, ml_pair(ml_seg_key(seg, slen), v));
    }
    return ml_v_obj(V_FIELDS, fields);
}

/* A sparse RESULT (MOJOLEARN_RESULT_FORM_CSR: "data", "indices", "indptr", "shape") as a CSR NDArray over the three
 * arrays the RESULT was read into (Buffer.sparse: three objects, then layout, flags, index and pointer dtype tags).
 * `prefix` NULL: the RESULT's own fields (MOJOLEARN_RESULT_FORM_CSR); else a function output the RESULT keeps as the
 * dotted fields "<prefix>.data" / ".indices" / ".indptr" / ".shape" (neighbors_graph's distances, spatial_neighbors'
 * connectivities: a sparse output among others, as Go reads it nested) */
static const char *const ML_CSR_PARTS[4] = {"data", "indices", "indptr", "shape"};
static lean_object *ml_result_csr_read(int64_t result, const char *const *full);

static lean_object *ml_result_csr(int64_t result, const char *prefix) {
    /* the four field names built at their own length (no cap of the adapter's own): on the stack when they fit, as
     * before; a heap block only for a longer prefix */
    size_t cap = (prefix != NULL ? strlen(prefix) + 1 : 0) + sizeof "indices";
    char stack[4 * 256];
    char *block = 4 * cap <= sizeof stack ? stack : (char *)malloc(4 * cap);
    if (block == NULL) return (ml_fail("out of memory for a sparse output's field names"), NULL);
    const char *full[4];
    for (int k = 0; k < 4; k++) {
        if (prefix == NULL) snprintf(block + k * cap, cap, "%s", ML_CSR_PARTS[k]);
        else snprintf(block + k * cap, cap, "%s.%s", prefix, ML_CSR_PARTS[k]);
        full[k] = block + k * cap;
    }
    lean_object *out = ml_result_csr_read(result, full);
    if (block != stack) free(block);
    return out;
}

static lean_object *ml_result_csr_read(int64_t result, const char *const *full) {
    int64_t shape[2] = {0, 0}, rows = 0, cols = 0, dtype = -1, rc = 0;
    const char *const *names = ML_CSR_PARTS;
    /* (lane fields-form: the shape's int64 words from the RESULT's one read when stored so; the three arrays by
     * ml_result_field, from the same read) */
    int64_t at = ml_dir_find(result, full[3]), ns = 0;
    const void *stored = at >= 0 ? ml_dir_bytes(at, &ns) : NULL;
    if (stored != NULL && ns == 16 && t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * at + 1] == MOJOLEARN_DTYPE_I64) {
        memcpy(shape, stored, 16);
    } else {
        rc = ml_result_get(result, full[3], shape, 16, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
    }
    if (rc != 0) {
        (void)ml_core_text("mojolearn_result_get", rc);
        return NULL;
    }
    lean_object *parts[3] = {NULL, NULL, NULL};
    for (int k = 0; k < 3; k++) {
        parts[k] = ml_result_field(result, full[k]);
        if (parts[k] == NULL || lean_is_scalar(parts[k]) || lean_obj_tag(parts[k]) != V_ARRAY) {
            for (int j = 0; j <= k; j++) {
                if (parts[j] != NULL) lean_dec(parts[j]);
            }
            return parts[k] == NULL ? NULL : (ml_fail("a CSR RESULT's %s is not an array", names[k]), NULL);
        }
    }
    lean_object *nds[3];
    for (int k = 0; k < 3; k++) nds[k] = lean_ctor_get(parts[k], 0);
    size_t tag_at = ML_ND_TAG_AT;
    lean_object *dbuf = lean_ctor_get(nds[0], 0), *ibuf = lean_ctor_get(nds[1], 0), *pbuf = lean_ctor_get(nds[2], 0);
    lean_inc(dbuf);
    lean_inc(ibuf);
    lean_inc(pbuf);
    lean_object *sp = lean_alloc_ctor(ML_BUFFER_SPARSE, 3, 4);
    lean_ctor_set(sp, 0, ml_v_obj(1, dbuf));  /* Option.some */
    lean_ctor_set(sp, 1, ibuf);
    lean_ctor_set(sp, 2, pbuf);
    size_t off = 3 * sizeof(void *);
    lean_ctor_set_uint8(sp, off, 1);  /* CSR */
    lean_ctor_set_uint8(sp, off + 1, 0);
    lean_ctor_set_uint8(sp, off + 2, lean_ctor_get_uint8(nds[1], tag_at));
    lean_ctor_set_uint8(sp, off + 3, lean_ctor_get_uint8(nds[2], tag_at));
    lean_object *ext = lean_alloc_array(2, 2);
    lean_array_set_core(ext, 0, lean_usize_to_nat((size_t)shape[0]));
    lean_array_set_core(ext, 1, lean_usize_to_nat((size_t)shape[1]));
    lean_object *nd = lean_alloc_ctor(0, 2, ML_ND_SCALARS);
    lean_ctor_set(nd, 0, sp);
    lean_ctor_set(nd, 1, ext);
    lean_ctor_set_uint64(nd, ML_ND_UNIT_AT, (uint64_t)(int64_t)-1);
    lean_ctor_set_uint8(nd, tag_at, lean_ctor_get_uint8(nds[0], tag_at));
    for (int k = 0; k < 3; k++) lean_dec(parts[k]);
    return ml_v_obj(V_ARRAY, nd);
}

/* The value of a function's or a rich method's output `name` read from its RESULT: the field itself, or (lane
 * adapters-thin, K3: an output the core cut by its sizes, a list / per-item output) the nested value under that name;
 * none when the RESULT holds neither. `t` is opened at the first output that needs the names (t->names NULL before);
 * the caller closes it. NULL on a refusal (t_err). */
static lean_object *ml_result_output(ml_nest *t, int64_t result, const char *name) {
    int exact = ml_result_has(result, name), nested = ml_result_has(result, "@nesting");
    /* (a cut or listed output is always listed in "@nesting": without it, the field or none, as before) */
    if (!nested && exact) return ml_result_field(result, name);
    if (!exact) {
        /* a sparse output the RESULT keeps only as its dotted parts "<name>.indptr" ... (no field of its own name):
         * the sparse array, as a CSR RESULT is read (was none: "graph.indptr: 0 elements"); one name lookup, only for
         * an output with no field of its own */
        size_t cap = strlen(name) + sizeof ".indptr";
        char stack[256];  /* (the name on the stack when it fits, as before; a heap copy only past it) */
        char *parts = cap <= sizeof stack ? stack : (char *)malloc(cap);
        if (parts == NULL) return (ml_fail("out of memory for an output's field name"), NULL);
        snprintf(parts, cap, "%s.indptr", name);
        int dotted = ml_result_has(result, parts);
        if (parts != stack) free(parts);
        if (dotted) return ml_result_csr(result, name);
    }
    if (t->names == NULL && ml_nest_open(t, result, nested) != 0) return NULL;
    /* the nested value under the name: an output the core cut or listed ("@nesting"), or a mapping output the RESULT
     * keeps only as dotted fields "<name>.<key>" (npde's npde_tests: the grammar's mapping; was none, "no output
     * npde_tests.n") */
    return ml_nest_has(t, name) ? ml_nest_node(t, name) : ml_v_none();
}

/* The RESULT's public fields no name of `names` names, each (name, value) pushed onto `fields` (NULL on a refusal,
 * `fields` released); a field under a named output ("graph.indptr" of "graph", read nested with it) counts as named
 * too: a function's unnamed fields. Once per call. (Deleted, lane w630a 2026-12-23: ml_result_keyed and the `nested`
 * word, the fields-by-key output of genfix4 G4-1 whose one output was read_h5ad's elements; read_h5ad answers a
 * SingleCellData now, task L7.) */
static lean_object *ml_result_unnamed(int64_t result, char *const *names, int64_t n, lean_object *fields) {
    /* (lane fields-form: the public count from the RESULT's one read; each name and field from it too) */
    if (ml_dir_load(result) != 0) {
        lean_dec(fields);
        return NULL;
    }
    int64_t count = t_dir.form[1];
    for (int64_t k = 0; k < count; k++) {  /* small-loop(the RESULT's public fields) */
        /* lane thin9-g3: the one name reader (ml_result_name_dup, THE TEXT BUFFER PROTOCOL; was a second copy here
         * with its own small buffer and retry) */
        char *name = ml_result_name_dup(result, k);
        if (name == NULL) {
            lean_dec(fields);
            return NULL;
        }
        int named = 0;  /* (lane adapters-thin: the core names the public fields only; no '@' or notice filter here) */
        for (int64_t q = 0; q < n && !named; q++) {  /* small-loop(the function's outputs) */
            if (names[q] == NULL) continue;
            size_t len = strlen(names[q]);
            named = !strcmp(names[q], name) || (!strncmp(names[q], name, len) && name[len] == '.');
        }
        lean_object *v = named ? NULL : ml_result_field(result, name);
        lean_object *key = (named || v == NULL) ? NULL : lean_mk_string(name);
        free(name);
        if (named) continue;
        if (v == NULL) {
            lean_dec(fields);
            return NULL;
        }
        fields = lean_array_push(fields, ml_pair(key, v));
    }
    return fields;
}

/* ANY RESULT as a Lean value, by its form (mojolearn_result_form, one call): VALUE the one public field itself (rank 0
 * a number, a rank-0 TEXT a String, NONE none, else an NDArray); STATE / STATES / NAMED_STATES the new states adopted;
 * CSR a sparse NDArray; FIELDS a Value.fields of the public fields, dotted names nested by the grammar. `method`: a
 * method's answer, whose LIST FORM (MOJOLEARN_CALL_FORM_LIST: one "<output>" key holding a list of arrays) answers the
 * list itself. The notices are written to stderr. NULL on a refusal (t_err). */
static lean_object *ml_result_value(int64_t result, int method) {
    ml_notices(NULL, result);
    /* (lane fields-form: the form words with the directory, ONE mojolearn_result_read; every reader below answers from
     * it: no name, has, shape or form-field call) */
    if (ml_dir_load(result) != 0) return NULL;
    const int64_t *fw = t_dir.form;
    int64_t form = fw[0];
    /* (Removed, lane thin2-g3: the Lean-side re-read of a NESTED RESULT answering VALUE (a container attribute of 0 or 1
     * items). The core answers FIELDS for every RESULT carrying "@nesting" (core/result_store.mojo `reindex`: VALUE
     * only for one public field and no nesting; core/member_container_result.mojo lists the root "" for every list /
     * tuple / rows container, 0 and 1 items included), so the FIELDS branch below reads it by the grammar.) */
    if (form == MOJOLEARN_RESULT_FORM_VALUE) {
        if (fw[1] == 0) return ml_v_none();
        char *name = ml_result_name_dup(result, 0);
        if (name == NULL) return NULL;
        lean_object *v = ml_result_field(result, name);
        free(name);
        return v;
    }
    if (form == MOJOLEARN_RESULT_FORM_CSR) return ml_result_csr(result, NULL);
    if (form == MOJOLEARN_RESULT_FORM_SHARED_TABLE) {
        lean_object *fields = ml_empty_array();
        if (fw[1] > 0) {
            lean_object *table = ml_result_field(result, ml_dir_name(0));
            if (table == NULL) return (lean_dec(fields), NULL);
            for (int64_t i = 0; i < fw[1]; i++) {
                const char *name = ml_dir_name(i);
                lean_inc(table);
                fields = lean_array_push(fields, ml_pair(ml_seg_key(name, strlen(name)), table));
            }
            lean_dec(table);
        }
        return ml_v_obj(V_FIELDS, fields);
    }
    if (form == MOJOLEARN_RESULT_FORM_FIELDS) {
        ml_nest t;
        if (ml_nest_open(&t, result, fw[2] != 0) != 0) return NULL;
        lean_object *v = ml_nest_node(&t, "");
        ml_nest_close(&t);
        if (v != NULL && method && lean_obj_tag(v) == V_FIELDS && lean_array_size(lean_ctor_get(v, 0)) == 1) {
            lean_object *one = lean_ctor_get(lean_array_get_core(lean_ctor_get(v, 0), 0), 1);
            if (!lean_is_scalar(one) && lean_obj_tag(one) == V_LIST) {  /* the list form's one "<output>" */
                lean_inc(one);
                lean_dec(v);
                return one;
            }
        }
        return v;
    }
    /* the states' forms: the handle field ("@handles", else the one public field) and the names field ("@names") */
    char *first = ml_result_name_dup(result, 0);
    if (first == NULL) return NULL;
    const char *attribute = first;
    /* (lane fields-form: "@handles" / "@names" are form fields of the one read: their TEXT bytes copied whole, no call,
     * no cap of the adapter's own) */
    static const char *const words[2] = {"@handles", "@names"};
    char held[2][256];  /* (on the stack when they fit, as before; a heap copy only past it) */
    char *into[2] = {NULL, NULL};
    for (int q = 0; q < 2; q++) {  /* small-loop(the two form words) */
        int64_t at = ml_dir_find(result, words[q]), nb = 0;
        const void *stored = at >= 0 ? ml_dir_bytes(at, &nb) : NULL;
        if (stored != NULL && t_dir.words[MOJOLEARN_RESULT_FIELD_WORDS * at + 1] == MOJOLEARN_DTYPE_TEXT && nb > 0) {
            into[q] = (size_t)nb < sizeof held[q] ? held[q] : (char *)malloc((size_t)nb + 1);
            if (into[q] == NULL) {
                if (into[0] != held[0]) free(into[0]);
                free(first);
                return (ml_fail("out of memory for a RESULT's form word"), NULL);
            }
            memcpy(into[q], stored, (size_t)nb);
            into[q][nb] = '\0';
        }
    }
    char *handles = into[0], *names = into[1];
    const char *hf = (handles != NULL && handles[0]) ? handles : attribute;
    lean_object *list = ml_wrap_states(result, hf, form != MOJOLEARN_RESULT_FORM_STATE);
    free(first);
    if (handles != held[0]) free(handles);
    if (form != MOJOLEARN_RESULT_FORM_NAMED_STATES || list == NULL || names == NULL || !names[0]) {
        if (names != held[1]) free(names);
        return list;
    }
    lean_object *labels = ml_result_field(result, names);
    if (names != held[1]) free(names);
    if (labels == NULL) {
        lean_dec(list);
        return NULL;
    }
    lean_object *items = lean_ctor_get(list, 0);
    lean_object *fields = ml_empty_array();
    if (lean_obj_tag(labels) == V_TEXTS && lean_array_size(lean_ctor_get(labels, 0)) == lean_array_size(items)) {
        for (size_t j = 0; j < lean_array_size(items); j++) {
            lean_object *nm = lean_array_get_core(lean_ctor_get(labels, 0), j);
            lean_object *it = lean_array_get_core(items, j);
            lean_inc(nm);
            lean_inc(it);
            fields = lean_array_push(fields, ml_pair(nm, it));
        }
        lean_dec(list);
        lean_dec(labels);
        return ml_v_obj(V_FIELDS, fields);
    }
    lean_dec(fields);
    lean_dec(labels);
    return list;
}

/* ---- the method slots: each generated method's core words, resolved by name ONCE -------------------------------- */

typedef struct ml_slot {
    int resolved;
    int64_t op, fit_output, inputs, output, odtype, role, query, n_outputs;
} ml_slot;

/* THE SLOT TABLES (lane adapters-cost): chunks of ML_SLOT_CHUNK slots, each chunk calloc'd once under g_slot_lock and
 * published by a release store (never moved or freed: the process keeps them), a slot's words written once under the
 * lock and published by its `resolved` flag (release store). A call reads a resolved slot with two acquire loads and
 * no lock. (Was: g_slot_lock taken on every call, and a realloc of the whole table, which for the function table
 * could move a slot another thread was still reading through its pointer.) */
#define ML_SLOT_CHUNK 256u
#define ML_SLOT_CHUNKS 4096u /* 1,048,576 slots: far beyond the generated methods and functions */

static ml_slot *g_slot_chunks[ML_SLOT_CHUNKS];

/* Slot `slot`'s place (NULL: its chunk is not made yet and `make` is 0, the slot is beyond the table, or out of
 * memory). `make` only under g_slot_lock. */
static ml_slot *ml_slot_at(uint32_t slot, int make) {
    uint32_t c = slot / ML_SLOT_CHUNK;
    if (c >= ML_SLOT_CHUNKS) return NULL;
    ml_slot *chunk = __atomic_load_n(&g_slot_chunks[c], __ATOMIC_ACQUIRE);
    if (chunk == NULL && make) {
        chunk = (ml_slot *)calloc(ML_SLOT_CHUNK, sizeof(ml_slot));
        if (chunk == NULL) return NULL;
        __atomic_store_n(&g_slot_chunks[c], chunk, __ATOMIC_RELEASE);
    }
    return chunk == NULL ? NULL : &chunk[slot % ML_SLOT_CHUNK];
}

static const char *ml_resolve_method(const char *cls, const char *method, ml_slot *s) {
    memset(s, 0, sizeof *s);
    int64_t count = 0;
    int64_t rc = ml_estimator_method(cls, method, 0, NULL, 0, &count, &s->op, &s->fit_output, &s->inputs, &s->output,
                                     &s->odtype, &s->role, &s->query);
    if (rc != 0) return ml_core_text("mojolearn_estimator_method", rc);
    s->n_outputs = 1;
    if (ml_estimator_method_output(cls, method, -1, NULL, 0, &s->n_outputs, NULL, NULL) != 0) s->n_outputs = 1;
    s->resolved = 1;
    return NULL;
}

/* The slot's words: from the cache when `slot` is a generated slot, else (the dynamic API) resolved for this call. */
static const char *ml_slot_of(uint32_t slot, const char *cls, const char *method, ml_slot *out) {
    if (slot == ML_NO_SLOT) return ml_resolve_method(cls, method, out);
    ml_slot *s = ml_slot_at(slot, 0);
    if (s != NULL && __atomic_load_n(&s->resolved, __ATOMIC_ACQUIRE)) {
        *out = *s;  /* resolved: written once, never again (no lock) */
        return NULL;
    }
    pthread_mutex_lock(&g_slot_lock);
    s = ml_slot_at(slot, 1);
    const char *why = NULL;
    if (s == NULL) {
        why = ml_fail("method slot %u is beyond the adapter's table, or out of memory", (unsigned)slot);
    } else if (!s->resolved) {
        ml_slot fresh;
        why = ml_resolve_method(cls, method, &fresh);
        if (why == NULL) {
            fresh.resolved = 0;
            *s = fresh;
            __atomic_store_n(&s->resolved, 1, __ATOMIC_RELEASE);  /* published after its words */
        }
    }
    if (why == NULL) *out = *s;
    pthread_mutex_unlock(&g_slot_lock);
    return why;
}

/* ---- the Lean entries ------------------------------------------------------------------------------------------- */

/* Mojolearn.load (generated): the schema hash the generated files were written from, compared with the library's now
 * (loading it first). No `initialize` calls this: Lean runs initializers in its interpreter at build time, where this
 * file is not loaded. Every load also compares the library with this header's hash (ml_load_locked). */
LEAN_EXPORT lean_obj_res ml_lean_expect_schema(uint64_t hash, lean_obj_arg world) {
    (void)world;
    pthread_mutex_lock(&g_load_lock);
    g_expected_hash = (int64_t)hash;
    pthread_mutex_unlock(&g_load_lock);
    ML_ENSURE();
    int64_t lib = ml_core_schema_hash();
    if (lib != (int64_t)hash) {
        return ml_io_error_text(ml_fail("%s was built from estimator schema %lld but the generated Lean files from "
                                        "schema %lld: run python3 tools/ops/gen_adapters.py --lang lean and rebuild",
                                        g_lib_path, (long long)lib, (long long)(int64_t)hash));
    }
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res ml_lean_load(lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    return lean_io_result_mk_ok(lean_mk_string(g_lib_path));
}

/* the input words of X / y / weights for a member call: a strided descriptor (TEXT y: its bytes, dense) */
typedef struct ml_input {
    int given;
    ml_nd a;
    mojolearn_strided s;
    const void *ptr;
    int64_t rows, cols, dtype;
} ml_input;

static void ml_input_set(ml_input *in) {
    if (!in->given) {
        in->ptr = NULL;
        in->rows = in->cols = 0;
        in->dtype = MOJOLEARN_DTYPE_F32;
        return;
    }
    in->rows = in->a.rank ? in->a.ext[0] : 1;
    in->cols = 1;
    for (int k = 1; k < in->a.rank; k++) in->cols *= in->a.ext[k];
    if (in->a.table) {
        /* lane forms-c: THE TABLE X (rows / cols its shape); `ml_input_table` lays it out into the call's scratch */
        in->ptr = NULL;
        in->dtype = MOJOLEARN_X_TABLE;
        return;
    }
    if (in->a.dlpack) {
        /* lane w687 (L4; ABI 17): a DLPack X as itself (the direct form; rows / cols are not read for it) */
        in->ptr = in->a.data;
        in->rows = 1;
        in->cols = 1;
        in->dtype = in->a.dlpack_word;
        return;
    }
    if (in->a.sparse) {
        /* a sparse X: its descriptor where the dense pointer goes (ABI 10); rows / cols the logical shape */
        in->ptr = &in->a.sp;
        in->dtype = MOJOLEARN_LAYOUT_SPARSE;
        return;
    }
    ml_strided_of(&in->a, &in->s);
    in->ptr = &in->s;
    in->dtype = in->a.dtype | MOJOLEARN_LAYOUT_STRIDED;
}

/* lane behind-c-b (E2): THE FORM OF THE COMING CALL (mojolearn_member_call_form), asked with the call's OWN op, flags,
 * X, y and keyword count (x / y as `ml_input_set` described them: a dense one as its strided descriptor of any rank, a
 * sparse, Table or TEXT one as it goes): form[0 .. 7] the member's rows, cols, dtype, rank, extents and call form (a call
 * given keywords that size its answer is formed MOJOLEARN_CALL_FORM_RESULT by the core), form[8 .. 16] the answer's
 * rank and extents in X's terms (for an X that is no strided descriptor, words 3 .. 6: the core's). A fit output's ask is
 * op FIT with the output in the flags' query field. Once per call. (Deleted: `ml_size`, its choice between
 * mojolearn_member_output_form and _output_form_x by X's layout, the X-terms words it copied, the y word with
 * MOJOLEARN_LAYOUT_Y_MATRIX and the targets this file computed, MOJOLEARN_SIZE_FIT_OUTPUT; earlier `ml_x_features` and
 * the MOJOLEARN_X_STEPS word.) */
static int64_t ml_call_form(const ml_est *e, int64_t op, int64_t flags, const ml_input *x, const ml_input *y,
                            int64_t n_kw, int64_t *form) {
    return ml_member_call_form(e->family, e->state, op, flags, x->ptr, x->rows, x->cols, x->dtype, y->ptr, y->rows,
                               y->cols, y->dtype, n_kw, form);
}

/* AUDIT predict-cache, THE RULE: an estimator's OWN call that may change its state (a fit, a partial step, any other op,
 * any call with a query word, set_params, set_attribute) drops its kept forms (`ml_forget_forms`, under its lock: the
 * per-estimator count, kept as the forms themselves); this process-wide count, which every kept form must also match,
 * is bumped only by a function call (which may fit the estimators it is given). Nothing else reaches a state through
 * another estimator: a meta-estimator CLONES the nested estimators it is given when it is made (capi/mojolearn_core.h
 * MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new states. Read and bumped atomically: tasks
 * call from several threads. (Was bumped by every fit of any estimator.) */
static uint64_t g_form_gen = 0;
static void ml_state_may_change(void) { (void)__atomic_add_fetch(&g_form_gen, 1, __ATOMIC_ACQ_REL); }
static void ml_forget_forms(ml_est *e) {
    e->n_forms = 0;
    e->next_form = 0;
}

/* A PLAIN call (lane predict-cache): an op that changes no state (predict, predict_proba, decision, score, transform,
 * inverse_transform, predict_std, score_samples, names) with no query word. Every method that changes its state outside
 * a fit carries a query word (a decode session's step / decode / forward / sync_state / close, a layer verb:
 * core/schema/*.json), so a plain call never changes its own form. Two compares. */
static int ml_plain_call(int64_t op, int64_t flags) {
    if ((flags & (int64_t)MOJOLEARN_QUERY_MASK) != 0) return 0;
    return ml_op_keeps_state(op); /* (the manifest's ops_keep_state, generated; was a list of compares here) */
}

/* THE FORM OF A CALL, KEPT OR ASKED (lane predict-cache): a plain call's form (no y, X its strided descriptor
 * `ml_input_set` made) from the estimator's kept forms while g_form_gen is the one it was asked at (*kept 1: the call then
 * passes MOJOLEARN_CALL_CHECK_DST, so the core sizes the answer inside the one call and refuses a dst of other extents
 * before anything is written, src/capi/mojolearn_core_capi.mojo `_dst_extents_refuse`); else asked (`ml_call_form`, its
 * answer returned) and kept when keyed (*kept 0). A steady predict is ONE C call (was two). Under the estimator's lock. */
/* Compare the admitted shape in place. Only a cache miss copies extents into a slot. */
static int64_t ml_formed(ml_est *e, int64_t op, int64_t flags, const ml_input *x, const ml_input *y, int64_t n_kw,
                         int64_t *form, int *kept) {
    int keyed = n_kw == 0 && ml_plain_call(op, flags) && x->given && !y->given && x->ptr == (const void *)&x->s &&
                (x->dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;
    const mojolearn_strided *x_desc = keyed ? &x->s : NULL;
    keyed = keyed && x_desc->rank >= 0 && x_desc->rank <= 8;
    int slot = -1;
    size_t bytes = keyed ? (size_t)x_desc->rank * sizeof(int64_t) : 0;
    uint64_t gen = __atomic_load_n(&g_form_gen, __ATOMIC_ACQUIRE);
    *kept = 0;
    if (keyed) {
        for (int i = 0; i < e->n_forms; i++) {
            ml_kept_form *f = &e->forms[i];
            if (f->op != op || f->flags != flags || f->rank != x_desc->rank ||
                memcmp(f->extents, &x_desc->extent0, bytes) != 0) continue;
            if (f->gen == gen) {
                memcpy(form, f->form, sizeof f->form);
                *kept = 1;
                return 0;
            }
            slot = i;
            break;
        }
    }
    int64_t ask = keyed ? flags | MOJOLEARN_CALL_KEEP_FORM : flags;
    int64_t rc = ml_call_form(e, op, ask, x, y, n_kw, form);
    if (rc != 0) return rc;
    if (keyed && form[16] < 0) {
        if (slot < 0 && e->n_forms < ML_FORM_SLOTS) slot = e->n_forms++;
        if (slot < 0) {
            slot = e->next_form;
            e->next_form = (e->next_form + 1) % ML_FORM_SLOTS;
        }
        ml_kept_form *f = &e->forms[slot];
        f->op = op;
        f->flags = flags;
        f->rank = x_desc->rank;
        memcpy(f->extents, &x_desc->extent0, bytes);
        f->gen = gen;
        memcpy(f->form, form, sizeof f->form);
    }
    return 0;
}

/* THE ONE MEMBER CALL (lane adopt-jl-lean; audit of behind-c-b (6): the Lean C file made its
 * mojolearn_member_call_named in five places, each with the refusal and notice test): x / y / w as `ml_input_set`
 * described them (`zero_absent`: an absent one's dtype word 0, as the rich form sends it), the named values `pk`, the
 * array block (`na` entries), the dst block (`nd` outputs), `flags`, `value` (a SCORE's number) and `result` (a RESULT
 * asked). Its warnings are written once when the call left some, or (`notices`) when the kind's mask says a fit leaves
 * them. NULL, or the refusal text. One call; nothing allocated. */
static const char *ml_member_call(ml_est *e, int64_t op, const ml_input *x, const ml_input *y, const ml_input *w,
                                  int zero_absent, const ml_pack *pk, int64_t na, const char *const *akeys,
                                  const void *const *adata, const int64_t *aranks, const int64_t *const *ashapes,
                                  const int64_t *adtypes, int64_t nd, void *const *dsts, const int64_t *dranks,
                                  const int64_t *const *dshapes, const int64_t *ddtypes, int64_t flags, double *value,
                                  int64_t *result, int notices) {
    int64_t rc = ml_member_call_named(e->family, e->state, op, x->ptr, x->rows, x->cols,
                                      zero_absent && !x->given ? 0 : x->dtype, y->ptr, y->rows, y->cols,
                                      zero_absent && !y->given ? 0 : y->dtype, w->ptr, w->rows,
                                      zero_absent && !w->given ? 0 : w->dtype, pk->n, pk->keys, pk->kinds, pk->numbers,
                                      pk->integers, pk->texts, pk->tuples, pk->handles, na, na ? akeys : NULL,
                                      na ? adata : NULL, na ? aranks : NULL, na ? ashapes : NULL, na ? adtypes : NULL,
                                      nd, nd ? dsts : NULL, nd ? dranks : NULL, nd ? dshapes : NULL,
                                      nd ? ddtypes : NULL, flags, value, result);
    /* lane predict-cache: a call that may change a state marks the kept forms stale (two compares for a plain one) */
    if (!ml_plain_call(op, flags)) ml_forget_forms(e);  /* (audit predict-cache: its own, not every estimator's) */
    if (rc != 0 && rc != MOJOLEARN_NOTICED) {
        const char *why = ml_core_text("mojolearn_member_call_named", rc);  /* (the refusal first: it is in t_err) */
        int64_t mask = 0;
        /* a refused fit's warnings: its members' before the refusal (the state's mask says it holds some) */
        if ((op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) && (e->mask & MOJOLEARN_CAN_NOTICES) != 0 &&
            ml_member_capabilities(e->family, e->state, &mask, NULL, NULL) == 0 &&
            (mask & MOJOLEARN_CALL_NOTICES) != 0) ml_notices(e, 0);
        return why;
    }
    if (rc == MOJOLEARN_NOTICED || notices) ml_notices(e, 0);
    return NULL;
}

/* audit adopt-jl-lean (core-forms B2): a fit's RESULT OBJECT (Python's DecomposeResult of STL.fit) as a Value.fields:
 * its fields by Python name, read by the one nested reader, and "@result_class" (the Python class, a Value.text; the
 * core keeps it beside the public fields). The RESULT stays the caller's to free. NULL on a refusal (t_err). Once per
 * such fit. */
static lean_object *ml_result_object(int64_t result) {
    lean_object *v = ml_result_value(result, 0);
    if (v == NULL || lean_is_scalar(v) || lean_obj_tag(v) != V_FIELDS || !ml_result_has(result, "@result_class")) {
        return v;
    }
    lean_object *cls = ml_result_field(result, "@result_class");
    if (cls == NULL) return (lean_dec(v), NULL);
    lean_object *fields = lean_ctor_get(v, 0);
    lean_inc(fields);
    lean_dec(v);
    fields = lean_array_push(fields, ml_pair(lean_mk_string("@result_class"), cls));
    return ml_v_obj(V_FIELDS, fields);
}

/* A flat public vector can span several native columns (one code per time step).
 * Keep the public NDArray's shape and pass the dimensions the member writes. */
static inline int64_t ml_dst_shape(const int64_t *form, int64_t shape[3]) {
    int64_t rank = form[3];
    if (rank == 1 && form[1] > 1) {
        shape[0] = form[0];
        shape[1] = form[1];
        return 2;
    }
    shape[0] = rank < 1 ? form[0] : form[4];
    shape[1] = form[5];
    shape[2] = form[6];
    return rank < 1 ? 1 : rank;
}

/* lane thin5-g3: an answer of rank 0 in X's terms (one value of a vector X, form[8] 0) is the Lean scalar of its one
 * element; any other answer the NDArray as allocated (consumed either way). */
static lean_object *ml_x_answer(lean_object *nd, int64_t rank, int64_t code, const void *dst) {
    if (rank != 0) return ml_v_obj(V_ARRAY, nd);
    lean_object *v = ml_rank0_value(code, dst);
    lean_dec(nd);
    return v;
}

/* lane forms-c: X given as a Table (`ml_opt_nd_x`): laid out once into the call's scratch (`ml_table_build`), passed
 * where x goes with MOJOLEARN_X_TABLE. One test for every other X. NULL, or the refusal text. */
static const char *ml_input_table(ml_input *in, ml_scratch *sc) {
    if (!in->given || !in->a.table) return NULL;
    mojolearn_table *tb = NULL;
    const char *why = ml_table_build(&in->a, sc, &tb);
    if (why) return why;
    in->ptr = tb;
    return NULL;
}

/* audit w481a: the RESULT of a method that keeps a sparse X's form (its fields data / indices / indptr / shape, the core
 * answering the structure too) as the CSR NDArray (`ml_result_csr`, the reader of every CSR answer), its warnings raised
 * first as `ml_result_value` raises them; none: Value.none. NULL with t_err on a failed read. */
static lean_object *ml_sparse_answer(int64_t result) {
    if (result == 0) return ml_v_none();
    ml_notices(NULL, result);
    if (ml_dir_load(result) != 0) return NULL;
    return ml_result_csr(result, NULL);
}

/* A sparse X of a member call asks MOJOLEARN_SPARSE_DENSIFY (ABI 14; the descriptor's last word 0: the core's limit):
 * the core makes it dense for a method whose X is dense only and ignores the request where the method reads the
 * descriptor (core/member_csr_input.mojo), as R's opt-in does. (Deleted, lane del-g3, core12 last-g3 2: this file's
 * refusal of a sparse y / sample_weight, the core's `_sparse_yw` refuses it in the same words, and its test of the
 * method's inputs mask for MOJOLEARN_INPUT_SPARSE.) */
static void ml_x_densify(ml_input *x) {
    if (x->given && x->a.sparse) {
        x->a.sp.flags |= MOJOLEARN_SPARSE_DENSIFY;
        x->a.sp.reserved = 0;
    }
    /* (Deleted, lane thin8-g3 (capi-root2 / thin7-core X4): this file's reshape of a CNN's rank-4 X (MOJOLEARN_INPUT_X4)
     * into its n x (c * h * w) matrix. Every rank-4 X goes as its rank-4 strided descriptor; the core admits it for a
     * METHOD_X_IMAGES method as n rows of c * h * w C-order columns (capi `_strided_in`) and sizes it the same way
     * (mojolearn_member_call_form), and refuses it in its words for any other method.) */
}

/* ONE METHOD CALL of a generated slot (or, slot ML_NO_SLOT, the dynamic Estimator.call): x / y / w as given (none:
 * not sent), the method's keywords by name. Answers Value.none for a fit, the output (an NDArray the core wrote in
 * place, a scalar, texts, ...) or Value.fields of several outputs. `ncls` (lane thin8-g3, mrun-g3's skip): a fit's
 * y given as class CODES 0 .. ncls-1 with their count, sent as call_named's reserved "__classes__" keyword
 * (capi/mojolearn_core.h: "class codes with their count stay valid"); 0, every generated call: y as the caller holds
 * it, routed by the core. */
LEAN_EXPORT lean_obj_res ml_lean_call(b_lean_obj_arg est, uint32_t slot, b_lean_obj_arg method, b_lean_obj_arg xo,
                                      b_lean_obj_arg yo, b_lean_obj_arg wo, b_lean_obj_arg kw, uint32_t ncls,
                                      lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    const char *mname = lean_string_cstr(method);
    ml_scratch sc = {0};
    ml_input x = {0}, y = {0}, w = {0};
    ml_pack pk;
    ml_slot s;
    const char *why = NULL;
    lean_object *answer = NULL;
    int64_t result = 0;
    int entered = 0;
    /* THE LIST FORM IN PLACE (lane thin3-g3): output j's NDArray (in the scratch: freed with it; each held once) */
    int64_t nl = 0;
    lean_object **lnds = NULL;
    /* audit w481a: a method that keeps a sparse X's form (the slot's ML_SLOT_SPARSE_SAME bit, from the schema) */
    int sparse_same = slot != ML_NO_SLOT && (slot & ML_SLOT_SPARSE_SAME) != 0;
    if (sparse_same) slot &= ~ML_SLOT_SPARSE_SAME;
    if ((x.given = ml_opt_nd_x(xo, &x.a)) < 0 || (y.given = ml_opt_nd(yo, &y.a, "y")) < 0 ||
        (w.given = ml_opt_nd(wo, &w.a, "sample_weight")) < 0) {
        why = t_err;
        goto done;
    }
    ml_input_set(&x);
    ml_input_set(&y);
    ml_input_set(&w);
    if ((why = ml_input_table(&x, &sc)) != NULL) goto done;  /* lane forms-c: THE TABLE X */
    if ((why = ml_pack_values(&pk, kw, 0, 0, NULL, NULL, &sc)) != NULL) goto done;
    if ((why = ml_slot_of(slot, e->cls, mname, &s)) != NULL) goto done;
    /* audit w481a: a sparse X of such a method is answered sparse, as every other adapter answers it: the call (a fit's
       fit output included) asks no dst and a RESULT, read as the CSR NDArray (`ml_sparse_answer`). Was: DENSIFY asked,
       which the core ignores for a method that reads the descriptor, then a dense dst, which it refuses for an output
       that keeps X's structure (core/sparse_admit.mojo `sparse_same_open`). One test per call */
    int sparse_x = sparse_same && x.given && x.a.sparse;
    if (!sparse_x) ml_x_densify(&x);
    ml_enter(e);
    entered = 1;
    /* (lane adapters-thin, row 22: a rank-3 X is its one rank-3 strided descriptor to the fit, the call and (lane
       behind-c-b, E2) the form ask (`ml_call_form`), so the core reads a steps X's t itself) */
    int64_t rc;
    if (s.op == MOJOLEARN_OP_FIT || s.op == MOJOLEARN_OP_PARTIAL_FIT) {
        /* lane behind-c-b (E1): EVERY fit and partial step is ONE mojolearn_member_call_named: op FIT / PARTIAL_FIT, the
           fit output (0: none) in the flags' query field, y as given, a class count as the reserved "__classes__"
           keyword. (Deleted: the mojolearn_member_fit call and its `classes` word, the choice of entry by the
           keywords' handles.) */
        int partial = s.op == MOJOLEARN_OP_PARTIAL_FIT;
        int several = s.n_outputs > 1 || s.output == MOJOLEARN_OUTPUT_RESULT;
        int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
        int to_result = 0;
        /* (lane forms-c: the whole fit asks for its warnings too, MOJOLEARN_CALL_NOTICES: a column y's
           DataConversionWarning is answered through that channel) */
        int64_t fflags = (partial ? 0 : s.fit_output) | MOJOLEARN_CALL_NOTICES;
        /* (lane del-g3, core12 last-g3 4: class codes with their count go as call_named's reserved "__classes__") */
        if (ncls > 0 && y.given && (why = ml_pack_classes(&pk, (int64_t)ncls, &sc)) != NULL) goto done;
        if (!partial && s.fit_output != 0) {
            if (several || sparse_x) {
                to_result = 1;
            } else {
                rc = ml_call_form(e, s.op, fflags, &x, &y, pk.n, form);
                if (rc != 0) {
                    why = ml_core_text("mojolearn_member_call_form", rc);
                    goto done;
                }
                /* RESULT, or (lane adapters-thin, K2) THE LIST FORM: the RESULT call, read by the nested reader */
                to_result = form[7] == MOJOLEARN_CALL_FORM_RESULT || form[7] == MOJOLEARN_CALL_FORM_LIST;
            }
        }
        if (to_result) {
            /* a fit whose output only a RESULT holds (the header: call_named op FIT, the query field its fit_output) */
            why = ml_member_call(e, MOJOLEARN_OP_FIT, &x, &y, &w, 0, &pk, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL,
                                 NULL, NULL, NULL, fflags, NULL, &result, (e->mask & MOJOLEARN_CAN_NOTICES) != 0);
            if (why != NULL) goto done;
            answer = sparse_x ? ml_sparse_answer(result) : result ? ml_result_value(result, 1) : ml_v_none();
            if (answer == NULL) why = t_err;
        } else {
            void *dst = NULL;
            int64_t dbytes = 0;
            lean_object *nd = NULL;
            if (!partial && s.fit_output != 0) {
                /* (lane thin5-g3: the NDArray in X's terms, form[8 .. 16]; the member writes form[0] x form[1], the
                   same C-order bytes) */
                nd = ml_nd_alloc(form[2], (int)form[8], form + 9, &dst, &dbytes);
                if (nd == NULL) {
                    why = t_err;
                    goto done;
                }
            }
            /* the fit and its output's dst (the dst words the member's rank and extents, as a call's below) */
            int64_t fshape[3], fdtype = form[2];
            int64_t frank = ml_dst_shape(form, fshape);
            void *fdsts[1] = {dst};
            const int64_t *fshapes[1] = {fshape};
            /* audit adopt-jl-lean (core-forms B2): a whole fit with no output is asked WITH a result, so a fit whose
               schema states Python's result object (STL.fit's DecomposeResult) answers it (one field per attribute and
               "@result_class"); every other such fit leaves *result 0 (the core's one method scan, once per fit; no
               C call added). Was: no result asked, the result object unreachable from a Lean fit */
            int ask_object = !partial && nd == NULL;
            why = ml_member_call(e, s.op, &x, &y, &w, 0, &pk, 0, NULL, NULL, NULL, NULL, NULL, nd ? 1 : 0, fdsts,
                                 &frank, fshapes, &fdtype, fflags, NULL, ask_object ? &result : NULL,
                                 !partial && (e->mask & MOJOLEARN_CAN_NOTICES) != 0);
            if (why != NULL) {
                if (nd) lean_dec(nd);
                goto done;
            }
            if (result != 0) {
                answer = ml_result_object(result);
                if (answer == NULL) why = t_err;
                goto done;
            }
            answer = nd ? ml_x_answer(nd, form[8], form[2], dst) : ml_v_none();
            if (answer == NULL) why = ml_fail("%s: a one-value answer of dtype %lld", mname, (long long)form[2]);
        }
        goto done;
    }
    /* a call: the query field, the per-call notice channel */
    int64_t flags = (s.query >= 0 ? s.query + 1 : 0) | MOJOLEARN_CALL_NOTICES;
    if (s.op == MOJOLEARN_OP_NAMES) flags = 0;
    double value = NAN;
    int scalar = s.output == MOJOLEARN_OUTPUT_SCALAR;
    /* (lane w620c) a call of another operation that answers the model (Python's `return self`: TfidfTransformer.fit,
       a Sequential builder method) is the RESULT call too: no dst is sized for it, the wrapper returns nothing (was:
       left out of the Lean adapter, the template's "returns the model from an operation that is not a fit"). One
       compare per call, at its admission */
    int to_result0 = s.op == MOJOLEARN_OP_NAMES || s.output == MOJOLEARN_OUTPUT_RESULT || s.n_outputs > 1 || !x.given
                     || sparse_x || s.output == MOJOLEARN_OUTPUT_SELF;
    int to_result = to_result0;
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
    int kept = 0;  /* lane predict-cache: the form kept on the estimator (`ml_formed`), its call made with CHECK_DST */
  formed:
    to_result = to_result0;
    if (!scalar && !to_result) {
        rc = ml_formed(e, s.op, flags, &x, &y, pk.n, form, &kept);
        if (rc != 0) {
            why = ml_core_text("mojolearn_member_call_form", rc);
            goto done;
        }
        /* RESULT, or (K2) THE LIST FORM (an answer this call's keywords size is answered RESULT by the core: lane
           behind-c-b, E2; the KEYWORDS test of form[7] here deleted) */
        to_result = form[7] == MOJOLEARN_CALL_FORM_RESULT || form[7] == MOJOLEARN_CALL_FORM_LIST;
        if (to_result) kept = 0;  /* (a RESULT or LIST call is sized by the core: nothing to check) */
    }
    void *dst = NULL;
    int64_t dbytes = 0, drank = 0, dshape[3] = {0}, ddtype = 0;
    lean_object *nd = NULL;
    if (!scalar && !to_result) {
        drank = ml_dst_shape(form, dshape);
        ddtype = form[2];
        /* (lane thin5-g3: the NDArray in X's terms, form[8 .. 16]; the call's dst words stay the member's rank and
           extents, the same C-order bytes) */
        nd = ml_nd_alloc(ddtype, (int)form[8], form + 9, &dst, &dbytes);
        if (nd == NULL) {
            why = t_err;
            goto done;
        }
    }
    void *dsts[1] = {dst};
    const int64_t *dshapes[1] = {dshape};
    void **ldsts = NULL;
    int64_t *lranks = NULL, *ldtypes = NULL, *lshape_w = NULL;
    const int64_t **lshapes = NULL;
    if (!scalar && to_result && form[7] == MOJOLEARN_CALL_FORM_LIST) {
        /* THE LIST FORM IN PLACE (lane thin3-g3; thin2-core item 3, capi/mojolearn_core.h): output j is written by the
         * core straight into its own NDArray of rows x counts[j] (one copy of the answer; the RESULT form wrote it into
         * the RESULT's fields and this file copied each again). Two sizing asks, once per call of such a fit. Every
         * count takes this one path: the core takes one dst per output for any count (the RESULT detour past 64
         * outputs, which only this adapter took while the others refused, is deleted). */
        int64_t lflags = flags & ~MOJOLEARN_CALL_NOTICES, t = 0, t2 = 0;
        rc = ml_member_list_counts(e->family, e->state, s.op, lflags, NULL, 0, &t);
        if (rc != 0) {
            why = ml_core_text("mojolearn_member_list_counts", rc);
            goto done;
        }
        if (t > 0) {
            int64_t *counts = (int64_t *)ml_salloc(&sc, (size_t)t * sizeof(int64_t));
            ldsts = (void **)ml_salloc(&sc, (size_t)t * sizeof(void *));
            lranks = (int64_t *)ml_salloc(&sc, (size_t)t * sizeof(int64_t));
            ldtypes = (int64_t *)ml_salloc(&sc, (size_t)t * sizeof(int64_t));
            lshape_w = (int64_t *)ml_salloc(&sc, (size_t)t * 2 * sizeof(int64_t));
            lshapes = (const int64_t **)ml_salloc(&sc, (size_t)t * sizeof(int64_t *));
            lnds = (lean_object **)ml_salloc(&sc, (size_t)t * sizeof(lean_object *));
            if (!counts || !ldsts || !lranks || !ldtypes || !lshape_w || !lshapes || !lnds) {
                why = ml_fail("out of memory");
                goto done;
            }
            rc = ml_member_list_counts(e->family, e->state, s.op, lflags, counts, t, &t2);
            if (rc != 0) {
                why = ml_core_text("mojolearn_member_list_counts", rc);
                goto done;
            }
            if (t2 != t) {
                why = ml_fail("%s: the core answered %lld outputs, then %lld", mname, (long long)t, (long long)t2);
                goto done;
            }
            for (int64_t j = 0; j < t; j++) {  /* small-loop(the fit's outputs: one NDArray each) */
                lshape_w[2 * j] = form[0];
                lshape_w[2 * j + 1] = counts[j];
                lshapes[j] = lshape_w + 2 * j;
                lranks[j] = 2;
                ldtypes[j] = form[2];
                int64_t lbytes = 0;
                lnds[j] = ml_nd_alloc(form[2], 2, lshape_w + 2 * j, &ldsts[j], &lbytes);
                if (lnds[j] == NULL) {
                    why = t_err;
                    goto done;
                }
                nl = j + 1;
            }
        }
    }
    /* (lane adopt-jl-lean: THE LIST FORM's outputs or the one dst, through the one member call) */
    why = nl > 0 ? ml_member_call(e, s.op, &x, &y, &w, 0, &pk, 0, NULL, NULL, NULL, NULL, NULL, nl, ldsts, lranks,
                                  lshapes, ldtypes, flags, NULL, NULL, 0)
                 : ml_member_call(e, s.op, &x, &y, &w, 0, &pk, 0, NULL, NULL, NULL, NULL, NULL, nd ? 1 : 0, dsts,
                                  &drank, dshapes, &ddtype, kept ? flags | -form[16] : flags,
                                  scalar ? &value : NULL, (scalar || to_result) ? &result : NULL, 0);
    if (why != NULL && kept && strstr(why, "the cached output form changed") != NULL) {
        /* lane predict-cache: a kept form's call refused: the estimator's kept forms are dropped and the form asked
           again (its refusal answered, as the uncached call's), then the call made again (its refusal answered) */
        if (nd) lean_dec(nd);
        if (result != 0) (void)ml_result_free(result);
        result = 0;
        e->n_forms = 0;
        e->next_form = 0;
        why = NULL;
        goto formed;
    }
    if (why != NULL) {
        if (nd) lean_dec(nd);
        goto done;
    }
    if (nl > 0) {
        lean_object *list = ml_empty_array();
        for (int64_t j = 0; j < nl; j++) {  /* small-loop(the fit's outputs) */
            list = lean_array_push(list, ml_v_obj(V_ARRAY, lnds[j]));
            lnds[j] = NULL;  /* (owned by the answer now) */
        }
        nl = 0;
        answer = ml_v_obj(V_LIST, list);
    } else if (nd) {
        answer = ml_x_answer(nd, form[8], ddtype, dst);
        if (answer == NULL) why = ml_fail("%s: a one-value answer of dtype %lld", mname, (long long)ddtype);
    } else if (sparse_x) {
        answer = ml_sparse_answer(result);  /* audit w481a: X's sparse form */
        if (answer == NULL) why = t_err;
    } else if (result != 0) {
        answer = ml_result_value(result, 1);
        if (answer == NULL) why = t_err;
    } else {
        answer = scalar ? ml_v_float(value) : ml_v_none();
    }
done:
    for (int64_t j = 0; lnds != NULL && j < nl; j++) {  /* (a list-form call that refused: its NDArrays, once each) */
        if (lnds[j] != NULL) lean_dec(lnds[j]);
    }
    ml_result_release(result);
    if (entered) ml_leave(e);
    ml_sfree(&sc);
    if (why != NULL) {
        if (answer) lean_dec(answer);
        return ml_io_error_text(why);
    }
    return lean_io_result_mk_ok(answer);
}

/* ---- THE RICH CALL (lane lean4b; the neural surface's typed admissions, C54 / C55 / C59) ------------------------ */

/* the output kinds of a rich call, as the generated wrappers number them (lean_template.py RICH_KIND_CODES): the word
 * of an output is kind | (conditional << 4) */
enum { RK_DATA = 0, RK_TENSOR, RK_TENSORS, RK_STATE, RK_INT, RK_SCALAR, RK_SELF, RK_NONE };

/* (Deleted, lane thin4-g3: ml_text_form, the join of a utf8 / json output the core answered as TEXT of several values
 * into one Lean String, and the text-form bits of the kind word. The core answers such an output as ONE rank-0 TEXT
 * value (thin3-core NEEDS 2: core/member_result.mojo `member_result_text_join`, member_host_door `_method_text_forms`),
 * read as `Value.text` as any TEXT field.) */

/* ONE RICH CALL of a generated slot: X (xform 0: as any method's, bytes and token ids included; 3: RAGGED, the items
 * `xitems` as the array block's entries named "X", the core joins them), y,
 * sample_weight, the keywords by name, the ARRAY BLOCK (key, NDArray) in the declared order (the
 * generated wrapper puts the model's kept arrays where a "held" array is declared), and the outputs `outs` (name, kind
 * word): a dst of one int64 for a tensor / int, of two (family, handle) for a state, a RESULT field for data /
 * tensors, `*value` for a scalar. One output answers itself; several a Value.fields; none the model ("self") or
 * none. */
LEAN_EXPORT lean_obj_res ml_lean_call_rich(b_lean_obj_arg est, uint32_t slot, b_lean_obj_arg method, b_lean_obj_arg xo,
                                           b_lean_obj_arg yo, b_lean_obj_arg wo, uint8_t xform, b_lean_obj_arg xitems,
                                           b_lean_obj_arg kw, b_lean_obj_arg block, b_lean_obj_arg outs,
                                           lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    const char *mname = lean_string_cstr(method);
    ml_scratch sc = {0};
    ml_block blk;
    ml_input x = {0}, y = {0}, w = {0};
    ml_pack pk;
    ml_slot s;
    const char *why = NULL;
    lean_object *answer = NULL;
    int64_t result = 0;
    int entered = 0;
    ml_nest nest;  /* (lane adapters-thin: a nested data output's names, opened at its first read) */
    memset(&nest, 0, sizeof nest);
    memset(&blk, 0, sizeof blk);
    if ((y.given = ml_opt_nd(yo, &y.a, "y")) < 0 || (w.given = ml_opt_nd(wo, &w.a, "sample_weight")) < 0) {
        why = t_err;
        goto done;
    }
    ml_input_set(&y);
    ml_input_set(&w);
    if (xform == 0) {
        if ((x.given = ml_opt_nd_x(xo, &x.a)) < 0) {
            why = t_err;
            goto done;
        }
        ml_input_set(&x);
        if ((why = ml_input_table(&x, &sc)) != NULL) goto done;  /* lane forms-c: THE TABLE X */
    }
    /* (Deleted, lane del-g3, core12 last-g3 3: xform 1 / 2, this file's dtype check of a bytes / token-ids X and its
     * 1 x n layout. Such an X goes as any method's, its strided descriptor; the core reads a rank-1 U8 / I64 X of an
     * "x_dtype" method as one row (x_vector) and refuses another dtype in its words: tokenizer_member.mojo, and
     * member_call_ids_x for ids.) */
    /* xform 3, RAGGED (lane thin4-g3; thin3-core row 31, capi/mojolearn_core.h THE RAGGED X): each item of `xitems`
     * goes as it is, one entry of the array block named "X", no X and no y; the core checks each item's dtype and
     * rank in its words and joins them once (core/member_call_forms.mojo `member_call_ragged`). (Deleted: this file's
     * dtype check per item, its packing copy of the items back to back and the lengths it sent as y.) */
    for (size_t j = 0; xform == 3 && j < lean_array_size(xitems); j++) {  /* driver-loop: over X's items (no copy) */
        if ((why = ml_block_push(&blk, &sc, "X", lean_array_get_core(xitems, j))) != NULL) goto done;
    }
    /* (lane w897) an array inside a nested value goes in the block when the call gives no array of its own: a session's
     * call of a function, its arguments one nested value each */
    if ((why = ml_pack_values(&pk, kw, 0, ML_METHOD_CALL, lean_array_size(block) == 0 && blk.n == 0 ? &blk : NULL, NULL,
                              &sc)) != NULL) {
        goto done;
    }
    if ((why = ml_block_pairs(&blk, &sc, block)) != NULL) goto done;
    ml_block_seal(&blk);
    if ((why = ml_slot_of(slot, e->cls, mname, &s)) != NULL) goto done;
    ml_x_densify(&x);  /* (x not given for a ragged X: no-op) */
    size_t no = lean_array_size(outs);
    int64_t *words = (int64_t *)ml_salloc(&sc, (no ? no : 1) * 2 * sizeof(int64_t));
    void **dsts = (void **)ml_salloc(&sc, (no ? no : 1) * sizeof(void *));
    int64_t *dranks = (int64_t *)ml_salloc(&sc, (no ? no : 1) * sizeof(int64_t));
    int64_t *ddtypes = (int64_t *)ml_salloc(&sc, (no ? no : 1) * sizeof(int64_t));
    const int64_t **dshapes = (const int64_t **)ml_salloc(&sc, (no ? no : 1) * sizeof(int64_t *));
    if (!words || !dsts || !dranks || !ddtypes || !dshapes) {
        why = ml_fail("out of memory");
        goto done;
    }
    static const int64_t two[1] = {2};
    /* (lane mrun-g3: no outputs named, `no` 0, asks the RESULT too: the dynamic call below answers it whole) */
    int any_dst = 0, want = s.op == MOJOLEARN_OP_FIT || no == 0;
    for (size_t k = 0; k < no; k++) {
        size_t word = lean_unbox(lean_ctor_get(lean_array_get_core(outs, k), 1));
        int kind = (int)(word & 15);
        ddtypes[k] = MOJOLEARN_DTYPE_I64;
        if (kind == RK_TENSOR || kind == RK_INT || kind == RK_STATE) {
            dsts[k] = words + 2 * k;
            dranks[k] = kind == RK_STATE ? 1 : 0;
            dshapes[k] = kind == RK_STATE ? two : NULL;
            any_dst = 1;
        }
        if (kind == RK_DATA || kind == RK_TENSORS) want = 1;
        /* (an output that exists for some calls only, + 16: the RESULT is asked so the core's "@present" can say whether
         * this call has it) */
        if ((word >> 4) & 1) want = 1;
    }
    /* (lane adapters-thin, row 22: a rank-3 X is its rank-3 strided descriptor; no MOJOLEARN_X_STEPS word) */
    int64_t flags = (s.op == MOJOLEARN_OP_FIT ? s.fit_output : (s.query >= 0 ? s.query + 1 : 0)) |
                    MOJOLEARN_CALL_NOTICES;
    double value = NAN;
    int64_t na = (int64_t)blk.n;
    ml_enter(e);
    entered = 1;
    /* (lane adopt-jl-lean: through the one member call; an absent input's dtype word 0, as this form sent it) */
    why = ml_member_call(e, s.op, &x, &y, &w, 1, &pk, na, blk.keys, blk.ptrs, blk.ranks, blk.shapes, blk.dtypes,
                         any_dst ? (int64_t)no : 0, dsts, dranks, dshapes, ddtypes, flags, &value,
                         want ? &result : NULL, 0);
    if (why != NULL) goto done;
    if (no == 0) {
        /* (lane mrun-g3) NO OUTPUTS NAMED: a call by name that does not know its outputs (Runtime.callRich with #[]
         * outputs: the conformance runner's member cases, any dynamic caller of a method taking an array block)
         * answers every output, the RESULT read whole as ml_lean_call reads it (one field itself, several a
         * Value.fields, its notices printed once by the reader); no RESULT: the call's *value. Once per call; the
         * generated wrappers always name their outputs and are unchanged. */
        answer = result != 0 ? ml_result_value(result, 1) : ml_v_float(value);
        if (answer == NULL) why = t_err;
        goto done;
    }
    if (result != 0) ml_notices(NULL, result);
    /* the outputs the core marked absent for this call (the RESULT's "@present": one byte per output in the method's
     * output order, 0 absent; no field: every output exists), copied once: an absent output is left out, as the core
     * says, never decided from the manifest */
    uint8_t *present = NULL;
    int64_t present_count = 0;
    if (result != 0) {
        if (ml_dir_load(result) != 0) { why = t_err; goto done; }
        for (int64_t i = t_dir.form[1]; i < t_dir.listed; i++) {
            if (strcmp(ml_dir_name(i), "@present")) continue;
            int64_t n = 0;
            const uint8_t *bytes = (const uint8_t *)ml_dir_bytes(i, &n);
            present = (uint8_t *)ml_salloc(&sc, (size_t)(n > 0 ? n : 1));
            if (present == NULL) { why = ml_fail("out of memory"); goto done; }
            present_count = bytes != NULL && n > 0 ? n : 0;
            if (present_count > 0) memcpy(present, bytes, (size_t)present_count);
            break;
        }
    }
    lean_object *fields = ml_empty_array();
    size_t visible = 0;
    int self = 0;
    for (size_t k = 0; k < no; k++) {
        lean_object *p = lean_array_get_core(outs, k);
        const char *name = lean_string_cstr(lean_ctor_get(p, 0));
        size_t word = lean_unbox(lean_ctor_get(p, 1));
        int kind = (int)(word & 15);
        lean_object *v = NULL;
        if (kind == RK_SELF) self = 1;
        if (kind == RK_SELF || kind == RK_NONE) continue;
        visible++;
        if (present != NULL && (int64_t)k < present_count && present[k] == 0) continue;  /* absent (the core's mark) */
        switch (kind) {
            case RK_TENSOR:
                v = words[2 * k] == 0 ? NULL : ml_v_tensor(est, words[2 * k]);
                break;
            case RK_INT: v = ml_v_int(words[2 * k]); break;
            case RK_STATE:
                if (words[2 * k + 1] == 0) {
                    v = ml_v_none();
                } else if ((v = ml_est_wrap(words[2 * k], words[2 * k + 1], NULL, 0)) == NULL) {
                    lean_dec(fields);
                    why = t_err;
                    goto done;
                } else {
                    v = ml_v_obj(V_ESTIMATOR, v);
                }
                break;
            case RK_SCALAR: v = ml_v_float(value); break;
            case RK_TENSORS:
            case RK_DATA:
                if (result == 0 || (!ml_result_has(result, name) && !ml_result_has(result, "@nesting"))) {
                    v = ml_v_none();
                    break;
                }
                /* the field, or (lane adapters-thin) the output nested under its name. (A conditional output the call
                 * did not give is left out above, by the core's "@present": no manifest test here) */
                if ((v = ml_result_output(&nest, result, name)) == NULL) {
                    lean_dec(fields);
                    why = t_err;
                    goto done;
                }
                if (kind == RK_TENSORS) {
                    /* the ids, as the session's tensors */
                    lean_object *list = ml_empty_array();
                    if (lean_obj_tag(v) == V_INT) {
                        list = lean_array_push(list, ml_v_tensor(est, (int64_t)lean_ctor_get_uint64(v, 0)));
                    } else if (lean_obj_tag(v) == V_ARRAY) {
                        ml_nd a;
                        if (ml_nd_read(lean_ctor_get(v, 0), &a, name) == NULL && !a.sparse && a.esize == 8) {
                            for (int64_t j = 0; j < a.count; j++) {
                                list = lean_array_push(list, ml_v_tensor(est, ((const int64_t *)a.data)[j]));
                            }
                        }
                    }
                    lean_dec(v);
                    v = ml_v_obj(V_LIST, list);
                }
                break;
            default: v = ml_v_none();
        }
        if (v == NULL) continue;   /* a conditional output the call did not give */
        fields = lean_array_push(fields, ml_pair(lean_mk_string(name), v));
    }
    if (lean_array_size(fields) == 0) {
        lean_dec(fields);
        if (self) lean_inc(est);
        answer = self ? ml_v_obj(V_ESTIMATOR, (lean_object *)est) : ml_v_none();
    } else if (lean_array_size(fields) == 1 && visible == 1) {
        answer = lean_ctor_get(lean_array_get_core(fields, 0), 1);
        lean_inc(answer);
        lean_dec(fields);
    } else {
        answer = ml_v_obj(V_FIELDS, fields);
    }
done:
    ml_nest_close(&nest);
    ml_result_release(result);
    if (entered) ml_leave(e);
    ml_block_free(&blk);
    ml_sfree(&sc);
    if (why != NULL) {
        if (answer) lean_dec(answer);
        return ml_io_error_text(why);
    }
    return lean_io_result_mk_ok(answer);
}

/* (lane adopt-jl-lean, core-forms B1: `ml_attribute_value`, the attribute's presented form asked and then read per
 * kind (a list item by item, a rank-4 shape by one more call) or as a manifest RESULT attribute, is deleted: one
 * mojolearn_estimator_present call answers every form, `ml_lean_attribute`) */

static lean_object *ml_given_value(ml_est *e, const char *key, int64_t kind, int64_t integer, int64_t handle);

/* ONE ATTRIBUTE ANSWER, ONE C CALL (lane adopt-jl-lean, core-forms B1: mojolearn_estimator_present; was
 * `ml_attribute_value`'s form ask and its read per kind or per list item, the RESULT attribute flag the generated code
 * passed, and Runtime.lean `containDict` / `typedItem` over a second read for a keyed one): the RESULT read by the one
 * nested reader (`ml_result_value`: a value, a list, a mapping, the NEW states of a state attribute, NAMED_STATES as
 * fields by name, a given model as the caller's own) and freed on every path. */
LEAN_EXPORT lean_obj_res ml_lean_attribute(b_lean_obj_arg est, b_lean_obj_arg name, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t result = 0;
    lean_object *v = NULL;
    ml_enter(e);
    /* (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read, kept as this thread's
     * directory: a param or text attribute is one C call; was present, then form, names and each field by name) */
    ml_dir_drop();
    int64_t rc = ml_estimator_present_read(e->state, lean_string_cstr(name), &result, t_dir.form, t_dir_words,
                                            ML_READ_FIELDS, t_dir_names, ML_READ_NAMES);
    if (rc != 0) {
        (void)ml_core_text("mojolearn_estimator_present", rc);
        ml_result_release(result);  /* (a result written before a refused read: freed) */
    } else {
        if (ml_dir_take(result, 0) == 0) v = ml_result_value(result, 0);
        ml_result_release(result);
    }
    ml_leave(e);
    if (v == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(v);
}

/* A DENSE array attribute in ONE copy (audit adopt-jl-lean, AGENTS.md "No refactor adds cost on a hot path": through
 * mojolearn_estimator_present it was copied twice, into the RESULT and out; lean_template.py emits Runtime.attrDense
 * for the attributes plan.py `dense_attribute` marks, chosen at generation): its rank and extents
 * (mojolearn_estimator_attribute_shape_n, the state's own), then mojolearn_estimator_attribute writes it straight into
 * the NDArray in `dtype` (row-major, as the Lean NDArray holds it). Two C calls, one copy; the NDArray freed on a
 * refusal. */
LEAN_EXPORT lean_obj_res ml_lean_attribute_dense(b_lean_obj_arg est, b_lean_obj_arg name, uint32_t dtype,
                                                 lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    const char *n = lean_string_cstr(name);
    int64_t rank = 0, ext[MOJOLEARN_SHAPE_MAX] = {0}, rows = 0, cols = 0, got = -1, one = 1;
    const char *why = NULL;
    lean_object *v = NULL;
    ml_enter(e);
    int64_t rc = ml_estimator_attribute_shape_n(e->cls, e->state, n, &rank, ext, MOJOLEARN_SHAPE_MAX);
    if (rc != 0) {
        why = ml_core_text("mojolearn_estimator_attribute_shape_n", rc);
    } else {
        void *data = NULL;
        int64_t bytes = 0;
        lean_object *nd = ml_nd_alloc((int64_t)dtype, rank == 0 ? 1 : (int)rank, rank == 0 ? &one : ext, &data,
                                      &bytes);
        if (nd == NULL) {
            why = t_err;
        } else if (bytes > 0 &&
                   (rc = ml_estimator_attribute(e->cls, e->state, n, data, bytes, (int64_t)dtype, &rows, &cols,
                                                &got)) != 0) {
            lean_dec(nd);
            why = ml_core_text("mojolearn_estimator_attribute", rc);
        } else if (rank == 0 && (v = ml_rank0_value((int64_t)dtype, data)) != NULL) {
            lean_dec(nd);
        } else {
            v = ml_v_obj(V_ARRAY, nd);
        }
    }
    ml_leave(e);
    if (why != NULL) return ml_io_error_text(why);
    return lean_io_result_mk_ok(v);
}

/* lane adopt-jl-lean (core-forms R15): the class a saved state's bytes hold (mojolearn_state_class, THE TEXT BUFFER
 * PROTOCOL; nothing is made). Any thread. */
LEAN_EXPORT lean_obj_res ml_lean_state_class(b_lean_obj_arg bytes, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    const uint8_t *p = lean_sarray_cptr(bytes);
    int64_t n = (int64_t)lean_sarray_size(bytes), len = 0;
    int64_t rc = ml_state_class(p, n, NULL, 0, &len);
    char *buf = rc == 0 ? (char *)malloc((size_t)len + 1) : NULL;
    if (buf != NULL) rc = ml_state_class(p, n, buf, len + 1, &len);
    if (buf == NULL || rc != 0) {
        free(buf);
        return ml_io_error_text(rc != 0 ? ml_core_text("mojolearn_state_class", rc) : ml_fail("out of memory"));
    }
    lean_object *s = lean_mk_string_from_bytes(buf, (size_t)len);
    free(buf);
    return lean_io_result_mk_ok(s);
}

/* lane adopt-jl-lean (core-forms R13, the member case word items_refuse): the item count of a LIST attribute
 * (mojolearn_estimator_attribute_items); `refuse`: *items given MOJOLEARN_ITEMS_REFUSE, so an attribute that is no list
 * is refused in the core's words (else -1). */
LEAN_EXPORT lean_obj_res ml_lean_attribute_items(b_lean_obj_arg est, b_lean_obj_arg name, uint8_t refuse,
                                                 lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t items = refuse ? MOJOLEARN_ITEMS_REFUSE : 0;
    ml_enter(e);
    int64_t rc = ml_estimator_attribute_items(e->cls, e->state, lean_string_cstr(name), &items);
    const char *why = rc != 0 ? ml_core_text("mojolearn_estimator_attribute_items", rc) : NULL;
    ml_leave(e);
    if (why != NULL) return ml_io_error_text(why);
    return lean_io_result_mk_ok(ml_v_int(items));
}

/* lane adopt-jl-lean (core-forms B8b, the member case word closed): the words a call on a CLOSED model of class `cls`
 * is refused in, asked AS A REFUSAL (mojolearn_estimator_closed_text, buf NULL, cap -1) and read as the core parsed
 * it (mojolearn_core_last_error_result: "kind", "message", "text", ...) by the one nested reader. A Lean model is
 * freed by its finalizer only, so no Lean call meets them; this answers what another language's caller gets. */
LEAN_EXPORT lean_obj_res ml_lean_closed_words(b_lean_obj_arg cls, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t len = 0, result = 0;
    int64_t rc = ml_estimator_closed_text(lean_string_cstr(cls), NULL, -1, &len);
    if (rc == 0) return ml_io_error_text(ml_fail("closed words of %s: the core answered no refusal",
                                                 lean_string_cstr(cls)));
    rc = ml_core_last_error_result(&result);
    if (rc != 0 || result == 0) {
        return ml_io_error_text(rc != 0 ? ml_core_text("mojolearn_core_last_error_result", rc)
                                        : ml_fail("closed words: the thread holds no refusal"));
    }
    lean_object *v = ml_result_value(result, 0);
    ml_result_release(result);
    if (v == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(v);
}

/* What the calling thread's last refusal is, as the core answers it (mojolearn_core_last_error_result), read by the one
 * nested reader: `kind`, `message`, `text`, the refusal's named values, and `error`, `operation`, `argument`, `reason`,
 * `supported`, `see`; none when the thread holds no refusal. A refusal of this file's own (t_own) has the same fields, the
 * ones it cannot say "". */
LEAN_EXPORT lean_obj_res ml_lean_last_refusal(lean_obj_arg world) {
    (void)world;
    if (t_own != NULL) {
        const char *reason = strncmp(t_err, ML_ADAPTER, strlen(ML_ADAPTER)) == 0 ? t_err + strlen(ML_ADAPTER) : t_err;
        const char *said[][2] = {{"kind", "Error"}, {"message", t_err}, {"text", t_err}, {"error", t_own}, {"operation", ""},
                                 {"argument", ""}, {"reason", reason}, {"supported", ""}, {"see", ""}};
        lean_object *fields = ml_empty_array();
        for (size_t k = 0; k < sizeof said / sizeof said[0]; k++) {  /* small-loop(the fields) */
            fields = lean_array_push(fields, ml_pair(lean_mk_string(said[k][0]), ml_v_obj(V_TEXT, lean_mk_string(said[k][1]))));
        }
        return lean_io_result_mk_ok(ml_v_obj(V_FIELDS, fields));
    }
    ML_ENSURE();
    int64_t result = 0;
    int64_t rc = ml_core_last_error_result(&result);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_core_last_error_result", rc));
    if (result == 0) return lean_io_result_mk_ok(ml_v_none());
    lean_object *v = ml_result_value(result, 0);
    ml_result_release(result);
    if (v == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(v);
}

/* What a warning is, for a program (mojolearn_notice_details): `text` its words, `operation` what was called, "" to read it from
 * them; the six fields a refusal has, `error` to `see`. */
LEAN_EXPORT lean_obj_res ml_lean_notice_details(b_lean_obj_arg text, b_lean_obj_arg operation, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t result = 0;
    const char *called = lean_string_cstr(operation);
    int64_t rc = ml_notice_details(lean_string_cstr(text), called[0] != '\0' ? called : NULL, &result);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_notice_details", rc));
    lean_object *v = ml_result_value(result, 0);
    ml_result_release(result);
    if (v == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(v);
}

/* scikit-learn's get_params(deep) WHOLE in ONE call (lane adopt-jl-lean, core-forms B4: mojolearn_estimator_get_params;
 * was Runtime.lean `getParams`: param_names then one get_param per key, 1 + N to 1 + 3N calls): the RESULT's fields by
 * key, read by the one nested reader (a model given the caller's own Estimator), as an Array (String x Value) in the
 * core's order. A key whose value the model was GIVEN as a model, a list or a nested value answers that given value,
 * as get_param does (`ml_given_value`). The RESULT freed on every path. */
LEAN_EXPORT lean_obj_res ml_lean_get_params(b_lean_obj_arg est, uint8_t deep, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t result = 0;
    lean_object *v = NULL;
    ml_enter(e);
    /* (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read, kept as this thread's
     * directory; was get_params, form, then a name call per field and the nesting fields by name) */
    ml_dir_drop();
    int64_t rc = ml_estimator_get_params_read(e->state, deep ? 1 : 0, &result, t_dir.form, t_dir_words,
                                               ML_READ_FIELDS, t_dir_names, ML_READ_NAMES);
    if (rc != 0) {
        (void)ml_core_text("mojolearn_estimator_get_params", rc);
        ml_result_release(result);  /* (a result written before a refused read: freed) */
    } else {
        ml_nest t;
        if (ml_dir_take(result, 0) != 0) {
            /* (t_err written) */
        } else if (ml_nest_open(&t, result, t_dir.form[2] != 0) == 0) {
            /* (always the mapping of the keys: one key's RESULT is no VALUE here) */
            v = ml_nest_node(&t, "");
            ml_nest_close(&t);
        }
        ml_result_release(result);
    }
    lean_object *pairs = NULL;
    if (v != NULL && (lean_is_scalar(v) || lean_obj_tag(v) != V_FIELDS)) {
        lean_dec(v);
        v = NULL;
        ml_fail("get_params: the core's RESULT is not a mapping of the keys");
    }
    if (v != NULL) {
        pairs = lean_ctor_get(v, 0);  /* (V_FIELDS: its Array (String x Value)) */
        lean_inc(pairs);
        lean_dec(v);
        for (size_t j = 0; j < lean_array_size(pairs); j++) {  /* small-loop(the model's keys) */
            lean_object *p = lean_array_get_core(pairs, j);
            lean_object *given = ml_given_value(e, lean_string_cstr(lean_ctor_get(p, 0)), -1, 0, 0);
            if (given == NULL) continue;
            int tag = lean_is_scalar(given) ? -1 : (int)lean_obj_tag(given);
            if (tag == V_ESTIMATOR || tag == V_ESTIMATORS || tag == V_TREE || tag == V_LIST || tag == V_TUPLE ||
                tag == V_MAP) {
                lean_object *key = lean_ctor_get(p, 0);
                lean_inc(key);
                pairs = lean_array_set(pairs, lean_box(j), ml_pair(key, given));
            } else {
                lean_dec(given);
            }
        }
    }
    ml_leave(e);
    if (pairs == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(pairs);
}

/* (Deleted, lane adapters-thin K2: ml_lean_split, the per-output cut of a split method's answer by its counts
 * attribute. The core answers a fit of several outputs in THE LIST FORM (MOJOLEARN_CALL_FORM_LIST): ml_lean_call makes
 * the RESULT call and ml_result_value answers the list.) */

/* a non-empty Value.list / .tuple of maps only (param groups) */
static int ml_all_maps(b_lean_obj_arg v) {
    lean_object *a = lean_ctor_get(v, 0);
    size_t n = lean_array_size(a);
    if (n == 0) return 0;
    for (size_t j = 0; j < n; j++) {
        lean_object *x = lean_array_get_core(a, j);
        if (lean_is_scalar(x) || lean_obj_tag(x) != V_MAP) return 0;
    }
    return 1;
}

/* CONSTRUCTION (lane lean4b: the whole one-call construction of ABI 14): the estimator `name` (a class, or a named
 * constructor's entry "Class.method") from named values, in ONE call (mojolearn_estimator_new_with_block) with
 *   - the construction's ARRAY BLOCK (`block`: (key, NDArray) pairs the generated constructor laid out: a
 *     "construct_with" param's named arrays, a dict-delivered param's arrays, a fit-on-construction input's items);
 *   - the arrays the model KEEPS (`held`, the value of param `held_name`: an NDArray, a list of them, each a block
 *     entry "" in order; or, `lift`, a list of group dicts: ONE TREE value of `held_name` whose arrays are the block's);
 *     the object keeps them (Estimator.held) and passes them where a method declares a "held" array;
 *   - x, for a class that fits on its data at construction;
 *   - every ARRAY value LENT (lane adapters-thin, row 9: the core decides view or copy).
 * The object keeps the lent arrays and the values given (get_param of a nested estimator answers them). */
LEAN_EXPORT lean_obj_res ml_lean_construct(b_lean_obj_arg name, b_lean_obj_arg values, b_lean_obj_arg xo,
                                           b_lean_obj_arg block, b_lean_obj_arg held, b_lean_obj_arg held_name,
                                           uint8_t lift, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_scratch sc = {0};
    ml_block blk;
    ml_pack pk;
    ml_input x = {0};
    const char *why = NULL;
    lean_object *est = NULL, *vals = NULL, *kept = ml_empty_array();
    memset(&blk, 0, sizeof blk);
    memset(&pk, 0, sizeof pk);  /* (lane forms-b: `done` releases the pack's float32 copies, none before the pack) */
    if ((x.given = ml_opt_nd(xo, &x.a, "data")) < 0) {
        why = t_err;
        goto done;
    }
    ml_input_set(&x);
    if ((why = ml_block_pairs(&blk, &sc, block)) != NULL) goto done;
    unsigned htag = lean_obj_tag(held);
    if (htag == V_ARRAY) {
        if ((why = ml_block_push(&blk, &sc, "", lean_ctor_get(held, 0))) != NULL) goto done;
        lean_inc(lean_ctor_get(held, 0));
        kept = lean_array_push(kept, lean_ctor_get(held, 0));
    } else if ((htag == V_LIST || htag == V_TUPLE) && !(lift && ml_all_maps(held))) {
        lean_object *items = lean_ctor_get(held, 0);
        for (size_t j = 0; j < lean_array_size(items); j++) {
            lean_object *it = lean_array_get_core(items, j);
            if (lean_is_scalar(it) || lean_obj_tag(it) != V_ARRAY) {
                why = ml_fail("%s: the kept arrays are NDArrays (or, for this class's param groups, group maps)",
                              lean_string_cstr(held_name));
                goto done;
            }
            if ((why = ml_block_push(&blk, &sc, "", lean_ctor_get(it, 0))) != NULL) goto done;
            lean_inc(lean_ctor_get(it, 0));
            kept = lean_array_push(kept, lean_ctor_get(it, 0));
        }
    } else if (htag != V_NONE) {
        if (!lift) {
            why = ml_fail("%s: the kept arrays are an NDArray or a list of them", lean_string_cstr(held_name));
            goto done;
        }
        /* param groups (a list of group maps): ONE TREE value, first, whose arrays go to the block and are kept */
        vals = lean_alloc_array(0, lean_array_size(values) + 1);
        lean_inc(held_name);
        lean_inc(held);
        vals = lean_array_push(vals, ml_pair(held_name, ml_v_obj(V_TREE, held)));
        for (size_t j = 0; j < lean_array_size(values); j++) {
            lean_object *p = lean_array_get_core(values, j);
            lean_inc(p);
            vals = lean_array_push(vals, p);
        }
    }
    size_t before = blk.n, after = blk.n;
    if ((why = ml_pack_values(&pk, vals ? vals : values, 1, 0, &blk, &after, &sc)) != NULL) goto done;
    for (size_t j = vals ? before : after; j < after; j++) {
        lean_inc(blk.objs[j]);
        kept = lean_array_push(kept, blk.objs[j]);
    }
    ml_block_seal(&blk);
    int64_t family = 0, state = 0, na = (int64_t)blk.n;
    /* (a meta construction's process lock is the core's: core/process_lock.mojo). With no array and no data: the plain
     * construction (mojolearn_estimator_new_with_handles), as the C runner's mc_make and the Go, Rust and C++
     * constructions make it: the block form delivers a required named-arrays parameter even when no block is given, so
     * Mamba1Block() made to be loaded later was refused 'missing block tensor norm.weight' (p3nn3_properties_*) */
    int64_t rc = (na == 0 && !x.given)
        ? ml_estimator_new_with_handles(lean_string_cstr(name), pk.n, pk.keys, pk.kinds, pk.numbers, pk.integers,
                                        pk.texts, pk.tuples, pk.handles, &family, &state)
        : ml_estimator_new_with_block(lean_string_cstr(name), pk.n, pk.keys, pk.kinds, pk.numbers, pk.integers,
                                      pk.texts, pk.tuples, pk.handles, na, na && blk.named ? blk.keys : NULL,
                                      na ? blk.ptrs : NULL, na ? blk.ranks : NULL, na ? blk.shapes : NULL,
                                      na ? blk.dtypes : NULL, x.ptr, x.rows, x.cols, x.given ? x.dtype : 0,
                                      &family, &state);
    if (rc != 0)
        why = ml_core_text(na == 0 && !x.given ? "mojolearn_estimator_new_with_handles" : "mojolearn_estimator_new_with_block",
                           rc);
    else if ((est = ml_est_wrap(family, state, pk.lent, pk.nlent)) == NULL) why = t_err;
    if (est != NULL) {
        lean_inc(values);
        ml_est_hold(est, values, kept);
        kept = NULL;
    }
done:
    /* lane forms-b: the float32 copies lent to the state kept by its object (a refused one: released) */
    ml_pack_fresh_done(&pk, est != NULL ? ml_est_of(est) : NULL);
    if (kept != NULL) lean_dec(kept);
    if (vals != NULL) lean_dec(vals);
    ml_block_free(&blk);
    ml_sfree(&sc);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(est);
}

/* the arrays the model keeps (its construction's held arrays; empty when none) */
LEAN_EXPORT lean_obj_res ml_lean_held(b_lean_obj_arg est, lean_obj_arg world) {
    (void)world;
    ml_est *e = ml_est_of(est);
    lean_object *h = e->held != NULL ? e->held : ml_empty_array();
    if (e->held != NULL) lean_inc(h);
    return lean_io_result_mk_ok(h);
}

/* lane w667 (task O, the manifest's "holds"): the arrays a method ADDED to the held ones (an optimizer's
 * add_param_group), kept after the call succeeded: every later "held" block entry passes them after the others, in
 * this order. Owned references taken here; nothing copied. */
LEAN_EXPORT lean_obj_res ml_lean_hold_more(b_lean_obj_arg est, b_lean_obj_arg arrays, lean_obj_arg world) {
    (void)world;
    ml_est *e = ml_est_of(est);
    lean_object *h = e->held != NULL ? e->held : ml_empty_array();
    e->held = NULL;  /* (its reference moves into the push below: lean_array_push consumes it) */
    size_t n = lean_array_size(arrays);
    for (size_t i = 0; i < n; i++) {  /* driver-loop: over the added arrays (a few, once per call) */
        lean_object *a = lean_array_get_core(arrays, i);
        lean_inc(a);
        h = lean_array_push(h, a);
    }
    e->held = h;
    return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res ml_lean_set_params(b_lean_obj_arg est, b_lean_obj_arg values, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    ml_scratch sc = {0};
    ml_pack pk;
    const char *why = ml_pack_values(&pk, values, 1, 0, NULL, NULL, &sc);
    if (why == NULL) {
        ml_enter(e);
        int64_t rc = ml_estimator_set_params(e->state, pk.n, pk.keys, pk.kinds, pk.numbers, pk.integers, pk.texts,
                                             pk.tuples, pk.handles);
        ml_forget_forms(e);  /* (lane predict-cache: its kept forms go stale, `ml_formed`) */
        if (rc != 0) {
            why = ml_core_text("mojolearn_estimator_set_params", rc);
        } else {
            /* the newly lent arrays are kept beside the older ones (an older one may still be lent to a parameter
             * set_params did not give: keeping both is the safe side) */
            for (size_t i = 0; i < pk.nlent && why == NULL; i++) {
                if (!ml_keep(e, pk.lent[i])) why = ml_fail("out of memory keeping a lent array");
            }
            /* lane forms-b: the float32 copies lent to the state, kept the same way */
            ml_pack_fresh_done(&pk, e);
            /* the values given, after the construction's (the later one of a key answers get_param) */
            if (e->given != NULL && lean_array_size(values) > 0) {
                lean_object *g = e->given;
                e->given = NULL;
                for (size_t j = 0; j < lean_array_size(values); j++) {
                    lean_object *p = lean_array_get_core(values, j);
                    lean_inc(p);
                    g = lean_array_push(g, p);
                }
                e->given = g;
            }
        }
        ml_leave(e);
    }
    ml_pack_fresh_done(&pk, NULL);  /* (a refused set_params, or a pack refused midway: its copies released) */
    ml_sfree(&sc);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(lean_box(0));
}

/* lane thin9-g3 (api-fix "FOR THE LANGUAGE LANES": the assignable attributes): ASSIGN A FITTED ATTRIBUTE
 * (mojolearn_estimator_set_attribute, Python's `est.components_ = A`): the NDArray described as every array argument
 * is (its strided descriptor, MOJOLEARN_LAYOUT_STRIDED: the core reads rows / cols from it); the core checks that the
 * schema declares the attribute assignable, the shape and the dtype, in Python's words, converts once and copies (the
 * array is not kept). Once per assignment, under the state's mutex. */
LEAN_EXPORT lean_obj_res ml_lean_set_attribute(b_lean_obj_arg est, b_lean_obj_arg name, b_lean_obj_arg nd,
                                               lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    ml_input v = {0};
    const char *why = ml_nd_read(nd, &v.a, lean_string_cstr(name));
    if (why == NULL && (v.a.sparse || v.a.dtype == MOJOLEARN_DTYPE_TEXT))
        why = ml_fail("%s: an assigned attribute is a dense NDArray of numbers", lean_string_cstr(name));
    if (why != NULL) return ml_io_error_text(why);
    v.given = 1;
    ml_input_set(&v);
    ml_enter(e);
    int64_t rc = ml_estimator_set_attribute(e->cls, e->state, lean_string_cstr(name), v.ptr, v.rows, v.cols, v.dtype);
    ml_forget_forms(e);  /* (lane predict-cache: its kept forms go stale, `ml_formed`) */
    if (rc != 0) why = ml_core_text("mojolearn_estimator_set_attribute", rc);
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(lean_box(0));
}

/* lane thin9-g3 (mrun2-g3 "FOR the Lean adapter lane"): A STATE FROM ANOTHER FRAMEWORK'S MODEL DESCRIPTION
 * (mojolearn_estimator_new_framework: `framework` "parsnip", its `model` and `mode`, the named values in that
 * framework's words): the core chooses the estimator and converts the values; the values are packed as a
 * construction's (lent arrays kept by the object) and the state wrapped as ml_lean_adopt wraps one. Once per make. */
LEAN_EXPORT lean_obj_res ml_lean_new_framework(b_lean_obj_arg framework, b_lean_obj_arg model, b_lean_obj_arg mode,
                                               b_lean_obj_arg values, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_scratch sc = {0};
    ml_pack pk;
    lean_object *est = NULL;
    const char *why = ml_pack_values(&pk, values, 1, 0, NULL, NULL, &sc);
    if (why == NULL) {
        int64_t family = 0, state = 0;
        int64_t rc = ml_estimator_new_framework(lean_string_cstr(framework), lean_string_cstr(model),
                                                lean_string_cstr(mode), pk.n, pk.keys, pk.kinds, pk.numbers,
                                                pk.integers, pk.texts, pk.tuples, pk.handles, &family, &state);
        if (rc != 0) why = ml_core_text("mojolearn_estimator_new_framework", rc);
        else if ((est = ml_est_wrap(family, state, pk.lent, pk.nlent)) == NULL) why = t_err;
    }
    ml_pack_fresh_done(&pk, est != NULL ? ml_est_of(est) : NULL);
    ml_sfree(&sc);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(est);
}

/* An estimator value among `v` (a model, a list of models, a nested value) whose state is `h` (a new reference), or
 * NULL */
static lean_object *ml_find_state(b_lean_obj_arg v, int64_t h) {
    if (lean_is_scalar(v) || h == 0) return NULL;
    switch (lean_obj_tag(v)) {
        case V_ESTIMATOR:
            if (ml_est_of(lean_ctor_get(v, 0))->state != h) return NULL;
            lean_inc(v);
            return (lean_object *)v;
        case V_ESTIMATORS: {
            lean_object *items = lean_ctor_get(v, 1);
            for (size_t j = 0; j < lean_array_size(items); j++) {
                lean_object *it = lean_array_get_core(items, j);
                if (!lean_is_scalar(it) && lean_obj_tag(it) == 0 && ml_est_of(lean_ctor_get(it, 0))->state == h) {
                    lean_object *one = lean_ctor_get(it, 0);
                    lean_inc(one);
                    return ml_v_obj(V_ESTIMATOR, one);   /* a new Value (the caller owns it) */
                }
            }
            return NULL;
        }
        case V_TREE: return ml_find_state(lean_ctor_get(v, 0), h);
        case V_LIST:
        case V_TUPLE: {
            lean_object *a = lean_ctor_get(v, 0);
            for (size_t j = 0; j < lean_array_size(a); j++) {
                lean_object *r = ml_find_state(lean_array_get_core(a, j), h);
                if (r) return r;
            }
            return NULL;
        }
        case V_MAP: {
            lean_object *a = lean_ctor_get(v, 0);
            for (size_t j = 0; j < lean_array_size(a); j++) {
                lean_object *r = ml_find_state(lean_ctor_get(lean_array_get_core(a, j), 1), h);
                if (r) return r;
            }
            return NULL;
        }
        default: return NULL;
    }
}

/* get_param's answer for a value the core answers by handle: the value given under `key` (the latest), or, for a
 * nested key (`a__b`), the given model whose state is the handle the core answered. A new reference, or NULL. */
static lean_object *ml_given_value(ml_est *e, const char *key, int64_t kind, int64_t integer, int64_t handle) {
    if (e->given == NULL) return NULL;
    size_t n = lean_array_size(e->given);
    for (size_t j = n; j-- > 0;) {
        lean_object *p = lean_array_get_core(e->given, j);
        if (!strcmp(lean_string_cstr(lean_ctor_get(p, 0)), key)) {
            lean_object *v = lean_ctor_get(p, 1);
            lean_inc(v);
            return v;
        }
    }
    if (kind != MOJOLEARN_VALUE_ESTIMATOR) return NULL;
    for (size_t j = n; j-- > 0;) {
        lean_object *val = lean_ctor_get(lean_array_get_core(e->given, j), 1);
        lean_object *r = ml_find_state(val, integer);
        if (r == NULL) r = ml_find_state(val, handle);
        if (r != NULL) return r;
    }
    return NULL;
}

/* lane thin8-g3 (core8: mojolearn_estimator_get_param_tree): ONE NODE of a nested value the core answers in the TREE
 * form a caller sends (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE: pre-order, two words, a number and a text per node)
 * as the Lean value it was given as: an INT / FLOAT / BOOL / TEXT / NONE leaf its scalar, a LIST / TUPLE / DICT its
 * items (Value.list / .tuple / .map of (key, value) entries), an ESTIMATOR its handle and an ARRAY node its position
 * in the block it was sent with (the word the core keeps). `*at` moves past the node and its children. NULL on a tree
 * that ends early (t_err). Recursion over the value's nesting only, once per get_param. */
static lean_object *ml_tree_value(const int64_t *words, const double *nums, const char *const *texts,
                                  const int64_t *tlens, int64_t n, int64_t *at) {
    if (*at >= n) return (ml_fail("get_param: the nested value the core answered ends early"), NULL);
    int64_t j = (*at)++;
    int64_t kind = words[2 * j] & 0xff, count = words[2 * j] >> 8;
    switch (kind) {
        case MOJOLEARN_VALUE_INT: return ml_v_int(words[2 * j + 1]);
        case MOJOLEARN_VALUE_FLOAT: return ml_v_float(nums[j]);
        case MOJOLEARN_VALUE_BOOL: return ml_v_bool(nums[j] != 0.0);
        case MOJOLEARN_VALUE_TEXT: return ml_v_obj(V_TEXT, lean_mk_string_from_bytes(texts[j], (size_t)tlens[j]));
        case MOJOLEARN_VALUE_NONE: return ml_v_none();
        case MOJOLEARN_TREE_LIST:
        case MOJOLEARN_TREE_TUPLE:
        case MOJOLEARN_TREE_DICT: {
            lean_object *items = ml_empty_array();
            for (int64_t c = 0; c < count; c++) {  /* small-loop(one node's children) */
                lean_object *a = ml_tree_value(words, nums, texts, tlens, n, at);
                lean_object *b = NULL;
                if (a != NULL && kind == MOJOLEARN_TREE_DICT) {
                    b = ml_tree_value(words, nums, texts, tlens, n, at);
                    if (b == NULL) {
                        lean_dec(a);
                        a = NULL;
                    }
                }
                if (a == NULL) {
                    lean_dec(items);
                    return NULL;
                }
                items = lean_array_push(items, kind == MOJOLEARN_TREE_DICT ? ml_pair(a, b) : a);
            }
            return ml_v_obj(kind == MOJOLEARN_TREE_DICT ? V_MAP : kind == MOJOLEARN_TREE_TUPLE ? V_TUPLE : V_LIST, items);
        }
        default: return ml_v_int(words[2 * j + 1]);  /* ESTIMATOR: its handle; ARRAY: its block position */
    }
}

/* get_params()[key] of a nested value the model was not given (a loaded model's param_grid): the core's TREE, sized
 * then read once, as `ml_tree_value` answers it. NULL on a refusal (t_err). */
static lean_object *ml_param_tree(int64_t state, const char *key) {
    int64_t n = 0, tl = 0;
    int64_t rc = ml_estimator_get_param_tree(state, key, &n, NULL, NULL, NULL, 0, &tl);
    if (rc != 0) return ((void)ml_core_text("mojolearn_estimator_get_param_tree", rc), NULL);  /* (in t_err) */
    int64_t *words = (int64_t *)calloc((size_t)(n ? 2 * n : 1), sizeof(int64_t));
    double *nums = (double *)calloc((size_t)(n ? n : 1), sizeof(double));
    const char **texts = (const char **)calloc((size_t)(n ? n : 1), sizeof(char *));
    int64_t *tlens = (int64_t *)calloc((size_t)(n ? n : 1), sizeof(int64_t));
    char *tb = (char *)calloc((size_t)tl + 1, 1);
    lean_object *v = NULL;
    if (!words || !nums || !texts || !tlens || !tb) {
        ml_fail("out of memory");
    } else if ((rc = ml_estimator_get_param_tree(state, key, &n, words, nums, tb, tl + 1, &tl)) != 0) {
        (void)ml_core_text("mojolearn_estimator_get_param_tree", rc);  /* (in t_err) */
    } else {
        /* each node's text: NUL-ended, or (a TEXT node whose second word is its byte length + 1) exactly that long */
        int64_t off = 0;
        for (int64_t j = 0; j < n; j++) {  /* small-loop(the value's nodes) */
            int64_t sized = (words[2 * j] & 0xff) == MOJOLEARN_VALUE_TEXT ? words[2 * j + 1] : 0;
            texts[j] = tb + (off < tl ? off : tl);
            tlens[j] = sized > 0 ? sized - 1 : (int64_t)strnlen(texts[j], (size_t)(tl - (off < tl ? off : tl)));
            off += tlens[j] + 1;
        }
        int64_t at = 0;
        v = ml_tree_value(words, nums, texts, tlens, n, &at);
    }
    free(words);
    free(nums);
    free(texts);
    free(tlens);
    free(tb);
    return v;
}

LEAN_EXPORT lean_obj_res ml_lean_get_param(b_lean_obj_arg est, b_lean_obj_arg key, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    const char *k = lean_string_cstr(key);
    int64_t kind = 0, integer = 0, tlen = 0, handle = 0;
    double number = 0.0;
    lean_object *v = NULL;
    const char *why = NULL;
    ml_enter(e);
    int64_t rc = ml_estimator_get_param(e->state, k, &kind, &number, &integer, NULL, 0, &tlen, &handle);
    if (rc != 0) {
        why = ml_core_text("mojolearn_estimator_get_param", rc);
        goto done;
    }
    switch (kind & 0xff) {
        case MOJOLEARN_VALUE_NONE: v = ml_v_none(); break;
        case MOJOLEARN_VALUE_INT: v = ml_v_int(integer); break;
        case MOJOLEARN_VALUE_FLOAT: v = ml_v_float(number); break;
        case MOJOLEARN_VALUE_BOOL: v = ml_v_bool(number != 0.0); break;
        case MOJOLEARN_VALUE_TEXT: {
            char *buf = (char *)malloc((size_t)tlen + 1);
            if (buf == NULL) {
                why = ml_fail("out of memory");
                goto done;
            }
            rc = ml_estimator_get_param(e->state, k, &kind, &number, &integer, buf, tlen + 1, &tlen, &handle);
            if (rc == 0) v = ml_v_obj(V_TEXT, lean_mk_string_from_bytes(buf, (size_t)tlen));
            else why = ml_core_text("mojolearn_estimator_get_param", rc);
            free(buf);
            break;
        }
        case MOJOLEARN_VALUE_NUMBERS:
        case MOJOLEARN_VALUE_ARRAY:
        case MOJOLEARN_VALUE_INTEGERS:
        case MOJOLEARN_VALUE_DICT:
            /* lane thin9-g3 (core9: mojolearn_estimator_get_param_tree answers a DICT as a TREE_DICT node of (key,
             * value) entries, keys TEXT / INT / FLOAT, values TEXT / FLOAT): the one TREE reader. (Deleted: the
             * joined-keys read and its NaN-plus-text test that told a text value from a number.) */
            v = ml_param_tree(e->state, k);
            if (v == NULL) why = t_err;
            break;
        case MOJOLEARN_VALUE_DATETIMES:
        case MOJOLEARN_VALUE_TEXTS: {
            /* lane behind-c-b (E3, mojolearn_estimator_get_param_sizes): the value's three parts sized by the core (was the
               items entry's sizing call and count doubles / count integers here). One call, as before */
            int64_t count = 0, tl = 0, nnum = 0, nint = 0;
            rc = ml_estimator_get_param_sizes(e->state, k, &nnum, &nint, &tl);
            if (rc != 0) {
                why = ml_core_text("mojolearn_estimator_get_param_sizes", rc);
                goto done;
            }
            int64_t kk = kind & 0xff;
            double *nums = (double *)calloc((size_t)(nnum ? nnum : 1), sizeof(double));
            int64_t *ints = (int64_t *)calloc((size_t)(nint ? nint : 1), sizeof(int64_t));
            char *tb = (char *)calloc((size_t)tl + 1, 1);
            if (!nums || !ints || !tb) {
                free(nums);
                free(ints);
                free(tb);
                why = ml_fail("out of memory");
                goto done;
            }
            rc = ml_estimator_get_param_items(e->state, k, 0, nnum ? nums : NULL, nnum, nint ? ints : NULL, nint, tb,
                                              tl + 1, &count, &tl);
            if (rc != 0) {
                why = ml_core_text("mojolearn_estimator_get_param_items", rc);
            } else if (kk == MOJOLEARN_VALUE_NUMBERS) {
                lean_object *f = lean_alloc_sarray(sizeof(double), (size_t)count, (size_t)count);
                memcpy(lean_float_array_cptr(f), nums, (size_t)count * sizeof(double));
                v = ml_v_obj(V_NUMBERS, f);
            } else if (kk == MOJOLEARN_VALUE_ARRAY) {
                int64_t c = (int64_t)number;
                int64_t ext[2] = {c > 0 ? count / c : count, c};
                void *data = NULL;
                int64_t bytes = 0;
                lean_object *nd = ml_nd_alloc(MOJOLEARN_DTYPE_F64, c > 0 ? 2 : 1, ext, &data, &bytes);
                if (nd != NULL) {
                    memcpy(data, nums, (size_t)count * sizeof(double));
                    v = ml_v_obj(V_ARRAY, nd);
                } else {
                    why = t_err;
                }
            } else if (kk == MOJOLEARN_VALUE_DATETIMES) {
                /* ABI 15 (lane forms-b): the date-times in Lean's own date-time type, an NDArray of datetimeNs (the
                 * value's shape), its ticks written by the core (mojolearn_estimator_get_param_times, unit ns 10 from
                 * 1970-01-01; NaT INT64_MIN): the core converts, this file allocates and wraps */
                int64_t c = (int64_t)number, got = 0;
                int64_t ext[2] = {c > 0 ? count / c : count, c};
                void *data = NULL;
                int64_t bytes = 0;
                lean_object *nd = ml_nd_alloc(MOJOLEARN_DTYPE_DATETIME_NS, c > 0 ? 2 : 1, ext, &data, &bytes);
                if (nd == NULL) {
                    why = t_err;
                } else {
                    rc = ml_estimator_get_param_times(e->state, k, 10, 1, 0, count > 0 ? (int64_t *)data : NULL, count,
                                                      &got);
                    if (rc != 0) {
                        lean_dec(nd);
                        why = ml_core_text("mojolearn_estimator_get_param_times", rc);
                    } else {
                        v = ml_v_obj(V_ARRAY, nd);
                    }
                }
            } else if (kk == MOJOLEARN_VALUE_INTEGERS) {
                lean_object *a = ml_empty_array();
                for (int64_t j = 0; j < count; j++) a = lean_array_push(a, lean_box_uint64((uint64_t)ints[j]));
                v = ml_v_obj(V_INTEGERS, a);
            } else {
                /* TEXTS: its `count` items each ended by its NUL */
                v = ml_v_obj(V_TEXTS, count > 0 ? ml_texts_of(tb, tl + 1) : ml_empty_array());
            }
            free(nums);
            free(ints);
            free(tb);
            break;
        }
        default:
            /* a nested estimator, a list of them or a nested value: the core answers the caller's own handle, so the
             * answer is the value given (Python's get_params returns the same object), as every adapter answers it.
             * Lane thin8-g3 (core8 / capi-root2: get_params' keys are only those the core answers): a value this
             * model was not given (a loaded or returned model) is the core's: a nested value its TREE as the core
             * keeps it (mojolearn_estimator_get_param_tree, read by `ml_param_tree`), an estimator its handle as
             * Python answers it (python_capi `_core_param`). (Deleted: this file's refusal of such a key, which
             * Runtime.lean getParams caught to leave the key out.) */
            v = ml_given_value(e, k, kind & 0xff, integer, handle);
            if (v == NULL && (kind & 0xff) == MOJOLEARN_VALUE_TREE) {
                v = ml_param_tree(e->state, k);
                if (v == NULL) why = t_err;
            } else if (v == NULL) {
                v = ml_v_int(handle != 0 ? handle : integer);
            }
    }
done:
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(v);
}

LEAN_EXPORT lean_obj_res ml_lean_param_names(b_lean_obj_arg est, uint8_t deep, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t len = 0, count = 0;
    ml_text_ctx c = {e->state, deep, NULL, &count};
    ml_enter(e);
    char *buf = ml_text_read(ml_tx_param_names, &c, "mojolearn_estimator_param_names", &len);
    ml_leave(e);
    if (buf == NULL) return ml_io_error_text(t_err);
    lean_object *names = ml_texts_of(buf, len);
    free(buf);
    return lean_io_result_mk_ok(names);
}

LEAN_EXPORT lean_obj_res ml_lean_clone(b_lean_obj_arg est, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t family = 0, clone = 0;
    ml_enter(e);
    int64_t rc = ml_estimator_clone(e->state, &family, &clone);
    lean_object *c = NULL;
    const char *why = NULL;
    /* a clone borrows the same lent memory (the header's LENT rule): it keeps the same Lean arrays */
    if (rc != 0) why = ml_core_text("mojolearn_estimator_clone", rc);
    else if ((c = ml_est_wrap(family, clone, e->kept, e->nkept)) == NULL) why = t_err;
    if (c != NULL) {
        /* the same values given and the same kept arrays (scikit-learn's clone keeps the parameters) */
        if (e->given != NULL) lean_inc(e->given);
        if (e->held != NULL) lean_inc(e->held);
        ml_est_hold(c, e->given, e->held);
    }
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(c);
}

/* lane forms-b round 2 (wiring-core's "state_family" / "handle_family"): a NEW state handle a function answered, of
 * member family `family`, as an Estimator object that owns it (freed once by its finalizer); 0 (a failed fit, no state)
 * is Value.none. Once per answered state. */
LEAN_EXPORT lean_obj_res ml_lean_adopt(int64_t family, int64_t handle, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    if (handle == 0) return lean_io_result_mk_ok(ml_v_none());
    if (family < 0) {
        /* a handle answered without its family (a function's scalar handle_of output read through the dynamic call:
           lm_corpus.prepare's corpus): the family of the class the core keeps for it (mojolearn_estimator_class, then
           mojolearn_estimator_describe), as the C runner's mc_take_states; once per adopted handle, off every loop */
        /* (the class: THE TEXT BUFFER PROTOCOL into a first buffer, one call when it fits as before; asked again at
         * the length the core answers past it: no cap of the adapter's own) */
        int64_t len = 0, kind = 0, n_params = 0;
        char first[256];
        char *longer = NULL;
        const char *cls = NULL;
        if (ml_estimator_class(handle, first, (int64_t)sizeof first, &len) == 0) {
            cls = first;
        } else if (len >= (int64_t)sizeof first && (longer = (char *)malloc((size_t)len + 1)) != NULL &&
                   ml_estimator_class(handle, longer, len + 1, &len) == 0) {
            cls = longer;
        }
        int known = cls != NULL && len > 0 && ml_estimator_describe(cls, &family, &kind, &n_params) == 0 && family >= 0;
        free(longer);
        if (!known) return ml_io_error_text(ml_fail("handle %lld is not a live state (no class)", (long long)handle));
    }
    lean_object *est = ml_est_wrap(family, handle, NULL, 0);
    if (est == NULL) return ml_io_error_text(t_err);
    return lean_io_result_mk_ok(ml_v_obj(V_ESTIMATOR, est));
}

/* lane forms-b round 2: the state handle an Estimator object holds (a function's answered handle compared with the
 * one the caller gave: the caller's own object is answered, never adopted twice) */
LEAN_EXPORT uint64_t ml_lean_state_handle(b_lean_obj_arg est) { return (uint64_t)ml_est_of(est)->state; }

LEAN_EXPORT lean_obj_res ml_lean_class(b_lean_obj_arg est, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    return lean_io_result_mk_ok(lean_mk_string(ml_est_of(est)->cls));
}

LEAN_EXPORT lean_obj_res ml_lean_digest(b_lean_obj_arg est, uint8_t training, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    char buf[128];
    int64_t len = 0;
    ml_enter(e);
    int64_t rc = training ? ml_member_training_digest(e->family, e->state, buf, sizeof buf, &len)
                          : ml_member_digest(e->family, e->state, buf, sizeof buf, &len);
    const char *why = rc != 0 ? ml_core_text(training ? "mojolearn_member_training_digest" : "mojolearn_member_digest", rc)
                              : NULL;
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(lean_mk_string_from_bytes(buf, (size_t)len));
}

/* (the device, vendor and mode words are the manifest's device_codes, vendor_codes and mode_codes, generated:
 * ml_device_name, ml_vendor_word, ml_mode_name in mojolearn_lean_words.h, "unknown" for a code it does not name; were
 * fixed tables ML_DEVICE_WORD, ML_VENDOR_WORD and ML_MODE_WORD here, which answered "?" for such a code) */
static lean_object *ml_words3(int64_t device, int64_t vendor, int64_t mode) {
    lean_object *a = ml_empty_array();
    a = lean_array_push(a, lean_mk_string(ml_device_name(device)));
    a = lean_array_push(a, lean_mk_string(ml_vendor_word(vendor)));
    a = lean_array_push(a, lean_mk_string(ml_mode_name(mode)));
    return a;
}

/* what the state runs on: #[device, vendor, mode] (Python's vendor_used / numeric_mode_used words) */
LEAN_EXPORT lean_obj_res ml_lean_used(b_lean_obj_arg est, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t device = -1, vendor = -1, mode = -1;
    ml_enter(e);
    int64_t rc = ml_member_used(e->family, e->state, &device, &vendor, &mode);
    const char *why = rc != 0 ? ml_core_text("mojolearn_member_used", rc) : NULL;
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(ml_words3(device, vendor, mode));
}

/* the loaded library's column: #[device, vendor, mode] */
LEAN_EXPORT lean_obj_res ml_lean_column(lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t device = -1, vendor = -1, mode = -1;
    int64_t rc = ml_core_column(&device, &vendor, &mode);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_core_column", rc));
    return lean_io_result_mk_ok(ml_words3(device, vendor, mode));
}

LEAN_EXPORT lean_obj_res ml_lean_version(lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    char buf[128];
    int64_t len = 0;
    int64_t rc = ml_core_version(buf, sizeof buf, &len);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_core_version", rc));
    return lean_io_result_mk_ok(lean_mk_string_from_bytes(buf, (size_t)len));
}

/* SAVES (the state blob, kind 0; a model file, kind 1): sized, then written by the core straight into the ByteArray
 * that is returned (the two calls back to back under the state's mutex: one operation of the state) */
LEAN_EXPORT lean_obj_res ml_lean_save(b_lean_obj_arg est, uint8_t model_file, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_est *e = ml_est_of(est);
    int64_t len = 0;
    lean_object *bytes = NULL;
    const char *why = NULL;
    ml_enter(e);
    int64_t rc = model_file ? ml_model_save(e->family, e->state, NULL, 0, &len)
                            : ml_state_save(e->family, e->state, NULL, 0, &len);
    if (rc == 0) {
        bytes = lean_alloc_sarray(1, (size_t)len, (size_t)len);
        rc = model_file ? ml_model_save(e->family, e->state, lean_sarray_cptr(bytes), len, &len)
                        : ml_state_save(e->family, e->state, lean_sarray_cptr(bytes), len, &len);
    }
    if (rc != 0) {
        why = ml_core_text(model_file ? "mojolearn_model_save" : "mojolearn_state_save", rc);
        if (bytes) lean_dec(bytes);
    }
    ml_leave(e);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(bytes);
}

/* LOADS: a state from a blob (kind 0) or a model file (kind 1), refused unless of class `expected` ("" any) */
LEAN_EXPORT lean_obj_res ml_lean_load_state(b_lean_obj_arg bytes, b_lean_obj_arg expected, uint8_t model_file,
                                            lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t family = 0, state = 0;
    int64_t rc = model_file ? ml_model_load_as(lean_sarray_cptr(bytes), (int64_t)lean_sarray_size(bytes),
                                               MOJOLEARN_DEVICE_DEFAULT, lean_string_cstr(expected), &family, &state)
                            : ml_state_load(lean_sarray_cptr(bytes), (int64_t)lean_sarray_size(bytes),
                                            MOJOLEARN_DEVICE_DEFAULT, lean_string_cstr(expected), &family, &state);
    lean_object *est = NULL;
    const char *why = NULL;
    if (rc != 0) why = ml_core_text(model_file ? "mojolearn_model_load_as" : "mojolearn_state_load", rc);
    else if ((est = ml_est_wrap(family, state, NULL, 0)) == NULL) why = t_err;
    /* ABI 15 (header: "an adapter reads them once after the load"): a model file's load warnings (a .npy header's
     * invalid escape: DeprecationWarning), held by the state until its first call or fit, printed once now */
    if (why == NULL && model_file) ml_notices(ml_est_of(est), 0);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(est);
}

/* (lane mrun-g3) THE FORMAT TAG of model file bytes, without loading (mojolearn_model_format; Python's model format
 * reader, C's capi_smoke member cases' save): THE TEXT BUFFER PROTOCOL, asked again with *len + 1 bytes when the
 * small buffer is short. Once per call; the bytes are read in place. */
LEAN_EXPORT lean_obj_res ml_lean_model_format(b_lean_obj_arg bytes, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t n = (int64_t)lean_sarray_size(bytes);
    ml_text_ctx c = {n, 0, n > 0 ? (const void *)lean_sarray_cptr(bytes) : NULL, NULL};
    char *buf = ml_text_read(ml_tx_model_format, &c, "mojolearn_model_format", NULL);
    if (buf == NULL) return ml_io_error_text(t_err);
    lean_object *out = lean_mk_string(buf);
    free(buf);
    return lean_io_result_mk_ok(out);
}

/* A function's required arrays (Runtime.functionRequiredArrays): the count of its arrays the core does not mark
 * optional (mojolearn_function_array), for the runners, as cpp/tests/conformance.cpp `required_arrays` */
LEAN_EXPORT lean_obj_res ml_lean_function_required_arrays(b_lean_obj_arg path, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t id = 0, n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0, flags = 0, n = 0;
    int64_t rc = ml_function_find(lean_string_cstr(path), &id);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_function_find", rc));
    rc = ml_function_describe(id, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_function_describe", rc));
    char name[1024];
    for (int64_t k = 0; k < n_arrays; k++) {  /* small-loop(the function's few arrays) */
        int64_t dtypes = 0, rank = 0, optional = 0;
        rc = ml_function_array(id, k, name, (int64_t)sizeof name, &dtypes, &rank, &optional);
        if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_function_array", rc));
        if (optional == 0) n++;
    }
    return lean_io_result_mk_ok(lean_box((size_t)n));
}

/* lane forms-c: one built table piece's words appended to `a` (Runtime.lean `tableWords` documents the layout) */
static lean_object *ml_piece_words(lean_object *a, const mojolearn_column *p) {
    int64_t dtype = -1, extent = -1;
    if (p->kind == MOJOLEARN_COLUMN_NUMBERS || p->kind == MOJOLEARN_COLUMN_CODES) {
        dtype = ((const mojolearn_strided *)p->data)->dtype;
        extent = ((const mojolearn_strided *)p->data)->extent0;
    }
    int64_t head[7] = {p->kind, p->feature, p->rows, p->flags, p->count, dtype, extent};
    for (int k = 0; k < 7; k++) a = lean_array_push(a, lean_box_uint64((uint64_t)head[k]));
    if (p->kind == MOJOLEARN_COLUMN_CELLS) {
        const uint8_t *tags = (const uint8_t *)p->data;
        const unsigned char *text = (const unsigned char *)p->text;
        for (int64_t r = 0; r < p->rows; r++) a = lean_array_push(a, lean_box_uint64((uint64_t)tags[r]));
        for (int64_t r = 0; r <= p->rows; r++) a = lean_array_push(a, lean_box_uint64((uint64_t)p->offsets[r]));
        for (int64_t i = 0; i < p->offsets[p->rows]; i++) a = lean_array_push(a, lean_box_uint64((uint64_t)text[i]));
    }
    if (p->kind == MOJOLEARN_COLUMN_CODES && p->count > 0) a = ml_piece_words(a, (const mojolearn_column *)p->aux);
    return a;
}

/* lane forms-c (for tests): THE TABLE X a Table NDArray is laid out as, read back without a core call */
LEAN_EXPORT lean_obj_res ml_lean_table_words(b_lean_obj_arg nd, lean_obj_arg world) {
    (void)world;
    ml_nd a;
    ml_scratch sc = {0};
    mojolearn_table *tb = NULL;
    const char *why = ml_nd_read_as(nd, &a, "X", 1);
    if (why == NULL && !a.table) why = ml_fail("tableWords: the NDArray is not a Table (Table.toNDArray)");
    if (why == NULL) why = ml_table_build(&a, &sc, &tb);
    if (why != NULL) {
        ml_sfree(&sc);
        return ml_io_error_text(why);
    }
    lean_object *out = ml_empty_array();
    int64_t head[3] = {tb->rows, tb->cols, tb->n_pieces};
    for (int k = 0; k < 3; k++) out = lean_array_push(out, lean_box_uint64((uint64_t)head[k]));
    for (int64_t j = 0; j < tb->n_pieces; j++) out = ml_piece_words(out, &tb->pieces[j]);
    ml_sfree(&sc);
    return lean_io_result_mk_ok(out);
}

/* the core words of a method by name (for tests and tools): #[op, fit_output, inputs, output, dtype, role, query] */
LEAN_EXPORT lean_obj_res ml_lean_method_info(b_lean_obj_arg cls, b_lean_obj_arg method, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    ml_slot s;
    const char *why = ml_resolve_method(lean_string_cstr(cls), lean_string_cstr(method), &s);
    if (why) return ml_io_error_text(why);
    int64_t words[7] = {s.op, s.fit_output, s.inputs, s.output, s.odtype, s.role, s.query};
    lean_object *a = ml_empty_array();
    for (int k = 0; k < 7; k++) a = lean_array_push(a, lean_box_uint64((uint64_t)words[k]));
    return lean_io_result_mk_ok(a);
}

/* ---- THE FUNCTIONS: each generated function's id and output table, found ONCE ---------------------------------- */

typedef struct ml_fslot {
    int resolved;
    int64_t id, n_outputs;    /* (lane thin6-g3: `flags` deleted; its one reader was the process lock's GIL_FREE test) */
    char **names;             /* visible output k's name */
    int64_t *kinds;           /* MOJOLEARN_OUTPUT_KIND_* */
} ml_fslot;

/* The function slots: the method slots' chunked table (ml_slot_at), so a slot's address never moves */
static ml_fslot *g_fslot_chunks[ML_SLOT_CHUNKS];

static ml_fslot *ml_fslot_at(uint32_t slot, int make) {
    uint32_t c = slot / ML_SLOT_CHUNK;
    if (c >= ML_SLOT_CHUNKS) return NULL;
    ml_fslot *chunk = __atomic_load_n(&g_fslot_chunks[c], __ATOMIC_ACQUIRE);
    if (chunk == NULL && make) {
        chunk = (ml_fslot *)calloc(ML_SLOT_CHUNK, sizeof(ml_fslot));
        if (chunk == NULL) return NULL;
        __atomic_store_n(&g_fslot_chunks[c], chunk, __ATOMIC_RELEASE);
    }
    return chunk == NULL ? NULL : &chunk[slot % ML_SLOT_CHUNK];
}

static const char *ml_resolve_function(const char *path, ml_fslot *f) {
    int64_t id = 0, n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0, flags = 0;
    int64_t rc = ml_function_find(path, &id);
    if (rc != 0) return ml_core_text("mojolearn_function_find", rc);
    rc = ml_function_describe(id, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags);
    if (rc != 0) return ml_core_text("mojolearn_function_describe", rc);
    char **names = (char **)calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(char *));
    int64_t *kinds = (int64_t *)calloc((size_t)(n_outputs ? n_outputs : 1), sizeof(int64_t));
    if (names == NULL || kinds == NULL) {
        free(names);
        free(kinds);
        return ml_fail("out of memory");
    }
    for (int64_t k = 0; k < n_outputs; k++) {  /* small-loop(the function's outputs, once per slot) */
        int64_t words[3] = {0, 0, 0};  /* kind, dtype, rank */
        ml_text_ctx c = {id, k, NULL, words};
        names[k] = ml_text_read(ml_tx_function_output, &c, "mojolearn_function_output", NULL);
        if (names[k] == NULL) {
            for (int64_t j = 0; j < k; j++) free(names[j]);
            free(names);
            free(kinds);
            return t_err;
        }
        kinds[k] = words[0];
    }
    f->id = id;
    f->n_outputs = n_outputs;
    f->names = names;
    f->kinds = kinds;
    f->resolved = 1;
    return NULL;
}

/* The function slot (kept for the process; the dynamic API's ML_NO_SLOT resolves into `tmp`, freed by the caller) */
static const char *ml_fslot_of(uint32_t slot, const char *path, ml_fslot **out, ml_fslot *tmp) {
    if (slot == ML_NO_SLOT) {
        memset(tmp, 0, sizeof *tmp);
        const char *why = ml_resolve_function(path, tmp);
        *out = tmp;
        return why;
    }
    ml_fslot *f = ml_fslot_at(slot, 0);
    if (f != NULL && __atomic_load_n(&f->resolved, __ATOMIC_ACQUIRE)) {
        *out = f;  /* resolved: written once, its address never moves (no lock) */
        return NULL;
    }
    pthread_mutex_lock(&g_slot_lock);
    f = ml_fslot_at(slot, 1);
    const char *why = NULL;
    if (f == NULL) {
        memset(tmp, 0, sizeof *tmp);  /* (the caller reads *out: an empty slot, never NULL) */
        *out = tmp;
        why = ml_fail("function slot %u is beyond the adapter's table, or out of memory", (unsigned)slot);
    } else {
        if (!f->resolved) {
            ml_fslot fresh;
            memset(&fresh, 0, sizeof fresh);
            why = ml_resolve_function(path, &fresh);
            if (why == NULL) {
                fresh.resolved = 0;
                *f = fresh;
                __atomic_store_n(&f->resolved, 1, __ATOMIC_RELEASE);  /* published after its words */
            }
        }
        *out = f;
    }
    pthread_mutex_unlock(&g_slot_lock);
    return why;
}

static void ml_fslot_drop(ml_fslot *f) {
    for (int64_t k = 0; k < f->n_outputs; k++) free(f->names[k]);
    free(f->names);
    free(f->kinds);
}

/* ONE FUNCTION CALL: arrays as (key, Option NDArray) in the signature's order (an absent optional one none; a list's
 * items under its key repeated), values by name. The outputs the core sizes before the call are allocated as Lean
 * arrays and written by the core in place; the rest come from the RESULT (lane adapters-thin, K3: an output the core
 * cut or listed is read nested under its name). One output: itself; several: Value.fields. `tree_items`: an array inside
 * a nested value is item k of the call's "items" list (K5, digest(value)). */
static lean_obj_res ml_function_body(uint32_t slot, b_lean_obj_arg path, b_lean_obj_arg arrays, b_lean_obj_arg values,
                                     int tree_items);

LEAN_EXPORT lean_obj_res ml_lean_function(uint32_t slot, b_lean_obj_arg path, b_lean_obj_arg arrays,
                                          b_lean_obj_arg values, lean_obj_arg world) {
    (void)world;
    return ml_function_body(slot, path, arrays, values, 0);
}

/* (Deleted, lane w630a 2026-12-23: ml_lean_function_shaped, Runtime.functionShaped's entry for a function whose output
 * is one RESULT field per key, genfix4 G4-1, whose one user was read_h5ad's elements; read_h5ad answers a
 * SingleCellData now, task L7.) */

static lean_obj_res ml_function_body(uint32_t slot, b_lean_obj_arg path, b_lean_obj_arg arrays, b_lean_obj_arg values,
                                     int tree_items) {
    ML_ENSURE();
    ml_scratch sc = {0};
    ml_pack pk;
    ml_nest nest;  /* (lane adapters-thin: a nested output's names, opened at its first read) */
    memset(&nest, 0, sizeof nest);
    ml_fslot tmp, *f = NULL;
    const char *why = NULL;
    lean_object *answer = NULL;
    int64_t result = 0, no = 0, n_values = 0, rc = 0;
    int64_t *dranks = NULL, *dshapes_w = NULL, *ddtypes = NULL, *dforms = NULL;
    void **dsts = NULL;
    const int64_t **dshapes = NULL;
    lean_object **outs = NULL;
    double *vals = NULL;
    memset(&tmp, 0, sizeof tmp);
    /* (lane last-g3: the call's arrays are THE ARRAY BLOCK, ml_block_opt_pairs, the one describer every call uses;
     * was a second inline describer here: keys / pointers / ranks / extents / dtypes in scratch) */
    ml_block blk;
    memset(&blk, 0, sizeof blk);
    if ((why = ml_block_opt_pairs(&blk, &sc, arrays)) != NULL) goto done;
    /* lane del-g3 (core12 last-g3 5): an array inside a function value goes into the same block after the call's own
     * arrays, its TREE node naming its position (mojolearn_function_call reads a TREE's ARRAY nodes as the call's
     * arrays: core/member_param_tree.mojo; a reader that takes none refuses it in its words). Was refused here. */
    if ((why = ml_pack_values(&pk, values, 0, tree_items, &blk, NULL, &sc)) != NULL) goto done;
    ml_block_seal(&blk);
    int64_t na;
    na = (int64_t)blk.n;
    if ((why = ml_fslot_of(slot, lean_string_cstr(path), &f, &tmp)) != NULL) goto done;
    no = f->n_outputs;
    dranks = (int64_t *)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(int64_t));
    dshapes_w = (int64_t *)ml_salloc(&sc, (size_t)(no ? no : 1) * 8 * sizeof(int64_t));
    ddtypes = (int64_t *)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(int64_t));
    dforms = (int64_t *)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(int64_t));
    dsts = (void **)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(void *));
    dshapes = (const int64_t **)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(int64_t *));
    outs = (lean_object **)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(lean_object *));
    vals = (double *)ml_salloc(&sc, (size_t)(no ? no : 1) * sizeof(double));
    if (!dranks || !dshapes_w || !ddtypes || !dforms || !dsts || !dshapes || !outs || !vals) {
        why = ml_fail("out of memory");
        goto done;
    }
    /* (lane thin6-g3: no lock here; the core's function_run takes the process lock for the call) */
    /* lane behind-c-b (E4, mojolearn_function_call_form): every output sized AND formed for these values and arrays in
     * one call (an output whose dtype follows an input array answered in it, for every function):
     * MOJOLEARN_CALL_FORM_DST a dst to allocate, _RESULT read from the RESULT, _NONE absent for these values, _SCALAR a
     * number in `values`. (Deleted: the mojolearn_function_outputs call, the generated `follows` word and its
     * mojolearn_function_output_dtypes call, the kind / dtype -1 / rank -1 / unknown-extent dst rule, the RESULT's
     * "@present" read after the call.) Lane w691 (ABI 17): given the block the call takes, its addresses included, so
     * the core reads a described array's element dtype and a DLPack tensor's shape itself. */
    rc = ml_function_call_form(f->id, pk.n, pk.keys, pk.kinds, pk.numbers, pk.integers, pk.texts, pk.tuples,
                               pk.handles, na, blk.keys, blk.ptrs, blk.ranks, blk.shapes, blk.dtypes, dranks, dshapes_w,
                               ddtypes, dforms);
    if (rc != 0) {
        why = ml_core_text("mojolearn_function_call_form", rc);
        goto done;
    }
    for (int64_t k = 0; k < no; k++) {
        dshapes[k] = dshapes_w + 8 * k;
        dsts[k] = NULL;
        outs[k] = NULL;
        if (f->kinds[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            n_values++;
            continue;
        }
        /* (a dst where the core forms one and Lean has an NDArray of its dtype, `ml_tag_of_code`) */
        if (dforms[k] == MOJOLEARN_CALL_FORM_DST && ml_tag_of_code(ddtypes[k]) >= 0 &&
            ddtypes[k] != MOJOLEARN_DTYPE_TEXT) {
            int64_t bytes = 0;
            int64_t one = 1;
            lean_object *nd = ml_nd_alloc(ddtypes[k], dranks[k] ? (int)dranks[k] : 1,
                                          dranks[k] ? dshapes_w + 8 * k : &one, &dsts[k], &bytes);
            if (nd == NULL) {
                why = t_err;
                goto done;
            }
            outs[k] = nd;
        }
    }
    for (int64_t j = 0; j < n_values; j++) vals[j] = NAN;
    rc = ml_function_call(f->id, pk.n, pk.keys, pk.kinds, pk.numbers, pk.integers, pk.texts, pk.tuples, pk.handles,
                          na, blk.keys, blk.ptrs, blk.ranks, blk.shapes, blk.dtypes, no, dsts, dranks, dshapes, ddtypes,
                          n_values ? vals : NULL, n_values, &result);
    /* (lane predict-cache: a function may fit or change the estimators it is given: the kept forms go stale) */
    ml_state_may_change();
    if (rc != 0) {
        why = ml_core_text("mojolearn_function_call", rc);
        /* the warnings it gave before its refusal are the refusal RESULT's: written as every call's, not left as the
         * last lines of the text (in t_err) */
        int64_t told = 0;
        if (ml_core_last_error_result(&told) == 0 && told != 0) {
            ml_notices(NULL, told);
            (void)ml_result_free(told);
        }
        char *lines = strstr(t_err, "\n@notice: ");
        if (lines != NULL) *lines = '\0';
        goto done;
    }
    if (result != 0) ml_notices(NULL, result);
    /* An output absent for these values is Lean's none: never the NaN its scalar place holds, never a dst the core did
     * not write. Absent BEFORE the call: MOJOLEARN_CALL_FORM_NONE (lane behind-c-b, E4). Absent only AFTER it (a
     * "none_when_result" scalar: CatBoost's learning_rate when has_rate is 0; an "entry_omits" array: lfilter's zf
     * without zi): the RESULT's form field "@present" (one uint8 per visible output, in mojolearn_function_output's
     * order; kept only when one is absent). Audit of lane behind-c-b: restored (a SCALAR keeps its slot whether it exists
     * or not). One test per call; the bytes read once. */
    const uint8_t *present = NULL;
    int64_t present_count = 0;
    lean_object **borrowed = NULL;
    if (result != 0 && no > 0) {
        if (ml_dir_load(result) != 0) { why = t_err; goto done; }
        for (int64_t i = t_dir.form[1]; i < t_dir.listed; i++) {
            const char *field = ml_dir_name(i);
            if (!strcmp(field, "@present")) {
                present = (const uint8_t *)ml_dir_bytes(i, &present_count);
            } else if (!strncmp(field, "@given.", 7)) {
                int64_t n = 0;
                const char *param = (const char *)ml_dir_bytes(i, &n);
                if (borrowed == NULL) borrowed = (lean_object **)ml_salloc(&sc, (size_t)no * sizeof *borrowed);
                if (borrowed == NULL) { why = ml_fail("out of memory"); goto done; }
                for (int64_t k = 0; k < no; k++) {
                    if (strcmp(field + 7, f->names[k])) continue;
                    for (size_t g = 0; g < lean_array_size(values); g++) {
                        lean_object *pair = lean_array_get_core(values, g);
                        if (param != NULL && !strcmp(param, lean_string_cstr(lean_ctor_get(pair, 0)))) {
                            borrowed[k] = lean_ctor_get(pair, 1);
                            break;
                        }
                    }
                    if (borrowed[k] == NULL || lean_is_scalar(borrowed[k]) || lean_obj_tag(borrowed[k]) != V_ESTIMATOR) {
                        why = ml_fail("missing caller model for %s", field);
                        goto done;
                    }
                    break;
                }
            }
        }
    }
    lean_object *fields;
    fields = ml_empty_array();
    int64_t j;
    j = 0;
    for (int64_t k = 0; k < no; k++) {
        lean_object *v = NULL;
        if (dforms[k] == MOJOLEARN_CALL_FORM_NONE || (present != NULL && k < present_count && present[k] == 0)) {
            if (f->kinds[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) j++;  /* (its place in `values`) */
            if (outs[k] != NULL) {
                lean_dec(outs[k]);
                outs[k] = NULL;
            }
            v = ml_v_none();
        } else if (f->kinds[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            double x = vals[j++];
            if (borrowed != NULL && borrowed[k] != NULL) {
                v = borrowed[k];
                lean_inc(v);
            } else if (result != 0 && ml_result_has(result, f->names[k])) v = ml_result_field(result, f->names[k]);
            /* lane thin6-g3 (thin6-core M3): a flag the core answers as MOJOLEARN_DTYPE_BOOL (its value word 0 / 1) is
             * Lean's Bool; read from the core's dtype word (was Runtime.lean `boolsOf` by the plan's names) */
            else if (ddtypes[k] == MOJOLEARN_DTYPE_BOOL) v = ml_v_bool(x != 0.0);
            else v = ml_v_float(x);
        } else if (outs[k] != NULL) {
            if (dranks[k] == 0) {
                v = ml_rank0_value(ddtypes[k], dsts[k]);
                if (v != NULL) lean_dec(outs[k]);
                else v = ml_v_obj(V_ARRAY, outs[k]);
            } else {
                v = ml_v_obj(V_ARRAY, outs[k]);
            }
            outs[k] = NULL;
        } else if (result != 0 && f->names[k] != NULL) {
            /* the field, or (lane adapters-thin, K3) the output the core cut / listed, nested under its name */
            v = ml_result_output(&nest, result, f->names[k]);
        } else {
            v = ml_v_none();
        }
        if (v == NULL) {
            lean_dec(fields);
            why = t_err;
            goto done;
        }
        fields = lean_array_push(fields, ml_pair(lean_mk_string(f->names[k]), v));
    }
    if (result != 0) {
        /* every public RESULT field no output names, by its own name, as the C runner reads any field (the Mojo
         * adapter's every_field; the Go and Rust function calls): lowbit.pack's w and b, deeponet_backward's
         * branch_weights_0 (was "no output"); a field under a named output (a CSR's graph.indptr) is read with it */
        if ((fields = ml_result_unnamed(result, f->names, no, fields)) == NULL) {
            why = t_err;
            goto done;
        }
    }
    if (lean_array_size(fields) == 1) {
        answer = lean_ctor_get(lean_array_get_core(fields, 0), 1);
        lean_inc(answer);
        lean_dec(fields);
    } else {
        answer = ml_v_obj(V_FIELDS, fields);
    }
done:
    /* outputs allocated for a call that then refused (ml_salloc zeroes, so an unset place is NULL) */
    for (int64_t k = 0; outs != NULL && k < no; k++) {
        if (outs[k] != NULL) lean_dec(outs[k]);
    }
    ml_nest_close(&nest);
    ml_result_release(result);
    if (f == &tmp && tmp.resolved) ml_fslot_drop(&tmp);
    ml_block_free(&blk);
    ml_sfree(&sc);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(answer);
}

/* (Deleted, lane adapters-thin K5: THE STRUCTURE ENCODER, ml_text / ml_put / ml_putf / ml_puthex / ml_put_text /
 * ml_put_float / ml_digest_walk, which wrote digest(value)'s structure text. The value now goes as ONE TREE (the call's
 * one tree packer, ml_tree_walk with `items`: MOJOLEARN_TREE_BYTES / _RECORD / _OTHER leaves, arrays as the items
 * list); the core writes the structure text from it: core/runtime_digest_value.mojo.) */

/* The arrays inside a value, in ml_tree_walk's pre-order (each NDArray once, pushed onto *items) */
static void ml_tree_items(lean_object **items, b_lean_obj_arg v) {
    if (lean_is_scalar(v)) return;
    unsigned tag = lean_obj_tag(v);
    switch (tag) {
        case V_ARRAY: {
            lean_object *nd = lean_ctor_get(v, 0);
            lean_inc(nd);
            *items = lean_array_push(*items, nd);
            return;
        }
        case V_LIST:
        case V_TUPLE: {
            lean_object *a = lean_ctor_get(v, 0);
            for (size_t i = 0; i < lean_array_size(a); i++) ml_tree_items(items, lean_array_get_core(a, i));
            return;
        }
        case V_MAP:
        case V_FIELDS:
        case V_RECORD: {
            lean_object *a = lean_ctor_get(v, tag == V_RECORD ? 1 : 0);
            for (size_t i = 0; i < lean_array_size(a); i++) {
                lean_object *p = lean_array_get_core(a, i);
                if (tag == V_MAP) ml_tree_items(items, lean_ctor_get(p, 0));
                ml_tree_items(items, lean_ctor_get(p, 1));
            }
            return;
        }
        case V_TREE: ml_tree_items(items, lean_ctor_get(v, 0)); return;
        default: return;
    }
}

/* A FUNCTION WHOSE ONE ARGUMENT TRAVELS AS ONE TREE (lane adapters-thin K5, plan `tree_filled`: the digest of any
 * value): a numeric array (float32 / float64 / int32 / int64) goes whole as `source`; any other value as ONE TREE under
 * the structure param (`param_key`), the arrays inside it the list `array_key` (an ARRAY node's word is its index).
 * Then the one function call. */
LEAN_EXPORT lean_obj_res ml_lean_function_filled(uint32_t slot, b_lean_obj_arg path, b_lean_obj_arg source,
                                                 b_lean_obj_arg array_key, b_lean_obj_arg param_key, b_lean_obj_arg value,
                                                 b_lean_obj_arg values, lean_obj_arg world) {
    lean_object *arrays = ml_empty_array(), *vals = NULL;
    if (lean_obj_tag(value) == V_ARRAY) {
        ml_nd a;
        /* (lane w669, task L2 (B): a TEXT array, NDArray.ofStrings' list of str, goes whole too: the core's text
         * digest, the same as Python's digest of the list) */
        if (ml_nd_read(lean_ctor_get(value, 0), &a, lean_string_cstr(source)) == NULL && !a.sparse &&
            (a.dtype == MOJOLEARN_DTYPE_F32 || a.dtype == MOJOLEARN_DTYPE_F64 || a.dtype == MOJOLEARN_DTYPE_I32 ||
             a.dtype == MOJOLEARN_DTYPE_I64 || a.dtype == MOJOLEARN_DTYPE_TEXT)) {
            lean_object *nd = lean_ctor_get(value, 0);
            lean_inc(nd);
            lean_inc(source);
            arrays = lean_array_push(arrays, ml_pair(source, ml_v_obj(1, nd)));   /* Option.some */
            lean_obj_res r = ml_lean_function(slot, path, arrays, values, world);
            lean_dec(arrays);
            return r;
        }
    }
    lean_object *items = ml_empty_array();
    ml_tree_items(&items, value);
    for (size_t i = 0; i < lean_array_size(items); i++) {
        lean_object *nd = lean_array_get_core(items, i);
        lean_inc(nd);
        lean_inc(array_key);
        arrays = lean_array_push(arrays, ml_pair(array_key, ml_v_obj(1, nd)));
    }
    lean_dec(items);
    vals = lean_alloc_array(0, lean_array_size(values) + 1);
    for (size_t j = 0; j < lean_array_size(values); j++) {
        lean_object *p = lean_array_get_core(values, j);
        lean_inc(p);
        vals = lean_array_push(vals, p);
    }
    lean_inc(param_key);
    lean_inc(value);
    vals = lean_array_push(vals, ml_pair(param_key, ml_v_obj(V_TREE, value)));
    (void)world;
    lean_obj_res r = ml_function_body(slot, path, arrays, vals, 1);
    lean_dec(arrays);
    lean_dec(vals);
    return r;
}

/* The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's words): an
 * Int64 (boxed as IO's result). Once per verify call that names a test. */
LEAN_EXPORT lean_obj_res ml_lean_verify_lane(b_lean_obj_arg test, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t lane = 0;
    int64_t rc = ml_verify_find(lean_string_cstr(test), &lane);
    if (rc != 0) return ml_io_error_text(ml_core_text("mojolearn_verify_find", rc));
    return lean_io_result_mk_ok(lean_box_uint64((uint64_t)lane));
}

/* THE CORE VERIFY: the report (coverage 0; flags 0 or MOJOLEARN_VERIFY_FLAG_TAMPER) or the coverage listing, as the
 * RESULT's columns (Value.fields of name -> texts / an int64 NDArray); the core holds the process lock for it */
LEAN_EXPORT lean_obj_res ml_lean_verify(uint8_t coverage, uint32_t flags, int64_t lane, lean_obj_arg world) {
    (void)world;
    ML_ENSURE();
    int64_t result = 0;
    /* `lane`: the generated verify's (the manifest's verify_all, or what ml_lean_verify_lane answered) */
    int64_t rc = coverage ? ml_verify_coverage(&result) : ml_verify_run(lane, (int64_t)flags, &result);
    lean_object *v = NULL;
    const char *why = NULL;
    if (rc != 0) why = ml_core_text(coverage ? "mojolearn_verify_coverage" : "mojolearn_verify_run", rc);
    else if ((v = ml_result_value(result, 0)) == NULL) why = t_err;
    ml_result_release(result);
    if (why) return ml_io_error_text(why);
    return lean_io_result_mk_ok(v);
}

/* ---- NDArray reads (no core call) -------------------------------------------------------------------------------- */

/* the buffer's bytes: the ByteArray itself (no copy), a FloatArray's doubles copied once into one */
LEAN_EXPORT lean_obj_res ml_lean_nd_bytes(b_lean_obj_arg nd) {
    lean_object *store = ml_buf_store(lean_ctor_get(nd, 0));
    if (store == NULL) return lean_alloc_sarray(1, 0, 0);   /* a sparse NDArray: its parts hold the bytes */
    if (lean_sarray_elem_size(store) == 1) {
        lean_inc(store);
        return store;
    }
    size_t nb = lean_sarray_size(store) * lean_sarray_elem_size(store);
    lean_object *b = lean_alloc_sarray(1, nb, nb);
    memcpy(lean_sarray_cptr(b), lean_sarray_cptr(store), nb);
    return b;
}

/* element i (row-major) as a Float: exact for every dtype but int64 / uint64 beyond 2^53; NaN for TEXT, complex,
 * half precision or an index past the end */
LEAN_EXPORT double ml_lean_nd_float(b_lean_obj_arg nd, size_t i) {
    ml_nd a;
    if (ml_nd_read(nd, &a, "NDArray") != NULL || a.sparse || (int64_t)i >= a.count) return NAN;
    const char *p = (const char *)a.data + i * (size_t)a.esize;
    switch (a.dtype) {
        case MOJOLEARN_DTYPE_F32: return (double)*(const float *)p;
        case MOJOLEARN_DTYPE_F64: return *(const double *)p;
        case MOJOLEARN_DTYPE_I32: return (double)*(const int32_t *)p;
        case MOJOLEARN_DTYPE_I64:
        case MOJOLEARN_DTYPE_DATETIME:
        case MOJOLEARN_DTYPE_TIMEDELTA:
        case MOJOLEARN_DTYPE_DATETIME_NS: return (double)*(const int64_t *)p;
        case MOJOLEARN_DTYPE_U8:
        case MOJOLEARN_DTYPE_BOOL: return (double)*(const uint8_t *)p;
        case MOJOLEARN_DTYPE_U32: return (double)*(const uint32_t *)p;
        case MOJOLEARN_DTYPE_I8: return (double)*(const int8_t *)p;
        case MOJOLEARN_DTYPE_I16: return (double)*(const int16_t *)p;
        case MOJOLEARN_DTYPE_U16: return (double)*(const uint16_t *)p;
        case MOJOLEARN_DTYPE_U64: return (double)*(const uint64_t *)p;
        default: return NAN;
    }
}

/* element i of an integer array as an Int64 (0 for any other dtype or past the end) */
LEAN_EXPORT uint64_t ml_lean_nd_int(b_lean_obj_arg nd, size_t i) {
    ml_nd a;
    if (ml_nd_read(nd, &a, "NDArray") != NULL || a.sparse || (int64_t)i >= a.count) return 0;
    const char *p = (const char *)a.data + i * (size_t)a.esize;
    switch (a.dtype) {
        case MOJOLEARN_DTYPE_I32: return (uint64_t)(int64_t)*(const int32_t *)p;
        case MOJOLEARN_DTYPE_I64:
        case MOJOLEARN_DTYPE_DATETIME_NS:
        case MOJOLEARN_DTYPE_DATETIME:
        case MOJOLEARN_DTYPE_TIMEDELTA:
        case MOJOLEARN_DTYPE_U64: return *(const uint64_t *)p;
        case MOJOLEARN_DTYPE_U8:
        case MOJOLEARN_DTYPE_BOOL: return *(const uint8_t *)p;
        case MOJOLEARN_DTYPE_U32: return *(const uint32_t *)p;
        case MOJOLEARN_DTYPE_I8: return (uint64_t)(int64_t)*(const int8_t *)p;
        case MOJOLEARN_DTYPE_I16: return (uint64_t)(int64_t)*(const int16_t *)p;
        case MOJOLEARN_DTYPE_U16: return *(const uint16_t *)p;
        default: return 0;
    }
}

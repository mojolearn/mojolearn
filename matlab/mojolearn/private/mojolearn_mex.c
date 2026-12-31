/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
 *
 * mojolearn_mex.c: THE MATLAB ADAPTER'S ONE MEX GATEWAY over the core's flat C API (capi/mojolearn_core.h, ABI 11; lane
 * matlab-adapter, 2026-12-06). Written against the C Matrix API only (mex.h, matrix.h: no C++ MEX
 * API), so the same file builds with MATLAB's `mex` and with GNU Octave's `mkoctfile --mex` (build_mojolearn.m passes
 * -DML_OCTAVE there). Nothing here names an estimator, a parameter, a default, a choice, a word position or where an
 * attribute is stored: estimators are made BY NAME from named values (mojolearn_estimator_new_with_handles: the core's
 * defaults, checks, refusal texts and stages), fitted and called by the operation words the core gives for each method,
 * and their attributes read BY NAME. The MATLAB classes that call this gateway are generated from
 * capi/mojolearn_api.json (tools/ops/adapter_templates/matlab_template.py) over the hand-written +mojolearn/Model.m.
 *
 * THE RUNTIME'S FIVE DUTIES (capi/README.md "ADDING A LANGUAGE"):
 *   1. load and check: the core library of the chosen column is opened ONCE (dlopen, after its two Mojo runtime
 *      libraries by full path, as the Julia and ctypes adapters do), every C entry resolved ONCE into a typed pointer
 *      (`ml_*` below: nothing is looked up by name per call), the library's ABI version and schema hash compared with
 *      this header's, and (command 'load') with the hash the generated MATLAB classes were made from;
 *   2. values: a MATLAB value becomes one named value (`ml_named_of`) by the manifest parameter's value type, packed
 *      once per call;
 *   3. arrays in and out AS MATLAB HOLDS THEM: X, y and the weights are passed by pointer, column-major, with
 *      MOJOLEARN_LAYOUT_COLUMN_MAJOR (the core casts them once over the host's cores); every output and attribute is
 *      allocated here as the MATLAB array it becomes and written by the core in MATLAB's layout and in the core's own
 *      dtype (a float32 output is a `single`, an int32 one an `int32`). The copies this file makes, each once per call
 *      at the boundary and never per element in interpreted code: a logical or a narrow integer X / y / weights widened
 *      to double; a rank-3 X reordered into the core's X3 form; an ARRAY / INTEGERS named value made row-major (the
 *      value encoding is row-major); a function array of rank above 2 made row-major; complex data interleaved; text
 *      labels packed into one UTF-8 buffer; a table's text cells laid out once as its CELLS pieces (lane forms-c, THE
 *      TABLE X, `ml_table_of`: its numbers and codes lent by pointer); and the reverse for outputs the core cannot write in MATLAB's layout (rank
 *      above 2, complex, uint8 / int8 / uint32 fields).
 *   4. errors: a nonzero return becomes a MATLAB error whose identifier is `mojolearn:<class word>` (the Python
 *      exception class every core refusal starts with: mojolearn:ValueError, mojolearn:TypeError, ...) and whose
 *      message is the core's full text; this file's own refusals are `mojolearn:adapter`. The text is read on the
 *      thread whose call refused, at once, and a RESULT handle held is freed after the text is read and before the
 *      error is raised (audit-a2-r: never the other way round). mxMalloc'd scratch is reclaimed by MATLAB when the
 *      MEX function returns or raises, so nothing leaks when mexErrMsgIdAndTxt jumps out.
 *   5. lifetime: the core owns the state; a mojolearn.Model handle object holds its handle and its `delete` frees it
 *      once (command 'free', which never raises: a destructor must not). The core library is never closed, and the
 *      MEX locks itself in memory once the library is loaded (mexLock: `clear mex` / `clear all` do not unload it
 *      while models may hold handles of its library).
 *
 * THREADS (capi/mojolearn_core.h "THREADS"): MATLAB and Octave call a MEX function from their one interpreter thread,
 * one call at a time (a thread-based pool cannot run MEX functions; a process-based pool is another process with its own
 * library), so every rule the header leaves to the caller holds by construction: one state is used by one thread. The
 * PROCESS-WIDE LOCK is the core's (core/process_lock.mojo): the core takes it itself for every call that names a state
 * of a kind without MOJOLEARN_GIL_FREE, every function call, every load, a meta-estimator's construction and the
 * verify. mojolearn_model_save's sizing and copy calls are made back to back inside one command, the one operation of
 * the state the header asks for. This file holds no lock and starts no thread.
 *
 * COST: every command is one public call: one or two core calls (an output's size, then the call) and the allocation of
 * its MATLAB result. Nothing here loops over the data except the boundary copies listed in duty 3.
 *
 * OCTAVE (built with -DML_OCTAVE): Octave's char arrays hold UTF-8 bytes (mxArrayToString / mxCreateString are the
 * conversion), MATLAB's hold UTF-16 code units (converted here, `ml_utf8` / `ml_str`); Octave has no
 * mxCreateUninitNumericArray, so its outputs are allocated zero-filled (one more pass over each output's memory, Octave
 * only). Not used anywhere, for Octave's sake: the interleaved-complex API (-R2018a: mxGetComplexDoubles; this file uses
 * the separate real / imaginary parts of mxGetData / mxGetImagData, the default API of both), mxArrayToUTF8String,
 * mxGetProperty (classdef objects never reach this file: +mojolearn/Model.m turns a nested model into its handle first),
 * the C++ MEX API.
 *
 * PLATFORMS: Linux and macOS (dlopen). Windows has no dlopen here and is refused at build time.
 */
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "mex.h"
/* MATLAB's matrix.h is the C Matrix API; Octave's file of that name is a C++ header (its mex.h declares the whole
   C API), so it is not included there. octave_mex_h is Octave's own include guard. */
#if !defined(octave_mex_h)
#include "matrix.h"
#endif

#include "mojolearn_core.h"

/* ABI 13 (wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md A3.3): the BYTES value kind, until the header in use declares it */
#ifndef MOJOLEARN_VALUE_BYTES
#define MOJOLEARN_VALUE_BYTES 15
#endif

#if defined(_WIN32)
#error "mojolearn_mex.c loads the core library with dlopen: Linux and macOS only"
#endif

/* build_mojolearn.m writes the directories it built against into this header beside the source (a build output, not
 * committed: .gitignore) and passes -DML_HAVE_PATHS; the environment's MOJOLEARN_LIB_DIR / _RUNTIME_LIB_DIR win over
 * them at load */
#ifdef ML_HAVE_PATHS
#include "mojolearn_mex_paths.h"
#endif
/* the manifest's words (ml_vendor_word, ml_device_name, ml_mode_name, ml_category_name), its state-keeping operations
 * (ml_op_keeps_state) and ML_ENTRIES, the core functions this file calls (generated: tools/ops/gen_adapters.py --lang
 * matlab) */
#include "mojolearn_mex_words.h"

#ifndef ML_DEFAULT_LIB_DIR
#define ML_DEFAULT_LIB_DIR ""
#endif
#ifndef ML_DEFAULT_RUNTIME_LIB_DIR
#define ML_DEFAULT_RUNTIME_LIB_DIR ""
#endif

#if defined(__APPLE__)
#define ML_EXT ".dylib"
#else
#define ML_EXT ".so"
#endif

/* The first buffer a name the core answers is read into (ML_TEXT_READ asks again at the length the core answers), and
 * the buffer of mojolearn_estimator_method_output's output names (that entry answers no length: a name that does not
 * fit is refused by the core in words naming the bytes it needs). Names MATLAB passes are never capped. */
#define ML_NAME_FIRST 128
#define ML_PATH_CAP 4096
#define ML_RANK_MAX MOJOLEARN_FUNCTION_RANK_MAX

/* ---- 1. the C entries: one typed pointer each, resolved ONCE at load (dlsym); __typeof__ of the header's own
 * prototype, so every call below is type-checked against capi/mojolearn_core.h. The list, ML_ENTRIES, is GENERATED
 * into mojolearn_mex_words.h from the core functions this file calls (`ml_<name>(`: tools/ops/adapter_templates/
 * r_glue.py `adapter_entries`); a new call here is listed by rerunning python3 tools/ops/gen_adapters.py --lang matlab
 * (its --check fails until then) ------------------------------------------------------------------------------------ */

#define ML_DECLARE(name) static __typeof__(&mojolearn_##name) ml_##name = NULL;
ML_ENTRIES(ML_DECLARE)
#undef ML_DECLARE

static void *g_lib = NULL;              /* the core library, never closed */
static char *g_lib_name = NULL;         /* its name (mojolearn_core, or mojolearn_core_<target>_<mode>), held whole */
static char g_lib_path[ML_PATH_CAP];    /* its path */
static char *g_use = NULL;              /* the name `use` chose before the load (NULL none), held whole */

/* ---- what an error would leak: the core handles THIS COMMAND holds that no MATLAB value owns yet ----------------
 * mexErrMsgIdAndTxt does not return: mxMalloc'd scratch and unreturned mxArrays are reclaimed by MATLAB, but a core
 * handle is not. A command that mints a RESULT (mojolearn_member_call_named, mojolearn_function_call,
 * mojolearn_estimator_result) or reads NEW state handles out of one (an ESTIMATOR field, a handle-valued attribute)
 * registers them here; every error path of this file (ml_fail, ml_raise_core*) frees them first, and mexFunction forgets
 * them when the command returns (its outputs then carry the states, which +mojolearn/Model.m adopts). Lane
 * adopt-r-matlab: a command that leaves the MEX any other way (an mxMalloc / mxCreate* that fails aborts it; an
 * interrupt) leaves them here, and the next command frees them at its entry (the pairs' memory is malloc'd, kept). Once
 * per command, never per element. */
static int64_t g_held_result = 0;       /* a RESULT this command holds (0 none) */
static int64_t g_held_error = 0;        /* the refusal RESULT being read on the error path (0 none; lane adopt-r-matlab) */
/* lane adopt-r-matlab (core-forms B1 / B3 / B4 and the AUDIT ADDENDA): `g_ml_given` 1 while a command reads an answer
 * whose nested estimators are the handles the caller GAVE (get_params, a 'present' of the construction's value, a grid
 * candidate's values): ml_result_field reads an ESTIMATOR field as {ml_estimator: handles} (never held nor adopted:
 * +mojolearn/Model.m maps it to the model given) and a DATETIME_NS one as {ml_datetime_ns}; any other answer's ESTIMATOR
 * field is a NEW state, held and adopted as before. `g_ml_bytes` 1 while a 'present' reads a byte text or a list of byte
 * strings: a uint8 field is MATLAB's uint8, not a logical. Set by those commands only; reset at every command's entry. */
static int g_ml_given = 0, g_ml_bytes = 0;
static int64_t *g_held = NULL;          /* (family, state) pairs this command holds */
static size_t g_held_n = 0, g_held_cap = 0;

static void ml_fail(const char *fmt, ...); /* below, with the errors */

/* lane w687 (task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md): MATLAB'S DEVICE ARRAYS ARE REFUSED IN
 * WORDS. A gpuArray reaches a MEX function as an mxArray of class "gpuArray". MATLAB's GPU interface for MEX files
 * (the mxGPUArray functions of the Parallel Computing Toolbox) has no DLPack export, and no installation or header of
 * it was at hand to read whether a gpuArray can wrap device memory MATLAB did not allocate (lane w603a, lane w687:
 * nothing is claimed beyond that), so this adapter takes no device array (a language limit, not the core's). The words
 * name the host path. Read on a refusal only (the class refusals of an array, X, y and sample_weight below): nothing
 * on a host call's path. */
static const char *ml_gpu_words(const mxArray *a) {
    return (a != NULL && strcmp(mxGetClassName(a), "gpuArray") == 0)
               ? " (a gpuArray: MATLAB lends no device memory to a C library; give gather(x), the host array)"
               : "";
}

/* a process-lifetime copy of a name of any length (malloc, never mxMalloc: it outlives the command); the old copy
 * freed. No length cap: the core reads NUL-ended names whole. */
static char *ml_keep_name(char *old, const char *name) {
    size_t n = strlen(name);
    char *kept = (char *)malloc(n + 1);
    if (kept == NULL) ml_fail("MemoryError: mojolearn: no memory for a library name of %zu bytes", n);
    memcpy(kept, name, n + 1);
    free(old);
    return kept;
}

/* A char array's text, whole: into `buf` (cap bytes) when it fits, else an mxArrayToString copy (reclaimed by MATLAB
 * when the command returns); NULL when it is no text. One copy, no heap use for a text that fits. */
static char *ml_field_name(const mxArray *a, char *buf, size_t cap) {
    if (mxGetString(a, buf, (mwSize)cap) == 0) return buf;
    return mxArrayToString(a);
}

/* lane adopt-r-matlab: the pairs live in malloc'd memory kept across commands (was mxMalloc'd per command): a command
 * that leaves the MEX without returning and without this file's error path (an mxMalloc / mxCreate* that fails aborts
 * the MEX; a Ctrl-C) leaves its held handles here, and the next command frees them first (mexFunction), so they are
 * never lost. */
static void ml_hold_state(int64_t family, int64_t state) {
    if (state == 0) return;
    if (g_held_n == g_held_cap) {
        size_t cap = g_held_cap ? 2 * g_held_cap : 16;
        int64_t *grown = (int64_t *)realloc(g_held, sizeof(int64_t) * 2 * cap);
        if (grown == NULL) {
            (void)ml_member_free(family, state);
            ml_fail("mojolearn_mex: out of memory holding a state");
        }
        g_held = grown;
        g_held_cap = cap;
    }
    g_held[2 * g_held_n] = family;
    g_held[2 * g_held_n + 1] = state;
    g_held_n++;
}

/* The RESULT `result` freed (0: nothing) and forgotten. */
static void ml_result_release(int64_t result) {
    if (result != 0 && g_lib != NULL) (void)ml_result_free(result);
    if (result == g_held_result) g_held_result = 0;
}

/* An error is about to be raised: every held state and the held RESULT freed (the error text was read before). */
static void ml_release_held(void) {
    if (g_lib != NULL) {
        for (size_t i = 0; i < g_held_n; i++) (void)ml_member_free(g_held[2 * i], g_held[2 * i + 1]);
    }
    g_held_n = 0;
    ml_result_release(g_held_result);
    if (g_held_error != 0 && g_lib != NULL) (void)ml_result_free(g_held_error);
    g_held_error = 0;
}

/* ---- 4. errors ------------------------------------------------------------------------------------------------ */

static mxArray *ml_str(const char *s, size_t n);                    /* below */

/* The one raise of this file: the error `id` with the message `text` exactly as given. GNU Octave's mexErrMsgIdAndTxt
 * puts "<MEX name>: " before every message (libinterp/corefcn/mex.cc), so the core's refusal would not start with its
 * class word and no case text would match (wave 2, box job cpc1-0080: 392 MATLAB failures were only that prefix):
 * under Octave the error is raised by error(struct) through mexCallMATLAB, which keeps the message and the identifier
 * and leaves the MEX with that error; MATLAB keeps mexErrMsgIdAndTxt, which adds nothing. Once per refusal, no loop. */
static void ml_throw(const char *id, const char *text) {
#ifdef ML_OCTAVE
    static const char *f[] = {"message", "identifier"};
    mxArray *s = mxCreateStructMatrix(1, 1, 2, f);
    mxSetField(s, 0, "message", ml_str(text, strlen(text)));
    mxSetField(s, 0, "identifier", mxCreateString(id));
    mexCallMATLAB(0, NULL, 1, &s, "error");  /* (does not return: Octave rethrows the callee's error) */
#endif
    mexErrMsgIdAndTxt(id, "%s", text);
}

static mxArray *ml_call_matlab(mxArray *in[], int nin, const char *name);  /* below */

/* This gateway's own refusal (an argument MATLAB gave in a form no core call takes; memory): a mojolearn.Error whose Code says
 * which (an identifier of core/error_identifiers.mojo, told by this file's own words, never by a value's), as a refusal of the
 * core has; under Octave, which has no such class, the message and the identifier alone. */
static void ml_fail(const char *fmt, ...) {
    char text[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(text, sizeof text, fmt, ap);
    va_end(ap);
    ml_release_held();
#ifndef ML_OCTAVE
    static const char *f[] = {"error"};
    mxArray *fields = mxCreateStructMatrix(1, 1, 1, f);
    mxSetField(fields, 0, "error", mxCreateString(strstr(fmt, "out of memory") != NULL ? "OUT_OF_MEMORY" : "INVALID_ARGUMENT"));
    mxArray *in[3] = {mxCreateString("mojolearn:adapter"), ml_str(text, strlen(text)), fields};
    mxArray *e = ml_call_matlab(in, 3, "mojolearn.Error");
    if (e != NULL) mexCallMATLAB(0, NULL, 1, &e, "throw");  /* (leaves the MEX with that error) */
#endif
    ml_throw("mojolearn:adapter", text);
}

/* (lane behind-c-b, B8: `ml_error_id`, the class word parsed off the refusal text into "mojolearn:<word>", deleted: the
 * core answers it, the refusal RESULT's "kind" field, mojolearn_core_last_error_result) */

static void ml_result_notices(int64_t result, mxArray **texts, mxArray **cats);  /* below */

/* A field name MATLAB takes (a letter, then letters, digits or '_'; at most 63) */
static int ml_field_name_ok(const char *s) {
    size_t n = 0;
    if (!((s[0] >= 'A' && s[0] <= 'Z') || (s[0] >= 'a' && s[0] <= 'z'))) return 0;
    for (; s[n] != '\0'; n++) {
        char c = s[n];
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return 0;
    }
    return n <= 63;
}

/* lane fields-form: the refusal RESULT's ONE read, RAW (mojolearn_result_read; never raises: it runs on the refusal
 * path), its names and directory mxMalloc'd (freed when the MEX call returns); listed 0 when the read is refused. Was a
 * sizing and a copy call per text part, a count call and a name call per field, a shape probe per problem. */
typedef struct {
    int64_t form[MOJOLEARN_RESULT_READ_WORDS];
    int64_t listed;
    int64_t *words;
    char *names;
} ml_rread;

static void ml_rread_of(int64_t r, ml_rread *rr) {
    memset(rr->form, 0, sizeof rr->form);
    rr->listed = 0;
    int64_t cap = 16, bytes = 1024;
    rr->words = (int64_t *)mxMalloc(sizeof(int64_t) * MOJOLEARN_RESULT_FIELD_WORDS * (size_t)cap);
    rr->names = (char *)mxMalloc((size_t)bytes);
    if (ml_result_read(r, rr->form, rr->words, cap, rr->names, bytes) != 0) return;
    if (rr->form[6] == 0) {
        cap = rr->form[1] + rr->form[4];
        bytes = rr->form[5] > 0 ? rr->form[5] : 1;
        if (cap < 0 || cap > 1000000) return;
        rr->words = (int64_t *)mxMalloc(sizeof(int64_t) * MOJOLEARN_RESULT_FIELD_WORDS * (size_t)(cap > 0 ? cap : 1));
        rr->names = (char *)mxMalloc((size_t)bytes);
        if (ml_result_read(r, rr->form, rr->words, cap, rr->names, bytes) != 0 || rr->form[6] == 0) return;
    }
    rr->listed = rr->form[1] + rr->form[4];
}

static const char *ml_rread_name(const ml_rread *rr, int64_t i) {
    return rr->names + (i == 0 ? 0 : rr->words[MOJOLEARN_RESULT_FIELD_WORDS * (i - 1)]);
}

/* lane behind-c-b (B8): TEXT field `name` of the refusal's read as a NUL-ended C string (mxMalloc'd: freed when the MEX
 * call returns), NULL when it has no such TEXT field: its stored bytes (lane fields-form: from the one read, no call).
 * Never raises: it runs on the refusal path. */
static char *ml_refusal_text(const ml_rread *rr, const char *name) {
    for (int64_t i = 0; i < rr->listed; i++) {  /* (the refusal's few names) */
        if (strcmp(ml_rread_name(rr, i), name) != 0) continue;
        const int64_t *w = rr->words + MOJOLEARN_RESULT_FIELD_WORDS * i;
        if (w[1] != MOJOLEARN_DTYPE_TEXT || w[11] < 0) return NULL;
        char *s = (char *)mxMalloc((size_t)w[11] + 1);
        memset(s, 0, (size_t)w[11] + 1);
        if (w[11] > 0 && w[12] != 0) memcpy(s, (const void *)(intptr_t)w[12], (size_t)w[11]);
        return s;
    }
    return NULL;
}

/* lane behind-c-b (B8): the refusal's named values as the 1 x 1 struct mojolearn.Error carries (`err.Fields.source`),
 * NULL when it has none: every public TEXT field of the refusal RESULT but "kind", "message", "text" and the problems,
 * and `problems`, an n x 3 cell {name, op ([] for a value), why} from the core's "problems.<i>.<j>" items. The core
 * splits the text into these (mojolearn_core_last_error_result); nothing is parsed here. Never raises. */
static mxArray *ml_refusal_struct(const ml_rread *rr) {
    mxArray *st = NULL;
    for (int64_t i = 0; i < rr->form[1] && i < rr->listed; i++) {  /* (the refusal's few public fields) */
        const char *name = ml_rread_name(rr, i);
        if (strncmp(name, "problems.", 9) == 0 || !strcmp(name, "kind") || !strcmp(name, "message") ||
            !strcmp(name, "text") || !ml_field_name_ok(name)) {
            continue;  /* (the problems are read below; the three words are the error's own) */
        }
        char *value = ml_refusal_text(rr, name);
        if (value == NULL) continue;
        if (st == NULL) st = mxCreateStructMatrix(1, 1, 0, NULL);
        int k = mxGetFieldNumber(st, name);
        if (k < 0) k = mxAddField(st, name);
        if (k >= 0) mxSetFieldByNumber(st, 0, k, ml_str(value, strlen(value)));
    }
    size_t n_problems = 0;
    for (;;) {  /* (the problems' count: item p is there while its name "problems.<p>.0" is listed) */
        char name[64];
        snprintf(name, sizeof name, "problems.%zu.0", n_problems);
        int64_t at = -1;
        for (int64_t i = 0; i < rr->listed && at < 0; i++) {  /* (the refusal's few names) */
            if (!strcmp(ml_rread_name(rr, i), name)) at = i;
        }
        if (at < 0) break;
        n_problems++;
    }
    if (n_problems > 0) {
        mxArray *problems = mxCreateCellMatrix(n_problems, 3);
        for (size_t p = 0; p < n_problems; p++) {  /* (the problems in the core's order) */
            for (int j = 0; j < 3; j++) {
                char name[64];
                snprintf(name, sizeof name, "problems.%zu.%d", p, j);
                char *part = ml_refusal_text(rr, name);  /* (op NONE for a value: no text, []) */
                mxSetCell(problems, (mwIndex)(p + (size_t)j * n_problems),
                          part != NULL ? ml_str(part, strlen(part)) : mxCreateDoubleMatrix(0, 0, mxREAL));
            }
        }
        if (st == NULL) st = mxCreateStructMatrix(1, 1, 0, NULL);
        int k = mxAddField(st, "problems");
        if (k >= 0) mxSetFieldByNumber(st, 0, k, problems);
    }
    return st;
}

/* The calling thread's refusal, read at once (the header: before this thread's next call that may refuse) AS THE CORE
 * SPLITS IT (lane behind-c-b, B8: mojolearn_core_last_error_result; deleted: this file's parse of the text, the class
 * word into the identifier `ml_error_id` and the "@" field lines into a struct `ml_refusal_fields`), then `result` and
 * every handle this command holds freed, then the error raised with the identifier "mojolearn:<kind>". A refusal with
 * field lines is raised as a mojolearn.Error (+mojolearn/Error.m: an MException whose `Fields` struct holds them,
 * `err.Fields.source`); the message is the text before them either way. */
static void ml_raise_core_freeing(const char *what, int64_t rc, int64_t result) {
    int64_t err = 0;
    int64_t erc = ml_core_last_error_result(&err);
    char *kind = NULL, *message = NULL, *text = NULL;
    mxArray *fields = NULL, *told[2] = {NULL, NULL};
    if (erc == 0 && err != 0) {
        /* (lane adopt-r-matlab: held while its parts are read, so an allocation that aborts the MEX here leaves it to
           the next command's ml_release_held) */
        g_held_error = err;
        ml_rread rr;
        ml_rread_of(err, &rr);  /* (lane fields-form: the refusal's one read, every part copied from it) */
        kind = ml_refusal_text(&rr, "kind");
        message = ml_refusal_text(&rr, "message");
        text = ml_refusal_text(&rr, "text");
        fields = ml_refusal_struct(&rr);  /* (unused under Octave, which raises the whole text below) */
        g_held_error = 0;  /* (the reader below frees it when its own read is refused) */
        ml_result_notices(err, &told[0], &told[1]);
        (void)ml_result_free(err);
    }
    ml_result_release(result);
    ml_release_held();
    if (told[0] != NULL && mxGetNumberOfElements(told[0]) > 0) {
        /* a refused function's warnings, given before its refusal: raised first, as in Python */
        mexCallMATLAB(0, NULL, 2, told, "mojolearn.internal.ml_warn");
    }
    if (text == NULL || message == NULL) {
        char none[256];
        snprintf(none, sizeof none, "mojolearn core: %s failed (code %lld) with no error text", what, (long long)rc);
        ml_throw("mojolearn:Error", none);
    }
    char id[80];
    snprintf(id, sizeof id, "mojolearn:%.48s", kind != NULL && kind[0] != '\0' ? kind : "Error");
#ifdef ML_OCTAVE
    /* lane matlab-mojo: GNU Octave has no MException class to extend (Octave 11.3 lists `MException` among its
     * unimplemented functions), so +mojolearn/Error.m is MATLAB's alone and is never made here: under Octave a refusal
     * keeps its field lines ("\n@<name>: <value>", core/refusal_fields.mojo) in its message, the values not lost, and
     * is raised with the same identifier: the whole text. */
    ml_throw(id, text);
#endif
    if (fields != NULL) {
        mxArray *in[3] = {mxCreateString(id), ml_str(message, strlen(message)), fields};
        mxArray *e = ml_call_matlab(in, 3, "mojolearn.Error");
        if (e != NULL) mexCallMATLAB(0, NULL, 1, &e, "throw");  /* (leaves the MEX with that error) */
    }
    ml_throw(id, message);  /* (no field, or mojolearn.Error could not be made: the message alone) */
}

static void ml_raise_core(const char *what, int64_t rc) { ml_raise_core_freeing(what, rc, 0); }

#define ML_CHECK(what, call)                                \
    do {                                                    \
        int64_t ml_rc_ = (call);                            \
        if (ml_rc_ != 0) ml_raise_core((what), ml_rc_);     \
    } while (0)

/* THE TEXT BUFFER PROTOCOL ("length, then bytes"), written ONCE (lane thin9-g2, py-thin's one reader: it replaces the
 * hand copies in the notices, a function's output names, a state's class (ml_class_text), a RESULT's field names,
 * get_param, model_format and the version). `call` is the entry's call written with the buffer ML_TB and its capacity
 * ML_TC. It is made with `first` bytes (0: a NULL buffer, which asks the length), and once more at *length + 1 bytes
 * when the text did not fit (`first` 0: the sizing call succeeded; else *length >= `first`). The text (mxMalloc'd:
 * freed when the MEX call returns) is left in `text`, the entry's return in `rc`, for the caller's own refusal path. */
#define ML_TEXT_READ(rc, text, length, first, call)                                    \
    do {                                                                               \
        int64_t ML_TC = (first);                                                       \
        char *ML_TB = ML_TC > 0 ? (char *)mxMalloc((size_t)ML_TC) : NULL;              \
        (rc) = (call);                                                                 \
        if (ML_TC == 0 ? (rc) == 0 : (length) >= ML_TC) {                              \
            ML_TC = (length) + 1;                                                      \
            ML_TB = (char *)mxMalloc((size_t)ML_TC);                                   \
            (rc) = (call);                                                             \
        }                                                                              \
        (text) = ML_TB;                                                                \
    } while (0)

/* The class of state `handle` (mojolearn_estimator_class) into `*cls` (mxMalloc'd; NULL on a refusal), its rc. */
static int64_t ml_class_text(int64_t handle, char **cls, int64_t *length) {
    int64_t rc = 0;
    ML_TEXT_READ(rc, *cls, *length, 0, ml_estimator_class(handle, ML_TB, ML_TC, length));
    return rc;
}

/* The package version the library was generated with (mojolearn_core_version), a char row ('version' and 'info'). */
static mxArray *ml_version_value(void) {
    int64_t length = 0, rc = 0;
    char *v = NULL;
    ML_TEXT_READ(rc, v, length, 0, ml_core_version(ML_TB, ML_TC, &length));
    if (rc != 0) ml_raise_core("core_version", rc);
    return ml_str(v, (size_t)length);
}

/* adapters3 (wire6 W6-2, THE PER-CALL NOTICE CHANNEL): a member call made with MOJOLEARN_CALL_NOTICES that answers
 * MOJOLEARN_NOTICED succeeded (its outputs written) and left warnings on the state: `g_noticed` records it, and the
 * command raises them at its end (`ml_warn_noticed`, through +mojolearn/+internal/ml_warn.m: MATLAB's warning with the Python
 * class as its id). Nothing is read when the call left none. */
static int g_noticed = 0;
/* (Deleted, lane predict-cache: ML_CHECK_N, the raising check of a call made with MOJOLEARN_CALL_NOTICES; its one
   user, ml_member_call, is ml_member_call_rc's answer and one raise, so a kept form's call can be retried) */
static void ml_warn_noticed(int64_t family, int64_t state);

/* ---- 1. load and check ------------------------------------------------------------------------------------------ */

static int ml_file(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static void ml_load_error(const char *why) {
    ml_fail("mojolearn: %s. Set MOJOLEARN_LIB_DIR (the directory of libmojolearn_core), MOJOLEARN_RUNTIME_LIB_DIR (the "
            "directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, <repo>/.pixi/envs/default/lib) and, to "
            "choose a column or the fast mode yourself, MOJOLEARN_LIB_NAME or mojolearn.Model.use(target, mode) "
            "(mojolearn_core_<target>_<identical|fast>), or rebuild with build_mojolearn; see matlab/README.md", why);
}

/* (the library-name pattern `ml_valid_name` and its 128-byte cap are deleted: the selector refuses a name that is no
 * installed library, naming the installed ones, adapters/select/mojolearn_select.c `sel_choose` rule 1) */

static void *ml_dlopen(const char *path) {
    /* RTLD_NOW | RTLD_LOCAL: the flags the known-good loaders use for the same libraries (R's dyn.load, the Julia and
     * ctypes adapters); not GLOBAL: the core's symbols are reached only through this handle */
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (h == NULL) {
        char why[ML_PATH_CAP + 512];
        const char *e = dlerror();
        snprintf(why, sizeof why, "cannot open %s: %s", path, e ? e : "unknown error");
        ml_load_error(why);
    }
    return h;
}

/* THE LOAD (once per process): the two Mojo runtime libraries FIRST by full path (libmojolearn_core names them as
 * @rpath / DT_NEEDED entries, which then match the images already loaded), then the core library of the chosen
 * column, every entry resolved, the ABI version and the schema hash of this header compared. Never closed. */
/* WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
 * choice wins: Model.use(target, mode), else MOJOLEARN_LIB_NAME; else the installed identical GPU library whose device
 * is present; else the CPU library; else an error), through libmojolearn_select in the library directory. */
static const char *ml_choose(const char *libdir, const char *explicit_name) {
    static char chosen[4096]; /* the selector's answer: a library name, or its refusal text */
    char path[ML_PATH_CAP];
    snprintf(path, sizeof path, "%s/libmojolearn_select%s", libdir, ML_EXT);
    if (!ml_file(path)) return (explicit_name && explicit_name[0]) ? explicit_name : "mojolearn_core";
    void *sel = ml_dlopen(path);
    typedef int64_t (*select_t)(const char *, const char *, char *, int64_t);
    select_t fn = (select_t)dlsym(sel, "mojolearn_select_library");
    if (fn == NULL) ml_load_error("libmojolearn_select has no mojolearn_select_library");
    if (fn(libdir, explicit_name ? explicit_name : "", chosen, (int64_t)sizeof chosen) != 0) ml_fail("%s", chosen);
    /* the message of a fall-back to the CPU library (a Mac whose Metal cannot run the installed Metal library), as a
     * MATLAB warning: the desktop's Command Window shows no standard error */
    typedef int64_t (*note_t)(char *, int64_t);
    note_t note = (note_t)dlsym(sel, "mojolearn_select_note");
    char said[4096];
    if (note != NULL && note(said, (int64_t)sizeof said) != 0) mexWarnMsgIdAndTxt("mojolearn:library", "%s", said);
    return chosen;
}

static void ml_load(void) {
    if (g_lib != NULL) return;
    const char *explicit_name = (g_use && g_use[0]) ? g_use : getenv("MOJOLEARN_LIB_NAME");
    const char *libdir = getenv("MOJOLEARN_LIB_DIR");
    if (libdir == NULL || libdir[0] == '\0') libdir = ML_DEFAULT_LIB_DIR;
    if (libdir[0] == '\0') ml_load_error("MOJOLEARN_LIB_DIR is not set and the MEX was built without one");
    const char *name = ml_choose(libdir, explicit_name);
    const char *rtgiven = getenv("MOJOLEARN_RUNTIME_LIB_DIR");
    const char *rtdir = (rtgiven && rtgiven[0]) ? rtgiven : ML_DEFAULT_RUNTIME_LIB_DIR;
    int rt_required = rtdir[0] != '\0';
    if (!rt_required) rtdir = libdir;
    static const char *runtime[] = {"libKGENCompilerRTShared", "libAsyncRTMojoBindings"};
    char path[ML_PATH_CAP];
    for (int i = 0; i < 2; i++) {
        snprintf(path, sizeof path, "%s/%s%s", rtdir, runtime[i], ML_EXT);
        if (ml_file(path)) {
            (void)ml_dlopen(path);
        } else if (rt_required) {
            char why[ML_PATH_CAP + 64];
            snprintf(why, sizeof why, "no %s%s in %s", runtime[i], ML_EXT, rtdir);
            ml_load_error(why);
        }
        /* else: not beside the core library either; the core library's own rpath must find it */
    }
    snprintf(path, sizeof path, "%s/lib%s%s", libdir, name, ML_EXT);
    if (!ml_file(path)) {
        char why[ML_PATH_CAP + 64];
        snprintf(why, sizeof why, "no lib%s%s in %s", name, ML_EXT, libdir);
        ml_load_error(why);
    }
    void *lib = ml_dlopen(path);
#define ML_RESOLVE(sym)                                                                                    \
    *(void **)(&ml_##sym) = dlsym(lib, "mojolearn_" #sym);                                                 \
    if (ml_##sym == NULL) {                                                                                \
        ml_fail("mojolearn: %s has no mojolearn_" #sym ": it is not a C API version %d library", path,     \
                MOJOLEARN_CORE_ABI_VERSION);                                                               \
    }
    ML_ENTRIES(ML_RESOLVE)
#undef ML_RESOLVE
    int64_t abi = ml_core_abi_version();
    if (abi != MOJOLEARN_CORE_ABI_VERSION) {
        ml_fail("mojolearn: %s has C API version %lld but this MEX was built against version %d: rebuild it "
                "(build_mojolearn) against the header of the library it loads", path, (long long)abi,
                MOJOLEARN_CORE_ABI_VERSION);
    }
    int64_t hash = ml_core_schema_hash();
    if (hash != (int64_t)MOJOLEARN_SCHEMA_HASH) {
        ml_fail("mojolearn: %s was built from estimator schema %lld but this MEX's header from schema %lld: rebuild the "
                "library and the MEX from one checkout", path, (long long)hash, (long long)MOJOLEARN_SCHEMA_HASH);
    }
    g_lib_name = ml_keep_name(g_lib_name, name);
    snprintf(g_lib_path, sizeof g_lib_path, "%s", path);
    g_lib = lib;
    mexLock();  /* models hold handles of this library: the MEX (and its entry table) stays for the process */
}

/* ---- arguments --------------------------------------------------------------------------------------------------- */

static int ml_is_none(const mxArray *a) {
    return a == NULL || (mxIsDouble(a) && mxGetNumberOfElements(a) == 0 && mxGetM(a) == 0 && mxGetN(a) == 0 &&
                         !mxIsSparse(a));
}

/* A whole number as int64 from a double, or 0 (not one). */
static int ml_whole(double d, int64_t *out) {
    if (!(d == d) || d != floor(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) return 0;
    *out = (int64_t)d;
    return 1;
}

/* The element count of `n` extents the CALLER stated (mojolearn.Model.shaped's shape), checked: a product that would
 * pass int64 is refused here, never wrapped (a wrapped count could equal the data's numel and hand the core extents
 * no buffer holds). Extents are whole and >= 0 (checked by the callers). */
static int64_t ml_count_of(const int64_t *ext, size_t n, const char *what) {
    int64_t total = 1;
    for (size_t k = 0; k < n; k++) {
        if (ext[k] != 0 && total > INT64_MAX / ext[k]) ml_fail("%s: its shape holds more than 2^63 elements", what);
        total *= ext[k];
    }
    return total;
}

/* One scalar integer argument (an int64 handle, a double code). */
static int64_t ml_i64(const mxArray *a, const char *what) {
    if (a == NULL || mxGetNumberOfElements(a) != 1 || mxIsComplex(a) || mxIsSparse(a)) ml_fail("%s is one number", what);
    switch (mxGetClassID(a)) {
        case mxINT64_CLASS: return *(const int64_t *)mxGetData(a);
        case mxUINT64_CLASS: {
            uint64_t u = *(const uint64_t *)mxGetData(a);
            if (u > (uint64_t)INT64_MAX) ml_fail("%s is beyond int64", what);
            return (int64_t)u;
        }
        case mxINT32_CLASS: return *(const int32_t *)mxGetData(a);
        case mxUINT32_CLASS: return *(const uint32_t *)mxGetData(a);
        case mxINT16_CLASS: return *(const int16_t *)mxGetData(a);
        case mxUINT16_CLASS: return *(const uint16_t *)mxGetData(a);
        case mxINT8_CLASS: return *(const int8_t *)mxGetData(a);
        case mxUINT8_CLASS: return *(const uint8_t *)mxGetData(a);
        case mxLOGICAL_CLASS: return *(const mxLogical *)mxGetData(a) ? 1 : 0;
        case mxDOUBLE_CLASS: {
            int64_t v;
            if (!ml_whole(*(const double *)mxGetData(a), &v)) ml_fail("%s is a whole number", what);
            return v;
        }
        case mxSINGLE_CLASS: {
            int64_t v;
            if (!ml_whole((double)*(const float *)mxGetData(a), &v)) ml_fail("%s is a whole number", what);
            return v;
        }
        default: ml_fail("%s is one number", what);
    }
    return 0;
}

static mxArray *ml_scalar(double v) { return mxCreateDoubleScalar(v); }

static mxArray *ml_scalar_i64(int64_t v) {
    mxArray *a = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
    *(int64_t *)mxGetData(a) = v;
    return a;
}

/* ---- text: MATLAB char <-> UTF-8 (the core's texts) ------------------------------------------------------------- */

/* A MATLAB char row (or '') as UTF-8 with a NUL, mxMalloc'd; *len its bytes. MATLAB holds UTF-16 code units (a
 * surrogate pair is one code point; a lone surrogate becomes U+FFFD); Octave holds the UTF-8 bytes themselves. */
static char *ml_utf8(const mxArray *a, const char *what, size_t *len) {
    if (a == NULL || !mxIsChar(a)) ml_fail("%s is a text (a char row or a string)", what);
    size_t n = mxGetNumberOfElements(a);
    if (n > 0 && mxGetM(a) != 1) ml_fail("%s is one row of text", what);
#ifdef ML_OCTAVE
    /* thin3-g2: the n bytes as held (Octave's mxChar is char), so a char(0) inside is kept and *len is every byte
     * (mxArrayToString's strlen cut the text at its first NUL) */
    char *s = (char *)mxMalloc(n + 1);
    if (n) memcpy(s, mxGetChars(a), n);
    s[n] = '\0';
    *len = n;
    return s;
#else
    const mxChar *c = mxGetChars(a);
    char *s = (char *)mxMalloc(3 * n + 1);
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {  /* one conversion of the text's code units */
        uint32_t u = (uint32_t)c[i], cp = u;
        /* (the next unit read as uint32_t: under a header whose mxChar is 8 bits the compare was always false, a
         * -Wtautological warning; MATLAB's mxChar is 16 bits) */
        uint32_t next = i + 1 < n ? (uint32_t)c[i + 1] : 0;
        if (u >= 0xD800 && u <= 0xDBFF && i + 1 < n && next >= 0xDC00 && next <= 0xDFFF) {
            cp = 0x10000 + ((u - 0xD800) << 10) + ((uint32_t)c[i + 1] - 0xDC00);
            i++;
        } else if (u >= 0xD800 && u <= 0xDFFF) {
            cp = 0xFFFD;
        }
        if (cp < 0x80) {
            s[o++] = (char)cp;
        } else if (cp < 0x800) {
            s[o++] = (char)(0xC0 | (cp >> 6));
            s[o++] = (char)(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            s[o++] = (char)(0xE0 | (cp >> 12));
            s[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            s[o++] = (char)(0x80 | (cp & 0x3F));
        } else {
            s[o++] = (char)(0xF0 | (cp >> 18));
            s[o++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            s[o++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            s[o++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    s[o] = '\0';
    *len = o;
    return s;
#endif
}

/* A NUL-ended text the core reads up to its NUL (a name, a key, a path, a callable's description): one holding char(0)
 * is refused, never cut there in silence (a text VALUE holding one travels as a TREE leaf with its length instead:
 * ml_value_of). */
static char *ml_text(const mxArray *a, const char *what) {
    size_t len = 0;
    char *s = ml_utf8(a, what, &len);
    if (memchr(s, '\0', len) != NULL) ml_fail("%s holds a NUL character", what);
    return s;
}

/* `n` UTF-8 bytes as a MATLAB char row (invalid bytes as U+FFFD). */
static mxArray *ml_str(const char *s, size_t n) {
    /* An empty text is '' (0 x 0) under MATLAB and GNU Octave alike, the language's own empty literal, so
     * isequal(x, '') holds for an empty text read back (lane w498: MATLAB's build made a 1 x 0 char here, Octave's
     * 0 x 0, and t_dtypes_read's text {'a', 'bc', ''} failed on real MATLAB only). */
    if (n == 0) {
        mwSize none[2] = {0, 0};
        return mxCreateCharArray(2, none);
    }
#ifdef ML_OCTAVE
    /* the n bytes as held (Octave's mxChar is char), a NUL among them kept: mxCreateString's strlen cut the text at
     * its first NUL */
    mwSize dims[2] = {1, (mwSize)n};
    mxArray *a = mxCreateCharArray(2, dims);
    memcpy(mxGetChars(a), s, n);
    return a;
#else
    mxChar *units = (mxChar *)mxMalloc(sizeof(mxChar) * (n + 1));
    size_t m = 0;
    const unsigned char *b = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {  /* one conversion of the text's bytes */
        uint32_t cp = 0xFFFD;
        size_t k = 1;
        if (b[i] < 0x80) {
            cp = b[i];
        } else if ((b[i] & 0xE0) == 0xC0 && i + 1 < n && (b[i + 1] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b[i] & 0x1F) << 6) | (b[i + 1] & 0x3F);
            k = 2;
        } else if ((b[i] & 0xF0) == 0xE0 && i + 2 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b[i] & 0x0F) << 12) | ((uint32_t)(b[i + 1] & 0x3F) << 6) | (b[i + 2] & 0x3F);
            k = 3;
        } else if ((b[i] & 0xF8) == 0xF0 && i + 3 < n && (b[i + 1] & 0xC0) == 0x80 && (b[i + 2] & 0xC0) == 0x80 &&
                   (b[i + 3] & 0xC0) == 0x80) {
            cp = ((uint32_t)(b[i] & 0x07) << 18) | ((uint32_t)(b[i + 1] & 0x3F) << 12) |
                 ((uint32_t)(b[i + 2] & 0x3F) << 6) | (b[i + 3] & 0x3F);
            k = 4;
        }
        i += k;
        if (cp >= 0x10000) {
            cp -= 0x10000;
            units[m++] = (mxChar)(0xD800 + (cp >> 10));
            units[m++] = (mxChar)(0xDC00 + (cp & 0x3FF));
        } else {
            units[m++] = (mxChar)cp;
        }
    }
    mwSize dims[2] = {1, (mwSize)m};
    mxArray *a = mxCreateCharArray(2, dims);
    memcpy(mxGetChars(a), units, sizeof(mxChar) * m);  /* (m >= 1: n >= 1 bytes make at least one unit) */
    mxFree(units);  /* (w498a: the conversion buffer was released only when the MEX call returned, so a cell of k
                     * texts held k buffers at once) */
    return a;
#endif
}

static mxArray *ml_cstr(const char *s) { return ml_str(s, strlen(s)); }

/* NUL-ended UTF-8 values back to back (`bytes` long, every NUL included) as a column cell of char rows: the split of
 * a TEXT attribute or a TEXT result field, once per read. A missing text (MOJOLEARN_TEXT_NA alone: an encoder's missing
 * category) is [], as an unset cell given travels: one search for its byte per read. */
static mxArray *ml_split(const char *buf, int64_t bytes) {
    mwSize n = 0;
    for (int64_t i = 0; i < bytes; i++) n += buf[i] == '\0';
    if (bytes > 0 && buf[bytes - 1] != '\0') n++;  /* (a last value without its NUL: kept) */
    mxArray *out = mxCreateCellMatrix(n, 1);
    int64_t start = 0;
    for (mwSize k = 0; k < n; k++) {
        int64_t end = start;
        while (end < bytes && buf[end] != '\0') end++;
        mxSetCell(out, k, ml_str(buf + start, (size_t)(end - start)));
        start = end + 1;
    }
    if (bytes > 0 && memchr(buf, MOJOLEARN_TEXT_NA, (size_t)bytes) != NULL) {
        start = 0;
        for (mwSize k = 0; k < n; k++) {
            int64_t end = start;
            while (end < bytes && buf[end] != '\0') end++;
            if (end - start == 1 && (unsigned char)buf[start] == MOJOLEARN_TEXT_NA) {
                mxDestroyArray(mxGetCell(out, k));
                mxSetCell(out, k, mxCreateDoubleMatrix(0, 0, mxREAL));
            }
            start = end + 1;
        }
    }
    return out;
}

/* A cell of texts (each a char row) as ONE buffer of NUL-ended UTF-8 values (the TEXT y / TEXTS / TEXT array form:
 * capi/mojolearn_core.h "THE LABELS RULE"): the one copy of the texts this adapter makes, DESCRIBED with its byte count
 * and the cell's `rank` extents ext[] ("DESCRIBED TEXTS"), so the core refuses a text holding a NUL character (lane
 * w712; deleted: the memchr of every text and this gateway's own words for it, and the branch for a keyword's texts,
 * which travel as a TEXT COLUMN: ml_pack_text_column).
 * adapters-a-owed (capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED): a y, a function's label array (Python's object
 * array): a cell that is no text (a number among the labels) is the byte 0xFE and its MATLAB class name ("double"),
 * which the core refuses in np.unique's words. */
static const mojolearn_strided *ml_pack_texts(const mxArray *c, const char *what, int rank, const int64_t *ext) {
    if (!mxIsCell(c)) ml_fail("%s is a cell array of texts", what);
    size_t n = mxGetNumberOfElements(c);
    char **parts = (char **)mxMalloc(sizeof(char *) * (n ? n : 1));
    size_t *lens = (size_t *)mxMalloc(sizeof(size_t) * (n ? n : 1));
    size_t bytes = 0;
    for (size_t i = 0; i < n; i++) {  /* one label of the caller's: its UTF-8 bytes */
        const mxArray *e = mxGetCell(c, (mwIndex)i);
        if (e == NULL || ml_is_none(e)) {
            /* lane thin8-g2 (core9 item 9, capi/mojolearn_core.h MOJOLEARN_TEXT_NA): an unset cell or [] is the
             * missing label, the one byte 0xFF; the core refuses it in scikit-learn's words where it takes labels
             * (deleted: this gateway's empty-cell refusal) */
            parts[i] = (char *)mxMalloc(2);
            parts[i][0] = (char)MOJOLEARN_TEXT_NA;
            parts[i][1] = '\0';
            lens[i] = 1;
            bytes += 2;
            continue;
        }
        if (!mxIsChar(e)) {
            const char *name = mxGetClassName(e);
            lens[i] = strlen(name) + 1;
            parts[i] = (char *)mxMalloc(lens[i] + 1);
            parts[i][0] = (char)MOJOLEARN_TEXT_MIXED;
            memcpy(parts[i] + 1, name, lens[i]);  /* with its NUL */
            bytes += lens[i] + 1;
            continue;
        }
        parts[i] = ml_utf8(e, what, &lens[i]);
        bytes += lens[i] + 1;
    }
    char *buf = (char *)mxMalloc(bytes ? bytes : 1);
    size_t off = 0;
    for (size_t i = 0; i < n; i++) {
        memcpy(buf + off, parts[i], lens[i] + 1);  /* with its NUL */
        off += lens[i] + 1;
    }
    mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
    memset(st, 0, sizeof *st);
    st->data = buf;
    st->dtype = MOJOLEARN_DTYPE_TEXT;
    st->rank = rank;
    st->count = (int64_t)bytes;
    st->extent0 = ext[0];
    if (rank == 2) st->extent1 = ext[1];
    return st;
}

/* ABI 16 (lane w663, task L2): a cell of texts as ONE TEXT COLUMN (capi/mojolearn_core.h MOJOLEARN_VALUE_TEXT_COLUMN):
 * its values' UTF-8 bytes back to back (no NUL after each; a NUL inside a value an ordinary byte) and their n + 1
 * int64 offsets into *offsets, both mxMalloc'ed for the call. Two passes: each value's UTF-8 form (ml_utf8, MATLAB's
 * UTF-16 to UTF-8, its own conversion; an unset cell or [] the missing text MOJOLEARN_TEXT_NA, as ml_pack_texts gives
 * it) and its end offset, then one copy of each. */
static char *ml_pack_text_column(const mxArray *c, const char *what, int64_t *count, const int64_t **offsets) {
    if (!mxIsCell(c)) ml_fail("%s is a cell array of texts", what);
    size_t n = mxGetNumberOfElements(c);
    char **parts = (char **)mxMalloc(sizeof(char *) * (n ? n : 1));
    int64_t *ends = (int64_t *)mxMalloc(sizeof(int64_t) * (n + 1));
    static char na[1] = {(char)MOJOLEARN_TEXT_NA};
    ends[0] = 0;
    for (size_t i = 0; i < n; i++) {  /* one value of the caller's: its UTF-8 bytes and its end */
        const mxArray *e = mxGetCell(c, (mwIndex)i);
        size_t len = 1;
        if (e == NULL || ml_is_none(e)) {
            parts[i] = na;
        } else {
            parts[i] = ml_utf8(e, what, &len);
        }
        ends[i + 1] = ends[i] + (int64_t)len;
    }
    char *buf = (char *)mxMalloc(ends[n] > 0 ? (size_t)ends[n] : 1);
    for (size_t i = 0; i < n; i++) {  /* one copy of each value's bytes, at its offset */
        memcpy(buf + ends[i], parts[i], (size_t)(ends[i + 1] - ends[i]));
        if (parts[i] != na) mxFree(parts[i]);
    }
    mxFree(parts);
    *count = (int64_t)n;
    *offsets = ends;
    return buf;
}

/* ---- 3. arrays ------------------------------------------------------------------------------------------------- */

static size_t ml_elem(int64_t dtype) {
    switch (dtype & 255) {
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_C64: case MOJOLEARN_DTYPE_ESTIMATOR:
        case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_U64: return 8;
        case MOJOLEARN_DTYPE_C128: return 16;
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_I8: case MOJOLEARN_DTYPE_TEXT: case MOJOLEARN_DTYPE_BOOL: return 1;
        case MOJOLEARN_DTYPE_F16: case MOJOLEARN_DTYPE_BF16: case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16: return 2;
        default: return 4;
    }
}

/* The MATLAB class of a core dtype (the core's dtype unchanged: float32 single, int32 int32, ...). */
static mxClassID ml_class(int64_t dtype) {
    switch (dtype & 255) {
        case MOJOLEARN_DTYPE_F32: return mxSINGLE_CLASS;
        case MOJOLEARN_DTYPE_I32: return mxINT32_CLASS;
        case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_ESTIMATOR: return mxINT64_CLASS;
        case MOJOLEARN_DTYPE_U8: return mxUINT8_CLASS;
        case MOJOLEARN_DTYPE_I8: return mxINT8_CLASS;
        case MOJOLEARN_DTYPE_U32: return mxUINT32_CLASS;
        /* (lane doors-data D1: a classifier's classes_ in the dtype of its fit's labels, which ml_class_dtype hands
         * the core as these codes; a double array would take their 2- or 8-byte words as doubles) */
        case MOJOLEARN_DTYPE_I16: return mxINT16_CLASS;
        case MOJOLEARN_DTYPE_U16: return mxUINT16_CLASS;
        case MOJOLEARN_DTYPE_U64: return mxUINT64_CLASS;
        default: return mxDOUBLE_CLASS;
    }
}

/* The dtypes the core writes straight into a MATLAB array (its dst conversion: float32 / float64 / int32 / int64, in
 * MATLAB's column-major layout); every other dtype is read as stored and reordered here. */
static int ml_direct(int64_t dtype) {
    int64_t d = dtype & 255;
    return d == MOJOLEARN_DTYPE_F32 || d == MOJOLEARN_DTYPE_F64 || d == MOJOLEARN_DTYPE_I32 || d == MOJOLEARN_DTYPE_I64;
}

static mwSize ml_extent(int64_t n, const char *what) {
    /* mwSize is size_t in MATLAB and Octave's signed octave_idx_type in Octave: its largest value either way (a signed
     * (mwSize)-1 is -1, which as uint64 would let every extent through) */
    const uint64_t most = ((mwSize)(-1) > 0) ? (uint64_t)((mwSize)(-1))
                                             : (((uint64_t)1 << (sizeof(mwSize) * 8 - 1)) - 1);
    if (n < 0) ml_fail("mojolearn: %s has a negative extent", what);
    if ((uint64_t)n > most) ml_fail("mojolearn: %s does not fit a MATLAB array", what);
    return (mwSize)n;
}

/* A numeric MATLAB array of `nd` extents (MATLAB: uninitialised; Octave: zero-filled, it has no uninitialised form). */
static mxArray *ml_numeric(mwSize nd, const mwSize *dims, mxClassID cls, mxComplexity cx) {
#ifdef ML_OCTAVE
    return mxCreateNumericArray(nd, dims, cls, cx);
#else
    return mxCreateUninitNumericArray(nd, (mwSize *)dims, cls, cx);
#endif
}

static mxArray *ml_matrix(int64_t rows, int64_t cols, mxClassID cls) {
    mwSize dims[2] = {ml_extent(rows, "an output"), ml_extent(cols, "an output")};
    return ml_numeric(2, dims, cls, mxREAL);
}

/* A numeric MATLAB array of any class as float64 (one widening pass): a logical, a narrow or unsigned integer, the
 * data a core call takes as doubles. */
static double *ml_as_double(const mxArray *a) {
    size_t n = mxGetNumberOfElements(a);
    double *d = (double *)mxMalloc(sizeof(double) * (n ? n : 1));
    const void *p = mxGetData(a);
    switch (mxGetClassID(a)) {  /* one widening of the caller's elements */
        case mxDOUBLE_CLASS: memcpy(d, p, n * sizeof(double)); break;
        case mxSINGLE_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const float *)p)[i]; break;
        case mxLOGICAL_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const mxLogical *)p)[i] ? 1.0 : 0.0; break;
        case mxINT8_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const int8_t *)p)[i]; break;
        case mxUINT8_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const uint8_t *)p)[i]; break;
        case mxINT16_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const int16_t *)p)[i]; break;
        case mxUINT16_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const uint16_t *)p)[i]; break;
        case mxINT32_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const int32_t *)p)[i]; break;
        case mxUINT32_CLASS: for (size_t i = 0; i < n; i++) d[i] = ((const uint32_t *)p)[i]; break;
        /* (a 64-bit element's double: a nested value's element is read exactly by ml_tree_scalar, not from here; the
         * refusal past 2^53 is deleted) */
        case mxINT64_CLASS: for (size_t i = 0; i < n; i++) d[i] = (double)((const int64_t *)p)[i]; break;
        case mxUINT64_CLASS: for (size_t i = 0; i < n; i++) d[i] = (double)((const uint64_t *)p)[i]; break;
        default: ml_fail("an array of class %s is not numeric%s", mxGetClassName(a), ml_gpu_words(a));
    }
    return d;
}

/* The core dtype a MATLAB array is passed as WITHOUT a copy (-1: it needs the widening to float64). */
static int64_t ml_dtype_as_is(const mxArray *a) {
    switch (mxGetClassID(a)) {
        case mxDOUBLE_CLASS: return MOJOLEARN_DTYPE_F64;
        case mxSINGLE_CLASS: return MOJOLEARN_DTYPE_F32;
        case mxINT32_CLASS: return MOJOLEARN_DTYPE_I32;
        case mxINT64_CLASS: return MOJOLEARN_DTYPE_I64;
        default: return -1;
    }
}

/* A non-NULL address for a given array of no elements (the header: a pointer with 0 rows is GIVEN and empty, NULL is
 * not given), and the data of a given one. */
static const double ml_no_rows = 0.0;

static const void *ml_data(const mxArray *a) {
    const void *p = mxGetData(a);
    return p != NULL ? p : (const void *)&ml_no_rows;
}

/* ABI 15 (capi/mojolearn_core.h MOJOLEARN_SPARSE_COUNTED): a sparse descriptor that carries its arrays' element counts
 * in three words after the twelve (pointers, indices, data; 0 for a NULL array), so the core refuses a short part in
 * words before reading it. MATLAB's sparse matrix knows them (jc: cols + 1, ir and pr: nzmax). */
typedef struct {
    mojolearn_sparse sp;
    int64_t counts[3];
} ml_sparse_counted;
_Static_assert(sizeof(ml_sparse_counted) == 15 * sizeof(int64_t), "a counted sparse descriptor is fifteen words");

/* A real double or logical MATLAB sparse matrix as its descriptor, read in place (X, and lane w791 a function's array). */
static void ml_sparse_of(const mxArray *X, ml_sparse_counted *spc) {
    memset(spc, 0, sizeof *spc);
    mojolearn_sparse *sp = &spc->sp;
    sp->layout = MOJOLEARN_SPARSE_CSC;
    sp->rows = (int64_t)mxGetM(X);
    sp->cols = (int64_t)mxGetN(X);
    const mwIndex *jc = mxGetJc(X);
    sp->nnz = (int64_t)jc[mxGetN(X)];
    sp->data = mxIsLogical(X) ? NULL : mxGetData(X);
    sp->data_dtype = MOJOLEARN_DTYPE_F64;
    sp->indices = (const void *)mxGetIr(X);
    sp->pointers = (const void *)jc;
    sp->index_dtype = sizeof(mwIndex) == 8 ? MOJOLEARN_DTYPE_I64 : MOJOLEARN_DTYPE_I32;
    sp->pointer_dtype = sp->index_dtype;
    /* (ABI 15: the arrays' own lengths, MOJOLEARN_SPARSE_COUNTED) */
    sp->flags = MOJOLEARN_SPARSE_CANONICAL | MOJOLEARN_SPARSE_COUNTED;
    spc->counts[0] = sp->cols + 1;
    spc->counts[1] = (int64_t)mxGetNzmax(X);
    spc->counts[2] = sp->data != NULL ? (int64_t)mxGetNzmax(X) : 0;
}

/* X as the core takes it (fit, call, call_named). */
typedef struct {
    const void *data;
    int64_t rows, cols, dtype;
    /* (lane behind-c-b, E2: `steps`, the sizing ask's MOJOLEARN_X_STEPS, deleted: mojolearn_member_call_form reads the
     * descriptor) */
    ml_sparse_counted spc;
    mojolearn_strided st;  /* lane adapters-cost: X described (another class, or rank 3), read by the core once */
    mojolearn_table tb;    /* lane forms-c: THE TABLE X (`ml_table_of`), its pieces the command's scratch */
} ml_xarg;

/* ABI 14 (capi/mojolearn_core.h "A STRIDED ARRAY": "No adapter converts or copies an array"): the core's dtype word of
 * a MATLAB numeric or logical class, as a strided descriptor names it; -1 for a class the core has no word for. */
static int64_t ml_class_dtype(mxClassID c) {
    switch (c) {
        case mxDOUBLE_CLASS: return MOJOLEARN_DTYPE_F64;
        case mxSINGLE_CLASS: return MOJOLEARN_DTYPE_F32;
        case mxINT32_CLASS: return MOJOLEARN_DTYPE_I32;
        case mxINT64_CLASS: return MOJOLEARN_DTYPE_I64;
        case mxLOGICAL_CLASS: return sizeof(mxLogical) == 1 ? MOJOLEARN_DTYPE_BOOL : -1;
        case mxINT8_CLASS: return MOJOLEARN_DTYPE_I8;
        case mxUINT8_CLASS: return MOJOLEARN_DTYPE_U8;
        case mxINT16_CLASS: return MOJOLEARN_DTYPE_I16;
        case mxUINT16_CLASS: return MOJOLEARN_DTYPE_U16;
        case mxUINT32_CLASS: return MOJOLEARN_DTYPE_U32;
        case mxUINT64_CLASS: return MOJOLEARN_DTYPE_U64;
        default: return -1;
    }
}

/* One strided descriptor of a COLUMN-MAJOR MATLAB array of `rank` (1 .. 8) extents ext[], `elem` bytes an element:
 * byte strides elem, elem * ext[0], elem * ext[0] * ext[1], ... (borrowed: the data is read during the call only).
 * (thin5-g2: rank up to 8, an x form's array of any rank; was 1 .. 3, the same words for those) */
static void ml_strided_col(mojolearn_strided *st, const void *data, int64_t dtype, int rank, const int64_t *ext,
                           size_t elem) {
    memset(st, 0, sizeof *st);
    st->data = data != NULL ? data : (const void *)&ml_no_rows;
    st->dtype = dtype;
    st->rank = rank;
    int64_t *extent = &st->extent0, *stride = &st->stride0;  /* words 6 .. 13 and 14 .. 21, axis 0 first */
    int64_t step = (int64_t)elem;
    for (int a = 0; a < rank && a < 8; a++) {  /* driver-loop: over the array's axes (at most 8) */
        extent[a] = ext[a];
        stride[a] = step;
        step *= ext[a] > 0 ? ext[a] : 1;
    }
}

/* lane w682b: the descriptor's BYTE strides made C order (the last axis fastest) over its own extents: a shaped
 * array whose data are laid out in C order (Model.fresh_arrays, c_order). Layout only. */
static void ml_strided_c_order(mojolearn_strided *st, size_t elem) {
    int64_t *extent = &st->extent0, *stride = &st->stride0;
    int64_t step = (int64_t)elem;
    for (int a = (int)st->rank - 1; a >= 0; a--) {  /* driver-loop: over the array's axes (at most 8) */
        stride[a] = step;
        step *= extent[a] > 0 ? extent[a] : 1;
    }
}

/* A block array's descriptor when it describes float32 words (a model's held row, read back after the call), else NULL.
 * (Lane last-g2: every block array is described, `ml_farray_of`.) */
static const mojolearn_strided *ml_described_f32(const void *data, int64_t dtype) {
    if (dtype != MOJOLEARN_LAYOUT_STRIDED || data == NULL) return NULL;
    const mojolearn_strided *st = (const mojolearn_strided *)data;
    return st->dtype == MOJOLEARN_DTYPE_F32 ? st : NULL;
}

/* A complex single or double array AS MATLAB HOLDS IT (lane adopt-r-matlab, core-forms B7: MOJOLEARN_STRIDED_IMAG_PLANE):
 * ONE strided descriptor of its two planes in MATLAB's column-major order, `data` the real plane (mxGetData), the word
 * `count` the imaginary plane's address (mxGetImagData; 0 when MATLAB holds none: every imaginary part 0), the byte
 * strides those of one part (4 or 8 bytes an element); the core reads the pairs from the two planes once. (Deleted:
 * `ml_complex_pairs`, the interleave of the parts into scratch, the gateway's one copy of a complex input.) */
static void ml_complex_planes(mojolearn_strided *st, const mxArray *a, const char *key, int rank, const int64_t *ext) {
    int single = mxIsSingle(a);
    if (!single && !mxIsDouble(a)) ml_fail("%s: a complex array is single or double", key);
    ml_strided_col(st, mxGetData(a), single ? MOJOLEARN_DTYPE_C64 : MOJOLEARN_DTYPE_C128, rank, ext, single ? 4 : 8);
    st->flags = MOJOLEARN_STRIDED_IMAG_PLANE;
    st->count = (int64_t)(intptr_t)mxGetImagData(a);
}

/* X DESCRIBED, MATLAB's column-major order (lane adapters-cost: was widened to float64 and, for rank 3, reordered into
 * the X3 columns here, a copy per call; the core converts once): `words` of dtype `dt`, `elem` bytes each. rows and
 * cols stay the call's sizing words (cols = steps * features); ABI 15 (lane adapters-thin K7 row 22): a rank-3 X is ONE
 * strided descriptor of rank 3 for the fit, the call and (lane behind-c-b, E2) the form ask (the core reads its steps
 * from it). (Lane last-g2: the words apart from the mxArray, so a complex X's laid-out pairs take the same body.) */
static void ml_x_words(const void *words, int64_t dt, size_t elem, const int64_t *ext, int rank, ml_xarg *x) {
    ml_strided_col(&x->st, words, dt, rank, ext, elem);
    x->data = (const void *)&x->st;
    x->rows = ext[0];
    /* (thin5-g2: cols the product of the other extents, at any rank; the same words for rank 1 .. 3) */
    int64_t rest = 1;
    for (int a = 1; a < rank; a++) rest *= ext[a];  /* driver-loop: over the array's axes (at most 8) */
    x->cols = rest;
    x->dtype = MOJOLEARN_LAYOUT_STRIDED;
}

/* A real numeric or logical X as MATLAB holds it (`ml_x_words` over its own data: no copy). */
static void ml_x_described(const mxArray *data, const int64_t *ext, int rank, ml_xarg *x) {
    int64_t dt = ml_class_dtype(mxGetClassID(data));
    if (dt < 0) ml_fail("X of class %s is not read by the core%s", mxGetClassName(data), ml_gpu_words(data));
    ml_x_words(mxGetData(data), dt, mxGetElementSize(data), ext, rank, x);
}

/* ---- lane forms-c: THE TABLE X (capi/mojolearn_core.h "A TABLE X"; tools/ops/adapter_templates/plan.py TABLE_FORM).
 * +mojolearn/Model.m `table_in` hands a MATLAB table as the struct {mojolearn_table: true, rows, vars: a cell row of the
 * variables' own arrays, categories: a cell row, a categorical variable's categories (a column cellstr in code order)
 * and [] for any other variable}; a categorical variable's array is then its codes (uint32: MATLAB's codes, counting
 * from 1, 0 for <undefined>), a string variable a cellstr with [] for <missing>. It becomes ONE mojolearn_table of
 * column pieces passed where x goes with MOJOLEARN_X_TABLE:
 *   - a numeric or logical variable of m columns: m NUMBERS pieces, each a rank-1 strided descriptor of one column of
 *     the variable's own array, by pointer, in its class's dtype (the core converts once);
 *   - a cell variable (one column): one CELLS piece, its cells laid out ONCE (`ml_table_cells`);
 *   - a categorical variable: one CODES piece, its codes by pointer with MOJOLEARN_COLUMN_ONE_BASED, its aux one CELLS
 *     piece of its k categories.
 * LIFETIME: the descriptors, the pieces and the laid-out cells are mxMalloc'd scratch of the command (MATLAB reclaims
 * them when the command returns or raises, after the core call); the variables' arrays are the command's argument,
 * alive through the call. Nothing is encoded, sorted, hashed or parsed here: the core keys the categories (the families
 * of TABLE_FORM, GradientBoosting's cat_features) and refuses in words what it cannot read. Taken only for a table: a
 * numeric X reaches this file as before (Model.m's one class test). */

/* One NUMBERS piece: one column of a variable (rows elements of `elem` bytes at `data`), lent by pointer. */
static void ml_table_numbers(mojolearn_column *p, int64_t feature, const void *data, int64_t dtype, int64_t rows,
                             size_t elem) {
    mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof(mojolearn_strided));
    ml_strided_col(st, data, dtype, 1, &rows, elem);
    memset(p, 0, sizeof *p);
    p->kind = MOJOLEARN_COLUMN_NUMBERS;
    p->feature = feature;
    p->rows = rows;
    p->data = (const void *)st;
}

/* One CELLS piece of a cell array's cells, laid out ONCE as the header says: a uint8 tag per row, an int64 word per row,
 * the text cells' UTF-8 bytes back to back and rows + 1 offsets. A cell's EXACT kind is its tag (no conversion): a char
 * row (or '') TEXT, [] (or an unset cell) NONE, a double or single scalar REAL (its float64 bits; NaN the missing
 * category, the core's reading), a logical or integer scalar INTEGER (its value; a uint64 at or above 2^63 WIDE, its
 * own bits: the core rounds it), anything else OTHER (refused by the core in words naming the cell). Serial by nature: MATLAB's
 * cells are read one at a time. */
static void ml_table_cells(mojolearn_column *p, int64_t feature, const mxArray *c, const char *what) {
    size_t n = mxGetNumberOfElements(c);
    uint8_t *tags = (uint8_t *)mxMalloc(n ? n : 1);
    int64_t *words = (int64_t *)mxMalloc(sizeof(int64_t) * (n ? n : 1));
    int64_t *offsets = (int64_t *)mxMalloc(sizeof(int64_t) * (n + 1));
    char **parts = (char **)mxMalloc(sizeof(char *) * (n ? n : 1));
    size_t total = 0;
    offsets[0] = 0;
    for (size_t r = 0; r < n; r++) {  /* one cell of the caller's: its tag, its word, its UTF-8 */
        const mxArray *e = mxGetCell(c, (mwIndex)r);
        size_t len = 0;
        uint8_t tag = MOJOLEARN_CELL_OTHER;
        words[r] = 0;
        parts[r] = NULL;
        if (e == NULL || ml_is_none(e)) {
            tag = MOJOLEARN_CELL_NONE;
        } else if (mxIsChar(e) && (mxGetNumberOfElements(e) == 0 || mxGetM(e) == 1)) {
            parts[r] = ml_utf8(e, what, &len);
            tag = MOJOLEARN_CELL_TEXT;
        } else if (mxGetNumberOfElements(e) == 1 && !mxIsComplex(e) && !mxIsSparse(e)) {
            const void *v = mxGetData(e);
            double d = 0.0;
            tag = MOJOLEARN_CELL_INTEGER;
            switch (mxGetClassID(e)) {
                case mxDOUBLE_CLASS: memcpy(&words[r], v, sizeof(double)); tag = MOJOLEARN_CELL_REAL; break;
                case mxSINGLE_CLASS:
                    d = (double)*(const float *)v;
                    memcpy(&words[r], &d, sizeof(double));
                    tag = MOJOLEARN_CELL_REAL;
                    break;
                case mxLOGICAL_CLASS: words[r] = *(const mxLogical *)v ? 1 : 0; break;
                case mxINT8_CLASS: words[r] = *(const int8_t *)v; break;
                case mxUINT8_CLASS: words[r] = *(const uint8_t *)v; break;
                case mxINT16_CLASS: words[r] = *(const int16_t *)v; break;
                case mxUINT16_CLASS: words[r] = *(const uint16_t *)v; break;
                case mxINT32_CLASS: words[r] = *(const int32_t *)v; break;
                case mxUINT32_CLASS: words[r] = *(const uint32_t *)v; break;
                case mxINT64_CLASS: words[r] = *(const int64_t *)v; break;
                case mxUINT64_CLASS: {
                    /* from 2^63 on its own bits, CELL_WIDE: the core rounds it (was double() here) */
                    uint64_t u = *(const uint64_t *)v;
                    memcpy(&words[r], &u, sizeof u);
                    if (u > (uint64_t)INT64_MAX) tag = MOJOLEARN_CELL_WIDE;
                    break;
                }
                default: tag = MOJOLEARN_CELL_OTHER; break;
            }
        }
        tags[r] = tag;
        total += len;
        offsets[r + 1] = (int64_t)total;
    }
    char *text = (char *)mxMalloc(total ? total : 1);
    for (size_t r = 0; r < n; r++) {
        size_t len = (size_t)(offsets[r + 1] - offsets[r]);
        if (len) memcpy(text + offsets[r], parts[r], len);
    }
    memset(p, 0, sizeof *p);
    p->kind = MOJOLEARN_COLUMN_CELLS;
    p->feature = feature;
    p->rows = (int64_t)n;
    p->data = (const void *)tags;
    p->aux = (const void *)words;
    p->text = (const void *)text;
    p->offsets = offsets;
}

/* THE TABLE X of Model.m's table struct `T` into *tb (`what` names it in refusals: "X", "eval_set"). */
static void ml_table_of(const mxArray *T, mojolearn_table *tb, const char *what) {
    const mxArray *rows_a = mxGetField(T, 0, "rows"), *vars = mxGetField(T, 0, "vars"),
                  *cats = mxGetField(T, 0, "categories");
    if (rows_a == NULL || vars == NULL || cats == NULL || !mxIsCell(vars) || !mxIsCell(cats) ||
        mxGetNumberOfElements(cats) != mxGetNumberOfElements(vars)) {
        ml_fail("%s: a table is given as MATLAB's table (mojolearn.Model.table_in lays it out)", what);
    }
    int64_t rows = ml_i64(rows_a, "a table's rows");
    size_t nv = mxGetNumberOfElements(vars), np = 0;
    for (size_t v = 0; v < nv; v++) {  /* driver-loop: over the table's variables (the pieces' count) */
        const mxArray *a = mxGetCell(vars, (mwIndex)v), *cat = mxGetCell(cats, (mwIndex)v);
        if (a == NULL || mxGetNumberOfDimensions(a) != 2 || (int64_t)mxGetM(a) != rows) {
            ml_fail("%s: table variable %llu is not one array of the table's %lld rows", what,
                    (unsigned long long)(v + 1), (long long)rows);
        }
        if (cat != NULL && mxIsCell(cat)) {
            if (mxGetClassID(a) != mxUINT32_CLASS || mxGetN(a) != 1) {
                ml_fail("%s: categorical variable %llu travels as its uint32 codes", what, (unsigned long long)(v + 1));
            }
            np += 1;
        } else if (mxIsCell(a)) {
            if (mxGetN(a) != 1) ml_fail("%s: cell variable %llu is one column", what, (unsigned long long)(v + 1));
            np += 1;
        } else if ((mxIsNumeric(a) || mxIsLogical(a)) && !mxIsComplex(a) && !mxIsSparse(a) &&
                   ml_class_dtype(mxGetClassID(a)) >= 0) {
            np += mxGetN(a);
        } else {
            ml_fail("%s: table variable %llu of class %s is not read by the core (numbers, logical, text cells, "
                    "string or categorical)", what, (unsigned long long)(v + 1), mxGetClassName(a));
        }
    }
    mojolearn_column *pieces = (mojolearn_column *)mxMalloc(sizeof(mojolearn_column) * (np ? np : 1));
    int64_t feature = 0;
    size_t k = 0;
    for (size_t v = 0; v < nv; v++) {  /* driver-loop: over the table's variables */
        const mxArray *a = mxGetCell(vars, (mwIndex)v), *cat = mxGetCell(cats, (mwIndex)v);
        if (cat != NULL && mxIsCell(cat)) {
            mojolearn_column *block = (mojolearn_column *)mxMalloc(sizeof(mojolearn_column));
            ml_table_cells(block, feature, cat, what);
            mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof(mojolearn_strided));
            ml_strided_col(st, mxGetData(a), MOJOLEARN_DTYPE_U32, 1, &rows, sizeof(uint32_t));
            mojolearn_column *p = &pieces[k++];
            memset(p, 0, sizeof *p);
            p->kind = MOJOLEARN_COLUMN_CODES;
            p->feature = feature++;
            p->rows = rows;
            p->flags = MOJOLEARN_COLUMN_ONE_BASED;
            p->data = (const void *)st;
            p->aux = (const void *)block;
            p->count = 1;
        } else if (mxIsCell(a)) {
            ml_table_cells(&pieces[k++], feature++, a, what);
        } else {
            int64_t dt = ml_class_dtype(mxGetClassID(a));
            size_t elem = mxGetElementSize(a);
            const unsigned char *base = (const unsigned char *)mxGetData(a);
            for (size_t j = 0; j < mxGetN(a); j++) {  /* driver-loop: over the variable's columns */
                ml_table_numbers(&pieces[k++], feature++, base != NULL ? base + j * (size_t)rows * elem : NULL, dt,
                                 rows, elem);
            }
        }
    }
    memset(tb, 0, sizeof *tb);
    tb->rows = rows;
    tb->cols = feature;
    tb->n_pieces = (int64_t)k;
    tb->pieces = pieces;
}

/* X: none ([], a 0x0 double: a method without X); a MATLAB sparse matrix (CSC, read in place: MATLAB's ir / jc are
 * 0-based and its row indices strictly ascending within each column, so MOJOLEARN_SPARSE_CANONICAL is MATLAB's own
 * promise; a logical sparse matrix is a pattern, data NULL); a datetime column (a struct of int64 nanoseconds that
 * +mojolearn/Model.m makes from a datetime: MOJOLEARN_DTYPE_DATETIME_NS, the X of a member that takes X as given); a
 * matrix or an array of rank 3 .. 8 (rows x steps x features: the core reads its steps) of any numeric or logical
 * class DESCRIBED as it is (`ml_x_described`: the core takes a dense one by pointer, converts any other once; nothing
 * is converted or copied here); lane forms-c: a table (Model.m's table struct) as THE TABLE X (`ml_table_of`,
 * MOJOLEARN_X_TABLE; rows / cols the table's). (Lane last-g2: `xform`, which only chose between two equal descriptors,
 * deleted.) */

static void ml_x_of(const mxArray *X, ml_xarg *x) {
    memset(x, 0, sizeof *x);
    x->dtype = MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    if (ml_is_none(X)) return;
    if (mxIsStruct(X) && mxGetField(X, 0, "mojolearn_table") != NULL) {
        ml_table_of(X, &x->tb, "X");
        x->data = (const void *)&x->tb;
        x->rows = x->tb.rows;
        x->cols = x->tb.cols;
        x->dtype = MOJOLEARN_X_TABLE;
        return;
    }
    if (mxIsStruct(X) && mxGetField(X, 0, "mojolearn_shaped") != NULL) {
        /* mojolearn.Model.shaped(X, [rows steps features]): a rank-3 X MATLAB cannot hold as 3-D (one feature: MATLAB
         * drops a trailing extent of 1), its data a numeric array of rows * steps * features elements in MATLAB's
         * order; or [rows features], a matrix */
        const mxArray *shape = mxGetField(X, 0, "shape"), *data = mxGetField(X, 0, "data");
        if (shape == NULL || data == NULL || mxGetNumberOfElements(shape) < 1 || mxGetNumberOfElements(shape) > 3 ||
            mxIsComplex(data) || mxIsSparse(data) || (!mxIsNumeric(data) && !mxIsLogical(data))) {
            ml_fail("a shaped X is numeric data with a shape of [n], [rows features] or [rows steps features]");
        }
        if (mxGetNumberOfElements(shape) == 1) {
            /* thin4-g2 (thin3-core rows 23, D2): mojolearn.Model.shaped(x, [n]), Python's 1-D X (MATLAB holds no rank-1
             * array: a vector is a matrix): ONE rank-1 strided descriptor of the data as MATLAB holds it (no copy), its
             * sizing word MOJOLEARN_FEATURES_VECTOR, so mojolearn_member_call_form sizes it by the method's vector
             * form and the core refuses it, in its words, for a method that takes none */
            int64_t n = 0;
            if (!ml_whole(ml_as_double(shape)[0], &n) || n < 0) ml_fail("a shape is whole extents");
            if ((uint64_t)n != (uint64_t)mxGetNumberOfElements(data)) {
                ml_fail("a shaped X's shape does not hold its %llu elements", (unsigned long long)mxGetNumberOfElements(data));
            }
            int64_t ext[3] = {n, 0, 0};
            ml_x_described(data, ext, 1, x);
            x->cols = MOJOLEARN_FEATURES_VECTOR;
            return;
        }
        double *s = ml_as_double(shape);
        int64_t ext[3] = {0, 0, 1};
        for (size_t k = 0; k < mxGetNumberOfElements(shape); k++) {
            if (!ml_whole(s[k], &ext[k]) || ext[k] < 0) ml_fail("a shape is whole extents");
        }
        if ((uint64_t)ml_count_of(ext, 3, "a shaped X") != (uint64_t)mxGetNumberOfElements(data)) {
            ml_fail("a shaped X's shape does not hold its %llu elements", (unsigned long long)mxGetNumberOfElements(data));
        }
        /* described as it is (lane adapters-cost; lane last-g2: a matrix too, its dense pointer deleted) */
        ml_x_described(data, ext, mxGetNumberOfElements(shape) == 3 ? 3 : 2, x);
        return;
    }
    if (mxIsStruct(X)) {
        const mxArray *t = mxGetField(X, 0, "ml_datetime_ns");
        if (t == NULL || mxGetClassID(t) != mxINT64_CLASS) ml_fail("X is a numeric matrix");
        /* lane del-g2 (core12: a given X admits DATETIME_NS descriptors): Model.m's int64 nanosecond ticks DESCRIBED as
         * MATLAB holds them (`ml_x_words`, dtype MOJOLEARN_DTYPE_DATETIME_NS), as every other X; deleted: the dense
         * pointer with MOJOLEARN_LAYOUT_COLUMN_MAJOR */
        int64_t ext[2] = {(int64_t)mxGetM(t), (int64_t)mxGetN(t)};
        ml_x_words(mxGetData(t), MOJOLEARN_DTYPE_DATETIME_NS, sizeof(int64_t), ext, 2, x);
        return;
    }
    if (mxIsComplex(X) && mxIsSparse(X)) ml_fail("a sparse X is real (double or logical)");
    if (mxIsSparse(X)) {
        if (!mxIsDouble(X) && !mxIsLogical(X)) ml_fail("a sparse X is double or logical");
        ml_sparse_of(X, &x->spc);
        x->data = (const void *)&x->spc;
        x->rows = x->spc.sp.rows;
        x->cols = x->spc.sp.cols;
        x->dtype = MOJOLEARN_LAYOUT_SPARSE;
        return;
    }
    if (!mxIsNumeric(X) && !mxIsLogical(X)) {
        ml_fail("X is a numeric or logical matrix, not a %s%s", mxGetClassName(X), ml_gpu_words(X));
    }
    mwSize nd = mxGetNumberOfDimensions(X);
    const mwSize *d = mxGetDimensions(X);
    if (nd > 8) ml_fail("X has %d dimensions; an array has at most 8", (int)nd);
    /* EVERY numeric or logical X, of rank 2 .. 8, AS MATLAB HOLDS IT: one column-major strided descriptor (no copy, no
     * reorder); the core takes a dense one of a dtype it reads by pointer with its column-major bit (as the dense pointer
     * went), converts any other once, takes it in the method's form (thin5-g2: an x form's answer sized in X's terms,
     * `ml_call_form`) and refuses a rank the method does not take in its words. Lane thin8-g2 (capi-root2 thin7 FOR 2 / M1
     * X4): a CNN's n x c x h x w X too (`_strided_in` METHOD_X_IMAGES). (Deleted: the rank-4 reorder into C order and
     * Model.m's rank-4 refusal; lane last-g2: the dense pointer of a matrix of double / single / int32 / int64 beside
     * the describer, and the xform branch, the same descriptor.) */
    int64_t ext[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (mwSize a = 0; a < nd; a++) ext[a] = (int64_t)d[a];  /* driver-loop: over X's axes (at most 8) */
    if (mxIsComplex(X)) {
        /* lane last-g2: a complex X DESCRIBED as C64 / C128; the core takes it for a method of complex X and refuses it
         * for any other in its words. (Was: refused here for every estimator, "X is real".) Lane adopt-r-matlab (B7):
         * its two planes as MATLAB holds them (`ml_complex_planes`), the descriptor `ml_x_words` makes then given them */
        ml_x_words(mxGetData(X), 0, 0, ext, (int)nd, x);
        ml_complex_planes(&x->st, X, "X", (int)nd, ext);
        return;
    }
    ml_x_described(X, ext, (int)nd, x);
}


/* (lane behind-c-b, E2: `ml_step_width` and ML_SIZE_STEPS, the sizing ask's per-step width and step word of a rank-3 X,
 * deleted: mojolearn_member_call_form reads X's descriptor as the call does) */

/* y AS MATLAB HOLDS IT (ABI 14, row 4; lane adapters2): the core routes it by the method's schema (labels encoded,
 * targets cast, a y taken as given kept, a series in its form; lane behind-c-b, E1: every fit passes it to
 * mojolearn_member_call_named, which takes it as given). A cell of
 * texts is TEXT labels (packed once); numbers by pointer column-major: double / single / int32 / int64 as they are, a
 * logical as MOJOLEARN_DTYPE_BOOL (thin4-g2, row 29); another integer class widened once to double. A given y with no
 * rows keeps a non-NULL address (Python's
 * y=[]: the core's empty-y words). */
static const void *ml_y_of(const mxArray *y, int64_t *rows, int64_t *cols, int64_t *dtype) {
    *rows = 0;
    *cols = 0;
    *dtype = MOJOLEARN_DTYPE_F64;
    if (ml_is_none(y)) return NULL;
    if (mxIsStruct(y) && mxGetField(y, 0, "mojolearn_shaped") != NULL) {
        /* (wave 23, box job cpc1-0095) mojolearn.Model.shaped(y, shape): a y whose rank MATLAB's own array does not say
         * (a (1, n) row or an (n, 1) column of rank 2, a vector of rank 1), as X's stated shape is read: DESCRIBED with
         * the stated rank and extents over its data in MATLAB's order, the core taking it as given (KaplanMeierFitter's
         * (1, 6) durations met no "one-dimensional" refusal as a MATLAB row). mxMalloc'd scratch of the command.
         * (wave 27, matlab.log of box job cpc1-0097: any rank 1 .. 8, as the descriptor holds; a layer's backward takes a
         * (batch, steps, features) gradient y, as Python and the C runner pass it, and the mex refused it before the
         * core: "of rank 1 or 2", the case's core refusal never met) */
        const mxArray *shape = mxGetField(y, 0, "shape"), *data = mxGetField(y, 0, "data");
        size_t rank = shape != NULL ? mxGetNumberOfElements(shape) : 0;
        if (data == NULL || rank < 1 || rank > 8 || mxIsComplex(data) || mxIsSparse(data) ||
            (!mxIsNumeric(data) && !mxIsLogical(data))) {
            ml_fail("y: a stated shape is {mojolearn_shaped, data, shape} of rank 1 to 8 over numbers");
        }
        const double *sv = ml_as_double(shape);
        int64_t ext[8] = {0, 1, 0, 0, 0, 0, 0, 0};
        uint64_t count = 1;
        for (size_t a = 0; a < rank; a++) {  /* driver-loop: over the stated axes (at most 8) */
            if (!ml_whole(sv[a], &ext[a]) || ext[a] < 0) ml_fail("y: a stated shape is whole extents");
            count *= (uint64_t)ext[a];
        }
        if (count != (uint64_t)mxGetNumberOfElements(data)) {
            ml_fail("y: the stated shape does not hold its data's %llu elements",
                    (unsigned long long)mxGetNumberOfElements(data));
        }
        int64_t cdt = ml_class_dtype(mxGetClassID(data));
        if (cdt < 0) ml_fail("y of class %s is not read by the core%s", mxGetClassName(data), ml_gpu_words(data));
        mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
        ml_strided_col(st, mxGetData(data), cdt, (int)rank, ext, mxGetElementSize(data));
        *rows = ext[0];
        *cols = ext[1];
        *dtype = MOJOLEARN_LAYOUT_STRIDED;
        return (const void *)st;
    }
    if (mxIsCell(y)) {
        int matrix = mxGetNumberOfDimensions(y) == 2 && mxGetM(y) > 1 && mxGetN(y) > 1;
        *rows = (int64_t)mxGetNumberOfElements(y);
        *cols = 1;
        *dtype = MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_DTYPE_TEXT;
        if (matrix) {
            /* a cell MATRIX of text labels (a recurrent classifier's one label a step, n x T): its values in MATLAB's
             * column-major order, said so with its extents, as a numeric matrix is; was one vector of n T values in
             * that order, which the core read row by row */
            *rows = (int64_t)mxGetM(y);
            *cols = (int64_t)mxGetN(y);
            *dtype |= MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        }
        const int64_t ext[2] = {*rows, *cols};
        return ml_pack_texts(y, "y", matrix ? 2 : 1, ext);
    }
    if (mxIsComplex(y) || mxIsSparse(y) || (!mxIsNumeric(y) && !mxIsLogical(y))) {
        ml_fail("y is a numeric or logical vector or matrix, or a cell array of text labels");
    }
    if (mxGetNumberOfDimensions(y) != 2) ml_fail("y is a vector or a matrix");
    *rows = (int64_t)mxGetM(y);
    *cols = (int64_t)mxGetN(y);
    if (mxIsLogical(y)) {
        /* thin4-g2 (row 29): a logical y (MATLAB's one byte 0 / 1 each) as MOJOLEARN_DTYPE_BOOL by pointer: the core keeps
         * bool labels (classes_ and predictions in BOOL, member_present_label_dtype) and casts targets once. (Deleted:
         * Model.m `labels`' double(y) copy.) */
        *dtype = MOJOLEARN_DTYPE_BOOL | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        return ml_data(y);
    }
    int64_t dt = ml_dtype_as_is(y);
    if (dt < 0) {
        /* lane last-g2: another integer class (int8 / uint8 / int16 / uint16 / uint32 / uint64) DESCRIBED as MATLAB
         * holds it (a vector as rank 1, a matrix rank 2, column-major); the core converts it once and refuses a value
         * out of range in its words. (Deleted: the widening copy to float64 here, `ml_as_double`, and its 2^53 check.)
         * mxMalloc'd scratch of the command. */
        int64_t cdt = ml_class_dtype(mxGetClassID(y));
        if (cdt < 0) ml_fail("y of class %s is not read by the core%s", mxGetClassName(y), ml_gpu_words(y));
        mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
        int64_t ext[2] = {*rows, *cols};
        int64_t n = *rows * *cols;
        int vec = *rows == 1 || *cols == 1;
        ml_strided_col(st, mxGetData(y), cdt, vec ? 1 : 2, vec ? &n : ext, mxGetElementSize(y));
        *dtype = MOJOLEARN_LAYOUT_STRIDED;
        return (const void *)st;
    }
    *dtype = dt | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    return ml_data(y);
}

/* Sample weights of any numeric or logical class DESCRIBED as a vector of their elements (lane adapters-cost: was
 * widened to float64 here; the core takes double / single by pointer and converts any other once; lane last-g2: the
 * double / single pointer beside the describer deleted). The descriptor is mxMalloc'd scratch, reclaimed when the
 * command returns, as every scratch of a command. */
static const void *ml_w_of(const mxArray *w, int64_t *n, int64_t *dtype) {
    *n = 0;
    *dtype = MOJOLEARN_DTYPE_F64;
    if (ml_is_none(w)) return NULL;
    if (mxIsComplex(w) || mxIsSparse(w) || (!mxIsNumeric(w) && !mxIsLogical(w))) {
        ml_fail("sample_weight is numeric%s", ml_gpu_words(w));
    }
    *n = (int64_t)mxGetNumberOfElements(w);
    int64_t dt = ml_class_dtype(mxGetClassID(w));
    if (dt < 0) ml_fail("sample_weight of class %s is not read by the core%s", mxGetClassName(w), ml_gpu_words(w));
    mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof(mojolearn_strided));
    if (mxGetNumberOfDimensions(w) == 2 && mxGetM(w) > 1 && mxGetN(w) > 1) {
        /* lane w37-audit: a MATRIX sample_weight (a sequence estimator's one weight a step) described with its shape,
         * column-major, so the core reads it as (n_records, max_length) or refuses it naming the shape (capi/
         * mojolearn_core.h NULL RULES); was one vector of every element in MATLAB's column order, which the core read
         * row-major: the steps' weights transposed */
        int64_t ext[2] = {(int64_t)mxGetM(w), (int64_t)mxGetN(w)};
        ml_strided_col(st, mxGetData(w), dt, 2, ext, mxGetElementSize(w));
    } else {
        ml_strided_col(st, mxGetData(w), dt, 1, n, mxGetElementSize(w));
    }
    *dtype = MOJOLEARN_LAYOUT_STRIDED;
    return (const void *)st;
}

/* ---- 2. values: named values (a construction, set_params, a grid, a method's or a function's keywords) ----------- */

typedef struct {
    int64_t n;
    const char **keys;
    int64_t *kinds;
    double *numbers;
    int64_t *integers;
    const char **texts;
    const double **tuples;
    const int64_t **handles;
    /* thin4-g2 (D3): digest(value)'s arrays (the ARRAY leaves of its one TREE, ml_tree_node with `leaves`), each an
     * entry `tree_items_key` of the function's array list at the declared rank `tree_items_rank` (cmd_function_call
     * appends them); none for every other value */
    const mxArray **tree_items;
    size_t n_tree_items;
    const char *tree_items_key;
    int64_t tree_items_rank;
} ml_named;

/* Whether the manifest value type `types` ("int|float|None", "array|None", ...) names `word`. */
static int ml_type_has(const char *types, const char *word) {
    size_t n = strlen(word);
    const char *p = types;
    while (p && *p) {
        const char *bar = strchr(p, '|');
        size_t len = bar ? (size_t)(bar - p) : strlen(p);
        if (len == n && !strncmp(p, word, n)) return 1;
        p = bar ? bar + 1 : NULL;
    }
    return 0;
}

/* The rows x cols a value's elements are read as (`shaped`: the rows and columns mojolearn.Model.shaped stated,
 * columns 0 a vector; NULL: MATLAB's own size, a row or a column a vector). 0 for a vector, else the matrix's rows. */
static int64_t ml_value_rows(const mxArray *v, const int64_t *shaped, const char *key, int64_t *cols) {
    if (shaped != NULL) {
        *cols = shaped[1];
        return shaped[1] > 0 ? shaped[0] : 0;
    }
    if (mxGetNumberOfDimensions(v) != 2) ml_fail("%s is a vector or a matrix", key);
    mwSize m = mxGetM(v), n = mxGetN(v);
    if (m <= 1 || n <= 1) {
        *cols = 0;
        return 0;
    }
    *cols = (int64_t)n;
    return (int64_t)m;
}

/* lane thin8-g2 (mrun-g2's MATLAB gap: an ARRAY / INTEGERS matrix value was transposed here into a row-major copy): a
 * MATRIX value AS MATLAB HOLDS IT, one column-major mojolearn_strided (`ml_strided_col`, the gateway's one describer)
 * with MOJOLEARN_VALUE_STRIDED or-ed into its kind; the core admits and converts it once. Lane del-g2 (core12: a
 * NUMBERS value may carry MOJOLEARN_VALUE_STRIDED, and an INTEGERS value given float64 is read element by element as
 * whole numbers): a VECTOR, one row or one column is described too, rank 1 of its elements (a shaped 1 x n matrix rank
 * 2), so no value of a numeric class is converted here. 1 when described; 0 for a logical value or a class with no
 * descriptor dtype (the encodings below). The descriptor is mxMalloc'd for this command (no MEX value is lent). */
static int ml_value_described(const mxArray *v, const int64_t *shaped, const char *key, int64_t kind, ml_named *out,
                              int64_t i) {
    int64_t cols = 0;
    mwSize nd = mxGetNumberOfDimensions(v);
    int64_t m = (nd > 2 && nd <= 8 && shaped == NULL) ? 0 : ml_value_rows(v, shaped, key, &cols);
    int64_t dt = ml_class_dtype(mxGetClassID(v));
    /* (lane adopt-r-matlab, core-forms B5: a logical too, its bytes MOJOLEARN_DTYPE_BOOL: the core reads a bool array) */
    if (dt < 0) return 0;
    mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
    int matrix = cols > 0;
    if (nd > 2 && nd <= 8 && shaped == NULL) {
        /* lane w560-array-params: an N-D MATLAB array (rank 3 .. 8) described with ITS shape, column-major, so the
         * parameter receives its true rank and element type (one that reads them takes any rank; any other refuses a
         * rank above 2 in its words); a matrix and a vector as below */
        const mwSize *dims = mxGetDimensions(v);
        int64_t ext_n[8] = {0};
        for (mwSize a = 0; a < nd; a++) ext_n[a] = (int64_t)dims[a];  /* driver-loop: over the axes (at most 8) */
        ml_strided_col(st, mxGetData(v), dt, (int)nd, ext_n, mxGetElementSize(v));
        out->kinds[i] = kind | MOJOLEARN_VALUE_STRIDED;
        out->tuples[i] = (const double *)(const void *)st;
        out->numbers[i] = (double)dims[1];
        out->integers[i] = (int64_t)mxGetNumberOfElements(v);
        return 1;
    }
    int64_t ext[2] = {matrix ? m : (int64_t)mxGetNumberOfElements(v), cols};
    ml_strided_col(st, mxGetData(v), dt, matrix ? 2 : 1, ext, mxGetElementSize(v));
    out->kinds[i] = kind | MOJOLEARN_VALUE_STRIDED;
    out->tuples[i] = (const double *)(const void *)st;
    out->numbers[i] = (double)cols;
    out->integers[i] = (int64_t)mxGetNumberOfElements(v);
    return 1;
}

/* (Deleted, lane adopt-r-matlab (core-forms B5): `ml_row_major_doubles`, a numeric value widened to float64 and made
 * row-major: every numeric container goes untyped AS MATLAB HOLDS IT, ml_value_described.) */

static int ml_is_integer_class(mxClassID c) {
    return c == mxINT8_CLASS || c == mxUINT8_CLASS || c == mxINT16_CLASS || c == mxUINT16_CLASS ||
           c == mxINT32_CLASS || c == mxUINT32_CLASS || c == mxINT64_CLASS || c == mxUINT64_CLASS;
}

static int ml_is_cellstr(const mxArray *c) {
    if (!mxIsCell(c)) return 0;
    size_t n = mxGetNumberOfElements(c);
    for (size_t i = 0; i < n; i++) {
        const mxArray *e = mxGetCell(c, (mwIndex)i);
        if (e == NULL || !mxIsChar(e)) return 0;
    }
    return 1;
}

/* ONE MATLAB value as one named value of the core (kind, number, integer, text, tuple, handles), by the manifest value
 * type of its parameter (`types`, "" unknown): the R runtime's rule (r/mojolearn/R/model.R `.ml_values`) in MATLAB's
 * terms. [] (a 0x0 double) is Python's None; true / false a bool; a char row a str (a list of one text where the type
 * takes texts); a cell of texts a TEXTS list ({key, value} rows a TREE dict where the type takes a dict); a scalar of an
 * integer class an INT, exactly; a double or single scalar an INT when the type takes an int and the number is whole
 * and either the type takes no float or the number is above 1 in magnitude (a fraction is at most 1), else a FLOAT; an
 * integer-class array (or a double one where the type takes integers only) INTEGERS, exact and row-major; a numeric
 * array an ARRAY (row-major, its columns) where the type takes an array, else a NUMBERS tuple where it takes a tuple /
 * list; a scalar struct of numbers a DICT where the type takes one. MATLAB holds [5] and 5 alike, and a row vector
 * and a 1 x n matrix alike: one element is a list of one where the type takes only list forms (`one_is_list`), a row
 * or a column a vector (the ARRAY encoding's columns 0), and mojolearn.Model.shaped(data, [n]) / (data, [rows cols])
 * states the rank where that reading is not the one meant (a 1 x n matrix, a list of one where the type also takes a
 * number). +mojolearn/Model.m turns a nested model into a
 * struct {ml_estimator: its handle}, a list of models into {ml_estimators: handles, ml_names: names}, a function
 * handle into {ml_callable: its text} and a datetime into {ml_datetime_ns: int64 nanoseconds}. Every check of the
 * value itself is the core's. */
/* ABI 14 (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE; lane adapters2): a NESTED VALUE (a param_grid: a struct of
 * candidate lists, a struct array or a cell of such structs) as ONE TREE: its nodes in pre-order, two structure words
 * each (kind | count << 8, and the exact int or a nested model's handle), a number and a NUL-ended text. [] None, a
 * logical scalar a bool, a char row a str, a whole number of an integer class or a whole double an int, any other
 * number a float, a scalar struct a dict (each field: its name's node, then its value's), {ml_estimator: handle} a
 * nested model, a cell, a struct array or a numeric / logical array of other than one element a list. Structure only:
 * the walk is over the value's nodes, never over data. */
typedef struct {
    int64_t n, cap;
    int64_t *words;
    double *numbers;
    char *texts;
    size_t text_bytes, text_cap;
    /* thin4-g2 (D3): `leaves` 1 for digest(value)'s tree (the leaf kinds below, ml_tree_leaf); its numeric arrays are
     * collected in `items` (the function's "items" array list, item k at word 2 = k) */
    int leaves;
    const mxArray **items;
    size_t n_items, items_cap;
} ml_tree;

static void ml_tree_text(ml_tree *t, const char *s, size_t len) {
    if (t->text_bytes + len + 1 > t->text_cap) {
        t->text_cap = (t->text_bytes + len + 1) * 2;
        t->texts = (char *)mxRealloc(t->texts, t->text_cap);
    }
    memcpy(t->texts + t->text_bytes, s, len);
    t->text_bytes += len;
    t->texts[t->text_bytes++] = '\0';
}

/* thin2-g2 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): node j a TEXT leaf, its word 2 its UTF-8 byte length
 * + 1, so a text holding NUL (a MATLAB char row may: ml_utf8 keeps it) reaches the core whole */
static void ml_tree_leaf_text(ml_tree *t, int64_t j, const char *s, size_t len) {
    t->words[2 * j] = MOJOLEARN_VALUE_TEXT;
    t->words[2 * j + 1] = (int64_t)len + 1;
    ml_tree_text(t, s, len);
}

static int64_t ml_tree_slot(ml_tree *t) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 16;
        t->words = (int64_t *)mxRealloc(t->words, sizeof(int64_t) * 2 * (size_t)t->cap);
        t->numbers = (double *)mxRealloc(t->numbers, sizeof(double) * (size_t)t->cap);
    }
    int64_t j = t->n++;
    t->words[2 * j] = 0;
    t->words[2 * j + 1] = 0;
    t->numbers[j] = 0.0;
    return j;
}

static void ml_tree_node(ml_tree *t, const mxArray *x, const char *key);

static void ml_tree_scalar(ml_tree *t, int64_t j, const mxArray *x, const double *values, size_t k, const char *key) {
    /* element k of a numeric / logical array as one node; `values` the array's elements as float64, widened ONCE by
     * the caller (lane adapters-cost: each element widened the whole array again, n copies of n elements) */
    double d = values[k];
    int64_t whole = 0;
    mxClassID c = mxGetClassID(x);
    if (mxIsLogical(x)) {
        t->words[2 * j] = MOJOLEARN_VALUE_BOOL;
        t->numbers[j] = d != 0.0;
    } else if (c == mxINT64_CLASS || c == mxUINT64_CLASS) {
        /* a 64-bit element read exactly (its double may round): an INT, or from 2^63 on (uint64) the header's one
         * form of an integer outside int64, a BIGINT of its spelling. (Was refused past 2^53 in ml_as_double.) */
        uint64_t u = ((const uint64_t *)mxGetData(x))[k];
        if (c == mxUINT64_CLASS && u > (uint64_t)INT64_MAX) {
            char digits[24];
            t->words[2 * j] = MOJOLEARN_TREE_BIGINT;
            ml_tree_text(t, digits, (size_t)snprintf(digits, sizeof digits, "%llu", (unsigned long long)u));
            return;
        }
        t->words[2 * j] = MOJOLEARN_VALUE_INT;
        t->words[2 * j + 1] = (int64_t)u;
        t->numbers[j] = d;
    } else if (ml_is_integer_class(c) && ml_whole(d, &whole)) {
        t->words[2 * j] = MOJOLEARN_VALUE_INT;
        t->words[2 * j + 1] = whole;
        t->numbers[j] = d;
    } else {
        /* lane thin8-g2 (core8 g2 #4, core9 item 12): a double / single element is a FLOAT marked
         * MOJOLEARN_VALUE_UNTYPED: the core applies the int-or-float rule by the nested parameter's value type, reads a
         * whole one as a fold's row and writes it as a JSON int. (Deleted: the whole-double -> INT rule here.) */
        t->words[2 * j] = MOJOLEARN_VALUE_FLOAT | MOJOLEARN_VALUE_UNTYPED;
        t->numbers[j] = d;
    }
    (void)key;
    ml_tree_text(t, "", 0);
}

/* thin4-g2 (D3): node j of digest(value)'s ONE TREE, with the leaf kinds (capi/mojolearn_core.h "TREE LEAVES FOR ANY
 * VALUE"), in the reading order of the deleted Model.m `digest_tree` / `digest_tree_node` (last at f1322d801b), so every
 * value keeps its digest: an empty numeric array (and an unset cell element) None; a logical scalar a bool; a scalar of
 * an integer class an int (exact; a uint64 from 2^63 on a MOJOLEARN_TREE_BIGINT of its digits); a real double / single scalar a float (a whole
 * double too: a digest reads MATLAB's double as Python's float); a char row or a string scalar a text (its UTF-8 byte
 * length + 1 in word 2, a char(0) kept); a uint8 row MOJOLEARN_TREE_BYTES, its bytes RAW (word 2 their count + 1: the
 * core writes the hex, thin3-core); any other numeric or logical array an ARRAY node, item k of `items`; a cell a list
 * (its elements in MATLAB's order); a scalar struct naming ml_result_class a MOJOLEARN_TREE_RECORD (its class, then
 * every other field as a key node and its value node); any other scalar struct a dict (field name, value); a
 * containers.Map a dict (its keys in keys() order, each key node then its value node: one keys() and one values() call
 * back into MATLAB); anything else MOJOLEARN_TREE_OTHER, its class name. The core writes the structure text. Structure
 * only: the walk is over the value's nodes, never over an array's elements. */
/* thin5-g2 (audit of thin4-g2's tree packer): one call back into MATLAB (or Octave) with its error TRAPPED
 * (mexCallMATLABWithTrap, in both MEX APIs): its one output, or NULL when the called function raised (its MException
 * destroyed here), so the caller raises in its own words through ml_fail, which frees what this command holds
 * (ml_release_held) before returning to MATLAB. (Was mexCallMATLAB: an error there left the MEX at once, past
 * ml_release_held.) The output is the caller's to destroy. */
static mxArray *ml_call_matlab(mxArray *in[], int nin, const char *name) {
    mxArray *out = NULL;
    mxArray *err = mexCallMATLABWithTrap(1, &out, nin, in, name);
    if (err != NULL) {
        mxDestroyArray(err);  /* (no output is set when the call raised) */
        return NULL;
    }
    return out;
}

/* THE ONE containers.Map CONVERSION (wave 23): node j a dict of the Map's entries, keys() order, each key node (a text or
 * a number) then its value node, through ml_tree_node (so digest's leaf kinds or a value tree's kinds, as the tree is).
 * Used by digest's leaves, by every value tree's nodes (a Map inside a params struct or a cell) and by a Map given as a
 * whole parameter value (ml_value_of). One keys() and one values() call back into MATLAB. */
static void ml_tree_map(ml_tree *t, int64_t j, const mxArray *x, const char *key) {
    mxArray *in[2] = {(mxArray *)x, NULL};
    mxArray *ks = ml_call_matlab(in, 1, "keys");
    if (ks == NULL) ml_fail("%s: a containers.Map's keys could not be read", key);
    in[1] = ks;
    mxArray *vs = ml_call_matlab(in, 2, "values");
    if (vs == NULL) ml_fail("%s: a containers.Map's values could not be read", key);
    size_t m = mxGetNumberOfElements(ks);
    t->words[2 * j] = MOJOLEARN_TREE_DICT | ((int64_t)m << 8);
    ml_tree_text(t, "", 0);
    for (size_t e = 0; e < m; e++) {
        ml_tree_node(t, mxGetCell(ks, (mwIndex)e), key);
        ml_tree_node(t, mxGetCell(vs, (mwIndex)e), key);
    }
    /* thin5-g2 (audit of thin4-g2): the keys are texts or numbers, copied into the tree: `ks` destroyed now. `vs`
     * stays to the command's end, which frees it with the command's other arrays (MATLAB and Octave free every
     * array a MEX command made and did not return): an ARRAY item may be one of its cells, read by the core call */
    mxDestroyArray(ks);
}

static void ml_tree_leaf(ml_tree *t, int64_t j, const mxArray *x, const char *key) {
    size_t n = x == NULL ? 0 : mxGetNumberOfElements(x);
    if (x == NULL || (mxIsNumeric(x) && n == 0)) {
        t->words[2 * j] = MOJOLEARN_VALUE_NONE;
        ml_tree_text(t, "", 0);
        return;
    }
    mxClassID c = mxGetClassID(x);
    int integer = c == mxINT8_CLASS || c == mxUINT8_CLASS || c == mxINT16_CLASS || c == mxUINT16_CLASS ||
                  c == mxINT32_CLASS || c == mxUINT32_CLASS || c == mxINT64_CLASS || c == mxUINT64_CLASS;
    if (mxIsLogical(x) && n == 1) {
        t->words[2 * j] = MOJOLEARN_VALUE_BOOL;
        t->numbers[j] = mxGetLogicals(x)[0] ? 1.0 : 0.0;
        ml_tree_text(t, "", 0);
        return;
    }
    if (integer && n == 1) {
        int64_t v;
        if (c == mxINT64_CLASS) {
            v = *(const int64_t *)mxGetData(x);
        } else if (c == mxUINT64_CLASS) {
            uint64_t u = *(const uint64_t *)mxGetData(x);
            if (u > (uint64_t)INT64_MAX) {
                /* the header's one form of an integer outside int64: a BIGINT of its spelling, as every language's
                 * digest sends it (was saturated to INT64_MAX here: a digest that differed from Python's) */
                char digits[24];
                t->words[2 * j] = MOJOLEARN_TREE_BIGINT;
                ml_tree_text(t, digits, (size_t)snprintf(digits, sizeof digits, "%llu", (unsigned long long)u));
                return;
            }
            v = (int64_t)u;
        } else {
            v = (int64_t)ml_as_double(x)[0];  /* (exact: every value of the narrower classes is a double) */
        }
        t->words[2 * j] = MOJOLEARN_VALUE_INT;
        t->words[2 * j + 1] = v;
        t->numbers[j] = c == mxUINT64_CLASS ? (double)*(const uint64_t *)mxGetData(x) : (double)v;
        ml_tree_text(t, "", 0);
        return;
    }
    if ((c == mxDOUBLE_CLASS || c == mxSINGLE_CLASS) && n == 1 && !mxIsComplex(x)) {
        t->words[2 * j] = MOJOLEARN_VALUE_FLOAT;
        if (mxIsSparse(x)) {
            t->numbers[j] = mxGetJc(x)[1] > 0 ? mxGetPr(x)[0] : 0.0;  /* (a 1 x 1 sparse: its one stored value or 0) */
        } else {
            t->numbers[j] = c == mxDOUBLE_CLASS ? mxGetPr(x)[0] : (double)*(const float *)mxGetData(x);
        }
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsChar(x) || mxIsClass(x, "string")) {
        mxArray *chars = NULL;
        if (!mxIsChar(x)) {
            /* a string object: a scalar one is its text (char()), an array of them OTHER, as digest_tree read it */
            mxArray *in[1] = {(mxArray *)x};
            mxArray *scalar = ml_call_matlab(in, 1, "isscalar");
            int one = scalar != NULL && mxIsLogicalScalarTrue(scalar);
            if (scalar != NULL) mxDestroyArray(scalar);
            if (!one) {
                t->words[2 * j] = MOJOLEARN_TREE_OTHER;
                ml_tree_text(t, "string", strlen("string"));
                return;
            }
            chars = ml_call_matlab(in, 1, "char");
            if (chars == NULL) ml_fail("%s: a string could not be read as text", key);
        }
        size_t len = 0;
        char *s = ml_utf8(chars != NULL ? chars : x, key, &len);  /* (an error here: `chars` freed at the command's end) */
        ml_tree_leaf_text(t, j, s, len);
        mxFree(s);
        if (chars != NULL) mxDestroyArray(chars);
        return;
    }
    if (c == mxUINT8_CLASS && mxGetNumberOfDimensions(x) == 2 && mxGetM(x) == 1 && !mxIsComplex(x)) {
        /* thin3-core: MOJOLEARN_TREE_BYTES with word 2 = the byte count + 1, the bytes raw (a NUL among them kept) */
        t->words[2 * j] = MOJOLEARN_TREE_BYTES;
        t->words[2 * j + 1] = (int64_t)n + 1;
        ml_tree_text(t, (const char *)mxGetData(x), n);
        return;
    }
    if (mxIsNumeric(x) || mxIsLogical(x)) {
        /* an ARRAY node: item k of the digest's "items" list (the gateway describes it as any function array) */
        if (t->n_items == t->items_cap) {
            t->items_cap = t->items_cap ? 2 * t->items_cap : 4;
            t->items = (const mxArray **)mxRealloc((void *)t->items, sizeof(mxArray *) * t->items_cap);
        }
        t->words[2 * j] = MOJOLEARN_TREE_ARRAY;
        t->words[2 * j + 1] = (int64_t)t->n_items;
        t->items[t->n_items++] = x;
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsCell(x)) {
        t->words[2 * j] = MOJOLEARN_TREE_LIST | ((int64_t)n << 8);
        ml_tree_text(t, "", 0);
        for (size_t e = 0; e < n; e++) ml_tree_node(t, mxGetCell(x, (mwIndex)e), key);
        return;
    }
    if (mxIsStruct(x) && n == 1) {
        int nf = mxGetNumberOfFields(x);
        int record = mxGetFieldNumber(x, "ml_result_class");
        if (record >= 0) {
            size_t len = 0;
            char *cls = ml_utf8(mxGetFieldByNumber(x, 0, record), key, &len);
            if (memchr(cls, '\0', len) != NULL) ml_fail("%s: a result class name holds a NUL character", key);
            t->words[2 * j] = MOJOLEARN_TREE_RECORD | ((int64_t)(nf - 1) << 8);
            ml_tree_text(t, cls, len);
            mxFree(cls);
        } else {
            t->words[2 * j] = MOJOLEARN_TREE_DICT | ((int64_t)nf << 8);
            ml_tree_text(t, "", 0);
        }
        for (int f = 0; f < nf; f++) {  /* the fields in their order (the record's class field left out) */
            if (f == record) continue;
            const char *name = mxGetFieldNameByNumber(x, f);
            ml_tree_leaf_text(t, ml_tree_slot(t), name, strlen(name));
            ml_tree_node(t, mxGetFieldByNumber(x, 0, f), key);
        }
        return;
    }
    if (mxIsClass(x, "containers.Map")) {
        ml_tree_map(t, j, x, key);
        return;
    }
    const char *cls = mxGetClassName(x);
    t->words[2 * j] = MOJOLEARN_TREE_OTHER;
    ml_tree_text(t, cls, strlen(cls));
}

static void ml_tree_node(ml_tree *t, const mxArray *x, const char *key) {  /* driver-loop: over the value's nodes */
    int64_t j = ml_tree_slot(t);
    if (t->leaves) {
        ml_tree_leaf(t, j, x, key);  /* (digest(value)'s tree: the leaf kinds) */
        return;
    }
    if (ml_is_none(x)) {
        t->words[2 * j] = MOJOLEARN_VALUE_NONE;
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsChar(x)) {
        size_t len = 0;
        char *s = ml_utf8(x, key, &len);
        ml_tree_leaf_text(t, j, s, len);
        mxFree(s);  /* (thin3-g2: copied into the tree's texts) */
        return;
    }
    if (mxIsStruct(x) && mxGetNumberOfElements(x) == 1 && mxGetField(x, 0, "ml_estimator") != NULL) {
        t->words[2 * j] = MOJOLEARN_VALUE_ESTIMATOR;
        t->words[2 * j + 1] = ml_i64(mxGetField(x, 0, "ml_estimator"), key);
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsStruct(x) && mxGetNumberOfElements(x) == 1 && mxGetField(x, 0, "ml_tensor") != NULL) {
        t->words[2 * j] = MOJOLEARN_TREE_TENSOR;  /* (lane w885) a session's tensor, told from a number */
        t->words[2 * j + 1] = ml_i64(mxGetField(x, 0, "ml_tensor"), key);
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsStruct(x) && mxGetNumberOfElements(x) == 1 && mxGetField(x, 0, "ml_item") != NULL) {
        t->words[2 * j] = MOJOLEARN_TREE_ARRAY;  /* (lane w897) an array of a session's call, by its place in the block */
        t->words[2 * j + 1] = ml_i64(mxGetField(x, 0, "ml_item"), key);
        ml_tree_text(t, "", 0);
        return;
    }
    if (mxIsStruct(x) && mxGetNumberOfElements(x) == 1) {
        int nf = mxGetNumberOfFields(x);
        t->words[2 * j] = MOJOLEARN_TREE_DICT | ((int64_t)nf << 8);
        ml_tree_text(t, "", 0);
        for (int f = 0; f < nf; f++) {
            const char *name = mxGetFieldNameByNumber(x, f);
            int64_t kj = ml_tree_slot(t);
            ml_tree_leaf_text(t, kj, name, strlen(name));
            ml_tree_node(t, mxGetFieldByNumber(x, 0, f), key);
        }
        return;
    }
    if (mxIsClass(x, "containers.Map")) {
        /* (wave 23, the forms check: a Map in a value tree was refused "not a value the core takes inside a nested
         * value"; the one Map conversion above) */
        ml_tree_map(t, j, x, key);
        return;
    }
    size_t n = mxGetNumberOfElements(x);
    if (mxIsStruct(x)) {  /* a struct array: a list of dicts */
        t->words[2 * j] = MOJOLEARN_TREE_LIST | ((int64_t)n << 8);
        ml_tree_text(t, "", 0);
        int nf = mxGetNumberOfFields(x);
        for (size_t e = 0; e < n; e++) {
            int64_t dj = ml_tree_slot(t);
            t->words[2 * dj] = MOJOLEARN_TREE_DICT | ((int64_t)nf << 8);
            ml_tree_text(t, "", 0);
            for (int f = 0; f < nf; f++) {
                const char *name = mxGetFieldNameByNumber(x, f);
                int64_t kj = ml_tree_slot(t);
                ml_tree_leaf_text(t, kj, name, strlen(name));
                ml_tree_node(t, mxGetFieldByNumber(x, (mwIndex)e, f), key);
            }
        }
        return;
    }
    if (mxIsCell(x)) {
        t->words[2 * j] = MOJOLEARN_TREE_LIST | ((int64_t)n << 8);
        ml_tree_text(t, "", 0);
        for (size_t e = 0; e < n; e++) ml_tree_node(t, mxGetCell(x, (mwIndex)e), key);
        return;
    }
    if ((mxIsNumeric(x) || mxIsLogical(x)) && !mxIsComplex(x) && !mxIsSparse(x)) {
        const double *values = ml_as_double(x);  /* one widening of the array, read element by element below */
        if (n == 1) {
            ml_tree_scalar(t, j, x, values, 0, key);
            return;
        }
        size_t rows = mxGetM(x), cols = mxGetN(x);
        if (mxGetNumberOfDimensions(x) == 2 && rows > 1 && cols > 1) {
            /* lane w709: a matrix (metric_params = struct('V', V)) is the LIST of its rows, as in every language (it
             * went as one list of its elements, column by column, its two extents lost) */
            t->words[2 * j] = MOJOLEARN_TREE_LIST | ((int64_t)rows << 8);
            ml_tree_text(t, "", 0);
            for (size_t r = 0; r < rows; r++) {
                int64_t rj = ml_tree_slot(t);
                t->words[2 * rj] = MOJOLEARN_TREE_LIST | ((int64_t)cols << 8);
                ml_tree_text(t, "", 0);
                for (size_t c = 0; c < cols; c++) ml_tree_scalar(t, ml_tree_slot(t), x, values, r + c * rows, key);
            }
            return;
        }
        t->words[2 * j] = MOJOLEARN_TREE_LIST | ((int64_t)n << 8);
        ml_tree_text(t, "", 0);
        for (size_t e = 0; e < n; e++) ml_tree_scalar(t, ml_tree_slot(t), x, values, e, key);
        return;
    }
    ml_fail("%s: a %s is not a value the core takes inside a nested value", key, mxGetClassName(x));
}

/* POSITIONS (lane leftovers-b, Andrew, 2026-12-08: MATLAB presents 1-based indices like Julia and R): a parameter the
 * manifest marks positions goes as given, from 1, unmarked; the core takes it from the base: a construction's by its
 * "__index_base__" (lane thin8-g2), set_params' and a method's keywords by the state's base (core9; lane last-g2, core11
 * `_call_named_body`), a function's by "__index_base__" (thin9-g2). (Deleted, lane last-g2: `ml_value_of`'s per-value
 * MOJOLEARN_VALUE_BASE1 mark of a method keyword of positions, its `marking` types and ml_named_with's
 * `mark_positions`, which core11 would shift twice.) */
static void ml_value_of(const mxArray *v, const char *key, const char *types, ml_named *out, int64_t i) {
    out->kinds[i] = MOJOLEARN_VALUE_NONE;
    out->numbers[i] = 0.0;
    out->integers[i] = 0;
    out->texts[i] = NULL;
    out->tuples[i] = NULL;
    out->handles[i] = NULL;
    if (ml_is_none(v)) return;
    if (ml_type_has(types, "tree")) {
        /* ABI 14 (lane adapters2): a param_grid (+mojolearn/Model.m types it "tree"): ONE TREE value, checked by the
         * core against the nested estimator's parameters in the construction itself */
        ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
        ml_tree_node(&t, v, key);
        out->kinds[i] = MOJOLEARN_VALUE_TREE;
        out->integers[i] = t.n;
        out->handles[i] = t.words;
        out->tuples[i] = t.numbers;
        out->texts[i] = t.texts;
        return;
    }
    int64_t stated[2] = {0, 0};
    const int64_t *shaped = NULL;
    if (mxIsStruct(v) && mxGetNumberOfElements(v) == 1 && mxGetField(v, 0, "mojolearn_shaped") != NULL) {
        /* mojolearn.Model.shaped(data, shape): a list value of a stated rank ([n] a vector, [rows cols] a matrix) */
        const mxArray *shape = mxGetField(v, 0, "shape"), *data = mxGetField(v, 0, "data");
        size_t r = shape != NULL ? mxGetNumberOfElements(shape) : 0;
        if (data == NULL || (r != 1 && r != 2) || mxIsComplex(data) || mxIsSparse(data) ||
            (!mxIsNumeric(data) && !mxIsLogical(data)) || (!mxIsNumeric(shape) && !mxIsLogical(shape))) {
            ml_fail("%s: a shaped value is numeric data with a shape of [n] or [rows cols]", key);
        }
        double *s = ml_as_double(shape);
        for (size_t k = 0; k < r; k++) {
            if (!ml_whole(s[k], &stated[k]) || stated[k] < 0) ml_fail("%s: a shape is whole extents", key);
        }
        if (r == 1) stated[1] = 0;
        if ((uint64_t)ml_count_of(stated, r, key) != (uint64_t)mxGetNumberOfElements(data)) {
            ml_fail("%s: its shape does not hold its %llu elements", key,
                    (unsigned long long)mxGetNumberOfElements(data));
        }
        shaped = stated;
        v = data;
    }
    if (shaped == NULL && mxIsStruct(v) && mxGetNumberOfElements(v) == 1) {
        const mxArray *f;
        if ((f = mxGetField(v, 0, "ml_estimator")) != NULL) {
            out->kinds[i] = MOJOLEARN_VALUE_ESTIMATOR;
            out->integers[i] = ml_i64(f, key);
            return;
        }
        if ((f = mxGetField(v, 0, "ml_estimators")) != NULL) {
            /* (the class checked BEFORE the copy: n words of another class are not n * 8 bytes) */
            if (mxGetClassID(f) != mxINT64_CLASS) ml_fail("%s: the nested estimators are int64 handles", key);
            size_t n = mxGetNumberOfElements(f);
            int64_t *words = (int64_t *)mxMalloc(sizeof(int64_t) * (n ? n : 1));
            if (n) memcpy(words, mxGetData(f), n * sizeof(int64_t));
            out->kinds[i] = MOJOLEARN_VALUE_ESTIMATOR_LIST;
            out->integers[i] = (int64_t)n;
            out->handles[i] = words;
            const mxArray *names = mxGetField(v, 0, "ml_names");
            if (names != NULL && mxIsCell(names) && mxGetNumberOfElements(names) > 0) {
                size_t m = mxGetNumberOfElements(names);
                /* lane w712: the names as DESCRIBED TEXTS (a label array's one form): any character but NUL may be in a
                 * name; the core refuses a NUL and a count that differs (deleted: the join at a separator and the
                 * refusals of both here) */
                const int64_t ext[1] = {(int64_t)m};
                out->tuples[i] = (const double *)ml_pack_texts(names, key, 1, ext);
                out->kinds[i] |= MOJOLEARN_VALUE_STRIDED;
            }
            return;
        }
        if ((f = mxGetField(v, 0, "ml_tensors")) != NULL) {
            /* ABI 13 (wire-core A3.3; lane wire-gen C52): a list of session tensor ids (Model.m's {ml_tensors: int64}):
             * TENSORS, the count and the ids */
            if (mxGetClassID(f) != mxINT64_CLASS) ml_fail("%s: tensor ids are int64", key);
            size_t n = mxGetNumberOfElements(f);
            int64_t *words = (int64_t *)mxMalloc(sizeof(int64_t) * (n ? n : 1));
            if (n) memcpy(words, mxGetData(f), n * sizeof(int64_t));
            out->kinds[i] = MOJOLEARN_VALUE_TENSORS;
            out->integers[i] = (int64_t)n;
            out->handles[i] = words;
            return;
        }
        if ((f = mxGetField(v, 0, "ml_bytes")) != NULL) {
            /* ABI 13 (wire-core A3.3; lm1): a list of byte strings that may hold NUL (Model.m's {ml_bytes: a cell of
             * uint8 vectors}): BYTES, the bytes back to back in texts[i], their lengths through handles[i] */
            if (!mxIsCell(f)) ml_fail("%s: byte strings are a cell of uint8 vectors", key);
            size_t n = mxGetNumberOfElements(f);
            int64_t *lengths = (int64_t *)mxMalloc(sizeof(int64_t) * (n ? n : 1));
            size_t total = 0;
            for (size_t k = 0; k < n; k++) {
                const mxArray *one = mxGetCell(f, (mwIndex)k);
                if (one == NULL || mxGetClassID(one) != mxUINT8_CLASS) ml_fail("%s: item %llu is not uint8", key,
                                                                               (unsigned long long)k + 1);
                lengths[k] = (int64_t)mxGetNumberOfElements(one);
                total += (size_t)lengths[k];
            }
            char *buf = (char *)mxMalloc(total ? total : 1);
            size_t off = 0;
            for (size_t k = 0; k < n; k++) {  /* one copy of the bytes */
                if (lengths[k] > 0) memcpy(buf + off, mxGetData(mxGetCell(f, (mwIndex)k)), (size_t)lengths[k]);
                off += (size_t)lengths[k];
            }
            out->kinds[i] = MOJOLEARN_VALUE_BYTES;
            out->integers[i] = (int64_t)n;
            out->texts[i] = buf;
            out->handles[i] = lengths;
            return;
        }
        if ((f = mxGetField(v, 0, "ml_float")) != NULL) {
            /* mojolearn.Model.as_float(x): a FLOAT whatever the parameter's type (a whole double is otherwise an INT
             * where the type takes an int) */
            if (mxGetNumberOfElements(f) != 1 || (!mxIsNumeric(f) && !mxIsLogical(f))) ml_fail("%s: as_float takes one number", key);
            out->kinds[i] = MOJOLEARN_VALUE_FLOAT;
            out->numbers[i] = ml_as_double(f)[0];
            return;
        }
        if ((f = mxGetField(v, 0, "ml_callable")) != NULL) {
            /* the core refuses a callable in the parameter's own words (no callbacks) */
            out->kinds[i] = MOJOLEARN_VALUE_CALLABLE;
            out->texts[i] = ml_text(f, key);
            return;
        }
        if ((f = mxGetField(v, 0, "ml_tree")) != NULL) {
            /* lane w885 (Model.m session_function): the value as ONE TREE whatever it holds, a cell of texts or of
             * tensors too: a session function's arguments */
            ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
            ml_tree_node(&t, f, key);
            out->kinds[i] = MOJOLEARN_VALUE_TREE;
            out->integers[i] = t.n;
            out->handles[i] = t.words;
            out->tuples[i] = t.numbers;
            out->texts[i] = t.texts;
            return;
        }
        if ((f = mxGetField(v, 0, "ml_digest")) != NULL) {
            /* thin4-g2 (D3; ABI 15 lane adapters-thin K5): digest(value) (the generated digest.m: {ml_digest: {value},
             * ml_items: the items list's name, ml_rank: its declared rank}): the value packed as ONE TREE by THE tree
             * packer (ml_tree_node with the leaf kinds, ml_tree_leaf), its numeric arrays the items list's entries
             * (cmd_function_call appends them to the call's arrays). (Deleted: Model.m `digest_tree`,
             * `digest_tree_node`, `tree_put`, the second packer, and the laid-out {words, numbers, texts} read here.) */
            const mxArray *items = mxGetField(v, 0, "ml_items"), *rank = mxGetField(v, 0, "ml_rank");
            if (!mxIsCell(f) || mxGetNumberOfElements(f) != 1 || items == NULL || rank == NULL) {
                ml_fail("%s: a digest value is {ml_digest: {value}, ml_items, ml_rank}", key);
            }
            ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
            t.leaves = 1;
            ml_tree_node(&t, mxGetCell(f, 0), key);
            out->kinds[i] = MOJOLEARN_VALUE_TREE;
            out->integers[i] = t.n;
            out->handles[i] = t.words;
            out->tuples[i] = t.numbers;
            out->texts[i] = t.texts;
            out->tree_items = t.items;
            out->n_tree_items = t.n_items;
            out->tree_items_key = ml_text(items, "the digest's items list");
            out->tree_items_rank = ml_i64(rank, "the digest's items rank");
            return;
        }
        if ((f = mxGetField(v, 0, "ml_datetime_ns")) != NULL) {
            if (mxGetClassID(f) != mxINT64_CLASS) ml_fail("%s: date-times travel as int64 nanoseconds", key);
            /* (lane w712: described as MATLAB holds them, a matrix column-major, the core reading them once; deleted:
             * ml_row_major_int64, two copies of them here) */
            ml_value_described(f, NULL, key, MOJOLEARN_VALUE_DATETIMES, out, i);
            ((mojolearn_strided *)(void *)(uintptr_t)out->tuples[i])->dtype = MOJOLEARN_DTYPE_DATETIME_NS;
            return;
        }
        /* a struct is a MAPPING (MATLAB's idiom): ONE TREE whose root is a dict node (ml_tree_node: each field name a
         * key node, then its value node); the core reads it as the DICT value, and refuses it in the parameter's words
         * where the type takes none (lane core12; lane adopt-r-matlab, core-forms B5: no longer chosen by the value
         * type "dict" here, nor refused here for another type) */
        ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
        ml_tree_node(&t, v, key);
        out->kinds[i] = MOJOLEARN_VALUE_TREE;
        out->integers[i] = t.n;
        out->handles[i] = t.words;
        out->tuples[i] = t.numbers;
        out->texts[i] = t.texts;
        return;
    }
    if (mxIsChar(v)) {
        /* lane adopt-r-matlab (core-forms B5): ONE text, UNTYPED: the core makes it a list of one where the parameter's
         * type takes texts and not a str (get_feature_names_out's input_features). (Deleted: that rule here, read from
         * the value type.) */
        size_t len = 0;
        char *s = ml_utf8(v, key, &len);
        if (memchr(s, '\0', len) != NULL) {
            /* a TEXT value ends at its NUL, so a char row holding char(0) was cut there in silence: it travels as ONE
             * TREE of one TEXT leaf with its length (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python
             * sends it; the core takes it where it can (a tokenizer's text) and refuses it in its own words elsewhere */
            ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
            ml_tree_leaf_text(&t, ml_tree_slot(&t), s, len);
            mxFree(s);  /* (copied into the tree's texts) */
            out->kinds[i] = MOJOLEARN_VALUE_TREE;
            out->integers[i] = t.n;
            out->handles[i] = t.words;
            out->tuples[i] = t.numbers;
            out->texts[i] = t.texts;
            return;
        }
        out->kinds[i] = MOJOLEARN_VALUE_TEXT | MOJOLEARN_VALUE_UNTYPED;
        out->texts[i] = s;
        return;
    }
    if (mxIsCell(v)) {
        size_t n = mxGetNumberOfElements(v);
        /* (lane adopt-r-matlab, core-forms B5: {key, value; ...} rows are a mapping by MATLAB's idiom: an m x 2 cell
         * whose first column is all texts; no value type is read) */
        int rows_of_keys = mxGetN(v) == 2 && n > 0 && !ml_is_cellstr(v);
        for (size_t k = 0; rows_of_keys && k < mxGetM(v); k++) {
            const mxArray *kk = mxGetCell(v, (mwIndex)k);
            rows_of_keys = kk != NULL && mxIsChar(kk);
        }
        if (rows_of_keys) {
            /* a DICT as {key, value; ...} rows: ONE TREE whose root is a dict node of the m (key node, value node)
             * pairs, as a struct dict above; the core decodes a flat dict root as the DICT value and refuses a value no
             * number in its words (core-audit3 C3). (Lane final-adapt deleted the MOJOLEARN_VALUE_DICT packing here:
             * the joined keys, the numbers array and its "{key, number} rows" refusal.) */
            size_t m = mxGetM(v);
            ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
            int64_t root = ml_tree_slot(&t);
            t.words[2 * root] = MOJOLEARN_TREE_DICT | ((int64_t)m << 8);
            ml_tree_text(&t, "", 0);
            for (size_t k = 0; k < m; k++) {  /* driver-loop: over the dict's rows */
                ml_tree_node(&t, mxGetCell(v, (mwIndex)k), key);
                ml_tree_node(&t, mxGetCell(v, (mwIndex)(k + m)), key);
            }
            out->kinds[i] = MOJOLEARN_VALUE_TREE;
            out->integers[i] = t.n;
            out->handles[i] = t.words;
            out->tuples[i] = t.numbers;
            out->texts[i] = t.texts;
            return;
        }
        if (!ml_is_cellstr(v)) {
            /* ABI 15 (lane adapters-thin, K7 rows 7, 8): any other cell (a nested value; explicit folds {{train, test},
             * ...}) is ONE TREE value (ml_tree_node), sent as given (MATLAB's rows count from 1); the core recognises
             * explicit folds and shifts their rows once by the CALL's base (lane core12: the state's base 1, or the
             * construction's / function's "__index_base__" 1). (Deleted: Model.m `is_fold_pairs` / `fold_pairs` and
             * the FOLD_PAIRS words branch here; lane del-g2: the MOJOLEARN_VALUE_BASE1 mark on the TREE.) */
            ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
            ml_tree_node(&t, v, key);
            out->kinds[i] = MOJOLEARN_VALUE_TREE;
            out->integers[i] = t.n;
            out->handles[i] = t.words;
            out->tuples[i] = t.numbers;
            out->texts[i] = t.texts;
            return;
        }
        /* ABI 16 (lane w663, task L2): a cell of texts (a string array arrives as one, Model.m) as ONE TEXT COLUMN:
         * texts[i] the values' UTF-8 bytes back to back, tuples[i] their n + 1 int64 offsets, numbers[i] the width 8
         * (ml_pack_text_column). A NUL inside a text is an ordinary byte (was: such a cell sent as a TREE list) */
        int64_t count = 0;
        const int64_t *offsets = NULL;
        out->kinds[i] = MOJOLEARN_VALUE_TEXT_COLUMN;
        out->texts[i] = ml_pack_text_column(v, key, &count, &offsets);
        out->tuples[i] = (const double *)offsets;
        out->numbers[i] = 8.0;
        out->integers[i] = count;
        return;
    }
    if (mxIsClass(v, "containers.Map")) {
        /* (wave 23, box job cpc1-0095, 15 member cases: class_weight, optimizer_options, options, fun_args, metric_params,
         * scaling_method_params, outlier_params, parameters and load_state_dict's state given as MATLAB's own mapping
         * were refused here, "a value of class containers.Map is not a parameter value", though a containers.Map
         * INSIDE a value was already a dict node) a containers.Map is a MAPPING as a struct is: ONE TREE whose root is
         * its dict node (ml_tree_node: keys() order, each key node, text or number, then its value node); the core
         * reads it as the DICT value and refuses it in the parameter's words where the type takes none */
        ml_tree t = {0, 0, NULL, NULL, NULL, 0, 0};
        ml_tree_node(&t, v, key);
        out->kinds[i] = MOJOLEARN_VALUE_TREE;
        out->integers[i] = t.n;
        out->handles[i] = t.words;
        out->tuples[i] = t.numbers;
        out->texts[i] = t.texts;
        return;
    }
    if (mxIsComplex(v) || mxIsSparse(v) || (!mxIsNumeric(v) && !mxIsLogical(v))) {
        ml_fail("%s: a value of class %s is not a parameter value", key, mxGetClassName(v));
    }
    size_t n = mxGetNumberOfElements(v);
    mxClassID cls = mxGetClassID(v);
    /* MATLAB holds [5] and 5 alike: one element is a SCALAR (a double UNTYPED, below: the core reads it as the list of
     * it where the parameter takes only a list, lane core10; lane adopt-r-matlab, core-forms B5: the `one_is_list` rule
     * read from the value type is deleted) */
    if (n == 1 && shaped == NULL) {
        if (cls == mxLOGICAL_CLASS) {
            out->kinds[i] = MOJOLEARN_VALUE_BOOL;
            out->numbers[i] = *(const mxLogical *)mxGetData(v) ? 1.0 : 0.0;
            out->integers[i] = (int64_t)out->numbers[i];
            return;
        }
        if (cls == mxUINT64_CLASS && *(const uint64_t *)mxGetData(v) > (uint64_t)INT64_MAX) {
            /* the header's one form of an integer outside int64: UNTYPED | INT, its decimal spelling (the core takes
             * the low word, reads the digits or refuses it in its own words; was a TEXT value) */
            char *t = (char *)mxMalloc(24);
            snprintf(t, 24, "%llu", (unsigned long long)*(const uint64_t *)mxGetData(v));
            out->kinds[i] = MOJOLEARN_VALUE_INT | MOJOLEARN_VALUE_UNTYPED;
            out->texts[i] = t;
            return;
        }
        if (ml_is_integer_class(cls)) {
            out->kinds[i] = MOJOLEARN_VALUE_INT;
            out->integers[i] = ml_i64(v, key);
            out->numbers[i] = (double)out->integers[i];
            return;
        }
        /* ABI 15 (lane adapters-thin, K7 row 25): MATLAB's double is UNTYPED (8 is a double): a FLOAT marked
         * MOJOLEARN_VALUE_UNTYPED, and the core applies the int-or-float rule by the parameter's value type (moved
         * there verbatim: a whole double is an INT where the type takes an int and either no float or |v| > 1).
         * (Deleted: that rule here. Inside a TREE ml_tree_scalar keeps its own reading: open decision 3.) */
        double d = mxIsSingle(v) ? (double)*(const float *)mxGetData(v) : *(const double *)mxGetData(v);
        out->kinds[i] = MOJOLEARN_VALUE_FLOAT | MOJOLEARN_VALUE_UNTYPED;
        out->numbers[i] = d;
        return;
    }
    /* lane adopt-r-matlab (core-forms B5): ONE NUMERIC CONTAINER, UNTYPED: a vector or a matrix of any numeric class or
     * a logical, as MATLAB holds it (ml_value_described: one column-major strided descriptor, the logical's bytes as
     * MOJOLEARN_DTYPE_BOOL), as MOJOLEARN_VALUE_NUMBERS | _STRIDED | _UNTYPED; the CORE reads it by the parameter's
     * stated type: a mask (INTEGERS | BOOLS) from logicals, exact INTEGERS from an integer class, an ARRAY, a tuple /
     * list's NUMBERS, positions as whole numbers, refused in the parameter's words otherwise. (Deleted: the value type
     * read here and its mask / integers / array / tuple branches, their row-major copies ml_row_major_doubles /
     * ml_row_major_int64 of a logical, and this refusal of a value no type took.) */
    if (!ml_value_described(v, shaped, key, MOJOLEARN_VALUE_NUMBERS | MOJOLEARN_VALUE_UNTYPED, out, i)) {
        ml_fail("%s: a %s array is not a parameter value", key, mxGetClassName(v));
    }
}

/* The named values of keys (a cell of texts) / values (a cell) / types (a cell of the manifest's value types, "" where
 * unknown), each array mxMalloc'd for this call. Positions go as given (`ml_value_of`: the core takes them from the
 * base). (Lane last-g2: `ml_named_with` and its `mark_positions` merged into this one reader.) */
static void ml_named_of(const mxArray *keys, const mxArray *values, const mxArray *types, ml_named *v) {
    memset(v, 0, sizeof *v);
    if (ml_is_none(keys) || mxGetNumberOfElements(keys) == 0) return;
    if (!mxIsCell(keys) || !mxIsCell(values) || mxGetNumberOfElements(values) != mxGetNumberOfElements(keys) ||
        (!ml_is_none(types) && (!mxIsCell(types) || mxGetNumberOfElements(types) != mxGetNumberOfElements(keys)))) {
        ml_fail("mojolearn: the named values are malformed (keys, values and types of one length)");
    }
    size_t n = mxGetNumberOfElements(keys);
    v->n = (int64_t)n;
    v->keys = (const char **)mxMalloc(sizeof(char *) * n);
    v->kinds = (int64_t *)mxMalloc(sizeof(int64_t) * n);
    v->numbers = (double *)mxMalloc(sizeof(double) * n);
    v->integers = (int64_t *)mxMalloc(sizeof(int64_t) * n);
    v->texts = (const char **)mxMalloc(sizeof(char *) * n);
    v->tuples = (const double **)mxMalloc(sizeof(double *) * n);
    v->handles = (const int64_t **)mxMalloc(sizeof(int64_t *) * n);
    for (size_t i = 0; i < n; i++) {
        v->keys[i] = ml_text(mxGetCell(keys, (mwIndex)i), "a parameter name");
        const char *t = "";
        if (!ml_is_none(types)) {
            const mxArray *te = mxGetCell(types, (mwIndex)i);
            if (te != NULL && mxIsChar(te) && mxGetNumberOfElements(te) > 0) t = ml_text(te, "a value type");
        }
        ml_value_of(mxGetCell(values, (mwIndex)i), v->keys[i], t, v, (int64_t)i);
    }
}

/* ---- notices and RESULT fields --------------------------------------------------------------------------------- */

/* The warnings a RESULT carries (mojolearn_result_notice: 0, 1, ... until the category answers -1) into plhs-style
 * outputs: a cell of texts and a double row of categories (1 UserWarning, 2 RuntimeWarning, 3
 * UndefinedMetricWarning); +mojolearn/Model.m raises each with warning(). */
static void ml_result_notices(int64_t result, mxArray **texts, mxArray **cats) {
    int64_t n = 0, category = 0, length = 0;
    for (;;) {
        int64_t rc = ml_result_notice(result, n, &category, NULL, 0, &length);
        if (rc != 0) ml_raise_core_freeing("result_notice", rc, result);
        if (category < 0 || n > 1000000) break;
        n++;
    }
    *texts = mxCreateCellMatrix(1, (mwSize)n);
    *cats = mxCreateDoubleMatrix(1, (mwSize)n, mxREAL);
    for (int64_t i = 0; i < n; i++) {
        char *buf = NULL;
        int64_t rc = 0;
        ML_TEXT_READ(rc, buf, length, 0, ml_result_notice(result, i, &category, ML_TB, ML_TC, &length));
        if (rc != 0) ml_raise_core_freeing("result_notice", rc, result);
        mxSetCell(*texts, (mwIndex)i, ml_str(buf, (size_t)length));
        mxGetPr(*cats)[i] = (double)category;
    }
}

/* MATLAB's extents of a value of `rank` row-major extents shape[]: rank 0 one element (1 x 1), rank 1 a column
 * (n x 1), rank 2 and above the extents themselves. */
static mwSize ml_dims_of(int64_t rank, const int64_t *shape, mwSize *dims) {
    if (rank <= 0) {
        dims[0] = 1;
        dims[1] = 1;
        return 2;
    }
    if (rank == 1) {
        dims[0] = ml_extent(shape[0], "an output");
        dims[1] = 1;
        return 2;
    }
    for (int64_t k = 0; k < rank; k++) dims[k] = ml_extent(shape[k], "an output");
    return (mwSize)rank;
}

/* Field `name` of RESULT `result` as MATLAB holds it: Python's None []; a field of NEW state handles (a function or
 * an attribute answering estimators) a struct {ml_states: int64 handles, families, classes} that +mojolearn/Model.m
 * adopts at once; TEXT a column cell of char rows; uint8 a logical array (a bool array, the header's byte rule; a
 * change of type, not a computation); complex a complex single / double array; every other dtype its own MATLAB class,
 * rank 0 a scalar, rank 1 a column, rank 2 a matrix (written by the core in MATLAB's layout where it converts that
 * dtype, else read as stored and reordered once), rank above 2 an N-D array. A refusal frees the result first. */
/* THE DIRECTORY OF A RESULT (audit adopt-r-matlab, item 1; lane fields-form: mojolearn_result_read, the form words with
 * it): every public field's name, dtype, rank, extents, stored bytes and their address, then the '@' form fields'
 * ("@nesting", "@handles", "@names", "@present", ...), in ONE call (two past 16 fields or 1024 name bytes), plus one
 * copy call only where the core must convert or reorder (a matrix, rank above 2, complex, another dtype); a field read
 * AS STORED of rank 0 / 1 is copied from its address (memcpy, readable until mojolearn_result_free). Was 1 + 4k: count,
 * then per field its name, shape, size and copy; then form, then fields, then each form field by name. */
#define ML_FW MOJOLEARN_RESULT_FIELD_WORDS
#define ML_READ_FIELDS 16   /* the first read's capacity: fields */
#define ML_READ_NAMES 1024  /* and name bytes */
typedef struct {
    int64_t form[MOJOLEARN_RESULT_READ_WORDS];  /* mojolearn_result_read's form words (0 .. 3: mojolearn_result_form's) */
    int64_t count;          /* the public fields */
    int64_t listed;         /* the public fields and the form fields after them */
    const int64_t *words;   /* ML_FW per field, mxMalloc'd */
    const char *names;      /* the names NUL-ended back to back, mxMalloc'd */
} ml_dir;

/* The directory from a first read already made into d->form, `words` (ML_READ_FIELDS fields) and `names`
 * (ML_READ_NAMES bytes): ml_result_dir's, or mojolearn_estimator_present_read's / _get_params_read's (the answer and its
 * read in one call); the second read only when the capacity was short. A refusal frees the result first. */
static void ml_dir_finish(int64_t result, ml_dir *d, int64_t *words, char *names) {
    if (d->form[6] == 0) {
        /* (the capacity was short: the sizes the core answered, then the whole read) */
        int64_t cap = d->form[1] + d->form[4], bytes = d->form[5];
        if (cap < 0 || cap > 1000000 || bytes < 0 || bytes > ((int64_t)1 << 40)) {
            ml_result_release(result);
            ml_fail("mojolearn: the result answered %lld fields of %lld name bytes", (long long)cap, (long long)bytes);
        }
        words = (int64_t *)mxMalloc(sizeof(int64_t) * ML_FW * (size_t)(cap > 0 ? cap : 1));
        names = (char *)mxMalloc((size_t)(bytes > 0 ? bytes : 1));
        int64_t rc = ml_result_read(result, d->form, words, cap, names, bytes > 0 ? bytes : 1);
        if (rc != 0) ml_raise_core_freeing("result_read", rc, result);
        if (d->form[6] == 0) {
            ml_result_release(result);
            ml_fail("mojolearn: the result answered no directory");
        }
    }
    d->count = d->form[1];
    d->listed = d->form[1] + d->form[4];
    d->words = words;
    d->names = names;
}

/* The form words and the directory of `result` in ONE mojolearn_result_read call (two for a large RESULT). A refusal
 * frees the result first. */
static void ml_result_dir(int64_t result, ml_dir *d) {
    memset(d->form, 0, sizeof d->form);
    int64_t *words = (int64_t *)mxMalloc(sizeof(int64_t) * ML_FW * ML_READ_FIELDS);
    char *names = (char *)mxMalloc(ML_READ_NAMES);
    int64_t rc = ml_result_read(result, d->form, words, ML_READ_FIELDS, names, ML_READ_NAMES);
    if (rc != 0) ml_raise_core_freeing("result_read", rc, result);
    ml_dir_finish(result, d, words, names);
}

/* Field i's name in a directory (field 0's starts at 0, each later one where the one before ended). */
static const char *ml_dir_name(const ml_dir *d, int64_t i) {
    return d->names + (i == 0 ? 0 : d->words[ML_FW * (i - 1)]);
}

/* Field i's index in a directory by name (a public field, or a form field after them), -1 when it lists none. */
static int64_t ml_dir_at(const ml_dir *d, const char *name) {
    for (int64_t i = 0; i < d->listed; i++) {  /* (the RESULT's few names) */
        if (!strcmp(ml_dir_name(d, i), name)) return i;
    }
    return -1;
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

static mxArray *ml_result_field_w(int64_t result, const char *name, const int64_t *w, int64_t rows, int64_t cols);

/* Field i of a directory: no name, shape or sizing call (the directory has them). */
static mxArray *ml_result_field_at(int64_t result, const ml_dir *d, int64_t i) {
    const int64_t *w = d->words + ML_FW * i;
    int64_t rows = 0, cols = 0;
    ml_w_rows_cols(w, &rows, &cols);
    return ml_result_field_w(result, ml_dir_name(d, i), w, rows, cols);
}

/* Field `name` read by name without a directory (an '@' form field, a named-states key field): its words probed, two
 * calls, no address. */
static mxArray *ml_result_field(int64_t result, const char *name) {
    int64_t w[ML_FW], rows = 0, cols = 0, dtype = 0, rank = 0;
    memset(w, 0, sizeof w);
    int64_t rc = ml_result_shape(result, name, &rank, w + 3);
    if (rc == 0) rc = ml_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    w[1] = dtype;
    w[2] = rank;
    w[13] = cols == MOJOLEARN_COLS_ZERO_WIDTH;
    return ml_result_field_w(result, name, w, rows, cols);
}

static mxArray *ml_result_field_w(int64_t result, const char *name, const int64_t *w, int64_t rows, int64_t cols) {
    int64_t rank = w[2], dtype = w[1], shape[ML_RANK_MAX];
    memcpy(shape, w + 3, sizeof shape);
    /* (audit adopt-r-matlab: a listed field's bytes as stored, row-major, else NULL: used for a read AS STORED of rank
     * 0 / 1 only, where row-major and MATLAB's column-major are the same order) */
    const void *stored = w[12] != 0 ? (const void *)(intptr_t)w[12] : NULL;
    int64_t rc = 0;
    if (cols == MOJOLEARN_COLS_ZERO_WIDTH && rows >= 0) {
        /* parity-api (2026-12-09): a ZERO-WIDTH field (scikit-learn's (n, 0)): a rows x 0 matrix of the field's class,
         * nothing to copy (cols 0 alone is a vector) */
        return ml_matrix(rows, 0, ml_class(ml_direct(dtype) ? dtype : MOJOLEARN_DTYPE_F64));
    }
    if (rows < 0 || cols < 0 || rank < 0 || rank > ML_RANK_MAX) {
        ml_result_release(result);
        ml_fail("mojolearn: the result field %s is %lld x %lld of rank %lld", name, (long long)rows, (long long)cols,
                (long long)rank);
    }
    int64_t count = rows * (cols > 0 ? cols : 1);
    if (dtype == MOJOLEARN_DTYPE_NONE) return mxCreateDoubleMatrix(0, 0, mxREAL);
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        char *buf = (char *)mxMalloc(cols > 0 ? (size_t)cols : 1);
        if (cols > 0 && stored != NULL) memcpy(buf, stored, (size_t)cols);  /* (as stored: the directory's address) */
        else if (cols > 0) rc = ml_result_get(result, name, buf, cols, -1, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        if (rank == 0) {
            /* adapters3 (wire6 W6-3): a TEXT field of rank 0 is ONE char row (Sequential.layers' layer name): its bytes
             * less the one NUL that ends it, a NUL inside kept (decode's text may hold one; it was cut at its first) */
            size_t n = cols > 0 ? (size_t)cols : 0;
            if (n > 0 && buf[n - 1] == '\0') n--;
            return ml_str(buf, n);
        }
        mxArray *texts = ml_split(buf, cols);
        if (rank == 2 && shape[1] > 0 && (int64_t)mxGetNumberOfElements(texts) == shape[0] * shape[1]) {
            /* the labels of several outputs (a recurrent classifier's one label a step): the row-by-row values as a
             * rows x cols cell, whose storage is column by column (each cell moved, no text copied) */
            mxArray *m = mxCreateCellMatrix((mwSize)shape[0], (mwSize)shape[1]);
            for (int64_t i = 0; i < shape[0]; i++) {
                for (int64_t j = 0; j < shape[1]; j++) {
                    mwIndex from = (mwIndex)(i * shape[1] + j);
                    mxSetCell(m, (mwIndex)(i + j * shape[0]), mxGetCell(texts, from));
                    mxSetCell(texts, from, NULL);
                }
            }
            mxDestroyArray(texts);
            return m;
        }
        return texts;
    }
    if (dtype == MOJOLEARN_DTYPE_ESTIMATOR && g_ml_given) {
        /* (an answer's nested estimator: the handles the caller gave, their words; never held, never adopted) */
        mxArray *hs = mxCreateNumericMatrix((mwSize)count, 1, mxINT64_CLASS, mxREAL);
        if (count > 0) rc = ml_result_get(result, name, mxGetData(hs), count * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        static const char *given[] = {"ml_estimator"};
        mxArray *out = mxCreateStructMatrix(1, 1, 1, given);
        mxSetField(out, 0, "ml_estimator", hs);
        return out;
    }
    if (dtype == MOJOLEARN_DTYPE_I64 && g_ml_given && rank == 0 && count == 1) {
        /* a parameter's int, get_params' / present's / a grid candidate's: MATLAB's int64, its exact carrier, as
         * 'get_param' answers it too (was a double within 2^53 and an int64 beyond: a fits rule of this gateway's) */
        int64_t one = 0;
        if (stored != NULL) memcpy(&one, stored, sizeof one);
        else rc = ml_result_get(result, name, &one, 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return ml_scalar_i64(one);
    }
    if (dtype == MOJOLEARN_DTYPE_DATETIME_NS && g_ml_given && rank <= 2) {
        /* (a DATETIMES parameter's answer: {ml_datetime_ns: its int64 nanoseconds, MATLAB's layout}, which Model.m
         * `param_value` wraps as a datetime, as 'get_param' answered it) */
        mxArray *ticks = ml_matrix(rank == 2 ? shape[0] : count, rank == 2 ? shape[1] : 1, mxINT64_CLASS);
        /* (audit of lane adopt-r-matlab: a matrix of date-times written COLUMN-MAJOR by the core in its own dtype, the
         * N-d pass by element size; was read as stored and reordered here, a second copy) */
        if (count > 0 && stored != NULL && rank <= 1) {
            memcpy(mxGetData(ticks), stored, (size_t)count * 8);  /* (a vector as stored: the directory's address) */
        } else if (count > 0) {
            rc = ml_result_get(result, name, mxGetData(ticks), count * 8,
                               MOJOLEARN_DTYPE_DATETIME_NS | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype);
        }
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        static const char *tf[] = {"ml_datetime_ns"};
        mxArray *out = mxCreateStructMatrix(1, 1, 1, tf);
        mxSetField(out, 0, "ml_datetime_ns", ticks);
        return out;
    }
    if (dtype == MOJOLEARN_DTYPE_U8 && (g_ml_bytes || w[14] == MOJOLEARN_FIELD_BYTES) && rank <= 1) {
        /* (an answer's bytes: a byte string of a "ragged" list, a "uint8" text: a uint8 row as stored. Lane w15-audit,
         * w14-core item 3: a field the core marks ONE BYTE STRING, directory word 14 MOJOLEARN_FIELD_BYTES (a BYTES
         * value's items: get_params of a vocabulary's tokens), by that word on every read; was a logical array of
         * 0 / 1 outside a bytes read) */
        mxArray *out = mxCreateNumericMatrix(1, (mwSize)count, mxUINT8_CLASS, mxREAL);
        if (count > 0 && stored != NULL) memcpy(mxGetData(out), stored, (size_t)count);  /* (the directory's address) */
        else if (count > 0) rc = ml_result_get(result, name, mxGetData(out), count, -1, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return out;
    }
    if (dtype == MOJOLEARN_DTYPE_ESTIMATOR) {
        /* each handle NEW and the caller's: its class (mojolearn_estimator_class) and family (_describe of the class) */
        int64_t *handles = (int64_t *)mxMalloc(sizeof(int64_t) * (count > 0 ? (size_t)count : 1));
        if (count > 0) rc = ml_result_get(result, name, handles, count * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        static const char *fields[] = {"ml_states", "families", "classes"};
        mxArray *out = mxCreateStructMatrix(1, 1, 3, fields);
        mxArray *hs = mxCreateNumericMatrix((mwSize)count, 1, mxINT64_CLASS, mxREAL);
        mxArray *fs = mxCreateDoubleMatrix((mwSize)count, 1, mxREAL);
        mxArray *cs = mxCreateCellMatrix((mwSize)count, 1);
        for (int64_t i = 0; i < count; i++) {
            int64_t length = 0, family = -1, kind = -1, params = 0;
            char *cls = NULL;
            rc = ml_class_text(handles[i], &cls, &length);
            if (rc == 0) rc = ml_estimator_describe(cls, &family, &kind, &params);
            if (rc != 0) ml_raise_core_freeing("estimator_class", rc, result);
            /* the state is this command's until MATLAB has the output: freed by any later error of the command (a
             * state whose class the core cannot name has no family to free it with: the core's own failure) */
            ml_hold_state(family, handles[i]);
            ((int64_t *)mxGetData(hs))[i] = handles[i];
            mxGetPr(fs)[i] = (double)family;
            mxSetCell(cs, (mwIndex)i, ml_cstr(cls));
        }
        mxSetField(out, 0, "ml_states", hs);
        mxSetField(out, 0, "families", fs);
        mxSetField(out, 0, "classes", cs);
        return out;
    }
    if (rank == 0 && count != 1) {
        /* (a field whose rank the RESULT does not record, or an empty one: rows x cols as its get answers) */
        rank = cols > 0 ? 2 : 1;
        shape[0] = rows;
        shape[1] = cols;
    }
    mwSize dims[ML_RANK_MAX];
    mwSize nd = ml_dims_of(rank, shape, dims);
    if (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) {
        /* complex: lane adopt-r-matlab (core-forms B6 / B7, MOJOLEARN_STRIDED_IMAG_PLANE): the MATLAB complex array's two
         * planes described as one strided dst (the real plane mxGetData, the imaginary mxGetImagData, MATLAB's
         * column-major byte strides of one part) and written by the core straight into them, once. (Deleted: the
         * row-major pairs read into scratch, ml_reorder of them and the split of the pairs into the planes.) */
        int single = dtype == MOJOLEARN_DTYPE_C64;
        mxArray *out = ml_numeric(nd, dims, single ? mxSINGLE_CLASS : mxDOUBLE_CLASS, mxCOMPLEX);
        if (count > 0) {
            mojolearn_strided planes;
            ml_strided_col(&planes, mxGetData(out), dtype, (int)rank, shape, single ? 4 : 8);
            planes.flags = MOJOLEARN_STRIDED_IMAG_PLANE;
            planes.count = (int64_t)(intptr_t)mxGetImagData(out);
            rc = ml_result_get(result, name, &planes, 0, dtype | MOJOLEARN_LAYOUT_STRIDED, &rows, &cols, &dtype);
        }
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return out;
    }
    if (dtype == MOJOLEARN_DTYPE_BOOL) {  /* (lane doors-data D1, bool labels) */
        /* thin4-g2 (thin3-core, thin3-g2 NEEDS 3): the core writes a BOOL field of any rank in COLUMN-MAJOR order
         * (result_store `_result_copy_column_major_nd` in its own dtype) straight into the logical array. (Deleted: the
         * row-major read and ml_reorder here. Lane w20-forms, found by the light tier: a U8 field is RAW BYTES (ABI 11),
         * a uint8 array by the numeric path below, as every other adapter reads it; it was made logical 0 / 1 here, so
         * 255 came back 1.) */
        mxArray *out = mxCreateLogicalArray(nd, dims);
        mxLogical *dst = mxGetLogicals(out);
        /* (audit adopt-r-matlab: a flag or a vector, rank 0 / 1, as stored from the directory's address: the same order) */
        if (count > 0 && stored != NULL && w[2] <= 1) memcpy(dst, stored, (size_t)count);
        else if (count > 0) rc = ml_result_get(result, name, dst, count, MOJOLEARN_DTYPE_BOOL | MOJOLEARN_LAYOUT_COLUMN_MAJOR,
                                               &rows, &cols, &dtype);
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
        return out;
    }
    int64_t want = (dtype == MOJOLEARN_DTYPE_F16 || dtype == MOJOLEARN_DTYPE_BF16) ? MOJOLEARN_DTYPE_F32 : dtype;
    mxArray *out = ml_numeric(nd, dims, ml_class(want), mxREAL);
    if (count > 0) {
        if (want == dtype && stored != NULL && w[2] <= 1) {
            /* (audit adopt-r-matlab: a number or a vector in its own dtype, as stored from the directory's address: the
             * same order, no copy call) */
            memcpy(mxGetData(out), stored, (size_t)count * ml_elem(dtype));
        } else if (ml_direct(want)) {
            /* thin3-g2 / thin4-g2 (thin2-core row 37, thin3-core): a field of any rank written by the core in COLUMN-MAJOR
             * order straight into the MATLAB array (the core reads a rank > 2 field so whatever its first extent:
             * thin3-g2 NEEDS 3, done). (Deleted: the (1, a, b) reorder here.) */
            rc = ml_result_get(result, name, mxGetData(out), count * (int64_t)ml_elem(want),
                               want | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype);
        } else {
            /* lane adopt-r-matlab (core-forms B6): a narrow dtype the core keeps as stored (uint32, int8, int16, uint16,
             * uint64) straight into the MATLAB array in its own dtype, COLUMN-MAJOR at any rank (result_store
             * `_result_copy_column_major_nd`; a matrix too since the audit of the lane extended the core's pass to
             * these dtypes by element size). (Deleted: its read into scratch and ml_reorder, a matrix's included.) */
            rc = ml_result_get(result, name, mxGetData(out), count * (int64_t)ml_elem(want),
                               want | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype);
        }
    }
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    return out;
}

/* (Deleted, audit adopt-r-matlab: ml_result_name_at, a field's name by index through mojolearn_result_name: every
 * reader takes the names from the directory, ml_dir_name.) */

/* EVERY PUBLIC field of a result (names, values: two cell rows; ABI 15, lane adapters-thin K1: the core leaves out the
 * '@' fields and the notices, no name is filtered here), from its directory `d`. Not freed. Once per call; the fields
 * are few. `dotted` 1: only the dotted fields (the items of a function's nested outputs, cmd_function_call; thin-g2
 * audit: reading every field there read an ESTIMATOR output a second time, holding and handing out its NEW states
 * twice). */
static void ml_result_public(int64_t result, const ml_dir *d, mxArray **names, mxArray **values, int dotted) {
    int64_t *all = (int64_t *)mxMalloc(sizeof(int64_t) * (d->count > 0 ? (size_t)d->count : 1));
    int64_t kept = 0;
    for (int64_t k = 0; k < d->count; k++) {
        if (dotted && strchr(ml_dir_name(d, k), '.') == NULL) continue;
        all[kept++] = k;
    }
    *names = mxCreateCellMatrix(1, (mwSize)kept);
    *values = mxCreateCellMatrix(1, (mwSize)kept);
    for (int64_t k = 0; k < kept; k++) {  /* (names as written: 'keys' decodes them; a SHARED_TABLE's one value) */
        mxSetCell(*names, (mwIndex)k, ml_cstr(ml_dir_name(d, all[k])));
        if (d->form[0] != MOJOLEARN_RESULT_FORM_SHARED_TABLE || k == 0)
            mxSetCell(*values, (mwIndex)k, ml_result_field_at(result, d, all[k]));
    }
}

/* THE FORM of a result (ABI 15, lane adapters-thin K1: mojolearn_result_form, read with the directory: `form`), a
 * struct Model.m `read_result` reads: ml_form [form, nested] and, for a NESTED result, its "@nesting" /
 * "@nesting_forms" / "@nesting_counts" (nesting, nesting_forms, nesting_counts; [] otherwise): form fields of the one
 * read `d` (lane fields-form: no call; was each read by name). Not freed. */
static mxArray *ml_dir_field(int64_t result, const ml_dir *d, const char *name) {
    int64_t at = ml_dir_at(d, name);
    return at >= 0 ? ml_result_field_at(result, d, at) : ml_result_field(result, name);
}

static mxArray *ml_result_meta(int64_t result, const ml_dir *d) {
    static const char *fields[4] = {"ml_form", "nesting", "nesting_forms", "nesting_counts"};
    const int64_t *form = d->form;
    mxArray *s = mxCreateStructMatrix(1, 1, 4, fields);
    mxArray *f = mxCreateDoubleMatrix(1, 2, mxREAL);
    mxGetPr(f)[0] = (double)form[0];
    mxGetPr(f)[1] = (double)form[2];
    mxSetField(s, 0, "ml_form", f);
    if (form[2] != 0) {
        mxSetField(s, 0, "nesting", ml_dir_field(result, d, "@nesting"));
        mxSetField(s, 0, "nesting_forms", ml_dir_field(result, d, "@nesting_forms"));
        mxSetField(s, 0, "nesting_counts", ml_dir_field(result, d, "@nesting_counts"));
    }
    return s;
}

/* A whole RESULT as Model.m `read_result` reads it from its directory: the meta struct (ml_result_meta) with its public
 * names and values added (fields 'names', 'values'). Not freed. `dotted`: ml_result_public's. */
static mxArray *ml_formed_dir(int64_t result, const ml_dir *d, int dotted) {
    mxArray *s = ml_result_meta(result, d);
    mxArray *names = NULL, *values = NULL;
    ml_result_public(result, d, &names, &values, dotted);
    mxAddField(s, "names");
    mxAddField(s, "values");
    mxSetField(s, 0, "names", names);
    mxSetField(s, 0, "values", values);
    return s;
}

/* As ml_formed_dir, the directory read here (lane fields-form: one call in all, mojolearn_result_read). */
static mxArray *ml_formed(int64_t result) {
    ml_dir d;
    ml_result_dir(result, &d);
    return ml_formed_dir(result, &d, 0);
}

/* EVERY public field of a result (names, values), its form (`meta`: ml_result_meta, when not NULL) and its notices,
 * then the result freed. (Was ml_result_fields; renamed by the audit of lane adopt-r-matlab when that name was the core
 * entry's pointer, which lane fields-form deleted: mojolearn_result_read answers the directory.) */
static void ml_result_all(int64_t result, mxArray **names, mxArray **values, mxArray **ntexts, mxArray **ncats,
                          mxArray **meta) {
    ml_dir d;
    ml_result_dir(result, &d);
    if (meta != NULL) *meta = ml_result_meta(result, &d);
    ml_result_public(result, &d, names, values, 0);
    ml_result_notices(result, ntexts, ncats);
    ml_result_release(result);
}

/* ---- the commands ------------------------------------------------------------------------------------------------ */

#define ML_ARGS int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]
#define ML_NEED(n)                                                                     \
    do {                                                                               \
        if (nrhs < (n)) ml_fail("mojolearn_mex: this command takes %d arguments", (n) - 1); \
    } while (0)

/* (ml_vendor_word is the manifest's vendor_codes, generated into mojolearn_mex_words.h; was a fixed table here) */

/* 'use', name: the core library the next load opens (before the load only: a process loads one column). */
static void cmd_use(ML_ARGS) {
    (void)nlhs; (void)plhs;
    ML_NEED(2);
    char *name = ml_text(prhs[1], "the library name");
    if (g_lib != NULL) {
        if (strcmp(name, g_lib_name) != 0) {
            ml_fail("mojolearn: %s is loaded already; a MATLAB session loads one core library: start a new session "
                    "to use %s", g_lib_name, name);
        }
        return;
    }
    g_use = ml_keep_name(g_use, name);
}

/* The loaded library's column: struct device, vendor, numeric_mode, library (its name), path. */
static mxArray *ml_column_struct(void) {
    int64_t device = -1, vendor = -1, mode = -1;
    ML_CHECK("core_column", ml_core_column(&device, &vendor, &mode));
    static const char *fields[] = {"device", "vendor", "numeric_mode", "library", "path"};
    mxArray *s = mxCreateStructMatrix(1, 1, 5, fields);
    /* (the manifest's device and mode words, generated: was a ternary of this file's own per word) */
    mxSetField(s, 0, "device", ml_cstr(ml_device_name(device)));
    mxSetField(s, 0, "vendor", ml_cstr(ml_vendor_word(vendor)));
    mxSetField(s, 0, "numeric_mode", ml_cstr(ml_mode_name(mode)));
    mxSetField(s, 0, "library", ml_cstr(g_lib_name));
    mxSetField(s, 0, "path", ml_cstr(g_lib_path));
    return s;
}

/* 'load', wrappers_hash: the load (once), and the check of the hash the generated MATLAB classes were made from (a
 * decimal text: a double cannot hold 60 bits). Returns the column, the ABI version, the schema hash (text) and the
 * library's package version. */
static void cmd_load(ML_ARGS) {
    ML_NEED(2);
    ml_load();
    char *text = ml_text(prhs[1], "the wrappers' schema hash");
    char *end = NULL;
    long long want = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || (int64_t)want != ml_core_schema_hash()) {
        ml_fail("mojolearn: the MATLAB classes were generated from estimator schema %s but %s was built from schema "
                "%lld: regenerate them (python3 tools/ops/gen_adapters.py --lang matlab) from the checkout the library "
                "was built from", text, g_lib_path, (long long)ml_core_schema_hash());
    }
    if (nlhs > 0) {
        mxArray *s = ml_column_struct();
        char hash[32];
        snprintf(hash, sizeof hash, "%lld", (long long)ml_core_schema_hash());
        mxAddField(s, "abi_version");
        mxSetField(s, 0, "abi_version", ml_scalar((double)ml_core_abi_version()));
        mxAddField(s, "schema_hash");
        mxSetField(s, 0, "schema_hash", ml_cstr(hash));
        mxAddField(s, "version");
        mxSetField(s, 0, "version", ml_version_value());
        plhs[0] = s;
    }
}

static void cmd_column(ML_ARGS) {
    (void)nlhs; (void)nrhs; (void)prhs;
    ml_load();
    plhs[0] = ml_column_struct();
}

/* 'new', estimator, keys, values, types -> [handle (int64), family] */
static void cmd_new(ML_ARGS) {
    (void)nlhs;
    ML_NEED(5);
    ml_load();
    char *name = ml_text(prhs[1], "estimator");
    ml_named v;
    ml_named_of(prhs[2], prhs[3], prhs[4], &v);  /* (a construction: "__index_base__": thin8-g2) */
    int64_t family = -1, state = 0;
    /* ABI 9: one construction call for every estimator (new_named's body with the nested estimators' handles). No
     * value is LENT (MOJOLEARN_VALUE_LENT): neither MATLAB nor Octave promises that a MEX input's data stays at its
     * address after the call (Octave may hand a copy), so every ARRAY is copied once by the core, as the header allows.
     * ABI 15 (lane forms-b; the NN blocks' in-place state, Mamba / Transformer h and conv_window, MOJOLEARN_VALUE_LENT on
     * a float32 view): NOT lent from MATLAB either. A MATLAB array is copy-on-write: its data may be shared with every
     * variable assigned from it, so a state writing its h in place into that memory would change those variables
     * behind MATLAB's back (and MATLAB may free or move the data when the caller's variable is cleared). The state
     * therefore owns its copy (the header: "Without the flag the value is copied once during the call and owned by the
     * state"), the core writes that copy in place, and the state attributes (m.h) read it back. Nothing is pinned, so
     * nothing can dangle */
    ML_CHECK("estimator_new", ml_estimator_new_with_handles(name, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                            v.tuples, v.handles, &family, &state));
    plhs[0] = ml_scalar_i64(state);
    plhs[1] = ml_scalar((double)family);
}

/* 'new_framework', framework, model, mode, keys, values, types -> handle, family, class: a state made from another
 * framework's model description (mojolearn_estimator_new_framework: "parsnip" with tidymodels' model and mode; lane
 * thin9-g2, mrun2-g2: MATLAB had no command for it). The core chooses the estimator and converts the arguments; the
 * class it made is answered for +mojolearn/Model.m from_framework to adopt. Nothing is lent (cmd_new's reason). */
static void cmd_new_framework(ML_ARGS) {
    (void)nlhs;
    ML_NEED(7);
    ml_load();
    char *framework = ml_text(prhs[1], "framework"), *model = ml_text(prhs[2], "model"), *mode = ml_text(prhs[3], "mode");
    ml_named v;
    ml_named_of(prhs[4], prhs[5], prhs[6], &v);
    int64_t family = -1, state = 0, length = 0;
    ML_CHECK("estimator_new_framework", ml_estimator_new_framework(framework, model, mode, v.n, v.keys, v.kinds,
                                                                   v.numbers, v.integers, v.texts, v.tuples, v.handles,
                                                                   &family, &state));
    ml_hold_state(family, state);  /* (freed by a later error of this command: the class read below) */
    char *cls = NULL;
    ML_CHECK("estimator_class", ml_class_text(state, &cls, &length));
    plhs[0] = ml_scalar_i64(state);
    plhs[1] = ml_scalar((double)family);
    plhs[2] = ml_str(cls, (size_t)length);
}

static void ml_forget_forms(int64_t family, int64_t state); /* below, with the kept forms (lane predict-cache) */

/* 'free', handle, family: never raises (a destructor's call); a handle the core no longer knows is nothing to do. */
static void cmd_free(ML_ARGS) {
    (void)nlhs; (void)plhs;
    if (nrhs < 3 || g_lib == NULL) return;
    if (mxGetNumberOfElements(prhs[1]) != 1 || mxGetNumberOfElements(prhs[2]) != 1) return;
    int64_t state = mxGetClassID(prhs[1]) == mxINT64_CLASS ? *(const int64_t *)mxGetData(prhs[1]) : 0;
    int64_t family = (int64_t)mxGetScalar(prhs[2]);
    if (state != 0) (void)ml_member_free(family, state);
    if (state != 0) ml_forget_forms(family, state);  /* (lane predict-cache: its kept forms go with it) */
}

/* 'describe', estimator -> [family kind n_params] */
static void cmd_describe(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    ml_load();
    int64_t family = -1, kind = -1, n = 0;
    ML_CHECK("estimator_describe", ml_estimator_describe(ml_text(prhs[1], "estimator"), &family, &kind, &n));
    plhs[0] = mxCreateDoubleMatrix(1, 3, mxREAL);
    mxGetPr(plhs[0])[0] = (double)family;
    mxGetPr(plhs[0])[1] = (double)kind;
    mxGetPr(plhs[0])[2] = (double)n;
}

/* 'method', estimator, method -> [op fit_output inputs output output_dtype role query] (query -1: none). The core
 * refuses an unknown method with Python's AttributeError words. Model.m reads it once per (estimator, method). */
static void cmd_method(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    ml_load();
    int64_t op = 0, fo = 0, in = 0, out = 0, dt = 0, role = 0, query = -1;
    ML_CHECK("estimator_method", ml_estimator_method(ml_text(prhs[1], "estimator"), ml_text(prhs[2], "method"), 0, NULL,
                                                     0, NULL, &op, &fo, &in, &out, &dt, &role, &query));
    plhs[0] = mxCreateDoubleMatrix(1, 7, mxREAL);
    double *p = mxGetPr(plhs[0]);
    p[0] = (double)op;
    p[1] = (double)fo;
    p[2] = (double)in;
    p[3] = (double)out;
    p[4] = (double)dt;
    p[5] = (double)role;
    p[6] = (double)query;
}

/* 'method_outputs', estimator, method -> [names (cell row), dtypes, ranks] */
static void cmd_method_outputs(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    ml_load();
    char *est = ml_text(prhs[1], "estimator"), *m = ml_text(prhs[2], "method");
    int64_t n = 0;
    ML_CHECK("method_output", ml_estimator_method_output(est, m, -1, NULL, 0, &n, NULL, NULL));
    if (n < 0) ml_fail("mojolearn: %s.%s answered %lld outputs", est, m, (long long)n);
    plhs[0] = mxCreateCellMatrix(1, (mwSize)n);
    plhs[1] = mxCreateDoubleMatrix(1, (mwSize)n, mxREAL);
    plhs[2] = mxCreateDoubleMatrix(1, (mwSize)n, mxREAL);
    for (int64_t k = 0; k < n; k++) {
        char name[ML_NAME_FIRST];
        name[0] = '\0';
        int64_t dtype = 0, rank = 0;
        ML_CHECK("method_output", ml_estimator_method_output(est, m, k, name, ML_NAME_FIRST, NULL, &dtype, &rank));
        mxSetCell(plhs[0], (mwIndex)k, ml_cstr(name));
        mxGetPr(plhs[1])[k] = (double)dtype;
        mxGetPr(plhs[2])[k] = (double)rank;
    }
}

/* The MATLAB array of an output of `dtype` (-1: the caller's fallback `fallback`) of rows x cols and what the core
 * writes into it (*dst_dtype: that dtype in MATLAB's layout; a dtype the core does not convert is asked as float64). */
static mxArray *ml_output(int64_t rows, int64_t cols, int64_t dtype, int64_t fallback, int64_t *dst_dtype) {
    if (dtype < 0) dtype = fallback;
    if ((dtype & 255) == MOJOLEARN_DTYPE_BOOL) {
        /* thin4-g2 (row 29): labels the core presents as BOOL (a fit on logical labels: member_present_label_dtype) are
         * written by the core into MATLAB's logical array itself (one byte each, 0 / 1). (Deleted: the double dst and
         * Model.m `map_output`'s LabelForm 'logical' conversion.) */
        *dst_dtype = MOJOLEARN_DTYPE_BOOL | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        return mxCreateLogicalMatrix((mwSize)ml_extent(rows, "rows"), (mwSize)ml_extent(cols, "columns"));
    }
    if (!ml_direct(dtype)) dtype = MOJOLEARN_DTYPE_F64;
    *dst_dtype = (dtype & 255) | MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    return ml_matrix(rows, cols, ml_class(dtype));
}

/* The RESULT an output was presented in (ABI 14 CALL_FORM_RESULT: the TEXT labels of a classifier fitted on text; ABI
 * 15, lane adapters-thin K2: CALL_FORM_LIST, one array per output of a fit of several) as Model.m `read_result` reads
 * it (ml_formed: the one field, or the list); the RESULT freed. */
#define ML_RESULT_FORMED(f) ((f) == MOJOLEARN_CALL_FORM_RESULT || (f) == MOJOLEARN_CALL_FORM_LIST)
/* (wave 27, matlab.log of box job cpc1-0097: an answer the core presents COMPLEX (form word 2 C64 / C128: a forward
 * spherical transform's coefficients) is read from the RESULT, which `ml_result_field` makes a MATLAB complex array;
 * `ml_output` makes no complex dst (it made a real one and the core refused it: RealSHT / RealVectorSHT __call__) */
#define ML_COMPLEX_FORM(form) (((form)[2] & 255) == MOJOLEARN_DTYPE_C64 || ((form)[2] & 255) == MOJOLEARN_DTYPE_C128)
static mxArray *ml_first_field(int64_t result) {
    g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
    mxArray *v = ml_formed(result);
    ml_result_release(result);
    return v;
}

/* lane behind-c-b (E2): THE FORM OF THE COMING CALL (mojolearn_member_call_form), asked with the call's OWN op, flags,
 * X, y and keyword count: form[0 .. 7] the member's rows, cols, dtype, rank, extents and call form (a call given
 * keywords that size its answer is formed MOJOLEARN_CALL_FORM_RESULT by the core), form[8 .. 16] the answer's rank and
 * extents in X's terms. A fit output's ask is op FIT with the output in the flags' query field. One call, as the ask it
 * replaces. (Deleted: mojolearn_member_output_form / _output_form_x chosen by the method data's 'xform',
 * MOJOLEARN_SIZE_FIT_OUTPUT, ml_step_width / ML_SIZE_STEPS, the X-less rows rule, the targets word, the KEYWORDS rule.) */
static void ml_call_form(int64_t family, int64_t state, int64_t op, int64_t flags, const ml_xarg *x, const void *yv,
                         int64_t ny, int64_t ycols, int64_t y_dtype, int64_t n_kw, int64_t *form) {
    ML_CHECK("call_form", ml_member_call_form(family, state, op, flags, x->data, x->rows, x->cols, x->dtype, yv, ny,
                                              ycols, y_dtype, n_kw, form));
}

static void ml_x_vector_dims(mxArray *a);  /* below */

/* THE FIRST OUTPUT'S DST, one body for cmd_fit, cmd_call and cmd_call_named (adapters-a-owed; Python's `_dst_shape`,
 * R's `ml_form_dst`): the MATLAB array of the presented form (`dtype`, else `fallback`) and its description to the
 * core: *drank 1 for a rank-1 answer of at most one native column (a rank-1 descriptor reads as one column), else 2;
 * extent[] the rows x cols the member writes (form[0], form[1]). An answer MATLAB shows as a vector (a rank-1 answer;
 * `by_x`: an answer in X's terms of rank 0 or 1, MATLAB's column, `ml_x_vector_dims`) of several native columns (one
 * code per time step) is the core's ONE vector of rows x cols values in its row-major order (core/member_present.mojo
 * `member_present_rank_words`): MATLAB's column of rows x cols elements written in C order (the column-major bit
 * cleared), so its elements read in the core's order with no copy or reorder here. Every other answer is `ml_output`'s
 * column-major rows x cols (a matrix in X's terms of rank 2 included). (audit cxb's `ml_form_output` sized that column
 * by form[4], a presented extent, and made it also for an answer in X's terms of rank 2; `ml_dst_rank` folded in.) */
static mxArray *ml_form_dst(const int64_t *form, int64_t dtype, int64_t fallback, int by_x, int64_t *dst_dtype,
                            int64_t *drank, int64_t *extent) {
    int64_t rows = form[0], cols = form[1];
    *drank = form[3] == 1 && cols <= 1 ? 1 : 2;
    extent[0] = rows;
    extent[1] = cols;
    mxArray *out;
    if ((by_x ? form[8] <= 1 : form[3] == 1) && cols > 1) {
        if (rows < 0 || rows > INT64_MAX / cols) ml_fail("mojolearn: an output of %lld x %lld does not fit a MATLAB "
                                                         "array", (long long)rows, (long long)cols);
        out = ml_output(rows * cols, 1, dtype, fallback, dst_dtype);
        *dst_dtype &= ~(int64_t)MOJOLEARN_LAYOUT_COLUMN_MAJOR;
    } else {
        out = ml_output(rows, *drank == 2 ? cols : 1, dtype, fallback, dst_dtype);
        if (by_x && form[8] <= 1) ml_x_vector_dims(out);  /* (the core's rank in X's terms: a column) */
    }
    return out;
}

/* thin5-g2 (MATLAB's presentation of an answer in X's terms, a method stating an x form: the method data's 'xform'): 1
 * when the answer is one MATLAB dst of form[0] x form[1] written as before (rank 0 or 1: a vector of one row or one
 * column, whose bytes are the same in either order; rank 2 at the member's own rows x cols), 0 when it is read from the
 * call's RESULT, which the core lays out in X's terms and `ml_formed` reads at any rank (an array of rank 3 .. 8, a
 * matrix of another shape, a RESULT form). Nothing reshaped here; no core call (lane behind-c-b: the ask is
 * `ml_call_form`'s). */
/* (wave 32: every call given a described X is presented in X's terms, as Python's `_empty(form[9:...])` and Julia's
 * `_form_x_array` present it; the 'xform' method mark that limited it to the methods stating an x form is deleted. A
 * rank-1 answer of rows x cols values, the core's one vector in row-major order (one code per time step), is that
 * vector dst as before, never a RESULT read: the third test, one compare.) */
static int ml_x_terms_dst(const int64_t *form) {
    if (ML_RESULT_FORMED(form[7])) return 0;
    if (form[8] <= 1) return form[0] <= 1 || form[1] <= 1 || (form[8] == 1 && form[9] == form[0] * form[1]);
    return form[8] == 2 && form[9] == form[0] && form[10] == form[1];
}

/* An answer in X's terms of rank 0 or 1 (`ml_form_x`) is MATLAB's column of its elements (a scalar 1 x 1), as a
 * Python 1-D answer is everywhere in this package: the dims only (the data is not moved). */
static void ml_x_vector_dims(mxArray *a) {
    size_t n = mxGetNumberOfElements(a);
    mxSetM(a, n);
    mxSetN(a, 1);
}

/* THE ONE MEMBER CALL (lane adopt-r-matlab; behind-c-b AUDIT (6): the gateway repeated the 37-argument call and its
 * input packing at seven call sites in cmd_fit, cmd_call, cmd_call_named and cmd_call_rich). A call's inputs
 * (ml_inputs_of: X described, y as given, the weights) are packed once and ml_member_call makes the ONE
 * mojolearn_member_call_named with MOJOLEARN_CALL_NOTICES and the refusal check (ml_member_call_rc); the commands keep only
 * what differs: what the call answers (a dst sized by the core, a RESULT, a score) and how MATLAB wraps it. `in` is
 * never copied once packed: X's descriptor points into its own ml_xarg. C calls per operation unchanged. */
typedef struct {
    ml_xarg x;
    const void *y;
    int64_t ny, ycols, y_dtype;
    const void *w;
    int64_t nw, w_dtype;
} ml_inputs;

static void ml_inputs_of(const mxArray *X, const mxArray *y, const mxArray *w, ml_inputs *in) {
    ml_x_of(X, &in->x);
    in->ny = 0;
    in->ycols = 0;
    in->y_dtype = 0;
    in->y = ml_y_of(y, &in->ny, &in->ycols, &in->y_dtype);
    in->nw = 0;
    in->w_dtype = 0;
    in->w = ml_w_of(w, &in->nw, &in->w_dtype);
}

/* THE KEPT FORMS (lane predict-cache, Andrew 2026-12-11; the model is Go's `presentedForm`, audit adopt-go-cpp): a
 * PLAIN call's presented form (ml_plain_call; no y, X a strided descriptor) kept by its model's (family, state) and its
 * key (ML_FORM_KEY words: family, state, op, flags, the keyword count, X's dtype word, rows and cols, then the
 * descriptor's words 1 .. 13: element dtype, rank, unit, flags, count and the eight extents; never its strides or data
 * pointer) with the generation it was asked at (g_form_gen). A model's state lives in this gateway's process, so its
 * kept forms live here, beside the handles the commands are given (Model.m passes the handle to every command; 'free'
 * drops its forms): at most ML_FORM_SLOTS for the session, the oldest replaced first. MATLAB runs the gateway on one
 * thread, one command at a time: no lock. */
#define ML_FORM_SLOTS 32
typedef struct {
    int64_t family, state;
    int64_t op, flags, rank, extents[8];
    uint64_t gen;
    int64_t form[MOJOLEARN_X_FORM_WORDS];
} ml_kept_form;
static ml_kept_form g_forms[ML_FORM_SLOTS];
static int g_n_forms = 0, g_next_form = 0;

/* AUDIT predict-cache, THE RULE: a model's OWN call that may change its state (a fit, a partial step, any other op, any
 * call with a query word, set_params, set_attribute) drops that state's kept forms (ml_forget_forms: the per-model
 * count, kept here as the forms themselves); this process-wide count, which every kept form must also match, is bumped
 * only by a function call (which may fit the models it is given). Nothing else reaches a state through another model: a
 * meta-estimator CLONES the nested models it is given when it is made (capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR)
 * and the states an attribute hands back are new states. (Was bumped by every fit of any model.) */
static uint64_t g_form_gen = 0;
static void ml_state_may_change(void) { g_form_gen++; }

/* A PLAIN call (lane predict-cache): an op that changes no state (predict, predict_proba, decision, score, transform,
 * inverse_transform, predict_std, score_samples, names) with no query word. Every method that changes its state outside
 * a fit carries a query word (a decode session's step / decode / forward / sync_state / close, a layer verb:
 * the JSON files of core/schema/), so a plain call never changes its own form. Two compares. */
static int ml_plain_call(int64_t op, int64_t flags) {
    if ((flags & (int64_t)MOJOLEARN_QUERY_MASK) != 0) return 0;
    return ml_op_keeps_state(op); /* (the manifest's ops_keep_state, generated; was a list of compares here) */
}

/* The ONE mojolearn_member_call_named, its answer returned (MOJOLEARN_NOTICED recorded in g_noticed and answered 0; any
 * other nonzero answer is the refusal, raised by the caller: ml_member_call, or a kept form's retry). */
static int64_t ml_member_call_rc(int64_t family, int64_t state, int64_t op, const ml_inputs *in, const ml_named *kw,
                                 int64_t na, const char *const *akeys, const void *const *adata,
                                 const int64_t *aranks, const int64_t *const *ashapes, const int64_t *adtypes,
                                 int64_t n_dst, void *const *dsts, const int64_t *dranks,
                                 const int64_t *const *dshapes, const int64_t *ddtypes, int64_t flags, double *value,
                                 int64_t *result) {
    int64_t rc = ml_member_call_named(
        family, state, op, in->x.data, in->x.rows, in->x.cols, in->x.dtype, in->y, in->ny, in->ycols, in->y_dtype,
        in->w, in->nw, in->w_dtype, kw->n, kw->n > 0 ? kw->keys : NULL, kw->kinds, kw->numbers, kw->integers, kw->texts,
        kw->tuples, kw->handles, na, na > 0 ? akeys : NULL, na > 0 ? adata : NULL, na > 0 ? aranks : NULL,
        na > 0 ? ashapes : NULL, na > 0 ? adtypes : NULL, n_dst, n_dst > 0 ? dsts : NULL, n_dst > 0 ? dranks : NULL,
        n_dst > 0 ? dshapes : NULL, n_dst > 0 ? ddtypes : NULL, flags | MOJOLEARN_CALL_NOTICES, value, result);
    /* lane predict-cache: a call that may change a state marks the kept forms stale (two compares for a plain one) */
    if (!ml_plain_call(op, flags)) ml_forget_forms(family, state);  /* (audit predict-cache: its own, not every model's) */
    if (rc == MOJOLEARN_NOTICED) {
        g_noticed = 1;
        return 0;
    }
    return rc;
}

static void ml_member_call(int64_t family, int64_t state, int64_t op, const ml_inputs *in, const ml_named *kw,
                           int64_t na, const char *const *akeys, const void *const *adata, const int64_t *aranks,
                           const int64_t *const *ashapes, const int64_t *adtypes, int64_t n_dst, void *const *dsts,
                           const int64_t *dranks, const int64_t *const *dshapes, const int64_t *ddtypes, int64_t flags,
                           double *value, int64_t *result) {
    int64_t rc = ml_member_call_rc(family, state, op, in, kw, na, akeys, adata, aranks, ashapes, adtypes, n_dst, dsts,
                                   dranks, dshapes, ddtypes, flags, value, result);
    if (rc != 0) ml_raise_core("member_call_named", rc);
}

/* Compare the admitted shape in place. Only a cache miss copies extents into a slot. */
static int ml_formed_call_form(int64_t family, int64_t state, int64_t op, int64_t flags, const ml_inputs *in,
                               int64_t n_kw, int64_t *form) {
    int keyed = n_kw == 0 && ml_plain_call(op, flags) && in->x.data != NULL && in->y == NULL && in->x.dtype == MOJOLEARN_LAYOUT_STRIDED;
    const mojolearn_strided *x_desc = keyed ? (const mojolearn_strided *)in->x.data : NULL;
    keyed = keyed && x_desc->rank >= 0 && x_desc->rank <= 8;
    int slot = -1;
    size_t bytes = keyed ? (size_t)x_desc->rank * sizeof(int64_t) : 0;
    uint64_t gen = g_form_gen;
    if (keyed) {
        for (int i = 0; i < g_n_forms; i++) {
            ml_kept_form *f = &g_forms[i];
            if (f->family != family || f->state != state || f->op != op || f->flags != flags || f->rank != x_desc->rank ||
                memcmp(f->extents, &x_desc->extent0, bytes) != 0) continue;
            if (f->gen == gen) {
                memcpy(form, f->form, sizeof f->form);
                return 1;
            }
            slot = i;
            break;
        }
    }
    int64_t ask = keyed ? flags | MOJOLEARN_CALL_KEEP_FORM : flags;
    ml_call_form(family, state, op, ask, &in->x, in->y, in->ny, in->ycols, in->y_dtype, n_kw, form);
    if (keyed && form[16] < 0) {
        if (slot < 0 && g_n_forms < ML_FORM_SLOTS) slot = g_n_forms++;
        if (slot < 0) {
            slot = g_next_form;
            g_next_form = (g_next_form + 1) % ML_FORM_SLOTS;
        }
        ml_kept_form *f = &g_forms[slot];
        f->family = family;
        f->state = state;
        f->op = op;
        f->flags = flags;
        f->rank = x_desc->rank;
        memcpy(f->extents, &x_desc->extent0, bytes);
        f->gen = gen;
        memcpy(f->form, form, sizeof f->form);
    }
    return 0;
}

/* The kept forms of one model's state dropped (its 'free', a kept form's refused call, its own call that may change it),
 * the others kept in order. By the state handle alone (audit predict-cache: set_params and set_attribute are given no
 * family; a handle names one state of one family, core/member_state_table.mojo: its slot and generation). */
static void ml_forget_forms(int64_t family, int64_t state) {
    (void)family;
    int kept = 0;
    for (int i = 0; i < g_n_forms; i++) {  /* small-loop(the session's few kept forms) */
        if (g_forms[i].state == state) continue;
        if (kept != i) g_forms[kept] = g_forms[i];
        kept++;
    }
    g_n_forms = kept;
    g_next_form = 0;
}

/* 'fit', handle, family, X, y, w, flags, fit_output, kw_keys, kw_values, kw_types -> the fit output ([] when
 * fit_output is 0). FIT the state on X (and y AS GIVEN: the core routes it by the method's schema; weights); flags 0 or
 * MOJOLEARN_OP_PARTIAL_FIT; fit_output 0, or the operation whose output for the training rows the fit also writes, in
 * the form the CORE presents (lane behind-c-b, E2: mojolearn_member_call_form, op FIT with the output in the query
 * field: from the settings, THIS X and y; TEXT labels in a RESULT field) and allocated here; the fit method's keywords
 * checked by the core at their stages. Lane behind-c-b (E1): ONE mojolearn_member_call_named (was mojolearn_member_fit
 * with its classes word, or call_named for an output in a RESULT). */
static void cmd_fit(ML_ARGS) {
    (void)nlhs;
    ML_NEED(11);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family");
    ml_inputs in;
    ml_inputs_of(prhs[3], prhs[4], prhs[5], &in);
    int64_t flags = ml_i64(prhs[6], "flags");
    int64_t op = ml_i64(prhs[7], "fit_output");
    int64_t fop = (flags & (int64_t)MOJOLEARN_QUERY_MASK) == MOJOLEARN_OP_PARTIAL_FIT ? MOJOLEARN_OP_PARTIAL_FIT
                                                                                      : MOJOLEARN_OP_FIT;
    /* adapters3 (wire6 W6-2): a partial step asks for its warnings; ABI 15 (lane forms-c): a WHOLE fit too (header
       MOJOLEARN_CALL_NOTICES: a column y where the method's y is a vector raises its DataConversionWarning only
       through this channel). Model.m fit_method reads a fit's notices after every fit (warn_notices), so
       MOJOLEARN_NOTICED is success here and nothing more. The flags' query field carries the fit output (0: none) */
    flags = (flags & ~(int64_t)MOJOLEARN_QUERY_MASK) | op | MOJOLEARN_CALL_NOTICES;
    ml_named kw;
    ml_named_of(prhs[8], prhs[9], prhs[10], &kw);
    void *dst = NULL;
    int64_t dst_dtype = 0, drank = 2;
    int64_t extent[2] = {0, 0};
    const int64_t *dshape = extent;
    double value = 0.0;
    if (op != 0) {
        int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
        ml_call_form(family, state, fop, flags, &in.x, in.y, in.ny, in.ycols, in.y_dtype, kw.n, form);
        if (ML_RESULT_FORMED(form[7]) || ML_COMPLEX_FORM(form)) {
            int64_t result = 0;
            ml_member_call(family, state, fop, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                           flags, &value, &result);
            g_noticed = 0;  /* (a fit's notices: read by Model.m after every fit) */
            plhs[0] = ml_first_field(result);
            return;
        }
        plhs[0] = ml_form_dst(form, form[2], MOJOLEARN_DTYPE_F64, 0, &dst_dtype, &drank, extent);
        dst = mxGetData(plhs[0]);
    } else {
        plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    int64_t n_dst = op != 0 ? 1 : 0;
    ml_member_call(family, state, fop, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, n_dst, (void *const *)&dst, &drank,
                   &dshape, &dst_dtype, flags, &value, NULL);
    g_noticed = 0;  /* (a fit's notices: read by Model.m after every fit) */
}

/* 'call', handle, family, op, query, X, y, w -> the output (in the form the core presents: lane behind-c-b, E2,
 * mojolearn_member_call_form with this call's own arguments; the labels in the fit's y dtype, TEXT labels as a column
 * cell from a RESULT field), or SCORE's one number. y: SCORE's (as at the fit) or a TRANSFORM's (a label transformer's
 * labels); w: SCORE's sample_weight. A method without X is sized by y's rows (the core's rule). */
static void cmd_call(ML_ARGS) {
    (void)nlhs;
    ML_NEED(8);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family");
    int64_t op = ml_i64(prhs[3], "op"), query = ml_i64(prhs[4], "query");
    /* (w: SCORE's sample_weight; Model.m passes [] for every other method) */
    ml_inputs in;
    ml_inputs_of(prhs[5], prhs[6], prhs[7], &in);
    ml_named kw;
    memset(&kw, 0, sizeof kw);
    int64_t flags = (query >= 0 ? query + 1 : 0);
    g_noticed = 0;  /* (adapters3, wire6 W6-2: the calls below ask for their warnings, MOJOLEARN_CALL_NOTICES) */
    if (op == MOJOLEARN_OP_SCORE) {
        double value = 0.0;
        /* lane behind-c-b (E1): through mojolearn_member_call_named (was mojolearn_member_call) */
        ml_member_call(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, flags,
                       &value, NULL);
        plhs[0] = ml_scalar(value);
        ml_warn_noticed(family, state);
        return;
    }
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0}, dst_dtype = 0;
    in.w = NULL;  /* (no weights but SCORE's, as before) */
    in.nw = 0;
    /* lane behind-c-b (E2): the form asked with this call's own arguments (`ml_call_form`; a method without X is sized
       by y by the core; lane predict-cache: a plain call's kept, `ml_formed_call_form`, its call made with CHECK_DST).
       thin5-g2: a method stating an x form, given X as its descriptor, presents its answer in X's terms
       (`ml_x_terms_dst`); every other method as before (one compare) */
    int kept = ml_formed_call_form(family, state, op, flags, &in, 0, form);
    /* (wave 32: any described X, `ml_x_terms_dst`; was only a method stating an x form, so InverseRealSHT's (10, 20)
       answer of a 10 x 10 complex X was the member's 1 x 200: box job cpc1-0097 fn42) */
    int by_x = in.x.data != NULL && (in.x.dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;
  formed:;
    int to_dst = (by_x ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7])) && !ML_COMPLEX_FORM(form);
    if (!to_dst) {
        double value = 0.0;
        int64_t result = 0;
        ml_member_call(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, flags,
                       &value, &result);
        plhs[0] = ml_first_field(result);
        ml_warn_noticed(family, state);
        return;
    }
    int64_t drank = 2, extent[2] = {0, 0};
    plhs[0] = ml_form_dst(form, form[2], MOJOLEARN_DTYPE_F32, by_x, &dst_dtype, &drank, extent);
    /* lane behind-c-b (E1): the call and its one dst through mojolearn_member_call_named (was mojolearn_member_call: a
       call with no keyword, one dst and no RESULT runs its body at its cost) */
    void *dst = mxGetData(plhs[0]);
    const int64_t *dshape = extent;
    if (kept) {
        /* lane predict-cache: a kept form's call; refused, the model's kept forms are dropped and the form asked again
           (its refusal raised, as the uncached call's), then the call made again (its refusal raised) */
        int64_t rc = ml_member_call_rc(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, 1,
                                       (void *const *)&dst, &drank, &dshape, &dst_dtype,
                                       flags | -form[16], NULL, NULL);
        if (rc != 0) {
            mxDestroyArray(plhs[0]);
            plhs[0] = NULL;
            if (rc != MOJOLEARN_FORM_STALE) ml_raise_core("member_call_named", rc);
            ml_forget_forms(family, state);
            kept = ml_formed_call_form(family, state, op, flags, &in, 0, form);
            goto formed;
        }
    } else {
        ml_member_call(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, 1, (void *const *)&dst, &drank,
                       &dshape, &dst_dtype, flags, NULL, NULL);
    }
    ml_warn_noticed(family, state);
}

/* 'call_named', handle, family, op, flags, X, y, y_role, w, kw_keys, kw_values, kw_types, n_dst, dst_dtypes,
 * dst_ranks, want_result -> [outputs (cell row), value, field_names, field_values, notice_texts, notice_categories].
 * One method through mojolearn_member_call_named: n_dst 1 or 2 outputs of rows SIZED BY THE CORE (the first one's dtype
 * the core's answer when dst_dtypes(k) is -1; a second has the first's shape, the rule the template offers it by), or,
 * want_result, every output kept in the RESULT (n_dst 0: several, data-sized, X-less or keyword-sized outputs; op FIT
 * with flags = the fit_output for a fit whose outputs are a RESULT); always the call's *value (a score-like method). */
static void cmd_call_named(ML_ARGS) {
    (void)nlhs;
    ML_NEED(15);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family");
    int64_t op = ml_i64(prhs[3], "op");
    /* want_result: 1 keeps the call's RESULT (wave 32: 2, the 'xform' mark, deleted: every described X is presented in
       X's terms); lane adopt-r-matlab (core-forms B3): 4 or-ed in, a grid candidate's values (the
       method data's 'grid'): its ESTIMATOR fields the handles the caller gave (g_ml_given), never held nor adopted */
    int64_t wr = ml_i64(prhs[14], "want_result");
    int want = (wr & 1) != 0;
    g_ml_given = (wr & 4) != 0;
    ml_inputs in;
    ml_inputs_of(prhs[5], prhs[6], prhs[7], &in);
    int64_t flags = ml_i64(prhs[4], "flags");
    ml_named kw;
    ml_named_of(prhs[8], prhs[9], prhs[10], &kw);
    int64_t n_dst = ml_i64(prhs[11], "n_dst");
    if (n_dst < 0 || n_dst > 2 || (int64_t)mxGetNumberOfElements(prhs[12]) < n_dst ||
        (int64_t)mxGetNumberOfElements(prhs[13]) < n_dst) {
        ml_fail("mojolearn: the method's outputs are malformed");
    }
    int by_x = in.x.data != NULL && (in.x.dtype & MOJOLEARN_LAYOUT_STRIDED) != 0;
    int64_t form[MOJOLEARN_X_FORM_WORDS] = {0};
    int64_t asked_dst = n_dst;  /* (lane predict-cache: the caller's dst count, again for a kept form's retry) */
    int asked_want = want;
    int kept = 0;  /* lane predict-cache: the form kept (ml_formed_call_form), its call made with CHECK_DST */
  formed:
    n_dst = asked_dst;
    want = asked_want;
    if (n_dst > 0) {
        /* ABI 14 (lane adapters2): the PRESENTED form; an output the core presents in a RESULT field (TEXT labels; an
           answer this call's keywords size) is read from the RESULT (Model.m takes the first field when no output came
           back), no dst. Lane behind-c-b (E2): asked with this call's own arguments and keyword count (`ml_call_form`;
           lane predict-cache: kept for a plain call, `ml_formed_call_form`). thin5-g2: a method stating an x form given
           X as its descriptor, an answer no MATLAB dst holds as written read from the RESULT (laid out by the core in
           X's terms) */
        if (asked_dst > 1) {
            /* audit predict-cache: a call of TWO outputs is never sized from a kept form: the core's dst check
               (MOJOLEARN_CALL_CHECK_DST) compares output 0 only, and the second is sized here from the first's form */
            ml_call_form(family, state, op, flags, &in.x, in.y, in.ny, in.ycols, in.y_dtype, kw.n, form);
            kept = 0;
        } else {
            kept = ml_formed_call_form(family, state, op, flags, &in, kw.n, form);
        }
        int to_dst = (by_x ? ml_x_terms_dst(form) : !ML_RESULT_FORMED(form[7])) && !ML_COMPLEX_FORM(form);
        if (!to_dst) {
            n_dst = 0;
            want = 1;
            kept = 0;  /* (a RESULT call writes no dst: nothing to check) */
        }
    }
    plhs[0] = mxCreateCellMatrix(1, (mwSize)n_dst);
    void *dsts[2] = {NULL, NULL};
    int64_t dranks[2] = {0, 0}, ddtypes[2] = {0, 0};
    int64_t extents[2][2] = {{0, 0}, {0, 0}};
    const int64_t *dshapes[2] = {extents[0], extents[1]};
    if (n_dst > 0) {
        int64_t orows = form[0], ocols = form[1], odt = form[2];
        for (int64_t k = 0; k < n_dst; k++) {
            int64_t dt = (int64_t)mxGetPr(prhs[12])[k];
            mxArray *obj;
            if (k == 0) {
                /* the first output: the core's presented form, described as cmd_fit's and cmd_call's (`ml_form_dst`;
                   thin5-g2: in X's terms of rank 0 or 1, MATLAB's column) */
                obj = ml_form_dst(form, dt < 0 ? odt : dt, MOJOLEARN_DTYPE_F32, by_x, &ddtypes[0], &dranks[0],
                                  extents[0]);
            } else {
                /* a second one at the caller's rank */
                int64_t rank = (int64_t)mxGetPr(prhs[13])[k] == 2 ? 2 : 1;
                obj = ml_output(orows, rank == 2 ? ocols : 1, dt < 0 ? odt : dt, MOJOLEARN_DTYPE_F32, &ddtypes[k]);
                dranks[k] = rank;
                extents[k][0] = orows;
                extents[k][1] = ocols;
            }
            dsts[k] = mxGetData(obj);
            mxSetCell(plhs[0], (mwIndex)k, obj);
        }
    }
    double value = 0.0;
    int64_t result = 0;
    g_noticed = 0;  /* (adapters3, wire6 W6-2: the call asks for its warnings, MOJOLEARN_CALL_NOTICES) */
    if (kept) {
        /* lane predict-cache: a kept form's call; refused, the model's kept forms are dropped and the form asked again
           (its refusal raised, as the uncached call's), then the call made again (its refusal raised). A RESULT it
           kept before its refusal is freed first */
        int64_t rc = ml_member_call_rc(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, n_dst,
                                       (void *const *)dsts, dranks, dshapes, ddtypes, flags | -form[16],
                                       &value, want ? &result : NULL);
        if (rc != 0) {
            if (rc != MOJOLEARN_FORM_STALE) ml_raise_core_freeing("member_call_named", rc, result);
            if (result != 0) ml_result_release(result);
            mxDestroyArray(plhs[0]);
            plhs[0] = NULL;
            ml_forget_forms(family, state);
            goto formed;
        }
    } else {
        ml_member_call(family, state, op, &in, &kw, 0, NULL, NULL, NULL, NULL, NULL, n_dst, (void *const *)dsts, dranks,
                       dshapes, ddtypes, flags, &value, want ? &result : NULL);
    }
    g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
    plhs[1] = ml_scalar(value);
    if (result != 0) {
        /* (lane adapters-thin K1: the RESULT's form rides as a 7th output, Model.m `read_result`) */
        mxArray *meta = NULL;
        ml_result_all(result, &plhs[2], &plhs[3], &plhs[4], &plhs[5], &meta);
        if (nlhs > 6) plhs[6] = meta; else mxDestroyArray(meta);
    } else {
        plhs[2] = mxCreateCellMatrix(1, 0);
        plhs[3] = mxCreateCellMatrix(1, 0);
        plhs[4] = mxCreateCellMatrix(1, 0);
        plhs[5] = mxCreateDoubleMatrix(1, 0, mxREAL);
        if (nlhs > 6) plhs[6] = mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    /* (lane forms-c: a fit's warnings are read by Model.m fit_method after the fit, warn_notices; raising them here
       too raised them twice) */
    if (op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) g_noticed = 0;
    ml_warn_noticed(family, state);
}

/* one array of a method's C54 block as the core takes it (the function arrays' rule, ml_farray_of below, any rank) */
static void ml_rich_array(const mxArray *a, const char *key, const void **data, int64_t *rank, const int64_t **shape,
                          int64_t *dtype);

/* ABI 13 (lane wire-gen; docs/plans/WIRE_WAVE1_CONTRACT.md A3, G2): a RESULT field's bytes AS STORED as a uint8 row (a
 * U8 text Model.m decodes: "utf8" / "json" / "uint8"). A refusal frees the result first. */
static mxArray *ml_result_raw(int64_t result, const char *name) {
    int64_t rows = 0, cols = 0, dtype = 0;
    int64_t rc = ml_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    int64_t bytes = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1) * (int64_t)ml_elem(dtype);
    if (bytes < 0) bytes = 0;
    mxArray *out = mxCreateNumericMatrix(1, (mwSize)bytes, mxUINT8_CLASS, mxREAL);
    if (bytes > 0) rc = ml_result_get(result, name, mxGetData(out), bytes, -1, &rows, &cols, &dtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    return out;
}

/* Field i of a directory AS STORED, as ml_result_raw reads it by name: its stored bytes (word 11) from their address
 * (word 12), no call (audit adopt-r-matlab, item 1). */
static mxArray *ml_result_raw_at(int64_t result, const ml_dir *d, int64_t i) {
    const int64_t *w = d->words + ML_FW * i;
    if (w[11] < 0 || (w[12] == 0 && w[11] > 0)) return ml_result_raw(result, ml_dir_name(d, i));
    mxArray *out = mxCreateNumericMatrix(1, (mwSize)w[11], mxUINT8_CLASS, mxREAL);
    if (w[11] > 0) memcpy(mxGetData(out), (const void *)(intptr_t)w[12], (size_t)w[11]);
    return out;
}

/* 'call_rich', handle, family, op, flags, X, y, y_role, w, kw_keys, kw_values, kw_types, array_keys, arrays, out_kinds,
 * out_classes, want_result, raw_fields -> [dsts (cell row), value, field_names, field_values, notice_texts,
 * notice_categories]. ONE METHOD OF THE RICH FORM (C54 array block, C55 outputs, C59 admit) through
 * mojolearn_member_call_named: X a uint8 row (x_dtype U8: bytes as given), an int64 row (x_dtype I64: ids), or what
 * ml_x_of takes; y an int64 vector (I64 d x 1: ids; thin4-g2: no longer a ragged X's lengths, which the core takes
 * from the array list) or what ml_y_of takes; the array block in the
 * method's declared order (ml_farray_of: a key per array, a variadic list's key repeated); out_kinds per output 0 (not a
 * dst), 1 (one int64: a tensor id, an int), 3 (two int64: a NEW state's family and handle, answered as
 * {ml_states, families, classes} for Model.m to adopt at once); want_result: the RESULT's fields (raw_fields read as
 * uint8 bytes). */
static void cmd_call_rich(ML_ARGS) {
    (void)nlhs;
    ML_NEED(18);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family");
    int64_t op = ml_i64(prhs[3], "op");
    int64_t flags = ml_i64(prhs[4], "flags");
    const mxArray *X = prhs[5], *Y = prhs[6];
    /* X, y and the weights as every call packs them (ml_inputs_of); then an X of ids / bytes and a y of ids in their own
       form. (prhs[7], the old y role, is not read: y goes as given, ABI 14; the slot stays so the rich call's other
       positions keep their places in +mojolearn/Model.m) */
    int x_own = !ml_is_none(X) && (mxGetClassID(X) == mxUINT8_CLASS || mxGetClassID(X) == mxINT64_CLASS);
    int y_own = !ml_is_none(Y) && mxGetClassID(Y) == mxINT64_CLASS;
    mxArray *none = mxCreateDoubleMatrix(0, 0, mxREAL);
    ml_inputs in;
    memset(&in, 0, sizeof in);
    ml_inputs_of(x_own ? none : X, y_own ? none : Y, prhs[8], &in);
    if (x_own) {
        in.x.data = mxGetData(X);
        in.x.rows = 1;
        in.x.cols = (int64_t)mxGetNumberOfElements(X);
        in.x.dtype = mxGetClassID(X) == mxUINT8_CLASS ? MOJOLEARN_DTYPE_U8 : MOJOLEARN_DTYPE_I64;
    }
    if (y_own) {
        in.y = mxGetData(Y);
        in.ny = (int64_t)mxGetNumberOfElements(Y);
        in.ycols = 1;
        in.y_dtype = MOJOLEARN_DTYPE_I64;
    }
    ml_named kw;
    ml_named_of(prhs[9], prhs[10], prhs[11], &kw);
    const mxArray *akeys_in = prhs[12], *arrays = prhs[13];
    size_t na = mxIsCell(arrays) ? mxGetNumberOfElements(arrays) : 0;
    if (na > 0 && (!mxIsCell(akeys_in) || mxGetNumberOfElements(akeys_in) != na)) {
        ml_fail("mojolearn: the method's arrays are malformed");
    }
    const char **akeys = (const char **)mxMalloc(sizeof(char *) * (na ? na : 1));
    const void **adata = (const void **)mxMalloc(sizeof(void *) * (na ? na : 1));
    int64_t *aranks = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    const int64_t **ashapes = (const int64_t **)mxMalloc(sizeof(int64_t *) * (na ? na : 1));
    int64_t *adtypes = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    for (size_t k = 0; k < na; k++) {
        akeys[k] = ml_text(mxGetCell(akeys_in, (mwIndex)k), "an array name");
        ml_rich_array(mxGetCell(arrays, (mwIndex)k), akeys[k], &adata[k], &aranks[k], &ashapes[k], &adtypes[k]);
    }
    const mxArray *kinds_in = prhs[14], *classes = prhs[15];
    size_t nout = mxGetNumberOfElements(kinds_in);
    if (!mxIsCell(classes) || mxGetNumberOfElements(classes) != nout) ml_fail("mojolearn: the method's outputs are malformed");
    double *kinds = ml_as_double(kinds_in);
    int want = ml_i64(prhs[16], "want_result") != 0;
    const mxArray *raw_in = prhs[17];
    void **dsts = (void **)mxMalloc(sizeof(void *) * (nout ? nout : 1));
    int64_t *dranks = (int64_t *)mxMalloc(sizeof(int64_t) * (nout ? nout : 1));
    const int64_t **dshapes = (const int64_t **)mxMalloc(sizeof(int64_t *) * (nout ? nout : 1));
    int64_t *ddtypes = (int64_t *)mxMalloc(sizeof(int64_t) * (nout ? nout : 1));
    int64_t *words = (int64_t *)mxMalloc(sizeof(int64_t) * 2 * (nout ? nout : 1));
    static const int64_t two[1] = {2};
    int any_dst = 0;
    for (size_t k = 0; k < nout; k++) {
        int kind = (int)kinds[k];
        words[2 * k] = 0;
        words[2 * k + 1] = 0;
        dsts[k] = (kind == 1 || kind == 3) ? (void *)&words[2 * k] : NULL;
        dranks[k] = kind == 3 ? 1 : 0;
        dshapes[k] = kind == 3 ? two : NULL;
        ddtypes[k] = MOJOLEARN_DTYPE_I64;
        any_dst |= dsts[k] != NULL;
    }
    double value = 0.0;
    int64_t result = 0;
    g_noticed = 0;  /* (adapters3, wire6 W6-2: the call asks for its warnings, MOJOLEARN_CALL_NOTICES) */
    ml_member_call(family, state, op, &in, &kw, (int64_t)na, akeys, (const void *const *)adata, aranks, ashapes,
                   adtypes, any_dst ? (int64_t)nout : 0, (void *const *)dsts, dranks, dshapes, ddtypes, flags, &value,
                   want ? &result : NULL);
    g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
    if (nlhs > 6) {
        /* lane adapt2 (nn2b2 W1, held arrays): the arrays listed in prhs[18] (1-based positions in the block: a model's
         * held float32 rows) as the core LEFT them, each copied once into a new single row (MATLAB's inputs are never
         * the caller's to keep; Model.m stores these as its held arrays) */
        size_t nh = nrhs > 18 ? mxGetNumberOfElements(prhs[18]) : 0;
        double *idx = nh ? ml_as_double(prhs[18]) : NULL;
        plhs[6] = mxCreateCellMatrix(1, (mwSize)nh);
        for (size_t k = 0; k < nh; k++) {  /* driver-loop: over the held arrays (a model's params) */
            size_t i = (size_t)idx[k] - 1;
            /* (lane last-g2: the block's arrays are described; the held row's words are its descriptor's data) */
            const mojolearn_strided *hs = i < na ? ml_described_f32(adata[i], adtypes[i]) : NULL;
            if (hs == NULL) ml_fail("mojolearn: a held array is float32");
            size_t n = mxGetNumberOfElements(mxGetCell(arrays, (mwIndex)i));
            mxArray *row = mxCreateNumericMatrix(1, (mwSize)n, mxSINGLE_CLASS, mxREAL);
            if (n) memcpy(mxGetData(row), hs->data, n * sizeof(float));
            mxSetCell(plhs[6], (mwIndex)k, row);
        }
    }
    plhs[0] = mxCreateCellMatrix(1, (mwSize)nout);
    for (size_t k = 0; k < nout; k++) {
        int kind = (int)kinds[k];
        if (kind == 1) {
            mxArray *one = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
            ((int64_t *)mxGetData(one))[0] = words[2 * k];
            mxSetCell(plhs[0], (mwIndex)k, one);
        } else if (kind == 3 && words[2 * k + 1] != 0) {
            /* a NEW state the caller owns: held by this command until MATLAB has it, adopted by Model.m at once */
            ml_hold_state(words[2 * k], words[2 * k + 1]);
            static const char *fields[] = {"ml_states", "families", "classes"};
            mxArray *s = mxCreateStructMatrix(1, 1, 3, fields);
            mxArray *hs = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
            ((int64_t *)mxGetData(hs))[0] = words[2 * k + 1];
            mxSetField(s, 0, "ml_states", hs);
            mxSetField(s, 0, "families", ml_scalar((double)words[2 * k]));
            mxArray *cs = mxCreateCellMatrix(1, 1);
            const char *named = ml_text(mxGetCell(classes, (mwIndex)k), "a class");
            if (named[0] == '\0') {
                /* lane adapt2 (lm3c (2)): a state the manifest names no one class of (a block of one of several kinds,
                 * another family's): the class the core answers for it (mojolearn_estimator_class) */
                int64_t length = 0;
                char *cls = NULL;
                int64_t crc = ml_class_text(words[2 * k + 1], &cls, &length);
                if (crc != 0) ml_raise_core("estimator_class", crc);
                named = cls;
            }
            mxSetCell(cs, 0, ml_cstr(named));
            mxSetField(s, 0, "classes", cs);
            mxSetCell(plhs[0], (mwIndex)k, s);
        }
    }
    plhs[1] = ml_scalar(value);
    if (result != 0) {
        /* (ABI 15, lane adapters-thin K1: the core's public names leave out the notices' fields; thin6-g2b: the
         * "notices" / "notice_categories" name filter here is deleted, as ml_result_public filters none. Audit
         * adopt-r-matlab, item 1: the directory; lane fields-form: with its form words, ONE call; was the count, then a
         * name call and four per field) */
        ml_dir d;
        ml_result_dir(result, &d);
        int64_t kept = d.count;
        plhs[2] = mxCreateCellMatrix(1, (mwSize)kept);
        plhs[3] = mxCreateCellMatrix(1, (mwSize)kept);
        for (int64_t k = 0; k < kept; k++) {
            const char *name = ml_dir_name(&d, k);
            int raw = 0;
            if (mxIsCell(raw_in)) {
                for (size_t j = 0; j < mxGetNumberOfElements(raw_in); j++) {
                    raw |= !strcmp(ml_text(mxGetCell(raw_in, (mwIndex)j), "a field name"), name);
                }
            }
            mxSetCell(plhs[2], (mwIndex)k, ml_cstr(name));
            mxSetCell(plhs[3], (mwIndex)k, raw ? ml_result_raw_at(result, &d, k) : ml_result_field_at(result, &d, k));
        }
        ml_result_notices(result, &plhs[4], &plhs[5]);
        ml_result_release(result);
    } else {
        plhs[2] = mxCreateCellMatrix(1, 0);
        plhs[3] = mxCreateCellMatrix(1, 0);
        plhs[4] = mxCreateCellMatrix(1, 0);
        plhs[5] = mxCreateDoubleMatrix(1, 0, mxREAL);
    }
    ml_warn_noticed(family, state);
}

/* 'new_block', estimator, keys, values, types, array_keys, arrays, X, held_positions -> [handle (int64), family, held
 * (cell row)]. adapters3 (item 4, MATLAB row 28; core-state row 28): THE ONE-CALL CONSTRUCTION through
 * mojolearn_estimator_new_with_block: the values (as 'new'), the construction's array block (each array with its key:
 * the held arrays under the delivering method's variadic name, a dict value's named arrays under their names) which the
 * core delivers to the methods the schema names, and X (ml_x_of; [] none) for a class that fits on its data at
 * construction. held_positions: the 1-based block positions of the held float32 rows, returned as the core LEFT them,
 * each copied once (as 'call_rich' answers them). (Replaces 'new' + bind_held's call + deliver_named's call + the
 * constructing fit: four C calls at most, now one.) No value is LENT (see 'new'). */
static void cmd_new_block(ML_ARGS) {
    (void)nlhs;
    ML_NEED(9);
    ml_load();
    char *name = ml_text(prhs[1], "estimator");
    ml_named v;
    ml_named_of(prhs[2], prhs[3], prhs[4], &v);  /* (a construction: "__index_base__": thin8-g2) */
    const mxArray *akeys_in = prhs[5], *arrays = prhs[6];
    size_t na = mxIsCell(arrays) ? mxGetNumberOfElements(arrays) : 0;
    if (na > 0 && (!mxIsCell(akeys_in) || mxGetNumberOfElements(akeys_in) != na)) {
        ml_fail("mojolearn: the construction's arrays are malformed");
    }
    const char **akeys = (const char **)mxMalloc(sizeof(char *) * (na ? na : 1));
    const void **adata = (const void **)mxMalloc(sizeof(void *) * (na ? na : 1));
    int64_t *aranks = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    const int64_t **ashapes = (const int64_t **)mxMalloc(sizeof(int64_t *) * (na ? na : 1));
    int64_t *adtypes = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    for (size_t k = 0; k < na; k++) {  /* driver-loop: over the construction's arrays (once) */
        akeys[k] = ml_text(mxGetCell(akeys_in, (mwIndex)k), "an array name");
        ml_rich_array(mxGetCell(arrays, (mwIndex)k), akeys[k], &adata[k], &aranks[k], &ashapes[k], &adtypes[k]);
    }
    ml_xarg x;
    memset(&x, 0, sizeof x);
    const void *xv = NULL;
    int64_t xrows = 0, xcols = 0, x_dtype = MOJOLEARN_DTYPE_F32;
    if (!ml_is_none(prhs[7])) {
        ml_x_of(prhs[7], &x);
        xv = x.data;
        xrows = x.rows;
        xcols = x.cols;
        x_dtype = x.dtype;
    }
    int64_t family = -1, state = 0;
    ML_CHECK("estimator_new", ml_estimator_new_with_block(
        name, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples, v.handles, (int64_t)na,
        na > 0 ? akeys : NULL, na > 0 ? (const void *const *)adata : NULL, na > 0 ? aranks : NULL,
        na > 0 ? ashapes : NULL, na > 0 ? adtypes : NULL, xv, xrows, xcols, x_dtype, &family, &state));
    plhs[0] = ml_scalar_i64(state);
    plhs[1] = ml_scalar((double)family);
    size_t nh = mxGetNumberOfElements(prhs[8]);
    double *idx = nh ? ml_as_double(prhs[8]) : NULL;
    plhs[2] = mxCreateCellMatrix(1, (mwSize)nh);
    for (size_t k = 0; k < nh; k++) {  /* driver-loop: over the held arrays (a model's params) */
        size_t i = (size_t)idx[k] - 1;
        /* (lane last-g2: the block's arrays are described; the held row's words are its descriptor's data) */
        const mojolearn_strided *hs = i < na ? ml_described_f32(adata[i], adtypes[i]) : NULL;
        if (hs == NULL) {
            (void)ml_member_free(family, state);
            ml_fail("mojolearn: a held array is float32");
        }
        size_t n = mxGetNumberOfElements(mxGetCell(arrays, (mwIndex)i));
        mxArray *row = mxCreateNumericMatrix(1, (mwSize)n, mxSINGLE_CLASS, mxREAL);
        if (n) memcpy(mxGetData(row), hs->data, n * sizeof(float));
        mxSetCell(plhs[2], (mwIndex)k, row);
    }
}

/* 'notices', handle, family -> [texts (cell row), categories]: the warnings a fit left, in Python's order. */
/* The warnings the state holds (mojolearn_estimator_notice), as a cell row of texts and a row of categories. */
static void ml_notices_of(int64_t family, int64_t state, mxArray **texts, mxArray **cats) {
    int64_t count = 0;
    ML_CHECK("estimator_notice", ml_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &count));
    if (count < 0 || count > 1000000) ml_fail("mojolearn: the state answered %lld warnings", (long long)count);
    *texts = mxCreateCellMatrix(1, (mwSize)count);
    *cats = mxCreateDoubleMatrix(1, (mwSize)count, mxREAL);
    for (int64_t i = 0; i < count; i++) {
        int64_t length = 0, category = 0, rc = 0;
        char *text = NULL;
        ML_TEXT_READ(rc, text, length, 0, ml_estimator_notice(family, state, i, ML_TB, ML_TC, &length, &category, NULL));
        if (rc != 0) ml_raise_core("estimator_notice", rc);
        mxSetCell(*texts, (mwIndex)i, ml_str(text, (size_t)length));
        mxGetPr(*cats)[i] = (double)category;
    }
}

/* ('refused_notices', handle, family: the same of a fit that refused, its members' before the refusal; none unless the
 * state's mask carries MOJOLEARN_CALL_NOTICES) */
static void cmd_refused_notices(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family"), mask = 0;
    ML_CHECK("member_capabilities", ml_member_capabilities(family, state, &mask, NULL, NULL));
    if ((mask & MOJOLEARN_CALL_NOTICES) != 0) {
        ml_notices_of(family, state, &plhs[0], &plhs[1]);
        return;
    }
    plhs[0] = mxCreateCellMatrix(1, 0);
    plhs[1] = mxCreateDoubleMatrix(1, 0, mxREAL);
}

static void cmd_notices(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family");
    ml_notices_of(family, state, &plhs[0], &plhs[1]);
}

/* adapters3 (wire6 W6-2): at the END of a command whose call answered MOJOLEARN_NOTICED (every output already set, any
 * RESULT already read and released), the state's warnings raised through +mojolearn/+internal/ml_warn.m; nothing otherwise. */
static void ml_warn_noticed(int64_t family, int64_t state) {
    if (!g_noticed) return;
    g_noticed = 0;
    mxArray *args[2];
    ml_notices_of(family, state, &args[0], &args[1]);
    /* (wave 27: a package function with its own file; GNU Octave's feval finds no static method by a dotted name,
     * "feval: function 'mojolearn.Model.warn' not found") */
    mexCallMATLAB(0, NULL, 2, args, "mojolearn.internal.ml_warn");
}

/* ---- attributes ------------------------------------------------------------------------------------------------ */

/* (item < 0: the whole attribute; else item `item` of a LIST attribute) */
static int64_t ml_attr_read(const char *est, int64_t state, const char *attribute, int64_t item, void *dst,
                            int64_t bytes, int64_t want, int64_t *rows, int64_t *cols, int64_t *dtype) {
    if (item < 0) return ml_estimator_attribute(est, state, attribute, dst, bytes, want, rows, cols, dtype);
    return ml_estimator_attribute_item(est, state, attribute, item, dst, bytes, want, rows, cols, dtype);
}

/* One attribute value (the whole attribute, item < 0, or one item of a list attribute) of `rank` (the schema's, or the
 * state's for a setting-shaped one; 3: extents[0 .. 2]), in `want` (-1: its stored dtype; else the manifest's "as"):
 * Python's None []; TEXT a column cell of char rows; BOOL a logical (uint8 a uint8); a rank-3 one an N-D array (read as stored,
 * reordered once); a matrix (or a list item of rows x cols) a matrix the core writes in MATLAB's layout; a scalar or a
 * vector a column; each in the core's dtype as its MATLAB class (int64 n_features_in_ an int64, float32 a single). */
static mxArray *ml_attribute_value(const char *est, int64_t state, const char *attribute, int64_t item, int64_t rank,
                                   const int64_t *extents, int64_t want) {
    int64_t rows = 0, cols = 0, dtype = 0;
    ML_CHECK("attribute", ml_attr_read(est, state, attribute, item, NULL, 0, -1, &rows, &cols, &dtype));
    if (rows < 0 || cols < 0) ml_fail("mojolearn: attribute %s is %lld x %lld", attribute, (long long)rows, (long long)cols);
    if (dtype == MOJOLEARN_DTYPE_NONE) return mxCreateDoubleMatrix(0, 0, mxREAL);
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        int64_t bytes = rows * cols;
        char *buf = (char *)mxMalloc(bytes > 0 ? (size_t)bytes : 1);
        if (bytes > 0) ML_CHECK("attribute", ml_attr_read(est, state, attribute, item, buf, bytes, -1, &rows, &cols, &dtype));
        return ml_split(buf, bytes);
    }
    int64_t n = rows * cols;
    if (item >= 0 && rows > 1 && cols > 1) rank = 2;  /* a list item of rows x cols (an MLP layer's weights) */
    /* ABI 15 (lane forms-b): a rank 3 .. 8 attribute (Conv2d weight_, a pool's indices_) at the extents the caller read
     * (mojolearn_estimator_attribute_form's three, or mojolearn_estimator_attribute_shape_n's up to eight) */
    int64_t ext[ML_RANK_MAX];
    memset(ext, 0, sizeof ext);
    int r;
    if (rank >= 3 && rank <= ML_RANK_MAX) {
        r = (int)rank;
        int64_t held = 1;
        for (int k = 0; k < r; k++) {  /* the extents: up to eight */
            ext[k] = extents[k];
            held *= ext[k];
        }
        if (held != n) ml_fail("mojolearn: attribute %s's extents do not hold its %lld values", attribute, (long long)n);
    } else if (rank == 2) {
        r = 2;
        ext[0] = rows;
        ext[1] = cols;
    } else {
        r = 1;
        ext[0] = n;
    }
    mwSize dims[ML_RANK_MAX];
    mwSize nd = ml_dims_of(r, ext, dims);
    if (dtype == MOJOLEARN_DTYPE_BOOL) {
        /* a flag attribute (a Python bool or bool array: one byte 0 / 1 an element; the core answers every such attribute
         * MOJOLEARN_DTYPE_BOOL, header mojolearn_estimator_attribute "Wave 2", core/member_schema_run.mojo
         * schema_attribute_read_dtype) and the classes_ of a fit on logical labels (lane doors-data D1). A U8 attribute
         * is NUMBERS (a byte string's bytes, LMTokenizer tokens' items; uint8 data): the uint8 read below (lane w22-tools:
         * it was made a logical here, from the header's stale "BYTE attribute = bool" sentence). Lane adopt-r-matlab
         * (core-forms B6): written by the core in MATLAB's COLUMN-MAJOR order, one byte 0 or 1 an element, straight into
         * the logical array, as a RESULT's BOOL field is (lane w712, deleted: a scratch copy and a pass over it here) */
        mxArray *out = mxCreateLogicalArray(nd, dims);
        if (n > 0) {
            ML_CHECK("attribute", ml_attr_read(est, state, attribute, item, mxGetLogicals(out), n,
                                               dtype | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype));
        }
        return out;
    }
    int64_t as = want >= 0 ? want : dtype;
    if (as == MOJOLEARN_DTYPE_F16 || as == MOJOLEARN_DTYPE_BF16) as = MOJOLEARN_DTYPE_F32;
    mxArray *out = ml_numeric(nd, dims, ml_class(as), mxREAL);
    if (n <= 0) return out;
    /* lane adopt-r-matlab (core-forms B6: MOJOLEARN_LAYOUT_COLUMN_MAJOR at ANY RANK): written by the core straight into
     * the MATLAB array in its column-major order, a rank 3 .. 8 attribute too (Conv2d weight_, covariances_), in `as`
     * (the four reals) or as stored (a narrow dtype: a matrix too since the audit of the lane extended the core's N-d
     * pass to the narrow integer dtypes by element size). (Deleted: the row-major read into scratch and ml_reorder of a
     * rank-3+ attribute and, by the audit, of a narrow-dtype matrix.) */
    int64_t read_as = ml_direct(as) ? as : dtype;
    if (ml_elem(read_as) != ml_elem(as)) ml_fail("mojolearn: attribute %s of dtype %lld is not read as %lld",
                                                 attribute, (long long)dtype, (long long)as);
    /* (a narrow-dtype vector, one row or one column, as stored, -1: the order is the same either way) */
    int64_t word = (ml_direct(as) || r > 2 || (r == 2 && ext[0] > 1 && ext[1] > 1))
                       ? (read_as | MOJOLEARN_LAYOUT_COLUMN_MAJOR) : -1;
    ML_CHECK("attribute", ml_attr_read(est, state, attribute, item, mxGetData(out), n * (int64_t)ml_elem(as), word,
                                       &rows, &cols, &dtype));
    return out;
}

/* (Deleted: ml_items_as_read, which turned a container's int64 items into doubles when every value fitted 2^53, a
 * presentation rule of this gateway's own: an int item is the int64 the core wrote, MATLAB's exact carrier.) */

/* 'attribute', handle, estimator, name, is_list, want -> the value; is_list (the manifest's "list": MLPClassifier's
 * coefs_) a column cell of its items. An attribute whose rank a setting decides (attribute_info's rank -2) at the
 * state's own rank (mojolearn_estimator_attribute_shape). */
/* 'set_attribute', handle, estimator, attribute, value: ASSIGN A FITTED ATTRIBUTE (lane thin9-g2; api-fix "FOR THE
 * LANGUAGE LANES": every attribute the core declares assignable). ONE mojolearn_estimator_set_attribute of `value` as
 * MATLAB holds it, by pointer: a real double / single / int32 / int64 matrix, column-major (MOJOLEARN_LAYOUT_COLUMN_MAJOR)
 * at its own extents (a row vector the core's 1 x n). The core refuses an attribute it does not declare assignable, a
 * shape or a dtype in Python's words, converts once and copies (`value` is not kept). +mojolearn/Model.m
 * set_attribute. */
static void cmd_set_attribute(ML_ARGS) {
    (void)nlhs;
    (void)plhs;
    ML_NEED(5);
    int64_t state = ml_i64(prhs[1], "handle");
    char *est = ml_text(prhs[2], "estimator"), *attribute = ml_text(prhs[3], "attribute");
    const mxArray *v = prhs[4];
    int64_t dt = ml_dtype_as_is(v);
    if (mxIsComplex(v) || mxIsSparse(v) || mxGetNumberOfDimensions(v) != 2 ||
        (dt != MOJOLEARN_DTYPE_F64 && dt != MOJOLEARN_DTYPE_F32 && dt != MOJOLEARN_DTYPE_I32 && dt != MOJOLEARN_DTYPE_I64)) {
        ml_fail("%s: the value is a real double, single, int32 or int64 vector or matrix", attribute);
    }
    int64_t rows = (int64_t)mxGetM(v), cols = (int64_t)mxGetN(v);
    ml_forget_forms(0, state);  /* (lane predict-cache: its kept forms go stale, ml_formed_call_form) */
    ML_CHECK("estimator_set_attribute", ml_estimator_set_attribute(est, state, attribute, mxGetData(v), rows, cols,
                                                                   dt | MOJOLEARN_LAYOUT_COLUMN_MAJOR));
}

static void cmd_attribute(ML_ARGS) {
    (void)nlhs;
    ML_NEED(6);
    int64_t state = ml_i64(prhs[1], "handle");
    char *est = ml_text(prhs[2], "estimator"), *attribute = ml_text(prhs[3], "attribute");
    (void)prhs[4];  /* (the caller's old list flag: the core's presented form says it now) */
    int64_t want = ml_i64(prhs[5], "want");
    /* ABI 14 (lane adapters2, rows 7, 8, 9): the PRESENTED FORM is the core's (mojolearn_estimator_attribute_form: kind,
     * rank, extents, dtype in one call): NONE is [], a LIST a column cell of its items, an OPTIONAL one a column cell
     * whose None items (read as MOJOLEARN_DTYPE_NONE, by item) are [], every other kind read at the core's rank */
    int64_t form[6] = {0, 0, 0, 0, 0, 0};
    ML_CHECK("attribute_form", ml_estimator_attribute_form(est, state, attribute, form));
    int64_t kind = form[0], rank = form[1];
    int64_t extents[ML_RANK_MAX];
    memset(extents, 0, sizeof extents);
    extents[0] = form[2];
    extents[1] = form[3];
    extents[2] = form[4];
    if (rank > 3 && kind == MOJOLEARN_PRESENT_ARRAY) {
        /* ABI 15 (lane forms-b): the full shape of a rank-4+ attribute (Conv2d weight_ (out, in / groups, kh, kw)),
         * one more call only for such an attribute */
        int64_t full_rank = 0;
        ML_CHECK("attribute_shape_n", ml_estimator_attribute_shape_n(est, state, attribute, &full_rank, extents,
                                                                     ML_RANK_MAX));
        rank = full_rank;
    }
    if (kind == MOJOLEARN_PRESENT_NONE) {
        plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL);
        return;
    }
    if (kind == MOJOLEARN_PRESENT_RESULT) {
        /* ABI 15 (lane adapters-thin K4): a CONTAINER attribute (tuple / list / csr, rows included) is the core's
         * nested RESULT (mojolearn_estimator_result), handed as Model.m `read_result` reads it (ml_formed) */
        int64_t result = 0;
        ML_CHECK("estimator_result", ml_estimator_result(state, attribute, &result));
        g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
        plhs[0] = ml_formed(result);
        ml_result_release(result);
        return;
    }
    if (kind == MOJOLEARN_PRESENT_LIST || kind == MOJOLEARN_PRESENT_OPTIONAL) {
        /* (an OPTIONAL one by item too: an item the core reads as MOJOLEARN_DTYPE_NONE is [], ml_attribute_value) */
        int64_t items = -1;
        ML_CHECK("attribute_items", ml_estimator_attribute_items(est, state, attribute, &items));
        if (items < 0) items = 0;
        plhs[0] = mxCreateCellMatrix((mwSize)items, 1);
        for (int64_t i = 0; i < items; i++) {  /* one read per item of the core's list */
            mxSetCell(plhs[0], (mwIndex)i, ml_attribute_value(est, state, attribute, i, rank > 2 ? 2 : rank,
                                                              extents, want));
        }
        return;
    }
    plhs[0] = ml_attribute_value(est, state, attribute, -1, rank, extents, want);
}

/* (Deleted, lane adopt-r-matlab (core-forms B1): 'attribute_raw' and its ml_raw_item, a "text" / "ragged_lengths"
 * attribute's bytes read item by item: the core answers both whole, 'present' with its bytes mode.) */

/* lane adopt-r-matlab (core-forms B1): 'present', handle, attribute -> EVERY ANSWER THE CORE ASSEMBLES for an attribute
 * (mojolearn_estimator_present: the construction's value, a composed object such as monitor_, keyed states, a U8 text,
 * a list of byte strings, a container / meta-estimator / handle-valued attribute), ONE core call. An answer of states
 * (MOJOLEARN_RESULT_FORM_STATE / _STATES / _NAMED_STATES: "@handles" names the int64 handle field, "family" their
 * families, "@names" the field of each state's name) is the struct {ml_states (int64 column), families, classes (cell),
 * ml_names (a cell of the keys, {} unless named), ml_listed (false for one STATE)}, every state held by this command
 * until MATLAB has it (Model.m adopts each at once); any other answer ml_formed (Model.m `read_result`). `mode` (the
 * optional 4th argument; Model.m knows which answer it asked for): 1 the construction's value, its nested estimators the
 * handles given (g_ml_given; any other answer's ESTIMATOR field a NEW state, held and adopted as before), 2 byte
 * strings, uint8 fields as uint8 (g_ml_bytes). Outputs 2 and 3: the RESULT's warnings (Model.m raises them).
 * (Replaces: Model.m `attribute_plain`'s manifest dispatch, `compose`, `keyed_map`'s two reads, `text_value`'s raw read;
 * this file's 'attribute_raw' and 'attribute_states'.) */
static void cmd_present(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle");
    char *attribute = ml_text(prhs[2], "attribute");
    int64_t mode = nrhs > 3 ? ml_i64(prhs[3], "mode") : 0;
    /* (lane fields-form: the answer, its form words and its directory in ONE call, mojolearn_estimator_present_read; was
     * present, then form, then fields: a param or byte-text attribute is one C call, as get_param / the bytes read was) */
    int64_t result = 0;
    ml_dir d;
    memset(d.form, 0, sizeof d.form);
    int64_t *dwords = (int64_t *)mxMalloc(sizeof(int64_t) * ML_FW * ML_READ_FIELDS);
    char *dnames = (char *)mxMalloc(ML_READ_NAMES);
    int64_t prc = ml_estimator_present_read(state, attribute, &result, d.form, dwords, ML_READ_FIELDS, dnames,
                                            ML_READ_NAMES);
    if (prc != 0) ml_raise_core_freeing("estimator_present", prc, result);  /* (a result written is freed first) */
    g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
    ml_dir_finish(result, &d, dwords, dnames);
    /* (audit adopt-r-matlab, item 4, THE OWNERSHIP RULE: a MOJOLEARN_DTYPE_ESTIMATOR field of ANY present answer is a
     * handle the caller GAVE: the construction's value, and a composed object's params too (`_present_param`, mode 0),
     * which this read as a NEW state, held it and Model.m adopted it: two owners of the caller's state, a double free.
     * A present answer's NEW states are int64 beside "family", an answer of states read below. Model.m `answer_value`
     * maps every {ml_estimator} to the model given.) */
    g_ml_given = 1;
    g_ml_bytes = (mode & 2) != 0;
    const int64_t *form = d.form;
    int64_t rc = 0;
    ml_result_notices(result, &plhs[1], &plhs[2]);
    if (form[0] != MOJOLEARN_RESULT_FORM_STATE && form[0] != MOJOLEARN_RESULT_FORM_STATES &&
        form[0] != MOJOLEARN_RESULT_FORM_NAMED_STATES) {
        plhs[0] = ml_formed_dir(result, &d, 0);  /* (the directory of the one call above) */
        ml_result_release(result);
        return;
    }
    /* (lane fields-form: "@handles" / "@names", the names field and both word fields from the one read: no call; was
     * two calls each, a sizing and a get per word field) */
    /* (the field names held whole: on the stack when they fit, as before, mxArrayToString only past it: no cap of the
     * gateway's own) */
    char hbuf[ML_NAME_FIRST], nbuf[ML_NAME_FIRST];
    char *hname = NULL;
    mxArray *hf = ml_dir_field(result, &d, "@handles");
    /* (wave 17, matlab.log estimators_ / estimator_ x6: "@handles" / "@names" are ONE TEXT value the core writes rank 1
     * (core/member_result.mojo), which the directory read answers as a one-cell column of texts, not a char row: its
     * one text is the name, as Julia's `_one_text` reads it) */
    if (mxIsCell(hf) && mxGetNumberOfElements(hf) == 1) hf = mxGetCell(hf, 0);
    if (hf == NULL || !mxIsChar(hf) || (hname = ml_field_name(hf, hbuf, sizeof hbuf)) == NULL) ml_fail("mojolearn: an answer of states names no handle field");
    mxArray *names = mxCreateCellMatrix(0, 0);
    if (form[0] == MOJOLEARN_RESULT_FORM_NAMED_STATES) {
        char *nname = NULL;
        mxArray *nf = ml_dir_field(result, &d, "@names");
        if (mxIsCell(nf) && mxGetNumberOfElements(nf) == 1) nf = mxGetCell(nf, 0);
        if (nf == NULL || !mxIsChar(nf) || (nname = ml_field_name(nf, nbuf, sizeof nbuf)) == NULL) ml_fail("mojolearn: named states name no names");
        /* numeric keys as the numbers the core states in "@keys"; else the TEXT field, a column cell of the keys */
        names = ml_dir_field(result, &d, ml_dir_at(&d, "@keys") >= 0 ? "@keys" : nname);
        if (mxIsChar(names)) {
            mxArray *one = mxCreateCellMatrix(1, 1);
            mxSetCell(one, 0, names);
            names = one;
        }
    }
    int64_t rows = 0, cols = 0, dtype = 0, frows = 0, fcols = 0, fdtype = 0;
    const int64_t hk = ml_dir_at(&d, hname), fk = ml_dir_at(&d, "family");
    if (hk >= 0) ml_w_rows_cols(d.words + ML_FW * hk, &rows, &cols);
    else rc = ml_result_get(result, hname, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc == 0 && fk >= 0) ml_w_rows_cols(d.words + ML_FW * fk, &frows, &fcols);
    else if (rc == 0) rc = ml_result_get(result, "family", NULL, 0, -1, &frows, &fcols, &fdtype);
    if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    int64_t n = rows * (cols > 0 ? cols : 1);
    if (n < 0 || frows * (fcols > 0 ? fcols : 1) != n) ml_fail("mojolearn: attribute %s answered %lld states", attribute, (long long)n);
    mxArray *hs = mxCreateNumericMatrix((mwSize)n, 1, mxINT64_CLASS, mxREAL);
    int64_t *families = (int64_t *)mxMalloc(sizeof(int64_t) * (n > 0 ? (size_t)n : 1));
    if (n > 0) {
        /* the families first, then the handles: once the handles are read each is held (freed by any later error);
         * each as stored when int64 of n words (the one read's address), else converted by the core by name */
        const int64_t *fw = fk >= 0 ? d.words + ML_FW * fk : NULL, *hw = hk >= 0 ? d.words + ML_FW * hk : NULL;
        if (fw != NULL && fw[1] == MOJOLEARN_DTYPE_I64 && fw[11] == n * 8 && fw[12] != 0) {
            memcpy(families, (const void *)(intptr_t)fw[12], (size_t)n * 8);
        } else {
            rc = ml_result_get(result, "family", families, n * 8, MOJOLEARN_DTYPE_I64, &frows, &fcols, &fdtype);
        }
        if (rc == 0 && hw != NULL && hw[1] == MOJOLEARN_DTYPE_I64 && hw[11] == n * 8 && hw[12] != 0) {
            memcpy(mxGetData(hs), (const void *)(intptr_t)hw[12], (size_t)n * 8);
        } else if (rc == 0) {
            rc = ml_result_get(result, hname, mxGetData(hs), n * 8, MOJOLEARN_DTYPE_I64, &rows, &cols, &dtype);
        }
        if (rc != 0) ml_raise_core_freeing("result_get", rc, result);
    }
    const int64_t *handles = (const int64_t *)mxGetData(hs);
    for (int64_t i = 0; i < n; i++) ml_hold_state(families[i], handles[i]);
    ml_result_release(result);
    static const char *fields[] = {"ml_states", "families", "classes", "ml_names", "ml_listed"};
    plhs[0] = mxCreateStructMatrix(1, 1, 5, fields);
    mxArray *fs = mxCreateDoubleMatrix((mwSize)n, 1, mxREAL);
    mxArray *cs = mxCreateCellMatrix((mwSize)n, 1);
    for (int64_t i = 0; i < n; i++) {
        mxGetPr(fs)[i] = (double)families[i];
        int64_t length = 0;
        char *cls = NULL;
        if (ml_class_text(handles[i], &cls, &length) != 0 || cls == NULL) cls = (char *)"";
        mxSetCell(cs, (mwIndex)i, ml_cstr(cls));
    }
    mxSetField(plhs[0], 0, "ml_states", hs);
    mxSetField(plhs[0], 0, "families", fs);
    mxSetField(plhs[0], 0, "classes", cs);
    mxSetField(plhs[0], 0, "ml_names", names);
    mxSetField(plhs[0], 0, "ml_listed", mxCreateLogicalScalar(form[0] != MOJOLEARN_RESULT_FORM_STATE));
}

/* lane adopt-r-matlab (core-forms B4): 'get_params', handle, deep -> scikit-learn's get_params(deep) WHOLE
 * (mojolearn_estimator_get_params), ONE core call, as ml_formed (Model.m `read_result`, read as a mapping), its nested
 * estimators the handles given ({ml_estimator}: Model.m `param_value` maps each to the model given). (Replaces: Model.m
 * `get_params`' one 'get_param' per name of the schema.) */
static void cmd_get_params(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), deep = ml_i64(prhs[2], "deep");
    /* (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read; was get_params, form,
     * fields: get_params of one or two parameters is one C call, at or below the per-name get_param it replaced) */
    int64_t result = 0;
    ml_dir d;
    memset(d.form, 0, sizeof d.form);
    int64_t *dwords = (int64_t *)mxMalloc(sizeof(int64_t) * ML_FW * ML_READ_FIELDS);
    char *dnames = (char *)mxMalloc(ML_READ_NAMES);
    int64_t prc = ml_estimator_get_params_read(state, deep != 0, &result, d.form, dwords, ML_READ_FIELDS, dnames,
                                               ML_READ_NAMES);
    if (prc != 0) ml_raise_core_freeing("estimator_get_params", prc, result);  /* (a result written is freed first) */
    g_held_result = result;
    g_ml_given = 1;
    ml_dir_finish(result, &d, dwords, dnames);
    plhs[0] = ml_formed_dir(result, &d, 0);
    ml_result_release(result);
}

/* lane adopt-r-matlab (core-forms B8b): 'closed', estimator -> never answers: the words a call on a CLOSED model of that
 * class is refused in, asked AS A REFUSAL (mojolearn_estimator_closed_text, buf NULL, cap -1), raised from its parts as
 * every refusal is (its class word the identifier). Model.m `live` for a model with no state. */
static void cmd_closed(ML_ARGS) {
    (void)nlhs;
    (void)plhs;
    ML_NEED(2);
    int64_t rc = ml_estimator_closed_text(ml_text(prhs[1], "estimator"), NULL, -1, NULL);
    ml_raise_core("estimator_closed_text", rc != 0 ? rc : 1);
}

/* lane adopt-r-matlab (core-forms R15): 'state_class', bytes -> the class a state blob holds (mojolearn_state_class). */
static void cmd_state_class(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    if (!mxIsUint8(prhs[1])) ml_fail("a saved state's blob is a uint8 array");
    int64_t length = 0, rc = 0;
    char *cls = NULL;
    ML_TEXT_READ(rc, cls, length, ML_NAME_FIRST, ml_state_class(mxGetData(prhs[1]), (int64_t)mxGetNumberOfElements(prhs[1]),
                                                              ML_TB, ML_TC, &length));
    if (rc != 0) ml_raise_core("state_class", rc);
    plhs[0] = ml_str(cls, (size_t)length);
}

/* lane adopt-r-matlab (core-forms R13; the member-case runner's items_refuse word, a test probe): 'attribute_items',
 * handle, estimator, attribute -> a LIST attribute's item count asked with MOJOLEARN_ITEMS_REFUSE, so an attribute that
 * is no list is refused in the core's one text. */
static void cmd_attribute_items(ML_ARGS) {
    (void)nlhs;
    ML_NEED(4);
    int64_t state = ml_i64(prhs[1], "handle"), items = MOJOLEARN_ITEMS_REFUSE;
    ML_CHECK("attribute_items", ml_estimator_attribute_items(ml_text(prhs[2], "estimator"), state,
                                                             ml_text(prhs[3], "attribute"), &items));
    plhs[0] = ml_scalar((double)items);
}

/* (Deleted, lane adopt-r-matlab (core-forms B1): 'attribute_states', a handle-valued attribute's NEW states from
 * mojolearn_estimator_result and a mojolearn_estimator_attribute_form call for one state or a list, or a meta-estimator's
 * RESULT attribute's fields: 'present' answers both in one RESULT, its "@form" saying which, with its warnings.) */

/* 'class', handle -> the Python class name of a state (made by name, loaded, cloned or handed out). */
static void cmd_class(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    int64_t state = ml_i64(prhs[1], "handle"), length = 0;
    char *buf = NULL;
    ML_CHECK("estimator_class", ml_class_text(state, &buf, &length));
    plhs[0] = ml_str(buf, (size_t)length);
}

/* 'index_base', handle, base: lane leftovers-b (Andrew, 2026-12-08: MATLAB counts from 1 like Julia and R): the
 * library adds `base` to this state's position outputs (attributes, method outputs, get_params); Model.m sets 1 on
 * every model it holds. The adapter shifts nothing. */
static void cmd_index_base(ML_ARGS) {
    (void)nlhs;
    (void)plhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), base = ml_i64(prhs[2], "base");
    ML_CHECK("estimator_index_base", ml_estimator_index_base(state, base));
}

/* 'clone', handle -> [handle, family]: scikit-learn's clone, a NEW UNFITTED state with the state's parameters. */
static void cmd_clone(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    int64_t family = -1, clone = 0;
    ML_CHECK("estimator_clone", ml_estimator_clone(ml_i64(prhs[1], "handle"), &family, &clone));
    plhs[0] = ml_scalar_i64(clone);
    plhs[1] = ml_scalar((double)family);
}

/* 'set_params', handle, keys, values, types: scikit-learn's set_params on THIS state (a fitted state keeps its fit
 * where the member takes the carry, else refused in words and the state left as it was). */
static void cmd_set_params(ML_ARGS) {
    (void)nlhs; (void)plhs;
    ML_NEED(5);
    int64_t state = ml_i64(prhs[1], "handle");
    ml_named v;
    /* (lane thin8-g2, core9 item 3: the core takes a 1-based state's position params in its base at set_params too;
     * deleted: their BASE1 marks here) */
    ml_named_of(prhs[2], prhs[3], prhs[4], &v);
    ml_forget_forms(0, state);  /* (lane predict-cache: its kept forms go stale, ml_formed_call_form) */
    ML_CHECK("estimator_set_params", ml_estimator_set_params(state, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                             v.tuples, v.handles));
}

/* lane thin8-g2 (core8 g2 #6): node *j of a TREE get_params() answered (the wire form: node words `w`, numbers `d`, the
 * node texts in `tb` at offsets `at`) as MATLAB's value, pre-order: None []; a bool a logical; an INT a double (an int64
 * beyond 2^53; an untyped FLOAT the core resolved to INT answers word 0 and its number); a FLOAT a double; a TEXT a char
 * row; a model {ml_estimator: its handle} (Model.m maps it to the model given); a DICT {ml_tree_keys, ml_tree_values}
 * (two row cells; Model.m makes the struct, its field names as `field_name` makes them); a LIST / TUPLE a row cell.
 * The structure walk only (a param_grid's few nodes); nothing is decided here. */
static mxArray *ml_tree_out(const int64_t *w, const double *d, const char *tb, const int64_t *at, int64_t n,
                            int64_t *j) {  /* driver-loop: over the value's nodes */
    if (*j >= n) ml_fail("mojolearn: a nested value's nodes end early");
    int64_t k = (*j)++;
    int64_t kind = w[2 * k] & 255, count = w[2 * k] >> 8, exact = w[2 * k + 1];
    if (kind == MOJOLEARN_VALUE_NONE) return mxCreateDoubleMatrix(0, 0, mxREAL);
    if (kind == MOJOLEARN_VALUE_BOOL) return mxCreateLogicalScalar(d[k] != 0.0);
    if (kind == MOJOLEARN_VALUE_INT) {
        int64_t x = exact != 0 ? exact : (int64_t)d[k];
        return ml_scalar_i64(x);  /* (MATLAB's int64, exact; was a double within 2^53) */
    }
    if (kind == MOJOLEARN_VALUE_FLOAT) return ml_scalar(d[k]);
    if (kind == MOJOLEARN_VALUE_TEXT) {
        size_t len = exact > 0 ? (size_t)(exact - 1) : strlen(tb + at[k]);
        return ml_str(tb + at[k], len);
    }
    if (kind == MOJOLEARN_VALUE_ESTIMATOR) {
        static const char *f[] = {"ml_estimator"};
        mxArray *s = mxCreateStructMatrix(1, 1, 1, f);
        mxSetField(s, 0, "ml_estimator", ml_scalar_i64(exact));
        return s;
    }
    if (kind == MOJOLEARN_TREE_DICT) {
        static const char *f[] = {"ml_tree_keys", "ml_tree_values"};
        mxArray *s = mxCreateStructMatrix(1, 1, 2, f);
        mxArray *ks = mxCreateCellMatrix(1, (mwSize)count), *vs = mxCreateCellMatrix(1, (mwSize)count);
        for (int64_t e = 0; e < count; e++) {  /* small-loop(the dict's entries: key node, value node) */
            mxSetCell(ks, (mwIndex)e, ml_tree_out(w, d, tb, at, n, j));
            mxSetCell(vs, (mwIndex)e, ml_tree_out(w, d, tb, at, n, j));
        }
        mxSetField(s, 0, "ml_tree_keys", ks);
        mxSetField(s, 0, "ml_tree_values", vs);
        return s;
    }
    if (kind == MOJOLEARN_TREE_LIST || kind == MOJOLEARN_TREE_TUPLE) {
        mxArray *c = mxCreateCellMatrix(1, (mwSize)count);
        for (int64_t e = 0; e < count; e++) mxSetCell(c, (mwIndex)e, ml_tree_out(w, d, tb, at, n, j));
        return c;
    }
    ml_fail("mojolearn: a nested value's node of kind %lld, which MATLAB does not read back", (long long)kind);
    return NULL;
}

/* 'get_param', handle, key -> the value as MATLAB holds it, and the core's kind word (MOJOLEARN_VALUE_*; lane
 * thin9-g2) (get_params()[key]): None []; int a double (an int64 beyond
 * 2^53); float a double; bool a logical; str a char row; a tuple a row of doubles; an array a column (a vector) or a
 * matrix; INTEGERS int64 the same way; TEXTS a column cell; a dict or a nested value its TREE (`ml_tree_out`: Model.m
 * makes the MATLAB struct); a nested estimator {ml_estimator: its handle as given}; a list of them {ml_estimators, ml_names}. */
static void cmd_get_param(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle");
    char *key = ml_text(prhs[2], "key");
    int64_t kind = -1, integer = 0, length = 0, handle = 0;
    double number = 0.0;
    char *text = NULL;
    int64_t rc = 0;
    ML_TEXT_READ(rc, text, length, ML_NAME_FIRST,
                 ml_estimator_get_param(state, key, &kind, &number, &integer, ML_TB, ML_TC, &length, &handle));
    if (rc != 0) ml_raise_core("estimator_get_param", rc);
    /* lane thin9-g2 (mrun2-g2: a whole double answers an int and a float alike in MATLAB's form): the core's kind word
     * (MOJOLEARN_VALUE_*) as the second output, so a caller that needs the kind reads the core's, never a guess */
    plhs[1] = ml_scalar((double)kind);
    switch (kind) {
        case MOJOLEARN_VALUE_NONE: plhs[0] = mxCreateDoubleMatrix(0, 0, mxREAL); return;
        case MOJOLEARN_VALUE_INT:
            plhs[0] = ml_scalar_i64(integer);  /* (MATLAB's int64, exact; was a double within 2^53) */
            return;
        case MOJOLEARN_VALUE_FLOAT: plhs[0] = ml_scalar(number); return;
        case MOJOLEARN_VALUE_BOOL: plhs[0] = mxCreateLogicalScalar(number != 0.0); return;
        case MOJOLEARN_VALUE_TEXT: plhs[0] = ml_str(text, (size_t)length); return;
        case MOJOLEARN_VALUE_ESTIMATOR: {
            static const char *f[] = {"ml_estimator"};
            plhs[0] = mxCreateStructMatrix(1, 1, 1, f);
            mxSetField(plhs[0], 0, "ml_estimator", ml_scalar_i64(handle));
            return;
        }
        case MOJOLEARN_VALUE_CALLABLE: plhs[0] = ml_str(text, (size_t)length); return;
        case MOJOLEARN_VALUE_TREE:
        case MOJOLEARN_VALUE_DICT: {
            /* lane thin8-g2 (core8 g2 #6; mojolearn_estimator_get_param_tree): a NESTED value (a param_grid, param
             * groups; core9 item 4: a DICT too, a TREE_DICT of its text / number keys and values) whole, as the core
             * holds it, sized by a first call, decoded node by node (`ml_tree_out`). (Deleted: the DICT items branch
             * below, its {ml_dict_keys, values} and the numeric-key split.) */
            int64_t n = 0, tl = 0;
            ML_CHECK("estimator_get_param_tree", ml_estimator_get_param_tree(state, key, &n, NULL, NULL, NULL, 0, &tl));
            if (n < 1 || n > (int64_t)1 << 32 || tl < 0) ml_fail("mojolearn: %s answered %lld nodes", key, (long long)n);
            int64_t *w = (int64_t *)mxMalloc(sizeof(int64_t) * (size_t)(2 * n));
            double *d = (double *)mxMalloc(sizeof(double) * (size_t)n);
            char *tb = (char *)mxMalloc((size_t)tl + 1);
            ML_CHECK("estimator_get_param_tree", ml_estimator_get_param_tree(state, key, &n, w, d, tb, tl + 1, &tl));
            int64_t *at = (int64_t *)mxMalloc(sizeof(int64_t) * (size_t)n);
            int64_t off = 0;
            for (int64_t k = 0; k < n; k++) {  /* small-loop(the node texts, NUL-ended back to back) */
                at[k] = off;
                int64_t len = (w[2 * k] & 255) == MOJOLEARN_VALUE_TEXT && w[2 * k + 1] > 0 ? w[2 * k + 1] - 1 : 0;
                if (len == 0) while (off + len < tl && tb[off + len] != '\0') len++;
                off += len + 1;
            }
            int64_t j = 0;
            plhs[0] = ml_tree_out(w, d, tb, at, n, &j);
            return;
        }
        default: break;
    }
    /* a value with elements (mojolearn_estimator_get_param_items), its three parts sized by the core (lane behind-c-b,
     * E3: mojolearn_estimator_get_param_sizes; was the items entry's sizing call and this file's 2 x count doubles /
     * count integers table). One call, as before */
    int64_t count = 0, tlen = 0, n_numbers = 0, n_ints = 0;
    ML_CHECK("estimator_get_param_sizes", ml_estimator_get_param_sizes(state, key, &n_numbers, &n_ints, &tlen));
    if (n_numbers < 0 || n_numbers > (int64_t)1 << 40 || n_ints < 0 || n_ints > (int64_t)1 << 40 || tlen < 0) {
        ml_fail("mojolearn: %s answered %lld items", key, (long long)(n_numbers > n_ints ? n_numbers : n_ints));
    }
    int64_t cols = (int64_t)number;  /* ABI 11: an ARRAY's / a matrix INTEGERS value's column count, 0 a vector */
    if (kind == MOJOLEARN_VALUE_ARRAY || kind == MOJOLEARN_VALUE_INTEGERS) {
        /* lane adopt-r-matlab (core-forms B6: get_param_items answers a matrix value COLUMN-MAJOR when asked): the part
         * written by the core straight into the MATLAB matrix, the numbers (an ARRAY) or the exact int64 words (INTEGERS).
         * (Deleted: their read into scratch and ml_reorder of them.) */
        int ints_kind = kind != MOJOLEARN_VALUE_ARRAY;
        int64_t n = ints_kind ? n_ints : n_numbers;
        int64_t ext[2] = {cols > 0 ? n / cols : n, cols > 0 ? cols : 1};
        plhs[0] = ml_matrix(ext[0], ext[1], ints_kind ? mxINT64_CLASS : mxDOUBLE_CLASS);
        void *dst = n > 0 ? mxGetData(plhs[0]) : NULL;
        ML_CHECK("estimator_get_param_items", ml_estimator_get_param_items(
            state, key, MOJOLEARN_LAYOUT_COLUMN_MAJOR, ints_kind ? NULL : (double *)dst, ints_kind ? 0 : n,
            ints_kind ? (int64_t *)dst : NULL, ints_kind ? n : 0, NULL, 0, &count, NULL));
        return;
    }
    if (kind == MOJOLEARN_VALUE_DATETIMES) {
        /* ABI 15 (lane forms-b): the date-times in MATLAB's tick, converted by the core (mojolearn_estimator_get_param_times,
         * unit ns 10 from 1970-01-01: the tick +mojolearn/Model.m `param_value` wraps as a datetime, NaT INT64_MIN),
         * as {ml_datetime_ns: an int64 column, or a matrix of the value's columns}, written by the core straight into
         * the MATLAB matrix, column-major (lane w712, deleted: two reads into scratch and ml_reorder) */
        int64_t got = 0;
        ML_CHECK("estimator_get_param_times", ml_estimator_get_param_times(state, key, 10, 1, 0, NULL, 0, &got));
        mxArray *ticks = ml_matrix(cols > 0 ? got / cols : got, cols > 0 ? cols : 1, mxINT64_CLASS);
        if (got > 0) {
            ML_CHECK("estimator_get_param_times",
                     ml_estimator_get_param_times(state, key, 10, 1, MOJOLEARN_LAYOUT_COLUMN_MAJOR,
                                                  (int64_t *)mxGetData(ticks), got, NULL));
        }
        static const char *tf[] = {"ml_datetime_ns"};
        plhs[0] = mxCreateStructMatrix(1, 1, 1, tf);
        mxSetField(plhs[0], 0, "ml_datetime_ns", ticks);
        return;
    }
    double *nums = (double *)mxMalloc(sizeof(double) * (size_t)(n_numbers > 0 ? n_numbers : 1));
    int64_t *ints = (int64_t *)mxMalloc(sizeof(int64_t) * (size_t)(n_ints > 0 ? n_ints : 1));
    char *tbuf = (char *)mxMalloc((size_t)tlen + 1);
    tbuf[0] = '\0';
    ML_CHECK("estimator_get_param_items", ml_estimator_get_param_items(state, key, 0, n_numbers > 0 ? nums : NULL,
                                                                       n_numbers, n_ints > 0 ? ints : NULL, n_ints,
                                                                       tbuf, tlen + 1, &count, &tlen));
    if (kind == MOJOLEARN_VALUE_NUMBERS) {
        plhs[0] = mxCreateDoubleMatrix(1, (mwSize)count, mxREAL);
        if (count) memcpy(mxGetPr(plhs[0]), nums, (size_t)count * sizeof(double));
        return;
    }
    if (kind == MOJOLEARN_VALUE_TEXTS) {
        plhs[0] = ml_split(tbuf, count > 0 ? tlen + 1 : 0);  /* (each item ended by its NUL) */
        return;
    }
    if (kind == MOJOLEARN_VALUE_ESTIMATOR_LIST) {
        static const char *f[] = {"ml_estimators", "ml_names"};
        plhs[0] = mxCreateStructMatrix(1, 1, 2, f);
        mxArray *hs = mxCreateNumericMatrix((mwSize)count, 1, mxINT64_CLASS, mxREAL);
        if (count) memcpy(mxGetData(hs), ints, (size_t)count * sizeof(int64_t));
        mxSetField(plhs[0], 0, "ml_estimators", hs);
        mxSetField(plhs[0], 0, "ml_names", ml_split(tbuf, tlen > 0 ? tlen + 1 : 0));
        return;
    }
    ml_fail("mojolearn: %s answered a value of kind %lld, which this adapter does not read", key, (long long)kind);
}

/* ---- model files, blocks, digests, what a state runs on ------------------------------------------------------- */

/* 'model_save', handle, family -> uint8 row: the bytes of the Python package's model file (the size asked, then the
 * copy, back to back: the state's one operation). */
static void cmd_model_save(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family"), length = 0;
    ML_CHECK("model_save", ml_model_save(family, state, NULL, 0, &length));
    plhs[0] = mxCreateNumericMatrix(1, ml_extent(length, "a model file"), mxUINT8_CLASS, mxREAL);
    ML_CHECK("model_save", ml_model_save(family, state, mxGetData(plhs[0]), length, &length));
}

static const void *ml_bytes(const mxArray *b, int64_t *n) {
    if (!mxIsUint8(b) && !mxIsInt8(b)) ml_fail("a model file's bytes are a uint8 array");
    *n = (int64_t)mxGetNumberOfElements(b);
    return *n > 0 ? mxGetData(b) : NULL;
}

/* 'model_load', bytes, estimator -> [handle, family]: a FITTED state from a model file's bytes on the library's column,
 * as `estimator` (the class whose load reads it): the loaded state's CLASS (mojolearn_estimator_class) must be
 * `estimator`, else the state is freed and refused. (audit-matlab: the check was the member family only, and classes
 * share families: a Ridge file loaded as LinearRegression was adopted as a LinearRegression whose every attribute read
 * the core then refused as another kind's.) */
static void cmd_model_load(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    ml_load();
    int64_t n = 0;
    const void *b = ml_bytes(prhs[1], &n);
    char *name = ml_text(prhs[2], "estimator");
    /* adapters3 (item 4, the device word in MATLAB; core-admission row 22): an optional 4th argument, the device: []
     * (the library's own column) or its text, as the core's device word (mojolearn_device_word refuses any other text
     * in the constructor's words; a value that is not text goes as "<not a text>", is_text 0) */
    int64_t word = MOJOLEARN_DEVICE_DEFAULT;
    if (nrhs < 4 || ml_is_none(prhs[3])) {
        ML_CHECK("device_word", ml_device_word(NULL, 1, &word));
    } else if (mxIsChar(prhs[3])) {
        ML_CHECK("device_word", ml_device_word(ml_text(prhs[3], "device"), 1, &word));
    } else {
        ML_CHECK("device_word", ml_device_word("<not a text>", 0, &word));
    }
    int64_t family = -1, state = 0;
    /* ABI 14 (core-state row 21): the core refuses a file of another class, in its words (mojolearn_model_load_as) */
    ML_CHECK("model_load", ml_model_load_as(b, n, word, name, &family, &state));
    plhs[0] = ml_scalar_i64(state);
    plhs[1] = ml_scalar((double)family);
}

/* 'model_format', bytes -> the format tag, without loading. */
static void cmd_model_format(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    ml_load();
    int64_t n = 0, len = 0;
    const void *b = ml_bytes(prhs[1], &n);
    char *buf = NULL;
    int64_t rc = 0;
    ML_TEXT_READ(rc, buf, len, 0, ml_model_format(b, n, ML_TB, ML_TC, &len));
    if (rc != 0) ml_raise_core("model_format", rc);
    plhs[0] = ml_str(buf, (size_t)len);
}

/* (thin6-g2b: 'estimator_model_format', the format tag a class saves, is deleted: no caller since thin6-g2 deleted the
 * adapter's model-file refusal; the core refuses a save or load of a class without model files in its words) */

/* 'digest' / 'training_digest', handle, family -> 64 lowercase hex digits. */
static void cmd_digest(ML_ARGS) {
    (void)nlhs;
    ML_NEED(4);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family"), length = 0;
    int training = ml_i64(prhs[3], "training") != 0;
    char text[80];
    text[0] = '\0';
    if (training) {
        ML_CHECK("member_training_digest", ml_member_training_digest(family, state, text, (int64_t)sizeof text, &length));
    } else {
        ML_CHECK("member_digest", ml_member_digest(family, state, text, (int64_t)sizeof text, &length));
    }
    plhs[0] = ml_cstr(text);
}

/* 'used', handle, family -> struct numeric_mode, vendor (Python's numeric_mode_used() / vendor_used()). */
static void cmd_used(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t vendor = -1, mode = -1;
    ML_CHECK("member_used", ml_member_used(ml_i64(prhs[2], "family"), ml_i64(prhs[1], "handle"), NULL, &vendor, &mode));
    static const char *f[] = {"numeric_mode", "vendor"};
    plhs[0] = mxCreateStructMatrix(1, 1, 2, f);
    mxSetField(plhs[0], 0, "numeric_mode", ml_cstr(ml_mode_name(mode)));
    mxSetField(plhs[0], 0, "vendor", ml_cstr(ml_vendor_word(vendor)));
}

/* 'state_save', handle, family -> the state's blob (uint8 row): ABI 14 (core-state row 15), the core's ONE saved-state
 * form, fitted or not. (Deleted: the export walk, the import walk and the labels restore.) */
static void cmd_state_save(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    int64_t state = ml_i64(prhs[1], "handle"), family = ml_i64(prhs[2], "family"), len = 0;
    ML_CHECK("state_save", ml_state_save(family, state, NULL, 0, &len));
    plhs[0] = mxCreateNumericMatrix(1, ml_extent(len, "a state blob"), mxUINT8_CLASS, mxREAL);
    if (len > 0) ML_CHECK("state_save", ml_state_save(family, state, mxGetData(plhs[0]), len, &len));
}

/* 'state_load', blob, estimator -> [handle, family]: the state a blob holds (the class expected: another class or another
 * library build refused in the core's words). */
static void cmd_state_load(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    ml_load();
    int64_t n = 0;
    const void *b = ml_bytes(prhs[1], &n);
    char *name = ml_text(prhs[2], "estimator");
    int64_t family = -1, state = 0;
    ML_CHECK("state_load", ml_state_load(b, n, MOJOLEARN_DEVICE_DEFAULT, name, &family, &state));
    plhs[0] = ml_scalar_i64(state);
    plhs[1] = ml_scalar((double)family);
}

/* ---- the functions (mojolearn_function_*) ---------------------------------------------------------------------- */

/* 'keys', segments (a cell of texts) -> [texts, keys]: each decoded BY THE CORE (mojolearn_result_key, THE KEY
 * SEGMENTS): its text, and the key as MATLAB holds it by its value kind (int64, double, logical, char; [] None). */
static void cmd_keys(ML_ARGS) {
    (void)nlhs;
    if (nrhs < 2 || !mxIsCell(prhs[1])) ml_fail("mojolearn: keys takes a cell of texts");
    mwSize n = mxGetNumberOfElements(prhs[1]);
    plhs[0] = mxCreateCellMatrix(1, n), plhs[1] = mxCreateCellMatrix(1, n);
    for (mwSize k = 0; k < n; k++) {  /* driver-loop: over one path's segments or one table's keys */
        size_t len = 0;
        char *seg = ml_utf8(mxGetCell(prhs[1], k), "a key segment", &len), *buf = (char *)mxMalloc(len + 4);
        int64_t kind = 0, integer = 0, got = 0;
        ML_CHECK("result_key", ml_result_key(seg, (int64_t)len, &kind, &integer, buf, (int64_t)len + 4, &got));
        mxSetCell(plhs[0], k, ml_str(buf, (size_t)got));
        mxArray *key = kind == MOJOLEARN_VALUE_INT ? mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL)
                       : kind == MOJOLEARN_VALUE_FLOAT ? mxCreateDoubleScalar(strtod(buf, NULL))
                       : kind == MOJOLEARN_VALUE_BOOL ? mxCreateLogicalScalar(integer != 0)
                       : kind == MOJOLEARN_VALUE_NONE ? mxCreateDoubleMatrix(0, 0, mxREAL) : ml_str(buf, (size_t)got);
        if (kind == MOJOLEARN_VALUE_INT) *(int64_t *)mxGetData(key) = integer;
        mxSetCell(plhs[1], k, key);
    }
}

/* 'sparse', data, indices, indptr, shape -> a MATLAB sparse matrix of the core's 0-based CSR answer; 'sparse', data, X
 * -> the values `data` in the structure of the sparse X they answer. Written BY THE CORE into the three arrays of a new
 * MATLAB sparse matrix (mojolearn_sparse_write: MATLAB's CSC, its index words, double values, no stored zero). Lane
 * w712: was Model.m's expansion of indptr into rows, its shift of the indices and sparse()'s sort. */
static void cmd_sparse(ML_ARGS) {
    (void)nlhs;
    ML_NEED(3);
    ml_load();
    const int64_t words = sizeof(mwIndex) == 8 ? MOJOLEARN_DTYPE_I64 : MOJOLEARN_DTYPE_I32;
    struct {
        mojolearn_sparse sp;
        int64_t counts[3];
    } src;
    memset(&src, 0, sizeof src);
    const mxArray *data = prhs[1];
    if (nrhs == 3) {
        const mxArray *X = prhs[2];
        if (!mxIsSparse(X)) ml_fail("mojolearn: sparse takes values and the sparse matrix whose structure they have");
        src.sp.layout = MOJOLEARN_SPARSE_CSC;
        src.sp.rows = (int64_t)mxGetM(X);
        src.sp.cols = (int64_t)mxGetN(X);
        src.sp.indices = (const void *)mxGetIr(X);
        src.sp.pointers = (const void *)mxGetJc(X);
        src.sp.index_dtype = src.sp.pointer_dtype = words;
        src.counts[0] = src.sp.cols + 1;
    } else {
        ML_NEED(5);
        if (mxGetNumberOfElements(prhs[4]) != 2) ml_fail("mojolearn: a sparse answer's shape is its rows and columns");
        double *extents = ml_as_double(prhs[4]);
        src.sp.layout = MOJOLEARN_SPARSE_CSR;
        if (!ml_whole(extents[0], &src.sp.rows) || !ml_whole(extents[1], &src.sp.cols) || src.sp.rows < 0 ||
            src.sp.cols < 0) {
            ml_fail("a shape is whole extents");
        }
        src.sp.indices = ml_data(prhs[2]);
        src.sp.index_dtype = ml_class_dtype(mxGetClassID(prhs[2]));
        src.sp.pointers = ml_data(prhs[3]);
        src.sp.pointer_dtype = ml_class_dtype(mxGetClassID(prhs[3]));
        src.counts[0] = (int64_t)mxGetNumberOfElements(prhs[3]);
    }
    src.sp.nnz = (int64_t)mxGetNumberOfElements(data);
    src.sp.data = ml_data(data);
    src.sp.data_dtype = ml_class_dtype(mxGetClassID(data));
    src.sp.flags = MOJOLEARN_SPARSE_COUNTED;
    src.counts[1] = nrhs == 3 ? src.sp.nnz : (int64_t)mxGetNumberOfElements(prhs[2]);
    src.counts[2] = src.sp.nnz;
    plhs[0] = mxCreateSparse((mwSize)src.sp.rows, (mwSize)src.sp.cols, (mwSize)(src.sp.nnz > 0 ? src.sp.nnz : 1), mxREAL);
    mojolearn_sparse dst;
    memset(&dst, 0, sizeof dst);
    dst.layout = MOJOLEARN_SPARSE_CSC;
    dst.rows = src.sp.rows;
    dst.cols = src.sp.cols;
    dst.nnz = src.sp.nnz;
    dst.data = mxGetData(plhs[0]);
    dst.data_dtype = MOJOLEARN_DTYPE_F64;
    dst.indices = (const void *)mxGetIr(plhs[0]);
    dst.pointers = (const void *)mxGetJc(plhs[0]);
    dst.index_dtype = dst.pointer_dtype = words;
    ML_CHECK("sparse_write", ml_sparse_write(&src.sp, &dst, MOJOLEARN_SPARSE_WRITE_NONZERO, NULL));
}

/* 'function_find', path -> its id (a double): resolved once per path per session by the generated function file. */
static void cmd_function_find(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    ml_load();
    int64_t id = -1;
    ML_CHECK("function_find", ml_function_find(ml_text(prhs[1], "path"), &id));
    plhs[0] = ml_scalar((double)id);
}

/* One function array as the core takes it: data, rank, extents, dtype. `declared` is the manifest's rank code of the
 * array (0 .. 8, MOJOLEARN_FUNCTION_RANK_1_OR_2 / _ANY / _2_OR_3; -1 unknown). The RANK RULE (MATLAB has no rank 1 of
 * its own): a struct {mojolearn_shaped: true, data, shape} (mojolearn.Model.shaped) states the rank and extents itself
 * (shape the logical extents, data a MATLAB array of that size); else a declared rank 0 is one element, 1 a vector of
 * every element, 2 a matrix, 1-or-2 a vector when one extent is 1 (else a matrix), 2-or-3 and any rank MATLAB's own
 * rank (a vector rank 1). Every array is DESCRIBED as MATLAB holds it, column-major (lane thin8-g2 above rank 2; lane
 * last-g2 every rank). A cell of texts is TEXT [values]; complex data are interleaved once (C64 single, C128 double);
 * a logical is uint8 (a mask); double / single / int32 / int64 / uint8 / int8 / uint32 go as they are; int16 / uint16
 * are widened to double, uint64 to int64. A datetime (Model.m's {ml_datetime_ns}) is MOJOLEARN_DTYPE_DATETIME_NS. */
typedef struct {
    const void *data;
    int64_t rank, dtype;
    int64_t *shape;
} ml_farray;

static void ml_farray_of(const mxArray *a, int64_t declared, const char *key, ml_farray *f) {
    f->shape = (int64_t *)mxMalloc(sizeof(int64_t) * ML_RANK_MAX);
    memset(f->shape, 0, sizeof(int64_t) * ML_RANK_MAX);
    f->rank = 0;
    f->data = NULL;
    f->dtype = MOJOLEARN_DTYPE_F64;
    if (ml_is_none(a)) return;  /* an absent optional array */
    if (mxIsStruct(a) && mxGetField(a, 0, "mojolearn_table") != NULL) {
        /* lane forms-c: a table in the array block (a fit's eval_set X, header "A TABLE X"): MOJOLEARN_X_TABLE, rank
         * 2, shape the table's rows and cols; the core refuses a table given as any other array in words */
        mojolearn_table *tb = (mojolearn_table *)mxMalloc(sizeof(mojolearn_table));
        ml_table_of(a, tb, key);
        f->data = (const void *)tb;
        f->rank = 2;
        f->shape[0] = tb->rows;
        f->shape[1] = tb->cols;
        f->dtype = MOJOLEARN_X_TABLE;
        return;
    }
    if (mxIsSparse(a) && !mxIsComplex(a)) {
        /* lane w791: a sparse matrix given as a function's array (sparse.linalg.splu's A): its descriptor, rank 2; the
         * core refuses it in words where the array is dense. mxMalloc'd scratch of the command */
        ml_sparse_counted *spc = (ml_sparse_counted *)mxMalloc(sizeof(ml_sparse_counted));
        ml_sparse_of(a, spc);
        f->data = (const void *)spc;
        f->rank = 2;
        f->shape[0] = spc->sp.rows;
        f->shape[1] = spc->sp.cols;
        f->dtype = MOJOLEARN_LAYOUT_SPARSE;
        return;
    }
    const mxArray *shape = NULL;
    int c_order = 0;
    if (mxIsStruct(a) && mxGetField(a, 0, "mojolearn_shaped") != NULL) {
        shape = mxGetField(a, 0, "shape");
        /* lane w682b: c_order true (Model.fresh_arrays: the fresh array of an "overwrite" array the core writes
         * whole, above rank 2; lane w682c: only that one, whose values are never read) says the data's elements are
         * in C order over `shape`; described so, the core takes it by pointer, with no write-back pass (a
         * column-major one of rank 3+ it copies and writes back after the call) */
        const mxArray *co = mxGetField(a, 0, "c_order");
        c_order = co != NULL && mxIsLogicalScalarTrue(co);
        a = mxGetField(a, 0, "data");
        if (a == NULL || shape == NULL) ml_fail("%s: a shaped array has data and shape", key);
    }
    int datetime = 0;
    if (mxIsStruct(a) && mxGetField(a, 0, "ml_datetime_ns") != NULL) {
        a = mxGetField(a, 0, "ml_datetime_ns");
        if (mxGetClassID(a) != mxINT64_CLASS) ml_fail("%s: date-times travel as int64 nanoseconds", key);
        datetime = 1;
    }
    size_t numel = mxGetNumberOfElements(a);
    if (mxIsCell(a)) {
        /* lane w675 (item 4): a row or a column cell is the list of texts it holds; a cell MATRIX goes with its two
         * extents, its values in MATLAB's column-major order, said so: the core takes it as the labels of several
         * outputs (cross_val_predict's y, train_test_split's stratify) and refuses it for every other array */
        if (mxGetNumberOfDimensions(a) > 2) ml_fail("%s: a text array is a cell vector or matrix of texts", key);
        f->dtype = MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_DTYPE_TEXT;
        f->rank = 1;
        f->shape[0] = (int64_t)numel;
        if (mxGetM(a) > 1 && mxGetN(a) > 1) {
            f->rank = 2;
            f->shape[0] = (int64_t)mxGetM(a);
            f->shape[1] = (int64_t)mxGetN(a);
            f->dtype |= MOJOLEARN_LAYOUT_COLUMN_MAJOR;
        }
        f->data = ml_pack_texts(a, key, (int)f->rank, f->shape);
        return;
    }
    if (mxIsSparse(a) || (!mxIsNumeric(a) && !mxIsLogical(a))) ml_fail("%s: an array is numeric, logical or a cell of texts",
                                                                       key);
    mwSize nd = mxGetNumberOfDimensions(a);
    const mwSize *d = mxGetDimensions(a);
    int isvec = nd == 2 && (d[0] == 1 || d[1] == 1);
    if (shape != NULL) {
        size_t r = mxGetNumberOfElements(shape);
        if (r > ML_RANK_MAX) ml_fail("%s: a shape of at most %d extents", key, ML_RANK_MAX);
        double *s = ml_as_double(shape);
        for (size_t k = 0; k < r; k++) {
            if (!ml_whole(s[k], &f->shape[k]) || f->shape[k] < 0) ml_fail("%s: a shape is whole extents", key);
        }
        if ((uint64_t)ml_count_of(f->shape, r, key) != (uint64_t)numel) {
            ml_fail("%s: its shape does not hold its %llu elements", key, (unsigned long long)numel);
        }
        f->rank = (int64_t)r;
    } else {
        int64_t want = declared;
        if (want == MOJOLEARN_FUNCTION_RANK_1_OR_2) want = isvec ? 1 : 2;
        else if (want == MOJOLEARN_FUNCTION_RANK_2_OR_3) want = nd >= 3 ? 3 : 2;
        else if (want < 0 || want > ML_RANK_MAX) want = nd > 2 ? (int64_t)nd : (isvec ? 1 : 2);
        if (want == 0) {
            if (numel != 1) ml_fail("%s is one number", key);
            f->rank = 0;
        } else if (want == 1 && (isvec || numel == 0)) {
            f->rank = 1;
            f->shape[0] = (int64_t)numel;
        } else if (want == 1) {
            /* a matrix (or an N-D array) where the function takes a vector: handed with its own rank, so the core
             * refuses or reads it in its words, as Python's 2-D array would be (audit-matlab: it was flattened
             * column-major into a vector, an order no other language gives) */
            f->rank = (int64_t)nd;
            if (f->rank > ML_RANK_MAX) ml_fail("%s has more than %d dimensions", key, ML_RANK_MAX);
            for (int64_t k = 0; k < f->rank; k++) f->shape[k] = (int64_t)d[k];
        } else if (want == 2 && nd == 2) {
            f->rank = 2;
            f->shape[0] = (int64_t)d[0];
            f->shape[1] = (int64_t)d[1];
        } else {
            f->rank = want > (int64_t)nd ? want : (int64_t)nd;
            if (f->rank > ML_RANK_MAX) ml_fail("%s has more than %d dimensions", key, ML_RANK_MAX);
            for (int64_t k = 0; k < f->rank; k++) f->shape[k] = k < (int64_t)nd ? (int64_t)d[k] : 1;
        }
    }
    /* the dtype and the data */
    int64_t dt;
    const void *data = mxGetData(a);
    size_t elem;
    if (mxIsComplex(a)) {
        /* lane thin8-g2 (mrun-g2's MATLAB gap): in MATLAB's column-major order, DESCRIBED; the core converts once.
         * Lane adopt-r-matlab (B7): its two planes as MATLAB holds them (`ml_complex_planes`; deleted: the interleave
         * into scratch, `ml_complex_pairs`). */
        mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
        ml_complex_planes(st, a, key, (int)f->rank, f->shape);
        f->data = (const void *)st;
        f->dtype = MOJOLEARN_LAYOUT_STRIDED;
        return;
    }
    switch (mxGetClassID(a)) {
        case mxDOUBLE_CLASS: dt = MOJOLEARN_DTYPE_F64; break;
        case mxSINGLE_CLASS: dt = MOJOLEARN_DTYPE_F32; break;
        case mxINT32_CLASS: dt = MOJOLEARN_DTYPE_I32; break;
        case mxINT64_CLASS: dt = MOJOLEARN_DTYPE_I64; break;
        case mxUINT8_CLASS: dt = MOJOLEARN_DTYPE_U8; break;
        /* ABI 14 (lane adapters2, row 11): MATLAB's logical (one byte each) described as MOJOLEARN_DTYPE_BOOL */
        case mxLOGICAL_CLASS: dt = MOJOLEARN_DTYPE_BOOL; break;
        case mxINT8_CLASS: dt = MOJOLEARN_DTYPE_I8; break;
        case mxUINT32_CLASS: dt = MOJOLEARN_DTYPE_U32; break;
        /* adapters3 (design-choices W5): MATLAB's int16 / uint16 / uint64 as they are (ABI 14 dtypes), by pointer; the
         * core converts them and checks their range ONCE (THE ONE dtype table). (Deleted: the widening of int16 /
         * uint16 to float64 and the uint64 -> int64 narrowing with its per-element check.) */
        case mxINT16_CLASS: dt = MOJOLEARN_DTYPE_I16; break;
        case mxUINT16_CLASS: dt = MOJOLEARN_DTYPE_U16; break;
        case mxUINT64_CLASS: dt = MOJOLEARN_DTYPE_U64; break;
        default: data = ml_as_double(a); dt = MOJOLEARN_DTYPE_F64; break;
    }
    if (datetime) dt = MOJOLEARN_DTYPE_DATETIME_NS;
    elem = ml_elem(dt);
    if (numel == 0) data = &ml_no_rows;
    /* lane thin8-g2 (mrun-g2's MATLAB gap): an array AS MATLAB HOLDS IT, one column-major strided descriptor
     * (`ml_strided_col`); the core takes a dense one by pointer and converts any other once. (Deleted: the reorder copy
     * into row-major; lane last-g2, core11 py-thin R3: the dense pointer of rank 0 .. 2 beside the describer, a block
     * entry and a label set being admitted from their descriptor.) mxMalloc'd scratch of the command. */
    mojolearn_strided *st = (mojolearn_strided *)mxMalloc(sizeof *st);
    ml_strided_col(st, data, dt, (int)f->rank, f->shape, elem);
    if (c_order) ml_strided_c_order(st, elem);  /* lane w682b: a shaped C-order array (its strides only) */
    f->data = (const void *)st;
    f->dtype = MOJOLEARN_LAYOUT_STRIDED;
}

static void ml_rich_array(const mxArray *a, const char *key, const void **data, int64_t *rank, const int64_t **shape,
                          int64_t *dtype) {
    ml_farray f;
    ml_farray_of(a, -1, key, &f);
    *data = f.data;
    *rank = f.rank;
    *shape = f.shape;
    *dtype = f.dtype;
}

/* 'function_call', id, keys, values, types, array_keys, arrays, array_ranks -> [names (cell row), outputs (cell row),
 * notice_texts, notice_categories]: ONE CALL of function `id` with its named values and arrays (a list of arrays is its
 * key repeated, one per item, by Model.m). Every visible output in order: a scalar one number ([] when absent for these
 * values), an ARRAY of rank 0 .. 2 whose size the call gives allocated here as its MATLAB array and written by the core
 * in MATLAB's layout, every other one (data-sized, rank above 2, text, bytes, complex, estimators) kept in the RESULT
 * and read out after (ml_result_field). */
static void cmd_function_call(ML_ARGS) {
    (void)nlhs;
    ML_NEED(8);
    int64_t id = ml_i64(prhs[1], "function id");
    ml_named v;
    /* (lane thin9-g2, core10: the function's position values go unmarked: the core takes its position params from 1 by
     * the "__index_base__" Model.m sends; a BASE1 mark beside it shifted them twice) */
    ml_named_of(prhs[2], prhs[3], prhs[4], &v);
    const mxArray *akeys_in = prhs[5], *arrays = prhs[6], *ranks_in = prhs[7];
    /* (Deleted, lane w630a: the optional 9th argument, the outputs of one RESULT field per key, genfix4 G4-1, whose one
     * output was read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7) */
    /* (thin3-g2: the 10th argument, the followed outputs, is gone: mojolearn_function_output_dtypes below) */
    size_t given = mxIsCell(arrays) ? mxGetNumberOfElements(arrays) : 0;
    if ((given > 0 && (!mxIsCell(akeys_in) || mxGetNumberOfElements(akeys_in) != given)) ||
        (given > 0 && mxGetNumberOfElements(ranks_in) != given)) {
        ml_fail("mojolearn: the function's arrays are malformed");
    }
    /* thin4-g2 (D3): digest(value)'s arrays (v.tree_items, from its one TREE) follow the given ones, each an entry of
     * its items list at that list's declared rank */
    size_t na = given + v.n_tree_items;
    const char **akeys = (const char **)mxMalloc(sizeof(char *) * (na ? na : 1));
    const void **adata = (const void **)mxMalloc(sizeof(void *) * (na ? na : 1));
    int64_t *aranks = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    const int64_t **ashapes = (const int64_t **)mxMalloc(sizeof(int64_t *) * (na ? na : 1));
    int64_t *adtypes = (int64_t *)mxMalloc(sizeof(int64_t) * (na ? na : 1));
    double *declared = given > 0 ? ml_as_double(ranks_in) : NULL;
    for (size_t i = 0; i < na; i++) {
        const mxArray *a = i < given ? mxGetCell(arrays, (mwIndex)i) : v.tree_items[i - given];
        akeys[i] = i < given ? ml_text(mxGetCell(akeys_in, (mwIndex)i), "an array name") : v.tree_items_key;
        ml_farray f;
        ml_farray_of(a, i < given ? (int64_t)declared[i] : v.tree_items_rank, akeys[i], &f);
        adata[i] = f.data;
        aranks[i] = f.rank;
        ashapes[i] = f.shape;
        adtypes[i] = f.dtype;
    }
    /* the visible outputs: their kinds, names, dtypes and sizes for these values and shapes (*flags, the thread word,
     * is read and not needed: one interpreter thread, THREADS above) */
    int64_t n_params = 0, n_arrays = 0, n_out = 0, devices = 0, modes = 0, thread_flags = 0;
    ML_CHECK("function_describe", ml_function_describe(id, &n_params, &n_arrays, &n_out, &devices, &modes, &thread_flags));
    if (n_out < 0 || n_out > 4096) ml_fail("mojolearn: the function answered %lld outputs", (long long)n_out);
    size_t no = n_out > 0 ? (size_t)n_out : 1;
    int64_t *okind = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    char **oname = (char **)mxMalloc(sizeof(char *) * no);
    int64_t *sranks = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    int64_t *sshapes = (int64_t *)mxMalloc(sizeof(int64_t) * no * ML_RANK_MAX);
    int64_t *sdtypes = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    for (int64_t k = 0; k < n_out; k++) {
        int64_t dtype = 0, rank = 0, length = 0, rc = 0;
        ML_TEXT_READ(rc, oname[k], length, ML_NAME_FIRST,
                     ml_function_output(id, k, ML_TB, ML_TC, &length, &okind[k], &dtype, &rank));
        if (rc != 0) ml_raise_core("function_output", rc);
    }
    /* lane behind-c-b (E4, mojolearn_function_call_form): every output sized AND formed for these values and arrays in
     * one call (its dtype following an input array's where it does): MOJOLEARN_CALL_FORM_DST a dst to allocate, _RESULT
     * read from the RESULT, _NONE absent for these values, _SCALAR a number in `values`. (Deleted: the
     * mojolearn_function_outputs and mojolearn_function_output_dtypes calls, the kind / dtype -1 / rank -1 / unknown
     * extent dst rule, and the RESULT's "@present" read after the call.) */
    int64_t *sforms = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    /* lane w691 (ABI 17): the sizing call is given the block the call takes, its addresses included, so the core reads
     * a described array's element dtype itself (deleted: THE SIZING CALL'S DTYPE WORDS, this gateway's copy of the
     * words, `fdtypes`) */
    ML_CHECK("function_call_form", ml_function_call_form(id, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts,
                                                         v.tuples, v.handles, (int64_t)na, akeys, adata, aranks,
                                                         ashapes, adtypes, sranks, sshapes, sdtypes, sforms));
    mxArray *names = mxCreateCellMatrix(1, (mwSize)n_out);
    mxArray *outs = mxCreateCellMatrix(1, (mwSize)n_out);
    void **dsts = (void **)mxMalloc(sizeof(void *) * no);
    int64_t *dranks = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    const int64_t **dshapes = (const int64_t **)mxMalloc(sizeof(int64_t *) * no);
    int64_t *ddtypes = (int64_t *)mxMalloc(sizeof(int64_t) * no);
    for (int64_t k = 0; k < n_out; k++) {
        mxSetCell(names, (mwIndex)k, ml_cstr(oname[k]));
        dsts[k] = NULL;
        dranks[k] = 0;
        dshapes[k] = NULL;
        ddtypes[k] = 0;
        int64_t *s = &sshapes[ML_RANK_MAX * k];
        /* (a dst only where the core forms one and MATLAB writes it straight: rank <= 2 of a class `ml_direct` takes) */
        if (sforms[k] != MOJOLEARN_CALL_FORM_DST || sranks[k] > 2 || !ml_direct(sdtypes[k])) {
            continue;  /* kept in the RESULT, read out after the call */
        }
        mwSize dims[2];
        (void)ml_dims_of(sranks[k], s, dims);
        mxArray *obj = ml_numeric(2, dims, ml_class(sdtypes[k]), mxREAL);
        mxSetCell(outs, (mwIndex)k, obj);
        dsts[k] = mxGetData(obj);
        if (dsts[k] == NULL) dsts[k] = (void *)&ml_no_rows;  /* (an empty output: a given, empty dst) */
        dranks[k] = sranks[k];
        dshapes[k] = s;
        ddtypes[k] = (sdtypes[k] & 255) | (sranks[k] == 2 ? MOJOLEARN_LAYOUT_COLUMN_MAJOR : 0);
    }
    double *values = (double *)mxMalloc(sizeof(double) * no);
    int64_t result = 0;
    /* lane predict-cache: a function may fit or change the models it is given: the kept forms go stale (one command at a
       time, so marking them before the call is the same as after) */
    ml_state_may_change();
    ML_CHECK("function_call", ml_function_call(id, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                               v.handles, (int64_t)na, akeys, adata, aranks, ashapes, adtypes, n_out,
                                               (void *const *)dsts, dranks, dshapes, ddtypes, values, n_out, &result));
    g_held_result = result;  /* freed by any later error of this command (ml_release_held) */
    /* an output absent for these values is []: its scalar's NaN and its dst's bytes are not read. Absent BEFORE the call:
     * MOJOLEARN_CALL_FORM_NONE (lane behind-c-b, E4). Absent only AFTER it (a "none_when_result" scalar: CatBoost's
     * learning_rate when has_rate is 0; an "entry_omits" array: lfilter's zf without zi): the RESULT's uint8 "@present",
     * one byte per visible output, kept by the core only when one is absent (audit of lane behind-c-b: restored; a
     * SCALAR keeps its slot whether it exists or not). A RESULT without the field has every output. Lane fields-form:
     * the RESULT's form words and directory in ONE call (mojolearn_result_read), once per call that kept a RESULT;
     * "@present" is a form field of it, copied from its stored bytes (was a shape probe and a get, then form and
     * directory). */
    unsigned char *present = NULL;
    ml_dir d;
    memset(&d, 0, sizeof d);
    if (result != 0) {
        ml_result_dir(result, &d);
        int64_t pk = -1;
        for (int64_t i = d.count; i < d.listed; i++) {
            const char *field = ml_dir_name(&d, i);
            if (!strcmp(field, "@present")) pk = i;
            else if (!strncmp(field, "@given.", 7)) {
                const int64_t *w = d.words + ML_FW * i;
                for (int64_t k = 0; k < n_out; k++) {
                    if (!strcmp(oname[k], field + 7)) {
                        mxSetCell(outs, (mwIndex)k, ml_cstr((const char *)(intptr_t)w[12]));
                        break;
                    }
                }
            }
        }
        if (pk >= 0) {
            const int64_t *pw = d.words + ML_FW * pk;
            size_t pn = pw[11] > 0 ? (size_t)pw[11] : 0;
            if (pn > no) pn = no;
            present = (unsigned char *)mxMalloc(no > 0 ? no : 1);
            memset(present, 1, no > 0 ? no : 1);
            if (pn > 0 && pw[12] != 0) memcpy(present, (const void *)(intptr_t)pw[12], pn);
        }
    }
    int64_t scalar = 0;
    for (int64_t k = 0; k < n_out; k++) {
        if (sforms[k] == MOJOLEARN_CALL_FORM_NONE || (present != NULL && present[k] == 0)) {
            if (okind[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) scalar++;
            mxArray *unread = mxGetCell(outs, (mwIndex)k);  /* (an absent output's dst, never written: freed once) */
            if (unread != NULL) mxDestroyArray(unread);
            mxSetCell(outs, (mwIndex)k, mxCreateDoubleMatrix(0, 0, mxREAL));  /* absent for these values: [] */
            continue;
        }
        if (okind[k] == MOJOLEARN_OUTPUT_KIND_SCALAR) {
            double x = values[scalar++];
            const mxArray *given = mxGetCell(outs, (mwIndex)k);
            if (given != NULL && mxIsChar(given)) continue;  /* caller's model */
            /* thin6-g2 (thin6-core M3): a scalar flag output is answered as MOJOLEARN_DTYPE_BOOL, its value word 0 / 1:
             * MATLAB's logical by that dtype word (Model.m's "bool_outputs" map of the manifest's list is deleted) */
            if (sdtypes[k] == MOJOLEARN_DTYPE_BOOL) {
                mxSetCell(outs, (mwIndex)k, mxCreateLogicalScalar(x != 0.0));
                continue;
            }
            if (sdtypes[k] == MOJOLEARN_DTYPE_I64 && result != 0 &&
                (x >= 9007199254740992.0 || x <= -9007199254740992.0)) {
                /* lane matlab-mojo (the C runner's rule, audit fix-conv-ab): an int64 scalar past 2^53 (a state
                 * handle, (generation << 32) | slot, of a function's "handle_family" output) has no exact double:
                 * answered as the RESULT field's exact int64 word, which Model.m's function_forms adopts. A scalar a
                 * double holds exactly keeps its double. */
                int64_t w = 0, wrows = 0, wcols = 0, wdtype = 0;
                if (ml_result_get(result, oname[k], &w, 8, MOJOLEARN_DTYPE_I64, &wrows, &wcols, &wdtype) == 0) {
                    mxArray *e = mxCreateNumericMatrix(1, 1, mxINT64_CLASS, mxREAL);
                    *(int64_t *)mxGetData(e) = w;
                    mxSetCell(outs, (mwIndex)k, e);
                    continue;
                }
            }
            if (sdtypes[k] >= 0) mxSetCell(outs, (mwIndex)k, ml_scalar(x));
            continue;
        }
        /* (an ENTRY-TYPED output, "dtype": "entry" (accuracy_score's score, the confusion matrices), exists and is read
         * from the RESULT below; an absent one is NONE above: lane behind-c-b, E4, the sizing's "rank 0, dtype -1" test
         * of absence deleted) */
        if (dsts[k] != NULL || result == 0) continue;
        /* (lane adapters-thin K3: an output with no field of its own name, a nested output read from the 5th output
         * below or a sizes output the core left out, stays [] here; audit adopt-r-matlab: looked up in the directory,
         * no shape call) */
        int64_t at = ml_dir_at(&d, oname[k]);
        if (at < 0) continue;
        mxSetCell(outs, (mwIndex)k, ml_result_field_at(result, &d, at));
    }
    if (result != 0) {
        /* (wave 2, the reader rule of the Go, Rust, Lean and Mojo adapters' every_field) every public RESULT field no
         * output names, and no dotted part of a nested one, is one more output of its own name (lowbit.pack /
         * unpack's w and b beside 'weights', deeponet_backward's branch_weights_0: 'no output named w'). From the
         * directory read once per call. */
        int64_t n_extra = 0;
        int64_t *extra = (int64_t *)mxMalloc(sizeof(int64_t) * (d.count > 0 ? (size_t)d.count : 1));
        for (int64_t i = 0; i < d.count; i++) {  /* (the RESULT's public fields: a handful) */
            const char *name = ml_dir_name(&d, i);
            if (strchr(name, '.') != NULL) continue;
            int named = 0;
            for (int64_t q = 0; q < n_out && !named; q++) named = !strcmp(name, oname[q]);
            if (!named) extra[n_extra++] = i;
        }
        if (n_extra > 0) {
            mxArray *names2 = mxCreateCellMatrix(1, (mwSize)(n_out + n_extra));
            mxArray *outs2 = mxCreateCellMatrix(1, (mwSize)(n_out + n_extra));
            for (int64_t k = 0; k < n_out; k++) {  /* moved, not copied: the old cells are emptied before they go */
                mxSetCell(names2, (mwIndex)k, mxGetCell(names, (mwIndex)k));
                mxSetCell(outs2, (mwIndex)k, mxGetCell(outs, (mwIndex)k));
                mxSetCell(names, (mwIndex)k, NULL);
                mxSetCell(outs, (mwIndex)k, NULL);
            }
            mxDestroyArray(names);
            mxDestroyArray(outs);
            for (int64_t e = 0; e < n_extra; e++) {
                mxSetCell(names2, (mwIndex)(n_out + e), ml_cstr(ml_dir_name(&d, extra[e])));
                mxSetCell(outs2, (mwIndex)(n_out + e), ml_result_field_at(result, &d, extra[e]));
            }
            names = names2;
            outs = outs2;
        }
    }
    plhs[0] = names;
    plhs[1] = outs;
    if (result != 0) {
        /* ABI 15 (lane adapters-thin K3): the whole RESULT as Model.m `read_result` reads it (ml_formed), a 5th output
         * when asked: the nested outputs (a cut "<out>.<j>", a list "<out>.<i>") are read from it by name (the
         * directory read once per call: audit adopt-r-matlab) */
        if (nlhs > 4) {
            plhs[4] = ml_formed_dir(result, &d, 1);  /* (the dotted fields only: thin-g2 audit) */
        }
        ml_result_notices(result, &plhs[2], &plhs[3]);
        ml_result_release(result);
    } else {
        plhs[2] = mxCreateCellMatrix(1, 0);
        plhs[3] = mxCreateDoubleMatrix(1, 0, mxREAL);
        if (nlhs > 4) plhs[4] = mxCreateDoubleMatrix(0, 0, mxREAL);
    }
}

/* 'details' -> what the last refusal of the core on this thread is, a struct of its named values (`error`, the stable identifier,
 * `operation`, `argument`, `reason`, `supported`, `see`), [] for none: how Octave, whose errors carry no struct, reads it;
 * 'details', text, operation -> the same six of a warning's words ('' reads the operation from them). */
static void cmd_details(ML_ARGS) {
    (void)nlhs;
    ml_load();
    int64_t result = 0;
    if (nrhs >= 3) {
        const char *text = ml_text(prhs[1], "text"), *operation = ml_text(prhs[2], "operation");
        ML_CHECK("notice_details", ml_notice_details(text, operation[0] != '\0' ? operation : NULL, &result));
    } else {
        ML_CHECK("core_last_error_result", ml_core_last_error_result(&result));
    }
    mxArray *found = NULL;
    if (result != 0) {
        g_held_result = result;  /* (freed by the next command when an allocation below leaves the MEX) */
        ml_rread rr;
        ml_rread_of(result, &rr);
        found = ml_refusal_struct(&rr);
        ml_result_release(result);
    }
    plhs[0] = found != NULL ? found : mxCreateDoubleMatrix(0, 0, mxREAL);
}

/* 'version' -> the package version the library was generated with. */
static void cmd_version(ML_ARGS) {
    (void)nlhs; (void)nrhs; (void)prhs;
    ml_load();
    plhs[0] = ml_version_value();
}

/* 'verify_lane', test -> the lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in
 * the core's words), a double. Once per verify call that names a test. */
static void cmd_verify_lane(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    ml_load();
    int64_t lane = 0;
    ML_CHECK("verify_find", ml_verify_find(ml_text(prhs[1], "test"), &lane));
    plhs[0] = mxCreateDoubleScalar((double)lane);
}

/* 'verify', coverage, flags, lane -> names, values (ABI 12, lane CORE-VERIFY): THE CORE VERIFY. coverage false:
 * mojolearn_verify_run over lane `lane` (the generated verify.m's: the manifest's verify_all, or what 'verify_lane'
 * answered) with `flags` (0, or MOJOLEARN_VERIFY_FLAG_TAMPER); true: mojolearn_verify_coverage.
 * The RESULT's every field (ml_result_all: two cell rows), the result freed. +mojolearn/verify.m (generated from the
 * manifest) makes the table. The core compares and hashes; this reads. */
static void cmd_verify(ML_ARGS) {
    (void)nlhs;
    ML_NEED(4);
    ml_load();
    int coverage = mxIsLogicalScalarTrue(prhs[1]);
    int64_t flags = ml_i64(prhs[2], "flags");
    int64_t lane = ml_i64(prhs[3], "lane");
    int64_t result = 0;
    if (coverage) {
        ML_CHECK("verify_coverage", ml_verify_coverage(&result));
    } else {
        ML_CHECK("verify_run", ml_verify_run(lane, flags, &result));
    }
    g_held_result = result;  /* freed by an error path until ml_result_all releases it */
    mxArray *nt = NULL, *nc = NULL;
    ml_result_all(result, &plhs[0], &plhs[1], &nt, &nc, NULL);
    if (nt != NULL) mxDestroyArray(nt);  /* the verify's RESULT carries no warning the caller reads */
    if (nc != NULL) mxDestroyArray(nc);
}

/* 'loaded' -> true once the core library is loaded (a test of the load; makes no call). */
static void cmd_loaded(ML_ARGS) {
    (void)nlhs; (void)nrhs; (void)prhs;
    plhs[0] = mxCreateLogicalScalar(g_lib != NULL);
}

/* 'check_abi', abi_version: the load refusal test's probe: refused in the load's words unless `abi_version` is this
 * header's (tests/run_stub_forms.m feeds it a wrong one; the load compares the library's number the same way). */
static void cmd_check_abi(ML_ARGS) {
    (void)nlhs; (void)plhs;
    ML_NEED(2);
    int64_t abi = ml_i64(prhs[1], "abi_version");
    if (abi != MOJOLEARN_CORE_ABI_VERSION) {
        ml_fail("mojolearn: the library has C API version %lld but this MEX was built against version %d: rebuild it "
                "(build_mojolearn) against the header of the library it loads", (long long)abi,
                MOJOLEARN_CORE_ABI_VERSION);
    }
}

/* lane forms-c: one built table piece as MATLAB values (the runtime test reads the descriptor back: its words, the
 * NUMBERS / CODES strided dtype and extent, the CELLS tags, words, offsets and text, a CODES piece's category piece). */
static mxArray *ml_piece_struct(const mojolearn_column *p) {
    static const char *fields[] = {"kind", "feature", "rows", "flags", "count", "dtype", "extent", "tags", "words",
                                   "offsets", "text", "categories"};
    mxArray *s = mxCreateStructMatrix(1, 1, 12, fields);
    mxSetField(s, 0, "kind", ml_scalar((double)p->kind));
    mxSetField(s, 0, "feature", ml_scalar((double)p->feature));
    mxSetField(s, 0, "rows", ml_scalar((double)p->rows));
    mxSetField(s, 0, "flags", ml_scalar((double)p->flags));
    mxSetField(s, 0, "count", ml_scalar((double)p->count));
    double dtype = -1.0, extent = -1.0;
    if (p->kind == MOJOLEARN_COLUMN_NUMBERS || p->kind == MOJOLEARN_COLUMN_CODES) {
        const mojolearn_strided *st = (const mojolearn_strided *)p->data;
        dtype = (double)st->dtype;
        extent = (double)st->extent0;
    }
    mxSetField(s, 0, "dtype", ml_scalar(dtype));
    mxSetField(s, 0, "extent", ml_scalar(extent));
    if (p->kind == MOJOLEARN_COLUMN_CELLS) {
        mwSize n = (mwSize)p->rows;
        mxArray *tags = mxCreateNumericMatrix(n, 1, mxUINT8_CLASS, mxREAL);
        mxArray *words = mxCreateNumericMatrix(n, 1, mxINT64_CLASS, mxREAL);
        mxArray *offsets = mxCreateNumericMatrix(n + 1, 1, mxINT64_CLASS, mxREAL);
        mxArray *text = mxCreateNumericMatrix(1, (mwSize)p->offsets[n], mxUINT8_CLASS, mxREAL);
        if (n) memcpy(mxGetData(tags), p->data, (size_t)n);
        if (n) memcpy(mxGetData(words), p->aux, sizeof(int64_t) * (size_t)n);
        memcpy(mxGetData(offsets), p->offsets, sizeof(int64_t) * ((size_t)n + 1));
        if (p->offsets[n] > 0) memcpy(mxGetData(text), p->text, (size_t)p->offsets[n]);
        mxSetField(s, 0, "tags", tags);
        mxSetField(s, 0, "words", words);
        mxSetField(s, 0, "offsets", offsets);
        mxSetField(s, 0, "text", text);
    }
    if (p->kind == MOJOLEARN_COLUMN_CODES && p->count > 0) {
        mxSetField(s, 0, "categories", ml_piece_struct((const mojolearn_column *)p->aux));
    }
    return s;
}

/* 'table_describe', table struct -> struct {rows, cols, pieces (a cell row of ml_piece_struct)}: the table X this
 * gateway would pass, built and read back without a core call (tests/run_stub_forms.m t_table_x). */
static void cmd_table_describe(ML_ARGS) {
    (void)nlhs;
    ML_NEED(2);
    if (!mxIsStruct(prhs[1]) || mxGetField(prhs[1], 0, "mojolearn_table") == NULL) ml_fail("a table struct (table_in)");
    mojolearn_table tb;
    ml_table_of(prhs[1], &tb, "X");
    static const char *fields[] = {"rows", "cols", "pieces"};
    plhs[0] = mxCreateStructMatrix(1, 1, 3, fields);
    mxSetField(plhs[0], 0, "rows", ml_scalar((double)tb.rows));
    mxSetField(plhs[0], 0, "cols", ml_scalar((double)tb.cols));
    mxArray *pieces = mxCreateCellMatrix(1, (mwSize)tb.n_pieces);
    for (int64_t k = 0; k < tb.n_pieces; k++) mxSetCell(pieces, (mwIndex)k, ml_piece_struct(&tb.pieces[k]));
    mxSetField(plhs[0], 0, "pieces", pieces);
}

typedef void (*ml_command)(ML_ARGS);
typedef struct {
    const char *name;
    ml_command fn;
    int outputs;  /* the outputs the command always sets */
} ml_entry;

static const ml_entry ml_commands[] = {
    {"use", cmd_use, 0}, {"load", cmd_load, 0}, {"column", cmd_column, 1}, {"version", cmd_version, 1},
    {"loaded", cmd_loaded, 1}, {"check_abi", cmd_check_abi, 0}, {"new", cmd_new, 2}, {"new_block", cmd_new_block, 3},
    {"new_framework", cmd_new_framework, 3},
    {"free", cmd_free, 0}, {"describe", cmd_describe, 1}, {"method", cmd_method, 1},
    {"method_outputs", cmd_method_outputs, 3}, {"fit", cmd_fit, 1}, {"call", cmd_call, 1},
    /* (thin6-g2b: the room of each command is the most outputs it can set: call_named's 7th (the RESULT's form),
     * call_rich's 7th (the held arrays), function_call's 5th (the formed RESULT); the table said 6 / 6 / 4, so
     * mexFunction refused the call Model.m makes with that many outputs) */
    {"call_named", cmd_call_named, 7}, {"call_rich", cmd_call_rich, 7}, {"notices", cmd_notices, 2},
    {"refused_notices", cmd_refused_notices, 2}, {"details", cmd_details, 1},
    {"attribute", cmd_attribute, 1},
    {"set_attribute", cmd_set_attribute, 0},
    {"class", cmd_class, 1}, {"clone", cmd_clone, 2},
    {"present", cmd_present, 3}, {"get_params", cmd_get_params, 1}, {"closed", cmd_closed, 0},
    {"state_class", cmd_state_class, 1}, {"attribute_items", cmd_attribute_items, 1},
    {"index_base", cmd_index_base, 0},
    {"set_params", cmd_set_params, 0}, {"get_param", cmd_get_param, 2}, {"model_save", cmd_model_save, 1},
    {"model_load", cmd_model_load, 2}, {"model_format", cmd_model_format, 1},
    {"digest", cmd_digest, 1}, {"used", cmd_used, 1},
    {"state_save", cmd_state_save, 1}, {"state_load", cmd_state_load, 2},
    {"function_find", cmd_function_find, 1}, {"function_call", cmd_function_call, 5}, {"keys", cmd_keys, 2},
    {"sparse", cmd_sparse, 1},
    {"verify", cmd_verify, 3}, {"verify_lane", cmd_verify_lane, 1}, {"table_describe", cmd_table_describe, 1},
};

/* mojolearn_mex(command, ...): the command name, then its arguments (each command's comment above). Every command but
 * use / loaded / free / check_abi loads the library first when it is not loaded yet; +mojolearn/Model.m calls 'load'
 * once before its first construction (the check of the wrappers' schema hash). A command writes its outputs into a
 * local table of ML_OUT_MAX slots; the caller receives the first max(nlhs, 1) of them (MATLAB gives plhs room for
 * max(nlhs, 1) arrays only), and the others are destroyed. */
#define ML_OUT_MAX 8

/* Audit adopt-r-matlab: the MEX unloaded (clear mex, clear functions, MATLAB's exit) with a command's handles still held
 * (it left the MEX without returning and without this file's error path, and no command ran since): freed here, and the
 * pairs' malloc'd memory with them. Registered at every entry (mexAtExit keeps the last; the same function). */
static void ml_at_exit(void) {
    if (g_held_n > 0 || g_held_result != 0 || g_held_error != 0) ml_release_held();
    free(g_held);
    g_held = NULL;
    g_held_n = 0;
    g_held_cap = 0;
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    mexAtExit(ml_at_exit);
    /* this command holds nothing yet. Lane adopt-r-matlab: what the last command still held (it left the MEX without
     * returning and without this file's error path, which frees them: an allocation that failed, an interrupt) is
     * freed now; the pairs' memory is malloc'd and kept (ml_hold_state). Correct because no command re-enters this MEX
     * (the MATLAB functions it calls, mexCallMATLAB / ml_call_matlab: isscalar, char, keys, values, mojolearn.Error,
     * mojolearn.internal.ml_warn, never call mojolearn_mex) and a command that returns clears the record (below). */
    if (g_held_n > 0 || g_held_result != 0 || g_held_error != 0) ml_release_held();
    g_ml_given = 0;
    g_ml_bytes = 0;
    if (nrhs < 1 || !mxIsChar(prhs[0])) ml_fail("mojolearn_mex: the first argument is a command name");
    char cmd[32];
    if (mxGetString(prhs[0], cmd, sizeof cmd) != 0) ml_fail("mojolearn_mex: unknown command");
    for (size_t i = 0; i < sizeof ml_commands / sizeof ml_commands[0]; i++) {
        if (strcmp(cmd, ml_commands[i].name) != 0) continue;
        if (g_lib == NULL && ml_commands[i].fn != cmd_use && ml_commands[i].fn != cmd_loaded &&
            ml_commands[i].fn != cmd_free && ml_commands[i].fn != cmd_check_abi) {
            ml_load();
        }
        int room = ml_commands[i].outputs > 1 ? ml_commands[i].outputs : 1;
        if (nlhs > room) ml_fail("mojolearn_mex: %s gives %d output%s", cmd, room, room == 1 ? "" : "s");
        mxArray *out[ML_OUT_MAX];
        memset(out, 0, sizeof out);
        ml_commands[i].fn(nlhs, out, nrhs, prhs);
        int give = nlhs > 1 ? nlhs : 1;
        for (int k = 0; k < ML_OUT_MAX; k++) {
            if (k < give) {
                if (out[k] != NULL) plhs[k] = out[k];
            } else if (out[k] != NULL) {
                mxDestroyArray(out[k]);
            }
        }
        /* the outputs carry the held states now (+mojolearn/Model.m adopts them); a RESULT is freed by its command */
        g_held_n = 0;
        g_held_result = 0;
        return;
    }
    ml_fail("mojolearn_mex: unknown command '%s'", cmd);
}

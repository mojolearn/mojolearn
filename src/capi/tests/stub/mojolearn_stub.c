/* SPDX-License-Identifier: Apache-2.0
 *
 * mojolearn_stub.c -- THE STUB CORE LIBRARY OF THE LIGHT ADAPTER TIER (lane w18-stub, 2026-12-12).
 *
 * Andrew, 2026-12-12: "do we have super light tests on the adapters... not end to end just within the adapter down to c
 * level?" This file is a plain C library (no Mojo, no core, about a second with cc) built as libmojolearn_core in a
 * directory of its own and loaded by every adapter IN PLACE OF the core, through the library path each adapter already
 * reads (MOJOLEARN_LIB_DIR / MOJOLEARN_LIB_NAME; no second loader). It COMPUTES NOTHING: it answers canned values in
 * every FORM an adapter must pass and read, and it records what it was given, so a test checks both directions:
 *
 *   SENT     stub_last_call(buf, cap, &length) answers the last call's record as text (the text buffer protocol of
 *            capi/mojolearn_core.h); the function "stub.echo" answers the same record as its TEXT output "call", so an
 *            adapter whose language cannot reach a symbol outside the header (R, MATLAB, Lean) reads it the same way.
 *            One line per array ("array <key> dtype=<NAME> layout=<C|F|strided|sparse|table|device> rank=<r>
 *            shape=<e0>x<e1>... sum=<s> first=<v> row0=<v>,<v>,..."; a strided array adds "strides=", "unit=",
 *            "count=", "flags="; a TEXT array "texts=a|b|"), one per named value ("value <key> kind=<NAME>
 *            [flags=<bits>] ..." with its number, integer, text or count), the function's path first.
 *   READ     the functions below answer each RESULT and output form the header defines.
 *
 *   stub.echo     arrays a, b (optional, any rank and dtype); output "call" (TEXT rank 0, the record above)
 *   stub.dtypes   one RESULT field per dtype, two elements each: f32 f64 i32 i64 u8 f16 bf16 i8 i16 u16 u32 u64 bool
 *                 c64 c128, text (3 values, the last empty), datetime (seconds: unit word 7 | 1 << 8), timedelta (10 ms
 *                 ticks: unit word 8 | 10 << 8), none (MOJOLEARN_DTYPE_NONE rank 0)
 *   stub.ranks    r0 SCALAR (values slot) 1.5; r1 DST float64 [3] = 1, 2, 3; r2 DST float32 [2, 3] = rows (1 2 3),
 *                 (4 5 6); r3 RESULT float64 [2, 2, 2] = 0 .. 7 row-major; absent NONE (and "@present" 0 for it); zw
 *                 RESULT float64 zero-width [2, 0]
 *   stub.sparse   output m: the dotted CSR fields m.data (float64 [3]), m.indices (int64 [3]), m.indptr (int64 [3]),
 *                 m.shape (int64 [2] = 2, 3): the matrix ((1 0 2) (0 3 0))
 *   stub.nested   outputs a (a TUPLE of a float64 [2] = 1, 2 and the text "x") and b (a mapping: k int64 7, m float64
 *                 2.5), by dotted names and "@nesting"
 *   stub.state    output model: one NEW state of class StubEstimator as the core answers a function's new state (a
 *                 SCALAR int64 output, its handle the word in `values`; the manifest's handle_family names such outputs),
 *                 owned by the caller (free it once with mojolearn_member_free); stub_live_states() counts the live ones.
 *                 (A MOJOLEARN_DTYPE_ESTIMATOR field is a handle the caller GAVE, never a new state: header get_params.)
 *   stub.warn     output value SCALAR 1.0 and two warnings on the RESULT: "stub warning one" (UserWarning, category 1),
 *                 "stub warning two" (RuntimeWarning, category 2)
 *   stub.refuse   refused; its TEXT value `kind` is the class word ("ValueError", "TypeError", "KeyError", ...; "" a
 *                 text with no class word: kind "Error"); a BOOL / INT value `field` true adds the field line
 *                 "@stub_field: forty-two" (read back by mojolearn_core_last_error_result); `problems` true adds two
 *                 "@problem" lines ("alpha\t>\tmust be > 0", "beta\t\tis not a number": the RESULT's "problems" LIST of
 *                 (name, op, why) TUPLEs, the empty op MOJOLEARN_DTYPE_NONE). The class word, the field lines and the
 *                 problems follow the core's mojolearn_core_last_error_result rules (a capitalised identifier before
 *                 the message's first ": ", else "Error")
 *   stub.bytes    output items: a LIST of two byte strings (U8 rank-1 fields marked MOJOLEARN_FIELD_BYTES in word 14):
 *                 "a\0b" (an embedded NUL) and "" (zero length)
 *   stub.labels   outputs fixed (TEXT rank 1 "cat", "dog", word 14 MOJOLEARN_TEXT_FIXED: a fixed-width text array) and
 *                 objects (TEXT rank 1 "cat", "dog", word 14 -1: objects)
 *   stub.last     output call: the record of the last ESTIMATOR call (mojolearn_member_call_named; TEXT rank 0; this
 *                 call's own record is not kept; of the function calls only a schema function's replaces it), so a language without
 *                 stub_last_call reads what an estimator's fit sent (lane w39-owners)
 *   stub.form     output call: the record of the last SIZING call (mojolearn_function_call_form: "form <path>", then
 *                 per array "array <key> rank=<r> shape=<..> dtype=<low byte of its word>[ strided=1]"; its own sizing
 *                 call is not kept), so a test checks that each array's real rank, shape and element dtype reached it
 *   stub.big_state output model: one NEW state of class KMeans whose handle is above 2^54: its exact int64 word in the
 *                 RESULT field "model", its double (another handle, never live) in `values`
 *   stub.counts   outputs live and double_frees (SCALAR): the live states and the frees of a handle that was not live
 *   SCHEMA FUNCTIONS  the typed entries the forms test calls, one per distinct signature shape (plan.py forms_cases,
 *                 written by tools/ops/gen_capi_stub.py --manifest into the generated companion file): answered by their
 *                 real path and array names, their outputs canned (a scalar 1.0; any other kept in the RESULT as
 *                 1, 2, ... at rank 1 or 2); the call's record is kept for stub.last as well
 *   MODEL FILES   mojolearn_model_save / _state_save write "MLSTUB1" NUL + the class name; mojolearn_model_load /
 *                 _load_as / mojolearn_state_load make a state of that class and record "load <entry> bytes=<n>
 *                 sum=<s> class=<c> expected=<e>" (stub_last_call and stub.last): a model loaded from a path and from
 *                 bytes reach the core as the same bytes
 *   RECORD FORMS  a FLOAT / BOOL value adds "bits=<16 hex digits>" (a NaN's payload, -0.0); a DICT value and a TREE
 *                 whose root is a dict add "map=<key>=<value>;..." (each "n:<number>" or "t:<text>"), a TREE
 *                 "nodes=" (one item per node); a fit's y marked MOJOLEARN_LAYOUT_Y_MATRIX is recorded rank 2 (n x 1);
 *                 mojolearn_member_free of a handle that is not live is counted (stub_double_frees)
 *   FIT          (lane w39-owners) every class's method "fit" is a plain fit taking X, y and sample weights
 *                (mojolearn_estimator_method / _method_output); mojolearn_member_call_named records "member op=<op>",
 *                then X, y and sample_weight as arrays (a plain vector of weights_len, or a described array with its
 *                shape) and the keywords, and fits nothing; a fit whose X holds a NaN (or R's NA lent with
 *                MOJOLEARN_STRIDED_INT_NA) is refused after the record, "ValueError: Input X contains NaN or infinity"
 *   STATES       mojolearn_estimator_new_named / _new_with_handles of ANY class name make a stub state holding the
 *                values given (a TEXT value "refuse" refuses the construction: no state made); set_params with a TEXT
 *                value "refuse" is refused as ValueError and LEAVES THE STATE AS IT WAS; get_param, get_params
 *                (_read), param_names, class, clone, capabilities (mask 0), used (CPU, identical), held and free answer
 *                from the record.
 *
 * Every other function of the header is EXPORTED with its exact signature by the generated companion file
 * (tools/ops/gen_capi_stub.py writes it from src/capi/mojolearn_core.h at build time, so a new C function can never be
 * missing from the stub) and answers a refusal (return 1) whose words name it: "NotImplementedError: mojolearn stub
 * library: <function> is not answered by the stub". An adapter that resolves every method at load (Python, Julia) keeps
 * those refusals as the method's and loads. The ABI and schema handshake answer the header's own
 * MOJOLEARN_CORE_ABI_VERSION and MOJOLEARN_SCHEMA_HASH, the values every generated adapter compares at load.
 *
 * WHAT THE STUB CANNOT CATCH: anything the core computes or decides (an estimator's numbers, a refusal's words and
 * order, dtype admission, the routes, the verify, thread and lock behaviour of the real tables, GPU columns). Those are
 * verify's, and the conformance cases' (src/capi/tests/conformance.cases) replayed over the real library by the C
 * program (src/capi/tests/capi_smoke.c, function_smoke.c) and the Mojo adapter; the adapters' own end-to-end replays
 * are deleted: this stub's forms test is each adapter's test.
 *
 * Threads: the tables below take one mutex; the refusal text is per thread (as the core keeps it). Lifetimes: a RESULT's
 * bytes live until mojolearn_result_free (the addresses mojolearn_result_read hands out stay valid until then).
 * Built by tools/ops/adapter_forms.sh: cc -shared -fPIC -std=c11 -I src/capi mojolearn_stub.c <generated>.c.
 */
#define _POSIX_C_SOURCE 200809L
#include "mojolearn_core.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- small text builder ------------------------------------------------------------------------------------------ */

typedef struct {
    char *p;
    size_t n, cap;
} sbuf;

static void sb_reserve(sbuf *b, size_t more) {
    if (b->n + more + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + more + 1) cap *= 2;
    char *p = (char *)realloc(b->p, cap);
    if (p == NULL) abort();
    b->p = p;
    b->cap = cap;
}

static void sb_raw(sbuf *b, const char *s, size_t n) {
    sb_reserve(b, n);
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void sb_add(sbuf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list aq;
    va_copy(aq, ap);
    int need = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (need < 0) need = 0;
    sb_reserve(b, (size_t)need);
    vsnprintf(b->p + b->n, (size_t)need + 1, fmt, ap);
    b->n += (size_t)need;
    va_end(ap);
}

/* a text value as the record shows it: printable ASCII as is, any other byte \xNN */
static void sb_text(sbuf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 0x20 && c < 0x7f && c != '\\' && c != '|') {
            sb_raw(b, (const char *)&c, 1);
        } else {
            sb_add(b, "\\x%02x", c);
        }
    }
}

/* ---- the refusal, per thread ------------------------------------------------------------------------------------ */

static _Thread_local char *t_err = NULL;
static _Thread_local size_t t_err_len = 0;

static int64_t stub_fail(int64_t rc, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list aq;
    va_copy(aq, ap);
    int need = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (need < 0) need = 0;
    char *text = (char *)malloc((size_t)need + 1);
    if (text == NULL) abort();
    vsnprintf(text, (size_t)need + 1, fmt, ap);
    va_end(ap);
    free(t_err);
    t_err = text;
    t_err_len = (size_t)need;
    return rc;
}

/* The answer of every header function the stub does not implement (the generated companion file calls it). */
int64_t mojolearn_stub_unanswered(const char *name) {
    return stub_fail(1, "NotImplementedError: mojolearn stub library: %s is not answered by the stub (the light adapter "
                        "tier answers the forms only: src/capi/tests/stub/mojolearn_stub.c)", name);
}

/* THE TEXT BUFFER PROTOCOL: *length first; buf NULL asks the length; a short buffer refused, nothing written. */
static int64_t text_out(const char *what, const char *s, size_t n, char *buf, int64_t cap, int64_t *length) {
    if (length != NULL) *length = (int64_t)n;
    if (buf == NULL) return 0;
    if (cap < (int64_t)n + 1) {
        return stub_fail(2, "ValueError: mojolearn core C API: %s: the buffer holds %lld bytes, the text needs %lld with "
                            "its NUL", what, (long long)cap, (long long)n + 1);
    }
    memcpy(buf, s, n);
    buf[n] = 0;
    return 0;
}

/* ---- dtypes ------------------------------------------------------------------------------------------------------ */

static const char *dtype_name(int64_t d) {
    switch (d) {
    case MOJOLEARN_DTYPE_F32: return "F32";
    case MOJOLEARN_DTYPE_F64: return "F64";
    case MOJOLEARN_DTYPE_I32: return "I32";
    case MOJOLEARN_DTYPE_I64: return "I64";
    case MOJOLEARN_DTYPE_U8: return "U8";
    case MOJOLEARN_DTYPE_TEXT: return "TEXT";
    case MOJOLEARN_DTYPE_F16: return "F16";
    case MOJOLEARN_DTYPE_BF16: return "BF16";
    case MOJOLEARN_DTYPE_U32: return "U32";
    case MOJOLEARN_DTYPE_I8: return "I8";
    case MOJOLEARN_DTYPE_C64: return "C64";
    case MOJOLEARN_DTYPE_C128: return "C128";
    case MOJOLEARN_DTYPE_ESTIMATOR: return "ESTIMATOR";
    case MOJOLEARN_DTYPE_NONE: return "NONE";
    case MOJOLEARN_DTYPE_DATETIME_NS: return "DATETIME_NS";
    case MOJOLEARN_DTYPE_BOOL: return "BOOL";
    case MOJOLEARN_DTYPE_I16: return "I16";
    case MOJOLEARN_DTYPE_U16: return "U16";
    case MOJOLEARN_DTYPE_U64: return "U64";
    case MOJOLEARN_DTYPE_DATETIME: return "DATETIME";
    case MOJOLEARN_DTYPE_DATETIME_F64: return "DATETIME_F64";
    case MOJOLEARN_DTYPE_BOOL32: return "BOOL32";
    case MOJOLEARN_DTYPE_TIMEDELTA: return "TIMEDELTA";
    default: return "UNKNOWN";
    }
}

/* the bytes of one element (the core's dtype table; TEXT counts bytes) */
static int64_t elem_bytes(int64_t d) {
    switch (d) {
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_TEXT: case MOJOLEARN_DTYPE_I8: case MOJOLEARN_DTYPE_BOOL: return 1;
    case MOJOLEARN_DTYPE_F16: case MOJOLEARN_DTYPE_BF16: case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16: return 2;
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_U32: case MOJOLEARN_DTYPE_BOOL32: return 4;
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_C64: case MOJOLEARN_DTYPE_DATETIME_NS:
    case MOJOLEARN_DTYPE_U64: case MOJOLEARN_DTYPE_DATETIME: case MOJOLEARN_DTYPE_DATETIME_F64:
    case MOJOLEARN_DTYPE_TIMEDELTA: return 8;
    case MOJOLEARN_DTYPE_C128: return 16;
    default: return 0; /* ESTIMATOR, NONE: no element bytes (the core's result_item_bytes) */
    }
}

static float half_to_float(uint16_t h) {
    int s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = ldexpf((float)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexpf((float)(m + 1024), e - 25);
    return s ? -v : v;
}

static float bf16_to_float(uint16_t h) {
    uint32_t w = (uint32_t)h << 16;
    float v;
    memcpy(&v, &w, 4);
    return v;
}

/* one element as a double (the real part of a complex one); integers exact below 2^53 */
static double elem_value(const unsigned char *p, int64_t d) {
    switch (d) {
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { float v; memcpy(&v, p, 4); return v; }
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: case MOJOLEARN_DTYPE_DATETIME_F64: {
        double v; memcpy(&v, p, 8); return v; }
    case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { int32_t v; memcpy(&v, p, 4); return v; }
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME:
    case MOJOLEARN_DTYPE_TIMEDELTA: case MOJOLEARN_DTYPE_ESTIMATOR: { int64_t v; memcpy(&v, p, 8); return (double)v; }
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: return p[0];
    case MOJOLEARN_DTYPE_I8: return (int8_t)p[0];
    case MOJOLEARN_DTYPE_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case MOJOLEARN_DTYPE_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
    case MOJOLEARN_DTYPE_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case MOJOLEARN_DTYPE_U64: { uint64_t v; memcpy(&v, p, 8); return (double)v; }
    case MOJOLEARN_DTYPE_F16: { uint16_t v; memcpy(&v, p, 2); return half_to_float(v); }
    case MOJOLEARN_DTYPE_BF16: { uint16_t v; memcpy(&v, p, 2); return bf16_to_float(v); }
    default: return NAN;
    }
}

static int is_int_dtype(int64_t d) {
    switch (d) {
    case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_I8:
    case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16: case MOJOLEARN_DTYPE_U32: case MOJOLEARN_DTYPE_U64:
    case MOJOLEARN_DTYPE_BOOL: case MOJOLEARN_DTYPE_BOOL32: case MOJOLEARN_DTYPE_DATETIME_NS:
    case MOJOLEARN_DTYPE_DATETIME: case MOJOLEARN_DTYPE_TIMEDELTA: case MOJOLEARN_DTYPE_ESTIMATOR: return 1;
    default: return 0;
    }
}

static int64_t elem_int(const unsigned char *p, int64_t d) {
    switch (d) {
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME:
    case MOJOLEARN_DTYPE_TIMEDELTA: case MOJOLEARN_DTYPE_ESTIMATOR: { int64_t v; memcpy(&v, p, 8); return v; }
    case MOJOLEARN_DTYPE_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t)v; }
    default: return (int64_t)elem_value(p, d);
    }
}

/* writes one element of dtype `d` at `p` from a value (an exact integer when `isint`) */
static int put_elem(unsigned char *p, int64_t d, double v, int64_t iv, int isint) {
    double x = isint ? (double)iv : v;
    int64_t k = isint ? iv : (int64_t)v;
    switch (d) {
    case MOJOLEARN_DTYPE_F32: { float f = (float)x; memcpy(p, &f, 4); return 1; }
    case MOJOLEARN_DTYPE_F64: memcpy(p, &x, 8); return 1;
    case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { int32_t w = (int32_t)k; memcpy(p, &w, 4); return 1; }
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: { memcpy(p, &k, 8); return 1; }
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: p[0] = (unsigned char)k; return 1;
    case MOJOLEARN_DTYPE_I8: p[0] = (unsigned char)(int8_t)k; return 1;
    case MOJOLEARN_DTYPE_I16: { int16_t w = (int16_t)k; memcpy(p, &w, 2); return 1; }
    case MOJOLEARN_DTYPE_U16: { uint16_t w = (uint16_t)k; memcpy(p, &w, 2); return 1; }
    case MOJOLEARN_DTYPE_U32: { uint32_t w = (uint32_t)k; memcpy(p, &w, 4); return 1; }
    case MOJOLEARN_DTYPE_U64: { uint64_t w = (uint64_t)k; memcpy(p, &w, 8); return 1; }
    default: return 0;
    }
}

/* ---- the record of the last call (stub_last_call) ----------------------------------------------------------------- */

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static char *g_last = NULL;
static size_t g_last_len = 0;
/* (lane w39-owners) the record of the last ESTIMATOR call (mojolearn_member_call_named), answered by stub.last */
static char *g_member = NULL;
static size_t g_member_len = 0;
/* the record of the last SIZING call (mojolearn_function_call_form: each array's key, rank, shape and dtype word as the
 * call received them), answered by stub.form; stub.form's own sizing call does not replace it */
static char *g_form = NULL;
static size_t g_form_len = 0;
/* the record of the last construction from another framework's description (mojolearn_estimator_new_framework), read
 * through stub.made: a later fit replaces stub.last, never this */
static char *g_made = NULL;
static size_t g_made_len = 0;
/* the frees of a handle that was not live (mojolearn_member_free) */
static int64_t g_double_frees = 0;

static void keep_text(char **slot, size_t *slot_len, const sbuf *rec) {
    pthread_mutex_lock(&g_lock);
    free(*slot);
    *slot = (char *)malloc(rec->n + 1);
    if (*slot == NULL) abort();
    memcpy(*slot, rec->p ? rec->p : "", rec->n);
    (*slot)[rec->n] = 0;
    *slot_len = rec->n;
    pthread_mutex_unlock(&g_lock);
}

static void keep_last(sbuf *rec) {
    pthread_mutex_lock(&g_lock);
    free(g_last);
    g_last = (char *)malloc(rec->n + 1);
    if (g_last == NULL) abort();
    memcpy(g_last, rec->p ? rec->p : "", rec->n);
    g_last[rec->n] = 0;
    g_last_len = rec->n;
    pthread_mutex_unlock(&g_lock);
}

/* The record of the last call the stub took (the text buffer protocol); "" before any. Not a header function: the
 * light tests reach it by name (Python's ctypes, Julia's ccall, cgo, Rust / C++ extern), or read stub.echo's output. */
int64_t stub_last_call(char *buf, int64_t cap, int64_t *length) {
    pthread_mutex_lock(&g_lock);
    size_t n = g_last_len;
    char *copy = (char *)malloc(n + 1);
    if (copy == NULL) abort();
    memcpy(copy, g_last ? g_last : "", n);
    copy[n] = 0;
    pthread_mutex_unlock(&g_lock);
    int64_t rc = text_out("stub_last_call", copy, n, buf, cap, length);
    free(copy);
    return rc;
}

/* the element's byte offset in an array of `rank` extents laid out C (row-major) or F (column-major, rank 2 only) */
static int64_t dense_offset(const int64_t *coord, const int64_t *ext, int64_t rank, int column_major, int64_t item) {
    int64_t off = 0;
    if (column_major && rank == 2) {
        off = coord[1] * ext[0] + coord[0];
    } else {
        for (int64_t a = 0; a < rank; ++a) off = off * ext[a] + coord[a];
    }
    return off * item;
}

/* the summary of one array's elements: sum, the first element and the first logical row (rank 2: its columns) */
static void summarize(sbuf *rec, const unsigned char *data, int64_t dtype, int64_t rank, const int64_t *ext,
                      const int64_t *byte_strides, int column_major) {
    int64_t item = elem_bytes(dtype);
    if (data == NULL || item == 0 || dtype == MOJOLEARN_DTYPE_TEXT) return;
    int64_t count = 1;
    for (int64_t a = 0; a < rank; ++a) count *= ext[a];
    double sum = 0.0;
    int64_t coord[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t rem = i;
        for (int64_t a = rank - 1; a >= 0; --a) {
            coord[a] = rem % ext[a];
            rem /= ext[a];
        }
        int64_t off = 0;
        if (byte_strides != NULL) {
            for (int64_t a = 0; a < rank; ++a) off += coord[a] * byte_strides[a];
        } else {
            off = dense_offset(coord, ext, rank, column_major, item);
        }
        sum += elem_value(data + off, dtype);
    }
    sb_add(rec, " sum=%.17g", sum);
    if (count > 0) {
        sb_add(rec, " first=%.17g", elem_value(data, dtype));
    }
    if (rank == 2 && count > 0) {
        sb_add(rec, " row0=");
        for (int64_t j = 0; j < ext[1]; ++j) {
            int64_t c[2] = {0, j};
            int64_t off = byte_strides != NULL ? j * byte_strides[1] : dense_offset(c, ext, 2, column_major, item);
            sb_add(rec, "%s%.17g", j ? "," : "", elem_value(data + off, dtype));
        }
    }
}

/* Whether X holds a missing value as the core reads it: a NaN of a float X (dense or strided), or R's NA_integer_
 * or a logical NA (INT32_MIN) of an int32 / bool32 X lent with MOJOLEARN_STRIDED_INT_NA. A table, sparse or device X is
 * not scanned. */
static int x_missing(const void *x, int64_t rows, int64_t cols, int64_t x_dtype) {
    if (x == NULL) return 0;
    const unsigned char *data;
    int64_t dtype, rank, ext[8] = {0}, st[8] = {0}, int_na = 0;
    const int64_t *byte_strides = NULL;
    int column_major = 0;
    if (x_dtype & MOJOLEARN_LAYOUT_STRIDED) {
        const mojolearn_strided *s = (const mojolearn_strided *)x;
        if (s->flags & (MOJOLEARN_STRIDED_IMAG_PLANE | MOJOLEARN_STRIDED_SWAP)) return 0;
        data = (const unsigned char *)s->data;
        dtype = s->dtype;
        rank = s->rank < 0 ? 0 : (s->rank > 8 ? 8 : s->rank);
        int64_t e[8] = {s->extent0, s->extent1, s->extent2, s->extent3, s->extent4, s->extent5, s->extent6, s->extent7};
        int64_t t[8] = {s->stride0, s->stride1, s->stride2, s->stride3, s->stride4, s->stride5, s->stride6, s->stride7};
        memcpy(ext, e, sizeof ext);
        memcpy(st, t, sizeof st);
        byte_strides = st;
        int_na = (s->flags & MOJOLEARN_STRIDED_INT_NA) != 0;
    } else if (x_dtype & (MOJOLEARN_LAYOUT_SPARSE | MOJOLEARN_X_TABLE | MOJOLEARN_LAYOUT_DEVICE)) {
        return 0;
    } else {
        data = (const unsigned char *)x;
        dtype = x_dtype & 255;
        rank = 2;
        ext[0] = rows;
        ext[1] = cols;
        column_major = (x_dtype & MOJOLEARN_LAYOUT_COLUMN_MAJOR) != 0;
    }
    int is_float = dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_F64;
    int is_na_int = int_na && (dtype == MOJOLEARN_DTYPE_I32 || dtype == MOJOLEARN_DTYPE_BOOL32);
    int64_t item = elem_bytes(dtype);
    if (data == NULL || item == 0 || !(is_float || is_na_int)) return 0;
    int64_t count = 1;
    for (int64_t a = 0; a < rank; ++a) count *= ext[a];
    int64_t coord[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t rem = i;
        for (int64_t a = rank - 1; a >= 0; --a) {
            coord[a] = rem % ext[a];
            rem /= ext[a];
        }
        int64_t off = 0;
        if (byte_strides != NULL) {
            for (int64_t a = 0; a < rank; ++a) off += coord[a] * byte_strides[a];
        } else {
            off = dense_offset(coord, ext, rank, column_major, item);
        }
        if (is_na_int) {
            int32_t v;
            memcpy(&v, data + off, 4);
            if (v == INT32_MIN) return 1;
        } else if (isnan(elem_value(data + off, dtype))) {
            return 1;
        }
    }
    return 0;
}

static void describe_texts(sbuf *rec, const char *data, int64_t count) {
    sb_add(rec, " texts=");
    const char *p = data;
    for (int64_t i = 0; i < count && p != NULL; ++i) {
        size_t n = strlen(p);
        if (i) sb_raw(rec, "|", 1);
        sb_text(rec, p, n);
        p += n + 1;
    }
}

static void describe_shape(sbuf *rec, int64_t rank, const int64_t *ext) {
    sb_add(rec, " rank=%lld shape=", (long long)rank);
    for (int64_t a = 0; a < rank; ++a) sb_add(rec, "%s%lld", a ? "x" : "", (long long)ext[a]);
}

/* One array of a call as the record shows it (its dtype word read as the header defines it). */
static void describe_array(sbuf *rec, const char *key, const void *data, int64_t rank, const int64_t *shape,
                           int64_t dtype_word) {
    sb_add(rec, "array %s", key ? key : "");
    if (data == NULL && rank == 0) {
        sb_add(rec, " none\n");
        return;
    }
    if (dtype_word & MOJOLEARN_LAYOUT_STRIDED) {
        const mojolearn_strided *s = (const mojolearn_strided *)data;
        int64_t ext[8] = {s->extent0, s->extent1, s->extent2, s->extent3, s->extent4, s->extent5, s->extent6,
                          s->extent7};
        int64_t st[8] = {s->stride0, s->stride1, s->stride2, s->stride3, s->stride4, s->stride5, s->stride6,
                         s->stride7};
        int64_t r = s->rank < 0 ? 0 : (s->rank > 8 ? 8 : s->rank);
        sb_add(rec, " dtype=%s layout=strided", dtype_name(s->dtype));
        describe_shape(rec, r, ext);
        sb_add(rec, " strides=");
        for (int64_t a = 0; a < r; ++a) sb_add(rec, "%s%lld", a ? "," : "", (long long)st[a]);
        sb_add(rec, " unit=%lld count=%lld flags=%lld", (long long)s->unit, (long long)s->count, (long long)s->flags);
        if (s->flags & MOJOLEARN_STRIDED_IMAG_PLANE) {
            /* split complex (MATLAB / Octave): `data` the real plane at the strides of ONE part, `count` the imaginary
             * plane's address (0: every imaginary part 0); the summary is the real plane's (lane w20-forms: the first
             * run read it as interleaved and printed no sum) */
            sb_add(rec, " imag=%s", s->count != 0 ? "plane" : "zero");
            summarize(rec, (const unsigned char *)s->data,
                      s->dtype == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64, r, ext, st, 0);
        } else if (!(s->flags & MOJOLEARN_STRIDED_SWAP)) {
            summarize(rec, (const unsigned char *)s->data, s->dtype, r, ext, st, 0);
        }
        sb_add(rec, "\n");
        return;
    }
    if (dtype_word & MOJOLEARN_LAYOUT_SPARSE) {
        const mojolearn_sparse *m = (const mojolearn_sparse *)data;
        const char *fmt = m->layout == MOJOLEARN_SPARSE_CSR ? "csr" : m->layout == MOJOLEARN_SPARSE_CSC ? "csc" : "coo";
        sb_add(rec, " layout=sparse format=%s rows=%lld cols=%lld nnz=%lld data=%s index=%s pointer=%s flags=%lld", fmt,
               (long long)m->rows, (long long)m->cols, (long long)m->nnz,
               m->data ? dtype_name(m->data_dtype) : "PATTERN", dtype_name(m->index_dtype),
               dtype_name(m->pointer_dtype), (long long)m->flags);
        /* MOJOLEARN_SPARSE_COUNTED: the three counts after the twelve words, as the adapter gave them (the core, not
         * the adapter, refuses counts that disagree with the shape and nnz) */
        const int64_t *counts = (const int64_t *)(m + 1);
        if (m->flags & MOJOLEARN_SPARSE_COUNTED)
            sb_add(rec, " counts=%lld,%lld,%lld", (long long)counts[0], (long long)counts[1], (long long)counts[2]);
        if (m->data != NULL && !(m->flags & MOJOLEARN_SPARSE_STRIDED_PARTS)) {
            int64_t n = m->nnz;
            if ((m->flags & MOJOLEARN_SPARSE_COUNTED) && counts[2] < n) n = counts[2]; /* never past the lent data */
            summarize(rec, (const unsigned char *)m->data, m->data_dtype, 1, &n, NULL, 0);
        }
        sb_add(rec, "\n");
        return;
    }
    if (dtype_word & MOJOLEARN_X_TABLE) {
        sb_add(rec, " layout=table");
        describe_shape(rec, rank, shape);
        sb_add(rec, "\n");
        return;
    }
    if (dtype_word & MOJOLEARN_LAYOUT_DEVICE) {
        sb_add(rec, " layout=device dtype=%s\n", dtype_name(dtype_word & 255));
        return;
    }
    int column_major = (dtype_word & MOJOLEARN_LAYOUT_COLUMN_MAJOR) != 0;
    int64_t dtype = dtype_word & 255;
    int64_t r = rank < 0 ? 0 : (rank > 8 ? 8 : rank);
    sb_add(rec, " dtype=%s layout=%s", dtype_name(dtype), column_major ? "F" : "C");
    describe_shape(rec, r, shape);
    if (dtype_word & MOJOLEARN_ARRAY_INOUT) sb_add(rec, " inout=1");
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        describe_texts(rec, (const char *)data, r >= 1 ? shape[0] : 1);
    } else {
        summarize(rec, (const unsigned char *)data, dtype, r, shape, NULL, column_major);
    }
    sb_add(rec, "\n");
}

static const char *kind_name(int64_t k) {
    switch (k) {
    case MOJOLEARN_VALUE_INT: return "INT";
    case MOJOLEARN_VALUE_FLOAT: return "FLOAT";
    case MOJOLEARN_VALUE_BOOL: return "BOOL";
    case MOJOLEARN_VALUE_TEXT: return "TEXT";
    case MOJOLEARN_VALUE_NONE: return "NONE";
    case MOJOLEARN_VALUE_NUMBERS: return "NUMBERS";
    case MOJOLEARN_VALUE_ARRAY: return "ARRAY";
    case MOJOLEARN_VALUE_DICT: return "DICT";
    case MOJOLEARN_VALUE_ESTIMATOR: return "ESTIMATOR";
    case MOJOLEARN_VALUE_ESTIMATOR_LIST: return "ESTIMATOR_LIST";
    case MOJOLEARN_VALUE_TENSORS: return "TENSORS";
    case MOJOLEARN_VALUE_INTEGERS: return "INTEGERS";
    case MOJOLEARN_VALUE_TEXTS: return "TEXTS";
    case MOJOLEARN_VALUE_DATETIMES: return "DATETIMES";
    case MOJOLEARN_VALUE_CALLABLE: return "CALLABLE";
    case MOJOLEARN_VALUE_BYTES: return "BYTES";
    case MOJOLEARN_VALUE_TREE: return "TREE";
    case MOJOLEARN_VALUE_OBJECT: return "OBJECT";
    default: return "UNKNOWN";
    }
}

/* THE MAPPING OF A DICT OR A TREE'S DICT ROOT, one form for both encodings, so a test checks a dictionary's keys and
 * values whatever encoding its adapter chose: " map=" then "<key>=<value>;" per entry, each "n:<number>" (an INT, FLOAT
 * or BOOL; %.17g) or "t:<text>" (a TEXT), "?" for anything else. A dictionary of numeric keys is "n:" keys; one whose
 * values are all numbers has no "t:" value (a text-valued DICT names its values after "\x1e"). */
static void map_number(sbuf *rec, double v) { sb_add(rec, "n:%.17g", v); }

static void map_text(sbuf *rec, const char *s, size_t n) {
    sb_raw(rec, "t:", 2);
    sb_text(rec, s, n);
}

static void describe_dict_map(sbuf *rec, int64_t n, const char *text, const double *tuple) {
    sb_add(rec, " map=");
    if (n <= 0) return;
    if (text == NULL) {
        /* numeric keys: tuple holds the n keys then the n values */
        for (int64_t k = 0; k < n && tuple != NULL; ++k) {
            map_number(rec, tuple[k]);
            sb_raw(rec, "=", 1);
            map_number(rec, tuple[n + k]);
            sb_raw(rec, ";", 1);
        }
        return;
    }
    const char *values = strchr(text, '\x1e');
    const char *key = text;
    const char *val = values != NULL ? values + 1 : NULL;
    for (int64_t k = 0; k < n; ++k) {
        const char *key_end = key;
        while (*key_end && *key_end != '\x1f' && *key_end != '\x1e') ++key_end;
        map_text(rec, key, (size_t)(key_end - key));
        sb_raw(rec, "=", 1);
        const char *val_end = val;
        if (val != NULL) {
            while (*val_end && *val_end != '\x1f') ++val_end;
        }
        if (val != NULL && val_end > val) {
            map_text(rec, val, (size_t)(val_end - val));
        } else if (tuple != NULL) {
            map_number(rec, tuple[k]);
        } else {
            sb_raw(rec, "?", 1);
        }
        sb_raw(rec, ";", 1);
        key = *key_end == '\x1f' ? key_end + 1 : key_end;
        if (val != NULL) val = *val_end == '\x1f' ? val_end + 1 : val_end;
    }
}

/* A TREE value (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE: n nodes pre-order, 2 words each, n doubles, n texts back to
 * back): " nodes=" one item per node ("i<int>", "f<float>", "b<0|1>", "t<text>", "n" None, "e<handle>", "L<count>"
 * list, "T<count>" tuple, "D<count>" dict, "A<item>" array, "?<kind>"), and for a DICT root of leaves its " map=". */
static void describe_tree(sbuf *rec, int64_t n, const int64_t *w, const double *d, const char *t) {
    if (n <= 0 || w == NULL) return;
    if (n > 4096) n = 4096;
    size_t *off = (size_t *)calloc((size_t)n, sizeof(size_t));
    if (off == NULL) abort();
    size_t at = 0;
    for (int64_t j = 0; j < n; ++j) {
        off[j] = at;
        int64_t kind = w[2 * j] & 255;
        if (t == NULL) continue;
        if (kind == MOJOLEARN_VALUE_TEXT && w[2 * j + 1] > 0) {
            at += (size_t)(w[2 * j + 1] - 1) + 1;
        } else {
            at += strlen(t + at) + 1;
        }
    }
    sb_add(rec, " nodes=");
    for (int64_t j = 0; j < n; ++j) {
        int64_t kind = w[2 * j] & 255;
        int64_t count = w[2 * j] >> 8;
        if (j) sb_raw(rec, ",", 1);
        double v = d != NULL ? d[j] : 0.0;
        switch (kind) {
        case MOJOLEARN_VALUE_INT: sb_add(rec, "i%lld", (long long)w[2 * j + 1]); break;
        case MOJOLEARN_VALUE_FLOAT: sb_add(rec, "f%.17g", v); break;
        case MOJOLEARN_VALUE_BOOL: sb_add(rec, "b%d", v != 0.0); break;
        case MOJOLEARN_VALUE_TEXT:
            sb_raw(rec, "t", 1);
            if (t != NULL) {
                size_t len = w[2 * j + 1] > 0 ? (size_t)(w[2 * j + 1] - 1) : strlen(t + off[j]);
                sb_text(rec, t + off[j], len);
            }
            break;
        case MOJOLEARN_VALUE_NONE: sb_raw(rec, "n", 1); break;
        case MOJOLEARN_VALUE_ESTIMATOR: sb_add(rec, "e%lld", (long long)w[2 * j + 1]); break;
        case MOJOLEARN_TREE_LIST: sb_add(rec, "L%lld", (long long)count); break;
        case MOJOLEARN_TREE_TUPLE: sb_add(rec, "T%lld", (long long)count); break;
        case MOJOLEARN_TREE_DICT: sb_add(rec, "D%lld", (long long)count); break;
        case MOJOLEARN_TREE_ARRAY: sb_add(rec, "A%lld", (long long)w[2 * j + 1]); break;
        default: sb_add(rec, "?%lld", (long long)kind); break;
        }
    }
    if ((w[0] & 255) == MOJOLEARN_TREE_DICT) {
        int64_t entries = w[0] >> 8;
        sb_add(rec, " map=");
        for (int64_t e = 0; e < entries && 2 + 2 * e < n + 1; ++e) {
            int64_t parts[2] = {1 + 2 * e, 2 + 2 * e};
            for (int p = 0; p < 2; ++p) {
                int64_t j = parts[p];
                if (j >= n) break;
                int64_t kind = w[2 * j] & 255;
                double v = d != NULL ? d[j] : 0.0;
                if (kind == MOJOLEARN_VALUE_INT) {
                    map_number(rec, (double)w[2 * j + 1]);
                } else if (kind == MOJOLEARN_VALUE_FLOAT || kind == MOJOLEARN_VALUE_BOOL) {
                    map_number(rec, v);
                } else if (kind == MOJOLEARN_VALUE_TEXT && t != NULL) {
                    size_t len = w[2 * j + 1] > 0 ? (size_t)(w[2 * j + 1] - 1) : strlen(t + off[j]);
                    map_text(rec, t + off[j], len);
                } else {
                    sb_raw(rec, "?", 1);
                }
                sb_raw(rec, p == 0 ? "=" : ";", 1);
            }
        }
    }
    free(off);
}

/* the flag bits a value kind word may carry (STRIDED 64, BOOLS 128, LENT 256, BASE1 512, UNTYPED 1024) */
#define STUB_KIND_FLAGS (MOJOLEARN_VALUE_STRIDED | MOJOLEARN_VALUE_BOOLS | MOJOLEARN_VALUE_LENT | MOJOLEARN_VALUE_BASE1 | \
                         MOJOLEARN_VALUE_UNTYPED)

/* One named value as the record shows it. */
static void describe_value(sbuf *rec, int64_t i, const char *const *keys, const int64_t *kinds, const double *numbers,
                           const int64_t *integers, const char *const *texts, const double *const *tuples,
                           const int64_t *const *handles) {
    int64_t word = kinds[i];
    int64_t flags = word & STUB_KIND_FLAGS;
    int64_t kind = word & ~(int64_t)STUB_KIND_FLAGS;
    sb_add(rec, "value %s kind=%s", keys != NULL && keys[i] != NULL ? keys[i] : "", kind_name(kind));
    if (flags) sb_add(rec, " flags=%lld", (long long)flags);
    double number = numbers != NULL ? numbers[i] : 0.0;
    int64_t integer = integers != NULL ? integers[i] : 0;
    const char *text = texts != NULL ? texts[i] : NULL;
    switch (kind) {
    case MOJOLEARN_VALUE_INT:
        sb_add(rec, " integer=%lld", (long long)(integers != NULL ? integer : (int64_t)number));
        break;
    case MOJOLEARN_VALUE_FLOAT: case MOJOLEARN_VALUE_BOOL: {
        /* the number and its 64 bits (a NaN's payload and sign, -0.0, which %.17g does not tell apart) */
        uint64_t bits = 0;
        memcpy(&bits, &number, sizeof bits);
        sb_add(rec, " number=%.17g bits=%016llx", number, (unsigned long long)bits);
        break;
    }
    case MOJOLEARN_VALUE_TEXT: case MOJOLEARN_VALUE_CALLABLE: case MOJOLEARN_VALUE_OBJECT:
        sb_add(rec, " text=");
        if (text != NULL) sb_text(rec, text, strlen(text));
        break;
    case MOJOLEARN_VALUE_NONE:
        break;
    case MOJOLEARN_VALUE_ESTIMATOR:
        sb_add(rec, " handle=%lld", (long long)integer);
        break;
    case MOJOLEARN_VALUE_NUMBERS: case MOJOLEARN_VALUE_ARRAY:
        if (flags & MOJOLEARN_VALUE_STRIDED) {
            sb_add(rec, " strided=1");
            if (tuples != NULL && tuples[i] != NULL) {
                const mojolearn_strided *s = (const mojolearn_strided *)(const void *)tuples[i];
                int64_t ext[8] = {s->extent0, s->extent1, s->extent2, s->extent3, s->extent4, s->extent5, s->extent6,
                                  s->extent7};
                int64_t st[8] = {s->stride0, s->stride1, s->stride2, s->stride3, s->stride4, s->stride5, s->stride6,
                                 s->stride7};
                int64_t r = s->rank < 0 ? 0 : (s->rank > 8 ? 8 : s->rank);
                sb_add(rec, " dtype=%s", dtype_name(s->dtype));
                describe_shape(rec, r, ext);
                summarize(rec, (const unsigned char *)s->data, s->dtype, r, ext, st, 0);
            }
            break;
        }
        sb_add(rec, " count=%lld cols=%.17g", (long long)integer, number);
        if (tuples != NULL && tuples[i] != NULL) {
            double s = 0.0;
            for (int64_t k = 0; k < integer; ++k) s += tuples[i][k];
            sb_add(rec, " sum=%.17g", s);
        }
        break;
    case MOJOLEARN_VALUE_INTEGERS: case MOJOLEARN_VALUE_DATETIMES:
        sb_add(rec, " count=%lld", (long long)integer);
        if (tuples != NULL && tuples[i] != NULL && !(flags & MOJOLEARN_VALUE_STRIDED)) {
            const int64_t *w = (const int64_t *)(const void *)tuples[i];
            sb_add(rec, " items=");
            for (int64_t k = 0; k < integer; ++k) sb_add(rec, "%s%lld", k ? "," : "", (long long)w[k]);
        }
        break;
    case MOJOLEARN_VALUE_TEXTS:
        sb_add(rec, " count=%lld", (long long)integer);
        if (text != NULL) describe_texts(rec, text, integer);
        break;
    case MOJOLEARN_VALUE_BYTES:
        sb_add(rec, " count=%lld lengths=", (long long)integer);
        if (handles != NULL && handles[i] != NULL) {
            const int64_t *len = (const int64_t *)(intptr_t)handles[i];
            int64_t at = 0;
            for (int64_t k = 0; k < integer; ++k) sb_add(rec, "%s%lld", k ? "," : "", (long long)len[k]);
            sb_add(rec, " bytes=");
            for (int64_t k = 0; k < integer; ++k) {
                if (k) sb_raw(rec, "|", 1);
                if (text != NULL) sb_text(rec, text + at, (size_t)len[k]);
                at += len[k];
            }
        }
        break;
    case MOJOLEARN_VALUE_DICT:
        sb_add(rec, " count=%lld", (long long)integer);
        if (text != NULL) {
            sb_add(rec, " keys=");
            sb_text(rec, text, strlen(text));
        }
        describe_dict_map(rec, integer, text, tuples != NULL ? tuples[i] : NULL);
        break;
    case MOJOLEARN_VALUE_TREE:
        sb_add(rec, " count=%lld", (long long)integer);
        if (handles != NULL && handles[i] != NULL) {
            describe_tree(rec, integer, (const int64_t *)(intptr_t)handles[i], tuples != NULL ? tuples[i] : NULL,
                          text);
        }
        break;
    default:
        sb_add(rec, " count=%lld", (long long)integer);
        break;
    }
    sb_add(rec, "\n");
}

/* the named value `key` of a call: its index, or -1 */
static int64_t find_key(int64_t n, const char *const *keys, const char *key) {
    if (keys == NULL) return -1;
    for (int64_t i = 0; i < n; ++i) {
        if (keys[i] != NULL && strcmp(keys[i], key) == 0) return i;
    }
    return -1;
}

/* ---- the RESULT store -------------------------------------------------------------------------------------------- */

typedef struct {
    char *name;
    int64_t dtype, rank;
    int64_t ext[8];
    unsigned char *data;
    int64_t nbytes;  /* the stored bytes (a TEXT field: every NUL-ended value) */
    int64_t unit;    /* word 14: the time unit word, MOJOLEARN_FIELD_BYTES, MOJOLEARN_TEXT_FIXED, else -1 */
} sfield;

typedef struct {
    int nf, cap;
    sfield *f;
} fieldlist;

typedef struct {
    int live;
    uint32_t gen;
    fieldlist fields;
} sresult;

#define STUB_RESULTS 4096
#define STUB_RESULT_TAG ((int64_t)1 << 62)
static sresult g_results[STUB_RESULTS];

static sfield *fl_add(fieldlist *L, const char *name, int64_t dtype, int64_t rank, const int64_t *ext, const void *data,
                      int64_t nbytes) {
    if (L->nf == L->cap) {
        int cap = L->cap ? 2 * L->cap : 16;
        sfield *f = (sfield *)realloc(L->f, (size_t)cap * sizeof(sfield));
        if (f == NULL) abort();
        L->f = f;
        L->cap = cap;
    }
    sfield *x = &L->f[L->nf++];
    memset(x, 0, sizeof(*x));
    x->name = strdup(name);
    x->dtype = dtype;
    x->rank = rank;
    for (int64_t a = 0; a < rank && a < 8; ++a) x->ext[a] = ext[a];
    x->nbytes = nbytes;
    x->unit = -1;
    if (nbytes > 0) {
        x->data = (unsigned char *)malloc((size_t)nbytes);
        if (x->data == NULL) abort();
        memcpy(x->data, data, (size_t)nbytes);
    }
    return x;
}

static void fl_scalar_f64(fieldlist *L, const char *name, double v) { fl_add(L, name, MOJOLEARN_DTYPE_F64, 0, NULL, &v, 8); }
static void fl_scalar_i64(fieldlist *L, const char *name, int64_t v) { fl_add(L, name, MOJOLEARN_DTYPE_I64, 0, NULL, &v, 8); }

static sfield *fl_vector(fieldlist *L, const char *name, int64_t dtype, int64_t n, const void *data) {
    return fl_add(L, name, dtype, 1, &n, data, n * elem_bytes(dtype));
}

/* a TEXT field of `n` values (rank 0 when `scalar`, then n is 1) */
static sfield *fl_texts(fieldlist *L, const char *name, const char *const *values, int64_t n, int scalar) {
    sbuf b = {0};
    for (int64_t i = 0; i < n; ++i) sb_raw(&b, values[i], strlen(values[i]) + 1);
    sfield *f = fl_add(L, name, MOJOLEARN_DTYPE_TEXT, scalar ? 0 : 1, &n, b.p, (int64_t)b.n);
    free(b.p);
    return f;
}

static void fl_text1(fieldlist *L, const char *name, const char *value, size_t n) {
    char *v = (char *)malloc(n + 1);
    if (v == NULL) abort();
    memcpy(v, value, n);
    v[n] = 0;
    int64_t one = 1;
    fl_add(L, name, MOJOLEARN_DTYPE_TEXT, 0, &one, v, (int64_t)n + 1);
    free(v);
}

static void fl_free(fieldlist *L) {
    for (int i = 0; i < L->nf; ++i) {
        free(L->f[i].name);
        free(L->f[i].data);
    }
    free(L->f);
    L->f = NULL;
    L->nf = L->cap = 0;
}

/* the core's shape words: rows, cols (0: rank 0 or 1), the element count, the bytes a read as stored copies */
static int64_t f_rows(const sfield *f) { return f->rank == 0 ? 1 : f->ext[0]; }
static int64_t f_cols(const sfield *f) {
    if (f->rank < 2) return 0;
    int64_t c = 1;
    for (int64_t a = 1; a < f->rank; ++a) c *= f->ext[a];
    return c;
}
static int f_zero_width(const sfield *f) { return f->rank >= 2 && f_cols(f) == 0; }
static int64_t f_count(const sfield *f) {
    int64_t c = f_cols(f);
    if (c > 0) return f_rows(f) * c;
    return f_zero_width(f) ? 0 : f_rows(f);
}
static int64_t f_bytes(const sfield *f) {
    if (f->dtype == MOJOLEARN_DTYPE_TEXT) return f->nbytes;
    return f_count(f) * elem_bytes(f->dtype == MOJOLEARN_DTYPE_ESTIMATOR ? MOJOLEARN_DTYPE_NONE : f->dtype);
}
static int f_public(const sfield *f) {
    return f->name[0] != '@' && strcmp(f->name, "notices") != 0 && strcmp(f->name, "notice_categories") != 0;
}

static int64_t mint(fieldlist *L) {
    pthread_mutex_lock(&g_lock);
    for (int64_t s = 0; s < STUB_RESULTS; ++s) {
        if (!g_results[s].live) {
            g_results[s].live = 1;
            g_results[s].gen = (g_results[s].gen + 1) & 0x3fffffff;
            g_results[s].fields = *L;
            int64_t h = STUB_RESULT_TAG | ((int64_t)g_results[s].gen << 32) | (s + 1);
            pthread_mutex_unlock(&g_lock);
            memset(L, 0, sizeof(*L));
            return h;
        }
    }
    pthread_mutex_unlock(&g_lock);
    fl_free(L);
    return 0;
}

static sresult *result_at(int64_t h) {
    if (!(h & STUB_RESULT_TAG)) return NULL;
    int64_t s = (h & 0xffffffff) - 1;
    uint32_t gen = (uint32_t)((h >> 32) & 0x3fffffff);
    if (s < 0 || s >= STUB_RESULTS || !g_results[s].live || g_results[s].gen != gen) return NULL;
    return &g_results[s];
}

static int64_t dead_result(int64_t h) {
    return stub_fail(1, "ValueError: mojolearn core C API: result %lld is not a live result", (long long)h);
}

static sfield *field_named(sresult *r, const char *name) {
    for (int i = 0; i < r->fields.nf; ++i) {
        if (strcmp(r->fields.f[i].name, name) == 0) return &r->fields.f[i];
    }
    return NULL;
}

/* (form, public count, nested, public names' bytes, form-field count, every listed name's bytes) */
static void result_words(sresult *r, int64_t *w) {
    int64_t pub = 0, formed = 0, pub_bytes = 0, all_bytes = 0, form = -1, nested = 0;
    for (int i = 0; i < r->fields.nf; ++i) {
        sfield *f = &r->fields.f[i];
        int64_t len = (int64_t)strlen(f->name) + 1;
        if (f->name[0] == '@') {
            formed++;
            all_bytes += len;
            if (strcmp(f->name, "@nesting") == 0) nested = 1;
            if (strcmp(f->name, "@form") == 0 && f->dtype == MOJOLEARN_DTYPE_I64 && f->nbytes >= 8) {
                memcpy(&form, f->data, 8);
            }
        } else if (f_public(f)) {
            pub++;
            pub_bytes += len;
            all_bytes += len;
        }
    }
    if (form < 0) form = (pub == 1 && !nested) ? MOJOLEARN_RESULT_FORM_VALUE : MOJOLEARN_RESULT_FORM_FIELDS;
    w[0] = form;
    w[1] = pub;
    w[2] = nested;
    w[3] = pub_bytes;
    w[4] = formed;
    w[5] = all_bytes;
}

static int64_t field_words(const sfield *f, int64_t *words, int64_t slot, char *names, int64_t at) {
    size_t len = strlen(f->name);
    memcpy(names + at, f->name, len + 1);
    int64_t end = at + (int64_t)len + 1;
    int64_t *w = words + (int64_t)MOJOLEARN_RESULT_FIELD_WORDS * slot;
    w[0] = end;
    w[1] = f->dtype;
    w[2] = f->rank;
    for (int64_t a = 0; a < 8; ++a) w[3 + a] = a < f->rank ? f->ext[a] : 0;
    w[11] = f_bytes(f);
    w[12] = (f->data != NULL && f->nbytes > 0) ? (int64_t)(intptr_t)f->data : 0;
    w[13] = f_zero_width(f) ? 1 : 0;
    w[14] = f->unit;
    return end;
}

/* the public fields then the form fields into words / names (capacity checked by the caller) */
static void directory(sresult *r, int64_t *words, char *names, int with_formed) {
    int64_t slot = 0, at = 0;
    for (int i = 0; i < r->fields.nf; ++i) {
        if (f_public(&r->fields.f[i])) at = field_words(&r->fields.f[i], words, slot++, names, at);
    }
    if (!with_formed) return;
    for (int i = 0; i < r->fields.nf; ++i) {
        if (r->fields.f[i].name[0] == '@') at = field_words(&r->fields.f[i], words, slot++, names, at);
    }
}

int64_t mojolearn_result_read(int64_t result, int64_t *form, int64_t *words, int64_t n_fields, char *names,
                              int64_t names_cap) {
    if (form == NULL) return stub_fail(2, "mojolearn_result_read: form must not be NULL");
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    int64_t w[6];
    result_words(r, w);
    for (int k = 0; k < 6; ++k) form[k] = w[k];
    form[7] = 0;
    int64_t listed = w[1] + w[4];
    if (listed == 0) {
        form[6] = 1;
        return 0;
    }
    if (words == NULL || names == NULL || n_fields < listed || names_cap < w[5]) {
        form[6] = 0;
        return 0;
    }
    directory(r, words, names, 1);
    form[6] = 1;
    return 0;
}

int64_t mojolearn_result_form(int64_t result, int64_t *form) {
    if (form == NULL) return stub_fail(2, "mojolearn_result_form: form must not be NULL");
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    int64_t w[6];
    result_words(r, w);
    for (int k = 0; k < 4; ++k) form[k] = w[k];
    return 0;
}

int64_t mojolearn_result_fields(int64_t result, int64_t *words, int64_t n_fields, char *names, int64_t names_cap,
                                int64_t *names_length) {
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    int64_t w[6];
    result_words(r, w);
    if (names_length != NULL) *names_length = w[3];
    if (words == NULL && names == NULL) return 0;
    if (words == NULL || names == NULL || n_fields < w[1] || names_cap < w[3]) {
        return stub_fail(2, "mojolearn_result_fields: the result has %lld fields and %lld name bytes", (long long)w[1],
                         (long long)w[3]);
    }
    directory(r, words, names, 0);
    return 0;
}

int64_t mojolearn_result_count(int64_t result, int64_t *count) {
    if (count == NULL) return stub_fail(2, "mojolearn_result_count: count must not be NULL");
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    int64_t w[6];
    result_words(r, w);
    *count = w[1];
    return 0;
}

int64_t mojolearn_result_name(int64_t result, int64_t index, char *buf, int64_t cap, int64_t *length) {
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    int64_t k = 0;
    for (int i = 0; i < r->fields.nf; ++i) {
        if (!f_public(&r->fields.f[i])) continue;
        if (k++ == index) {
            const char *n = r->fields.f[i].name;
            return text_out("mojolearn_result_name", n, strlen(n), buf, cap, length);
        }
    }
    return stub_fail(2, "mojolearn_result_name: index %lld is not in 0 .. %lld", (long long)index, (long long)k - 1);
}

int64_t mojolearn_result_shape(int64_t result, const char *name, int64_t *rank, int64_t *shape) {
    if (name == NULL || rank == NULL || shape == NULL) {
        return stub_fail(2, "mojolearn_result_shape: name, rank and shape must not be NULL");
    }
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    sfield *f = field_named(r, name);
    if (f == NULL) return stub_fail(1, "KeyError: the result has no field '%s'", name);
    *rank = f->rank;
    for (int64_t a = 0; a < 8; ++a) shape[a] = a < f->rank ? f->ext[a] : 0;
    return 0;
}

/* a field into the caller's buffer: as stored, or converted, or column-major (the core's result_copy) */
static int64_t copy_field(const sfield *f, void *dst, int64_t dst_bytes, int64_t dst_dtype) {
    if (f->dtype == MOJOLEARN_DTYPE_NONE) return 0;  /* Python's None: rows 0, cols 0, nothing copied */
    if (f->dtype == MOJOLEARN_DTYPE_TEXT) {
        if (dst_dtype >= 0 && (dst_dtype & 255) != MOJOLEARN_DTYPE_TEXT) {
            return stub_fail(1, "TypeError: mojolearn core: result field '%s' is TEXT (NUL-ended UTF-8 values): read it "
                                "with dtype -1 or MOJOLEARN_DTYPE_TEXT, not %lld", f->name, (long long)dst_dtype);
        }
        if (dst_bytes < f->nbytes) {
            return stub_fail(1, "ValueError: mojolearn core C API: result field '%s' needs %lld bytes, the buffer holds "
                                "%lld", f->name, (long long)f->nbytes, (long long)dst_bytes);
        }
        if (f->nbytes > 0) memcpy(dst, f->data, (size_t)f->nbytes);
        return 0;
    }
    int ticks = f->dtype == MOJOLEARN_DTYPE_DATETIME || f->dtype == MOJOLEARN_DTYPE_TIMEDELTA;
    int64_t stored = (f->dtype == MOJOLEARN_DTYPE_ESTIMATOR || ticks) ? MOJOLEARN_DTYPE_I64 : f->dtype;
    int64_t wanted = dst_dtype < 0 ? stored : (dst_dtype & (MOJOLEARN_LAYOUT_COLUMN_MAJOR - 1));
    if (wanted == MOJOLEARN_DTYPE_ESTIMATOR || (ticks && wanted == f->dtype)) wanted = MOJOLEARN_DTYPE_I64;
    int64_t count = f_count(f);
    if ((f->dtype == MOJOLEARN_DTYPE_C64 || f->dtype == MOJOLEARN_DTYPE_C128) &&
        (wanted == MOJOLEARN_DTYPE_F32 || wanted == MOJOLEARN_DTYPE_F64 ||
         (f->dtype == MOJOLEARN_DTYPE_C64 && wanted == MOJOLEARN_DTYPE_C128))) {
        int64_t parts = 2 * count;
        int64_t part = f->dtype == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
        int64_t into = wanted == MOJOLEARN_DTYPE_C128 ? MOJOLEARN_DTYPE_F64 : wanted;
        if (dst == NULL || dst_bytes < parts * elem_bytes(into)) {
            return stub_fail(1, "ValueError: mojolearn core C API: result field '%s' needs %lld bytes, the buffer holds "
                                "%lld", f->name, (long long)(parts * elem_bytes(into)), (long long)dst_bytes);
        }
        for (int64_t i = 0; i < parts; ++i) {
            put_elem((unsigned char *)dst + i * elem_bytes(into), into,
                     elem_value(f->data + i * elem_bytes(part), part), 0, 0);
        }
        return 0;
    }
    int64_t item = elem_bytes(wanted);
    if (item == 0) {
        return stub_fail(1, "TypeError: mojolearn core: a result field is read as float32, float64, int32 or int64, not "
                            "dtype %lld", (long long)wanted);
    }
    if (dst == NULL || dst_bytes < count * item) {
        return stub_fail(1, "ValueError: mojolearn core C API: result field '%s' needs %lld bytes, the buffer holds %lld",
                         f->name, (long long)(count * item), (long long)dst_bytes);
    }
    if (count == 0) return 0;
    int column = dst_dtype >= 0 && (dst_dtype & MOJOLEARN_LAYOUT_COLUMN_MAJOR) && f->rank >= 2;
    int64_t sitem = elem_bytes(stored);
    if (wanted == stored && !column) {
        memcpy(dst, f->data, (size_t)(count * item));
        return 0;
    }
    if (wanted == stored || put_elem((unsigned char *)dst, wanted, 0.0, 0, 1)) {
        int64_t coord[8] = {0};
        for (int64_t i = 0; i < count; ++i) {
            int64_t at = i;
            if (column) {
                int64_t rem = i;
                for (int64_t a = f->rank - 1; a >= 0; --a) {
                    coord[a] = rem % f->ext[a];
                    rem /= f->ext[a];
                }
                at = 0;
                for (int64_t a = f->rank - 1; a >= 0; --a) at = at * f->ext[a] + coord[a];
            }
            const unsigned char *src = f->data + i * sitem;
            unsigned char *out = (unsigned char *)dst + at * item;
            if (wanted == stored) {
                memcpy(out, src, (size_t)item);
            } else {
                put_elem(out, wanted, elem_value(src, stored), elem_int(src, stored), is_int_dtype(stored));
            }
        }
        return 0;
    }
    return stub_fail(1, "TypeError: mojolearn core: a result field of dtype %lld is not read as dtype %lld",
                     (long long)f->dtype, (long long)wanted);
}

int64_t mojolearn_result_get(int64_t result, const char *name, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                             int64_t *rows, int64_t *cols, int64_t *dtype) {
    if (name == NULL) return stub_fail(2, "mojolearn_result_get: name must not be NULL");
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    sfield *f = field_named(r, name);
    if (f == NULL) return stub_fail(1, "KeyError: the result has no field '%s'", name);
    if (dst != NULL && dst_dtype >= 0 && (dst_dtype & MOJOLEARN_LAYOUT_STRIDED)) {
        /* a complex field into the caller's two planes (MOJOLEARN_STRIDED_IMAG_PLANE) */
        const mojolearn_strided *s = (const mojolearn_strided *)dst;
        if (f->dtype != MOJOLEARN_DTYPE_C64 && f->dtype != MOJOLEARN_DTYPE_C128) {
            return stub_fail(1, "TypeError: mojolearn core: result field '%s' is not complex", f->name);
        }
        int64_t part = f->dtype == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
        int64_t into = s->dtype == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
        int64_t count = f_count(f);
        int64_t ext[8] = {s->extent0, s->extent1, s->extent2, s->extent3, s->extent4, s->extent5, s->extent6,
                          s->extent7};
        int64_t st[8] = {s->stride0, s->stride1, s->stride2, s->stride3, s->stride4, s->stride5, s->stride6,
                         s->stride7};
        int64_t coord[8] = {0};
        for (int64_t i = 0; i < count; ++i) {
            int64_t rem = i, off = 0;
            for (int64_t a = s->rank - 1; a >= 0; --a) {
                coord[a] = rem % (ext[a] ? ext[a] : 1);
                rem /= (ext[a] ? ext[a] : 1);
            }
            for (int64_t a = 0; a < s->rank; ++a) off += coord[a] * st[a];
            put_elem((unsigned char *)(intptr_t)s->data + off, into, elem_value(f->data + 2 * i * elem_bytes(part), part),
                     0, 0);
            if (s->count != 0) {
                put_elem((unsigned char *)(intptr_t)s->count + off, into,
                         elem_value(f->data + (2 * i + 1) * elem_bytes(part), part), 0, 0);
            }
        }
    } else if (dst != NULL) {
        int64_t rc = copy_field(f, dst, dst_bytes, dst_dtype);
        if (rc) return rc;
    }
    int none = f->dtype == MOJOLEARN_DTYPE_NONE;
    if (rows != NULL) *rows = none ? 0 : f->dtype == MOJOLEARN_DTYPE_TEXT ? (f->rank == 0 ? 1 : f->ext[0]) : f_rows(f);
    if (cols != NULL) {
        *cols = none ? 0 : f->dtype == MOJOLEARN_DTYPE_TEXT ? f->nbytes
                                                           : (f_zero_width(f) ? MOJOLEARN_COLS_ZERO_WIDTH : f_cols(f));
    }
    if (dtype != NULL) *dtype = f->dtype;
    return 0;
}

int64_t mojolearn_result_notice(int64_t result, int64_t index, int64_t *category, char *buf, int64_t cap,
                                int64_t *length) {
    if (index < 0) return stub_fail(2, "mojolearn_result_notice: index %lld is negative", (long long)index);
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    sfield *texts = field_named(r, "notices");
    sfield *cats = field_named(r, "notice_categories");
    int64_t n = texts != NULL ? f_count(texts) : 0;
    if (index >= n || cats == NULL) {
        if (category != NULL) *category = -1;
        if (length != NULL) *length = 0;
        return 0;
    }
    const char *p = (const char *)texts->data;
    for (int64_t i = 0; i < index; ++i) p += strlen(p) + 1;
    int64_t c;
    memcpy(&c, cats->data + 8 * index, 8);
    if (category != NULL) *category = c;
    return text_out("mojolearn_result_notice", p, strlen(p), buf, cap, length);
}

int64_t mojolearn_result_free(int64_t result) {
    if (result == 0) return 0;
    pthread_mutex_lock(&g_lock);
    sresult *r = result_at(result);
    if (r != NULL) {
        r->live = 0;
        fl_free(&r->fields);
    }
    pthread_mutex_unlock(&g_lock);
    return 0;
}

/* a 64-hex digest over the fields in order (names, dtypes, extents, bytes): FNV-1a in four lanes. Not the core's
 * digest: the stub promises only that equal RESULTs answer equal text and a different field changes it. */
int64_t mojolearn_result_digest(int64_t result, const char *name, char *buf, int64_t cap, int64_t *length) {
    if (name == NULL) return stub_fail(2, "mojolearn_result_digest: name must not be NULL");
    sresult *r = result_at(result);
    if (r == NULL) return dead_result(result);
    uint64_t h[4] = {0xcbf29ce484222325ULL, 0x84222325cbf29ce4ULL, 0x100000001b3ULL, 0x9e3779b97f4a7c15ULL};
    for (int i = 0; i < r->fields.nf; ++i) {
        const sfield *f = &r->fields.f[i];
        if (!f_public(f) && f->name[0] != '@') continue;
        for (size_t k = 0; f->name[k]; ++k) h[k & 3] = (h[k & 3] ^ (unsigned char)f->name[k]) * 0x100000001b3ULL;
        for (int64_t k = 0; k < f->nbytes; ++k) h[k & 3] = (h[k & 3] ^ f->data[k]) * 0x100000001b3ULL;
        h[0] = (h[0] ^ (uint64_t)f->dtype) * 0x100000001b3ULL;
    }
    char hex[65];
    snprintf(hex, sizeof hex, "%016llx%016llx%016llx%016llx", (unsigned long long)h[0], (unsigned long long)h[1],
             (unsigned long long)h[2], (unsigned long long)h[3]);
    return text_out("mojolearn_result_digest", hex, 64, buf, cap, length);
}

/* ---- the refusal as a RESULT ----------------------------------------------------------------------------------- */

int64_t mojolearn_core_last_error(char *buf, int64_t cap) {
    size_t n = t_err != NULL ? t_err_len : 0;
    if (buf != NULL && cap > 0) {
        size_t k = n < (size_t)(cap - 1) ? n : (size_t)(cap - 1);
        if (k) memcpy(buf, t_err, k);
        buf[k] = 0;
    }
    return (int64_t)n;
}

int64_t mojolearn_core_last_error_result(int64_t *result) {
    if (result == NULL) return stub_fail(2, "mojolearn_core_last_error_result: result must not be NULL");
    *result = 0;
    if (t_err == NULL) return 0;
    const char *text = t_err;
    size_t n = t_err_len;
    const char *at = strstr(text, "\n@");
    size_t message = at != NULL ? (size_t)(at - text) : n;
    /* THE CORE'S RULES (src/capi/mojolearn_core_capi.mojo mojolearn_core_last_error_result; lane w22-tools: the stub
     * took any identifier, a lower-case one too, as the class word and dropped the "@problem" lines, so a forms test
     * passed on answers the core never gives): the class word is the message's text before its first ": " when that is
     * a capitalised identifier (A-Z, then letters, digits, '_'), else "Error" */
    const char *colon = NULL;
    for (size_t i = 0; i + 1 < message; ++i) {  /* the first ": " of the message */
        if (text[i] == ':' && text[i + 1] == ' ') {
            colon = text + i;
            break;
        }
    }
    size_t w = colon != NULL ? (size_t)(colon - text) : 0;
    int has_word = w > 0 && text[0] >= 'A' && text[0] <= 'Z';
    for (size_t i = 0; has_word && i < w; ++i) {
        char c = text[i];
        has_word = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    }
    fieldlist L = {0};
    if (has_word) fl_text1(&L, "kind", text, w);
    else fl_text1(&L, "kind", "Error", 5);
    fl_text1(&L, "message", text, message);
    fl_text1(&L, "text", text, n);
    /* one TEXT field per "@<name>: <value>" line (split at its first ": ") but "problem"; each "@problem: <name>\t<op>\t
     * <why>" line the TUPLE "problems.<j>" of three TEXT fields (an empty op MOJOLEARN_DTYPE_NONE), "problems" their LIST,
     * in "@nesting" as the core lists them: each tuple, then the list */
    int64_t problems = 0;
    while (at != NULL) {
        const char *line = at + 2;
        const char *end = strstr(line, "\n@");
        size_t len = end != NULL ? (size_t)(end - line) : strlen(line);
        const char *sep = NULL;
        for (size_t i = 0; i + 1 < len; ++i) {
            if (line[i] == ':' && line[i + 1] == ' ') {
                sep = line + i;
                break;
            }
        }
        if (sep != NULL && sep > line) {
            char name[128];
            size_t nl = (size_t)(sep - line) < sizeof name - 1 ? (size_t)(sep - line) : sizeof name - 1;
            memcpy(name, line, nl);
            name[nl] = 0;
            const char *value = sep + 2;
            size_t vlen = (size_t)(line + len - value);
            if (strcmp(name, "problem") != 0) {
                fl_text1(&L, name, value, vlen);
            } else {
                const char *part = value;
                for (int p = 0; p < 3; ++p) {  /* the problem's name, op and why */
                    const char *stop = part != NULL ? memchr(part, '\t', (size_t)(value + vlen - part)) : NULL;
                    size_t plen = part == NULL ? 0 : (stop != NULL ? (size_t)(stop - part) : (size_t)(value + vlen - part));
                    char field[64];
                    snprintf(field, sizeof field, "problems.%lld.%d", (long long)problems, p);
                    if (p == 1 && plen == 0) fl_add(&L, field, MOJOLEARN_DTYPE_NONE, 0, NULL, NULL, 0);
                    else fl_text1(&L, field, part != NULL ? part : "", plen);
                    part = stop != NULL ? stop + 1 : NULL;
                }
                problems++;
            }
        }
        at = end;
    }
    if (problems > 0) {
        int64_t np = problems + 1;
        char **paths = (char **)calloc((size_t)np, sizeof(char *));
        int64_t *forms = (int64_t *)calloc((size_t)np, sizeof(int64_t));
        int64_t *counts = (int64_t *)calloc((size_t)np, sizeof(int64_t));
        if (paths == NULL || forms == NULL || counts == NULL) abort();
        for (int64_t j = 0; j < problems; ++j) {
            paths[j] = (char *)malloc(32);
            if (paths[j] == NULL) abort();
            snprintf(paths[j], 32, "problems.%lld", (long long)j);
            forms[j] = MOJOLEARN_NESTING_TUPLE;
            counts[j] = 3;
        }
        paths[problems] = strdup("problems");
        forms[problems] = MOJOLEARN_NESTING_LIST;
        counts[problems] = problems;
        fl_texts(&L, "@nesting", (const char *const *)paths, np, 0);
        fl_vector(&L, "@nesting_forms", MOJOLEARN_DTYPE_I64, np, forms);
        fl_vector(&L, "@nesting_counts", MOJOLEARN_DTYPE_I64, np, counts);
        for (int64_t j = 0; j < np; ++j) free(paths[j]);
        free(paths);
        free(forms);
        free(counts);
    }
    *result = mint(&L);
    return 0;
}

/* ---- info ------------------------------------------------------------------------------------------------------ */

int64_t mojolearn_core_abi_version(void) { return MOJOLEARN_CORE_ABI_VERSION; }

int64_t mojolearn_core_schema_hash(void) { return MOJOLEARN_SCHEMA_HASH; }

#define STUB_VERSION "0.0.0+stub"

int64_t mojolearn_core_version(char *buf, int64_t cap, int64_t *length) {
    return text_out("mojolearn_core_version", STUB_VERSION, strlen(STUB_VERSION), buf, cap, length);
}

int64_t mojolearn_core_citation(char *buf, int64_t cap, int64_t *length) {
    static const char text[] = "@misc{mojolearn_stub, title = {Mojolearn stub library (light adapter tier)}}\n";
    return text_out("mojolearn_core_citation", text, sizeof text - 1, buf, cap, length);
}

int64_t mojolearn_core_column(int64_t *device, int64_t *vendor, int64_t *mode) {
    if (device != NULL) *device = MOJOLEARN_DEVICE_CPU;
    if (vendor != NULL) *vendor = MOJOLEARN_VENDOR_CPU;
    if (mode != NULL) *mode = MOJOLEARN_MODE_IDENTICAL;
    return 0;
}

int64_t mojolearn_member_route_check(int64_t family, int64_t device, int64_t mode) {
    (void)family;
    (void)mode;
    if (device == MOJOLEARN_DEVICE_GPU) {
        return stub_fail(1, "ValueError: device='gpu' was asked of the CPU column's library (the stub)");
    }
    return 0;
}

int64_t mojolearn_estimator_count(void) { return 0; }

#define STUB_FAMILY 0

/* Any class name: the stub's one family, kind 0, no described parameters (an adapter owning a NEW state a function
 * answered reads its family here: the C++ adapter's Outputs; lane w20-forms, the first run's cpp failure). */
int64_t mojolearn_estimator_describe(const char *name, int64_t *family, int64_t *kind, int64_t *n_params) {
    if (name == NULL) return stub_fail(1, "TypeError: mojolearn_estimator_describe: the estimator name must not be NULL");
    if (family != NULL) *family = STUB_FAMILY;
    if (kind != NULL) *kind = 0;
    if (n_params != NULL) *n_params = 0;
    return 0;
}

/* ---- stub states ------------------------------------------------------------------------------------------------- */

typedef struct {
    char *key;
    int64_t kind;  /* MOJOLEARN_VALUE_* without its flags */
    double number;
    int64_t integer;
    char *text;
} sparam;

typedef struct {
    int live;
    uint32_t gen;
    char cls[96];
    int np;
    sparam p[64];
    /* the shape a fit (member_call_named with an X) leaves, answered by mojolearn_member_shape: X's columns, y's
     * columns (1 for a vector or no y), no classes; fitted 0 until then (a canned form: nothing is learned) */
    int fitted;
    int64_t features, outputs;
} sstate;

#define STUB_STATES 1024
static sstate g_states[STUB_STATES];

static sstate *state_at(int64_t h) {
    if (h <= 0 || (h & STUB_RESULT_TAG)) return NULL;
    int64_t s = (h & 0xffffffff) - 1;
    uint32_t gen = (uint32_t)((h >> 32) & 0x3fffffff);
    if (s < 0 || s >= STUB_STATES || !g_states[s].live || g_states[s].gen != gen) return NULL;
    return &g_states[s];
}

static int64_t dead_state(int64_t h) {
    return stub_fail(1, "ValueError: mojolearn core C API: state %lld is not a live state of this library", (long long)h);
}

static void param_set(sstate *st, const char *key, int64_t kind, double number, int64_t integer, const char *text) {
    sparam *p = NULL;
    for (int i = 0; i < st->np; ++i) {
        if (strcmp(st->p[i].key, key) == 0) p = &st->p[i];
    }
    if (p == NULL) {
        if (st->np == 64) return;
        p = &st->p[st->np++];
        memset(p, 0, sizeof(*p));
        p->key = strdup(key);
    }
    free(p->text);
    p->text = text != NULL ? strdup(text) : NULL;
    p->kind = kind;
    p->number = number;
    p->integer = integer;
}

static void state_clear(sstate *st) {
    for (int i = 0; i < st->np; ++i) {
        free(st->p[i].key);
        free(st->p[i].text);
    }
    st->np = 0;
    st->live = 0;
}

/* A new state's handle, (generation << 32) | (slot + 1): every handle is above 2^32. `high`: a generation of at least
 * 2^22, so the handle is above 2^54 and no float64 holds it exactly (stub.big_state: a handle read through a double is
 * another handle, refused as not live). */
static int64_t state_new_gen(const char *cls, int high) {
    pthread_mutex_lock(&g_lock);
    for (int64_t s = 0; s < STUB_STATES; ++s) {
        /* (a high handle's slot word is never a multiple of 4: above 2^54 a double's step is 4, so such a handle would
         * survive a float64 by chance) */
        if (high && ((s + 1) & 3) == 0) continue;
        if (!g_states[s].live) {
            sstate *st = &g_states[s];
            st->live = 1;
            st->gen = (st->gen + 1) & 0x3fffffff;
            if (st->gen == 0) st->gen = 1;
            if (high) {
                st->gen |= (uint32_t)1 << 22;
            } else {
                st->gen &= ~((uint32_t)1 << 22);  /* (an ordinary handle stays below 2^53 in a reused slot) */
                if (st->gen == 0) st->gen = 1;
            }
            snprintf(st->cls, sizeof st->cls, "%s", cls);
            st->np = 0;
            st->fitted = 0;
            st->features = 0;
            st->outputs = 0;
            int64_t h =((int64_t)st->gen << 32) | (s + 1);
            pthread_mutex_unlock(&g_lock);
            return h;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return 0;
}

static int64_t state_new(const char *cls) { return state_new_gen(cls, 0); }

/* The number of live stub states (a test reads it to check every state it was given is freed once). */
int64_t stub_live_states(void) {
    int64_t n = 0;
    pthread_mutex_lock(&g_lock);
    for (int64_t s = 0; s < STUB_STATES; ++s) n += g_states[s].live ? 1 : 0;
    pthread_mutex_unlock(&g_lock);
    return n;
}

/* the index of the first value that asks for a refusal (a TEXT value "refuse"), or -1 */
static int64_t refusing(int64_t n, const int64_t *kinds, const char *const *texts) {
    for (int64_t i = 0; i < n; ++i) {
        if (kinds != NULL && (kinds[i] & ~(int64_t)STUB_KIND_FLAGS) == MOJOLEARN_VALUE_TEXT && texts != NULL &&
            texts[i] != NULL && strcmp(texts[i], "refuse") == 0) {
            return i;
        }
    }
    return -1;
}

static void store_values(sstate *st, int64_t n, const char *const *keys, const int64_t *kinds, const double *numbers,
                         const int64_t *integers, const char *const *texts) {
    for (int64_t i = 0; i < n; ++i) {
        if (keys == NULL || keys[i] == NULL) continue;
        int64_t kind = kinds[i] & ~(int64_t)STUB_KIND_FLAGS;
        double number = numbers != NULL ? numbers[i] : 0.0;
        int64_t integer = integers != NULL ? integers[i] : (int64_t)number;
        const char *text = (kind == MOJOLEARN_VALUE_TEXT && texts != NULL) ? texts[i] : NULL;
        param_set(st, keys[i], kind, number, integer, text);
    }
}

static int64_t construct(const char *what, const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                         const double *numbers, const int64_t *integers, const char *const *texts,
                         const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                         const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                         const int64_t *const *shapes, const int64_t *array_dtypes, const void *x, int64_t rows,
                         int64_t cols, int64_t x_dtype, int64_t *family, int64_t *state) {
    if (name == NULL) return stub_fail(1, "TypeError: %s: the estimator name must not be NULL", what);
    if (family == NULL || state == NULL) return stub_fail(2, "%s: family and state must not be NULL", what);
    if (n > 0 && (keys == NULL || kinds == NULL)) return stub_fail(2, "%s: keys and kinds must not be NULL", what);
    if (n_arrays > 0 && (arrays == NULL || ranks == NULL || array_dtypes == NULL)) {
        return stub_fail(2, "%s: arrays, ranks and array_dtypes must not be NULL with n_arrays %lld", what,
                         (long long)n_arrays);
    }
    sbuf rec = {0};
    sb_add(&rec, "construct %s\n", name);
    /* (lane w22-tools) the construction's ARRAY BLOCK and x (mojolearn_estimator_new_with_block), one "array" line each
     * as a function call's arrays, x under the key "x"; then the values */
    for (int64_t i = 0; i < n_arrays; ++i) {
        static const int64_t no_shape[8] = {0};
        describe_array(&rec, array_keys != NULL && array_keys[i] != NULL ? array_keys[i] : "", arrays[i], ranks[i],
                       (shapes != NULL && shapes[i] != NULL) ? shapes[i] : no_shape, array_dtypes[i]);
    }
    if (x != NULL) {
        const int64_t xshape[2] = {rows, cols};
        describe_array(&rec, "x", x, cols > 0 ? 2 : 1, xshape, x_dtype);
    }
    for (int64_t i = 0; i < n; ++i) describe_value(&rec, i, keys, kinds, numbers, integers, texts, tuples, handles);
    keep_last(&rec);
    keep_text(&g_member, &g_member_len, &rec);  /* (stub.last: a language without stub_last_call reads it there) */
    free(rec.p);
    int64_t bad = refusing(n, kinds, texts);
    if (bad >= 0) {
        return stub_fail(1, "ValueError: %s: the stub refuses %s='refuse' (a construction refused makes no state)", name,
                         keys[bad] ? keys[bad] : "");
    }
    int64_t h = state_new(name);
    if (h == 0) return stub_fail(1, "MemoryError: the stub's state table is full");
    pthread_mutex_lock(&g_lock);
    store_values(state_at(h), n, keys, kinds, numbers, integers, texts);
    pthread_mutex_unlock(&g_lock);
    *family = STUB_FAMILY;
    *state = h;
    return 0;
}

int64_t mojolearn_estimator_new_named(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
                                      const double *numbers, const int64_t *integers, const char *const *texts,
                                      const double *const *tuples, int64_t *family, int64_t *state) {
    return construct("mojolearn_estimator_new_named", name, n, keys, kinds, numbers, integers, texts, tuples, NULL, 0,
                     NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, family, state);
}

int64_t mojolearn_estimator_new_with_handles(const char *name, int64_t n, const char *const *keys,
                                             const int64_t *kinds, const double *numbers, const int64_t *integers,
                                             const char *const *texts, const double *const *tuples,
                                             const int64_t *const *handles, int64_t *family, int64_t *state) {
    return construct("mojolearn_estimator_new_with_handles", name, n, keys, kinds, numbers, integers, texts, tuples,
                     handles, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, family, state);
}

/* THE ONE-CALL CONSTRUCTION (lane w22-tools; header mojolearn_estimator_new_with_block): as _new_with_handles, its
 * array block and x recorded too ("construct <name>", then one "array" line per block entry and "array x" for x, then
 * the values: stub_last_call). Nothing is delivered or fitted (the stub computes nothing); a refusal makes no state. */
int64_t mojolearn_estimator_new_with_block(const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
    const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
    const int64_t *const *handles, int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
    const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes, const void *x, int64_t rows,
    int64_t cols, int64_t x_dtype, int64_t *family, int64_t *state) {
    return construct("mojolearn_estimator_new_with_block", name, n, keys, kinds, numbers, integers, texts, tuples,
                     handles, n_arrays, array_keys, arrays, ranks, shapes, array_dtypes, x, rows, cols, x_dtype, family,
                     state);
}

/* A state from another framework's description (header mojolearn_estimator_new_framework): the stub translates
 * nothing (the core's core/member_parsnip.mojo does: its native check src/checks/native_tests/core_params_check.mojo
 * and the C program's src/capi/tests/smoke_core_params.h). It records "framework <f> model=<m> mode=<mode>" and the
 * values as they arrived (stub.made: what the adapter handed over, by the framework's names) and makes a canned state
 * of class LinearRegression (mode "regression") or LogisticRegression (any other), holding the values. */
int64_t mojolearn_estimator_new_framework(const char *framework, const char *model, const char *mode, int64_t n,
                                          const char *const *keys, const int64_t *kinds, const double *numbers,
                                          const int64_t *integers, const char *const *texts,
                                          const double *const *tuples, const int64_t *const *handles,
                                          int64_t *family, int64_t *state) {
    sbuf rec = {0};
    sb_add(&rec, "framework %s model=%s mode=%s\n", framework != NULL ? framework : "", model != NULL ? model : "",
           mode != NULL ? mode : "");
    if (n > 0 && kinds != NULL && keys != NULL) {
        for (int64_t i = 0; i < n; ++i) describe_value(&rec, i, keys, kinds, numbers, integers, texts, tuples, handles);
    }
    keep_text(&g_made, &g_made_len, &rec);
    free(rec.p);
    const char *cls = mode != NULL && strcmp(mode, "regression") == 0 ? "LinearRegression" : "LogisticRegression";
    return construct("mojolearn_estimator_new_framework", cls, n, keys, kinds, numbers, integers, texts, tuples, handles,
                     0, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, family, state);
}

int64_t mojolearn_member_free(int64_t family, int64_t state) {
    (void)family;
    if (state == 0) return 0;
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st != NULL) {
        state_clear(st);
    } else {
        /* a handle freed twice, or one this library never made: answered 0 as the core answers it, and COUNTED, so a
         * test reads that every handle it was given is freed exactly once (stub_double_frees, stub.counts) */
        g_double_frees++;
    }
    pthread_mutex_unlock(&g_lock);
    return 0;
}

/* The frees of a handle that was not live (a second free, or a handle never made): every adapter frees once. */
int64_t stub_double_frees(void) {
    pthread_mutex_lock(&g_lock);
    int64_t n = g_double_frees;
    pthread_mutex_unlock(&g_lock);
    return n;
}

int64_t mojolearn_member_held(int64_t state, int64_t *held) {
    if (held == NULL) return stub_fail(2, "mojolearn_member_held: held must not be NULL");
    pthread_mutex_lock(&g_lock);
    *held = state_at(state) != NULL ? 1 : 0;
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int64_t mojolearn_member_capabilities(int64_t family, int64_t state, int64_t *mask, int64_t *devices, int64_t *modes) {
    (void)family;
    if (mask == NULL && devices == NULL && modes == NULL) {
        return stub_fail(2, "mojolearn_member_capabilities: mask, devices and modes must not all be NULL");
    }
    if (state != 0 && state_at(state) == NULL) return dead_state(state);
    if (mask != NULL) *mask = 0;
    if (devices != NULL) *devices = (int64_t)1 << MOJOLEARN_DEVICE_CPU;
    if (modes != NULL) *modes = ((int64_t)1 << MOJOLEARN_MODE_IDENTICAL) | ((int64_t)1 << MOJOLEARN_MODE_FAST);
    return 0;
}

int64_t mojolearn_member_used(int64_t family, int64_t state, int64_t *device, int64_t *vendor, int64_t *mode) {
    (void)family;
    if (state_at(state) == NULL) return dead_state(state);
    return mojolearn_core_column(device, vendor, mode);
}

/* A fitted state's shape as the header states it: the last fit's X columns, y's columns (1 for a vector), no classes
 * (the stub encodes no labels); an unfitted state refused as the core refuses it. A canned form: nothing learned. */
int64_t mojolearn_member_shape(int64_t family, int64_t state, int64_t *features, int64_t *outputs, int64_t *classes) {
    (void)family;
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    int fitted = st != NULL && st->fitted;
    int64_t f = st != NULL ? st->features : 0, o = st != NULL ? st->outputs : 0;
    char cls[96] = "";
    if (st != NULL) snprintf(cls, sizeof cls, "%s", st->cls);
    pthread_mutex_unlock(&g_lock);
    if (st == NULL) return dead_state(state);
    if (!fitted) {
        return stub_fail(1, "NotFittedError: This %s instance is not fitted yet. Call 'fit' with appropriate arguments "
                            "before using this estimator.", cls);
    }
    if (features != NULL) *features = f;
    if (outputs != NULL) *outputs = o;
    if (classes != NULL) *classes = 0;
    return 0;
}

/* THE FIT'S FORMS (lane w39-owners, 2026-12-12: a matrix sample_weight went from Rust and Go as rows * cols elements of
 * a plain vector): every class's method "fit" is a plain fit taking X, y and sample weights (OUTPUT_SELF), and
 * mojolearn_member_call_named RECORDS what it was sent ("member op=<op>" then "array X", "array y" and
 * "array sample_weight" as describe_array shows each: a vector of weights_len, or a described array with its shape,
 * then the keywords) and fits nothing. Read back with stub.last (the record of the last estimator call). */
/* THE METHODS EVERY CLASS ANSWERS: fit, and the three canned operations an adapter presents rows from (predict: one
 * value a row; transform: one value a row per X column; predict_proba: two values a row), and score (one number). Their
 * forms come from mojolearn_member_call_form; their dst is written 1, 2, ... by mojolearn_member_call_named. */
typedef struct {
    const char *name;
    int64_t op, inputs, output, rank;
} stub_method;
static const stub_method STUB_METHODS[] = {
    {"fit", MOJOLEARN_OP_FIT,
     MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_Y_OPTIONAL | MOJOLEARN_INPUT_WEIGHTS, MOJOLEARN_OUTPUT_SELF,
     0},
    {"predict", MOJOLEARN_OP_PREDICT, MOJOLEARN_INPUT_X, MOJOLEARN_OUTPUT_ROWS, 1},
    {"transform", MOJOLEARN_OP_TRANSFORM, MOJOLEARN_INPUT_X, MOJOLEARN_OUTPUT_ROWS, 2},
    {"predict_proba", MOJOLEARN_OP_PREDICT_PROBA, MOJOLEARN_INPUT_X, MOJOLEARN_OUTPUT_ROWS, 2},
    {"score", MOJOLEARN_OP_SCORE, MOJOLEARN_INPUT_X | MOJOLEARN_INPUT_Y | MOJOLEARN_INPUT_WEIGHTS,
     MOJOLEARN_OUTPUT_SCALAR, 0},
    /* A METHOD OUTPUT THAT EXISTS FOR SOME CALLS ONLY (kneighbors' distances under return_distance=False): query 1 of
     * PREDICT, the RESULT form; mojolearn_member_call_named mints "indices" (int64 2 x 2: 0, 1, 2, 3) and, unless the
     * keyword return_distance is given false, "distances" (float32 2 x 2: 0.5, 1.5, 2.5, 3.5); given false, no
     * distances and "@present" = {0, 1}, the core's mark (stub_kneighbors) */
    {"kneighbors", MOJOLEARN_OP_PREDICT, MOJOLEARN_INPUT_X, MOJOLEARN_OUTPUT_ROWS, 2},
};
#define STUB_N_METHODS ((int64_t)(sizeof STUB_METHODS / sizeof STUB_METHODS[0]))
#define STUB_KNEIGHBORS_QUERY 1  /* the schema's query word of kneighbors (core/schema/neighbors.json) */

/* whether a member call is the canned kneighbors (op PREDICT, a query in the flags' low word) */
static int stub_is_kneighbors(int64_t op, int64_t flags) {
    return op == MOJOLEARN_OP_PREDICT && (flags & 0xffff) != 0;
}

static const stub_method *stub_method_of(const char *method, int64_t index) {
    for (int64_t k = 0; k < STUB_N_METHODS; ++k) {
        if (method != NULL ? strcmp(method, STUB_METHODS[k].name) == 0 : index == k) return &STUB_METHODS[k];
    }
    return NULL;
}

static const stub_method *stub_method_by_op(int64_t op) {
    for (int64_t k = 0; k < STUB_N_METHODS; ++k) {
        if (STUB_METHODS[k].op == op) return &STUB_METHODS[k];
    }
    return NULL;
}

/* THE FORM OF THE COMING CALL of a canned operation (predict, transform, predict_proba): X's rows by 1, X's columns or
 * 2, float64, at the method's rank, MOJOLEARN_CALL_FORM_DST, the same rank and extents in X's terms (words 8 ..). A fit
 * output, a fit and any other operation are refused in words. */
int64_t mojolearn_member_call_form(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x,
                                   int64_t rows, int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows,
                                   int64_t y_cols, int64_t y_dtype, int64_t n_keywords, int64_t *form) {
    (void)family; (void)x; (void)x_dtype; (void)y; (void)y_cols; (void)y_dtype; (void)n_keywords;
    if (form == NULL) return stub_fail(2, "mojolearn_member_call_form: form must not be NULL");
    if (state_at(state) == NULL) return dead_state(state);
    if (stub_is_kneighbors(op, flags)) {
        /* kneighbors: the RESULT form (no dst; its outputs by name in the RESULT, the absent one marked) */
        for (int k = 0; k < MOJOLEARN_X_FORM_WORDS; ++k) form[k] = 0;
        form[0] = x != NULL ? rows : 0;
        form[1] = 2;
        form[2] = MOJOLEARN_DTYPE_F32;
        form[3] = 2;
        form[4] = form[0];
        form[5] = 2;
        form[7] = MOJOLEARN_CALL_FORM_RESULT;
        return 0;
    }
    const stub_method *m = stub_method_by_op(op);
    if (m == NULL || m->output != MOJOLEARN_OUTPUT_ROWS || (flags & 0xffff) != 0) {
        return stub_fail(1, "NotImplementedError: mojolearn stub library: no canned form for op %lld (flags %lld)",
                         (long long)op, (long long)flags);
    }
    int64_t n = x != NULL ? rows : y_rows;
    int64_t width = op == MOJOLEARN_OP_PREDICT ? 1 : op == MOJOLEARN_OP_TRANSFORM ? (cols > 0 ? cols : 1) : 2;
    for (int k = 0; k < MOJOLEARN_X_FORM_WORDS; ++k) form[k] = 0;
    form[0] = n;
    form[1] = width;
    form[2] = MOJOLEARN_DTYPE_F64;
    form[3] = m->rank;
    form[4] = n;
    form[5] = m->rank == 2 ? width : 0;
    form[7] = MOJOLEARN_CALL_FORM_DST;
    form[8] = m->rank;
    form[9] = n;
    form[10] = m->rank == 2 ? width : 0;
    return 0;
}

int64_t mojolearn_estimator_method(const char *estimator, const char *method, int64_t index, char *name_buf,
                                   int64_t name_cap, int64_t *count, int64_t *op, int64_t *fit_output,
                                   int64_t *inputs, int64_t *output, int64_t *output_dtype, int64_t *role,
                                   int64_t *query) {
    (void)estimator;
    if (count != NULL) *count = STUB_N_METHODS;
    if (method == NULL && index == -1) return 0;
    const stub_method *m = stub_method_of(method, index);
    if (m == NULL) {
        return stub_fail(1, "AttributeError: the stub estimator has no method '%s'", method != NULL ? method : "?");
    }
    if (name_buf != NULL && name_cap > (int64_t)strlen(m->name)) memcpy(name_buf, m->name, strlen(m->name) + 1);
    if (op != NULL) *op = m->op;
    if (fit_output != NULL) *fit_output = 0;
    /* fit: X, an optional y (a fit's y form is recorded: a vector [n] or an (n, 1) matrix) and sample weights */
    if (inputs != NULL) *inputs = m->inputs;
    if (output != NULL) *output = m->output;
    if (output_dtype != NULL) *output_dtype = -1;
    if (role != NULL) *role = 0;
    if (query != NULL) *query = strcmp(m->name, "kneighbors") == 0 ? STUB_KNEIGHBORS_QUERY : -1;
    return 0;
}

int64_t mojolearn_estimator_method_output(const char *estimator, const char *method, int64_t index, char *name_buf,
                                          int64_t cap, int64_t *n_outputs, int64_t *dtype, int64_t *rank) {
    (void)estimator; (void)index;
    const stub_method *m = method != NULL ? stub_method_of(method, -1) : NULL;
    if (m == NULL) {
        return stub_fail(1, "AttributeError: the stub estimator has no method '%s'", method != NULL ? method : "?");
    }
    if (strcmp(m->name, "kneighbors") == 0) {
        /* kneighbors' two outputs in the schema's order: 0 distances (float32), 1 indices (int64), both rank 2 */
        static const char *const names[2] = {"distances", "indices"};
        int64_t at = index == 1 ? 1 : 0;
        if (name_buf != NULL && cap > (int64_t)strlen(names[at])) memcpy(name_buf, names[at], strlen(names[at]) + 1);
        if (n_outputs != NULL) *n_outputs = 2;
        if (dtype != NULL) *dtype = at == 0 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_I64;
        if (rank != NULL) *rank = 2;
        return 0;
    }
    if (name_buf != NULL && cap > (int64_t)strlen(m->name)) memcpy(name_buf, m->name, strlen(m->name) + 1);
    if (n_outputs != NULL) *n_outputs = 1;
    if (dtype != NULL) *dtype = m->output == MOJOLEARN_OUTPUT_ROWS ? MOJOLEARN_DTYPE_F64 : -1;
    if (rank != NULL) *rank = m->rank;
    return 0;
}

/* THE CANNED kneighbors RESULT (stub_is_kneighbors): "indices" int64 2 x 2 = 0, 1, 2, 3 and "distances" float32 2 x 2
 * = 0.5, 1.5, 2.5, 3.5; under the keyword return_distance given false (a BOOL or INT 0) no distances, and the form field
 * "@present" = {0, 1} (one byte per output in mojolearn_estimator_method_output's order: the core's mark of an output
 * the call does not have). An adapter reads the distances absent from that mark alone. */
static int64_t stub_kneighbors(int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                               const double *numbers, const int64_t *integers) {
    int with_distances = 1;
    for (int64_t i = 0; i < n_keywords; ++i) {
        if (keywords == NULL || keywords[i] == NULL || strcmp(keywords[i], "return_distance") != 0) continue;
        if (kinds[i] == MOJOLEARN_VALUE_BOOL) with_distances = numbers != NULL && numbers[i] != 0.0;
        else if (kinds[i] == MOJOLEARN_VALUE_INT) with_distances = integers != NULL && integers[i] != 0;
    }
    fieldlist L = {0};
    static const int64_t ext[2] = {2, 2};
    if (with_distances) {
        static const float distances[4] = {0.5f, 1.5f, 2.5f, 3.5f};
        fl_add(&L, "distances", MOJOLEARN_DTYPE_F32, 2, ext, distances, (int64_t)sizeof distances);
    }
    static const int64_t indices[4] = {0, 1, 2, 3};
    fl_add(&L, "indices", MOJOLEARN_DTYPE_I64, 2, ext, indices, (int64_t)sizeof indices);
    if (!with_distances) {
        static const unsigned char present[2] = {0, 1};
        fl_vector(&L, "@present", MOJOLEARN_DTYPE_U8, 2, present);
    }
    return mint(&L);
}

int64_t mojolearn_member_call_named(int64_t family, int64_t state, int64_t op,
                                    const void *x, int64_t rows, int64_t cols, int64_t x_dtype,
                                    const void *y, int64_t y_rows, int64_t y_cols, int64_t y_dtype,
                                    const void *weights, int64_t weights_len, int64_t weights_dtype,
                                    int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                                    const double *numbers, const int64_t *integers, const char *const *texts,
                                    const double *const *tuples, const int64_t *const *handles,
                                    int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
                                    const int64_t *ranks, const int64_t *const *shapes, const int64_t *array_dtypes,
                                    int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
                                    const int64_t *const *dst_shapes, const int64_t *dst_dtypes,
                                    int64_t flags, double *value, int64_t *result) {
    (void)family; (void)n_arrays; (void)array_keys; (void)arrays; (void)ranks; (void)shapes; (void)array_dtypes;
    (void)flags;
    if (result != NULL) *result = 0;
    if (state_at(state) == NULL) return dead_state(state);
    /* a method's one dst (predict, transform, predict_proba: mojolearn_member_call_form's DST form) is written with the
     * canned values 1, 2, ... in its dtype: nothing is computed, the caller reads what it allocated */
    if (n_dst >= 1 && dsts != NULL && dsts[0] != NULL && dst_ranks != NULL && dst_shapes != NULL &&
        dst_dtypes != NULL && !(dst_dtypes[0] & MOJOLEARN_LAYOUT_STRIDED)) {
        int64_t count = 1;
        for (int64_t k = 0; k < dst_ranks[0]; ++k) count *= dst_shapes[0] != NULL ? dst_shapes[0][k] : 0;
        int64_t dt = dst_dtypes[0] & 0xff;
        int64_t item = elem_bytes(dt);
        if (item > 0) {
            for (int64_t i = 0; i < count; ++i) {
                put_elem((unsigned char *)dsts[0] + i * item, dt, (double)(i + 1), i + 1, 0);
            }
        }
    }
    if (n_keywords > 0 && kinds == NULL) {
        return stub_fail(2, "mojolearn_member_call_named: kinds must not be NULL with n_keywords %lld", (long long)n_keywords);
    }
    sbuf rec = {0};
    sb_add(&rec, "member op=%lld\n", (long long)op);
    if (x != NULL && (op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT)) {
        /* the shape mojolearn_member_shape answers after this call (a canned form of the call's own extents) */
        pthread_mutex_lock(&g_lock);
        sstate *fit_st = state_at(state);
        if (fit_st != NULL) {
            fit_st->fitted = 1;
            fit_st->features = cols > 0 ? cols : 1;
            fit_st->outputs = y_cols > 1 ? y_cols : 1;
        }
        pthread_mutex_unlock(&g_lock);
    }
    const int64_t xs[2] = {rows, cols};
    const int64_t ys[2] = {y_rows, y_cols};
    const int64_t ws[1] = {weights_len};
    if (x != NULL) describe_array(&rec, "X", x, 2, xs, x_dtype);
    if (y != NULL) {
        /* a dense y of one column marked MOJOLEARN_LAYOUT_Y_MATRIX is an (n, 1) MATRIX (header: the word shares 4096
         * with MOJOLEARN_X_TABLE, which is x's): recorded rank 2, "n x 1", and told from a vector [n], rank 1 */
        int y_matrix = !(y_dtype & MOJOLEARN_LAYOUT_STRIDED) && (y_dtype & MOJOLEARN_LAYOUT_Y_MATRIX);
        describe_array(&rec, "y", y, (y_matrix || y_cols > 1) ? 2 : 1, ys,
                       y_matrix ? (y_dtype & ~(int64_t)MOJOLEARN_LAYOUT_Y_MATRIX) : y_dtype);
    }
    if (weights != NULL) describe_array(&rec, "sample_weight", weights, 1, ws, weights_dtype);
    for (int64_t i = 0; i < n_keywords; ++i) {
        describe_value(&rec, i, keywords, kinds, numbers, integers, texts, tuples, handles);
    }
    keep_last(&rec);
    /* kept apart too (stub.last): a function call of another test thread (stub.echo) never replaces it */
    pthread_mutex_lock(&g_lock);
    free(g_member);
    g_member = (char *)malloc(rec.n + 1);
    if (g_member == NULL) abort();
    memcpy(g_member, rec.p ? rec.p : "", rec.n);
    g_member[rec.n] = 0;
    g_member_len = rec.n;
    pthread_mutex_unlock(&g_lock);
    free(rec.p);
    if (value != NULL) *value = 0.0;
    /* a fit whose X holds a missing value (a NaN, or R's NA lent with MOJOLEARN_STRIDED_INT_NA) is refused in the
     * core's words, AFTER the record is kept (stub.last still shows what arrived): an adapter that adds its own words
     * to the core's NaN refusal is checked against this one */
    if ((op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) && x_missing(x, rows, cols, x_dtype)) {
        return stub_fail(1, "ValueError: Input X contains NaN or infinity");
    }
    if (stub_is_kneighbors(op, flags) && result != NULL) {
        *result = stub_kneighbors(n_keywords, keywords, kinds, numbers, integers);
        if (*result == 0) return stub_fail(1, "RuntimeError: mojolearn stub library: no free result");
    }
    return 0;
}

int64_t mojolearn_estimator_class(int64_t state, char *buf, int64_t cap, int64_t *length) {
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    char cls[96];
    if (st != NULL) snprintf(cls, sizeof cls, "%s", st->cls);
    pthread_mutex_unlock(&g_lock);
    if (st == NULL) return dead_state(state);
    return text_out("mojolearn_estimator_class", cls, strlen(cls), buf, cap, length);
}

/* ---- MODEL FILES AND STATE BLOBS: the bytes as they arrive ------------------------------------------------------
 * The stub's model file and state blob are the same bytes: "MLSTUB1" NUL, then the class name (mojolearn_model_save /
 * _state_save of any live state, the two-call protocol: buf NULL asks the length). mojolearn_model_load / _load_as /
 * mojolearn_state_load make a state of the class the bytes name and RECORD what arrived ("load <entry> bytes=<length>
 * sum=<byte sum> class=<name> expected=<expected>": stub_last_call, and stub.last), so a test checks that a model
 * loaded from a PATH (the language reads the file) and one loaded from BYTES reach the core as the same bytes. Bytes
 * that are not the stub's are refused in the core's words. Nothing is decoded beyond the class name. */
#define STUB_FILE_MAGIC "MLSTUB1"

static int64_t file_out(int64_t state, void *buf, int64_t cap, int64_t *length, const char *what) {
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    char cls[96];
    if (st != NULL) snprintf(cls, sizeof cls, "%s", st->cls);
    pthread_mutex_unlock(&g_lock);
    if (st == NULL) return dead_state(state);
    size_t n = sizeof(STUB_FILE_MAGIC) + strlen(cls);  /* the magic, its NUL, the class name */
    if (length != NULL) *length = (int64_t)n;
    if (buf == NULL) return 0;
    if (cap < (int64_t)n) {
        return stub_fail(2, "ValueError: mojolearn core C API: %s: the buffer holds %lld bytes, the file needs %lld", what,
                         (long long)cap, (long long)n);
    }
    memcpy(buf, STUB_FILE_MAGIC, sizeof(STUB_FILE_MAGIC));
    memcpy((char *)buf + sizeof(STUB_FILE_MAGIC), cls, strlen(cls));
    return 0;
}

int64_t mojolearn_model_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length) {
    (void)family;
    return file_out(state, buf, cap, length, "mojolearn_model_save");
}

int64_t mojolearn_state_save(int64_t family, int64_t state, void *buf, int64_t cap, int64_t *length) {
    (void)family;
    return file_out(state, buf, cap, length, "mojolearn_state_save");
}

static int64_t file_class(const void *bytes, int64_t length, char *cls, size_t cap) {
    const char *b = (const char *)bytes;
    if (bytes == NULL || length < (int64_t)sizeof(STUB_FILE_MAGIC) || memcmp(b, STUB_FILE_MAGIC, sizeof(STUB_FILE_MAGIC))) {
        return stub_fail(1, "ValueError: mojolearn: the model bytes are not a model file of this library (%lld bytes)",
                         (long long)length);
    }
    size_t n = (size_t)length - sizeof(STUB_FILE_MAGIC);
    if (n == 0 || n >= cap) return stub_fail(1, "ValueError: mojolearn: the model bytes name no class");
    memcpy(cls, b + sizeof(STUB_FILE_MAGIC), n);
    cls[n] = 0;
    return 0;
}

static int64_t file_load(const char *what, const void *bytes, int64_t length, const char *expected, int64_t *family,
                         int64_t *state) {
    if (family == NULL || state == NULL) return stub_fail(2, "%s: family and state must not be NULL", what);
    sbuf rec = {0};
    uint64_t sum = 0;
    for (int64_t i = 0; bytes != NULL && i < length; ++i) sum += ((const unsigned char *)bytes)[i];
    char cls[96] = "";
    int64_t rc = file_class(bytes, length, cls, sizeof cls);
    sb_add(&rec, "load %s bytes=%lld sum=%llu class=%s expected=%s\n", what, (long long)length,
           (unsigned long long)sum, cls, expected != NULL ? expected : "");
    keep_last(&rec);
    keep_text(&g_member, &g_member_len, &rec);
    free(rec.p);
    if (rc) return rc;
    if (expected != NULL && expected[0] && strcmp(expected, cls) != 0) {
        return stub_fail(1, "TypeError: mojolearn: the model bytes hold a %s, not a %s", cls, expected);
    }
    int64_t h = state_new(cls);
    if (h == 0) return stub_fail(1, "MemoryError: the stub's state table is full");
    *family = STUB_FAMILY;
    *state = h;
    return 0;
}

int64_t mojolearn_model_load(const void *bytes, int64_t length, int64_t device, int64_t *family, int64_t *state) {
    (void)device;
    return file_load("model_load", bytes, length, NULL, family, state);
}

int64_t mojolearn_model_load_as(const void *bytes, int64_t length, int64_t device, const char *expected,
                                int64_t *family, int64_t *state) {
    (void)device;
    return file_load("model_load_as", bytes, length, expected, family, state);
}

int64_t mojolearn_state_load(const void *bytes, int64_t length, int64_t device, const char *expected, int64_t *family,
                             int64_t *state) {
    (void)device;
    return file_load("state_load", bytes, length, expected, family, state);
}

/* `device` as the core's device word, as the header states it (NULL: MOJOLEARN_DEVICE_DEFAULT; 'gpu', 'cpu'; any other
 * text or a non-text repr refused in the constructor's words): every adapter's load and construction asks it, and the
 * stub answers the word so a load from bytes or a path reaches mojolearn_model_load. A word, no computing. */
int64_t mojolearn_device_word(const char *device, int64_t is_text, int64_t *word) {
    if (word == NULL) return stub_fail(1, "ValueError: mojolearn_device_word: word is NULL");
    if (device == NULL) {
        *word = MOJOLEARN_DEVICE_DEFAULT;
        return 0;
    }
    if (is_text != 0 && strcmp(device, "gpu") == 0) {
        *word = MOJOLEARN_DEVICE_GPU;
        return 0;
    }
    if (is_text != 0 && strcmp(device, "cpu") == 0) {
        *word = MOJOLEARN_DEVICE_CPU;
        return 0;
    }
    if (is_text != 0) return stub_fail(1, "ValueError: device must be None, 'gpu' or 'cpu', got '%s'", device);
    return stub_fail(1, "ValueError: device must be None, 'gpu' or 'cpu', got %s", device);
}

/* The warnings a fit left: the stub fits nothing, so a state has none (index -1 answers *count 0; any index is
 * refused as out of range). Every pointer may be NULL, as the header states. */
int64_t mojolearn_estimator_notice(int64_t family, int64_t state, int64_t index, char *buf, int64_t cap,
                                   int64_t *length, int64_t *category, int64_t *count) {
    (void)family;
    (void)state;
    (void)buf;
    (void)cap;
    if (count != NULL) *count = 0;
    if (length != NULL) *length = 0;
    if (category != NULL) *category = 0;
    if (index < 0) return 0;
    return stub_fail(1, "IndexError: mojolearn_estimator_notice: warning %lld of 0", (long long)index);
}

int64_t mojolearn_model_format(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *len) {
    char cls[96];
    if (file_class(bytes, length, cls, sizeof cls)) return 1;
    return text_out("mojolearn_model_format", "mojolearn-stub-1", strlen("mojolearn-stub-1"), buf, cap, len);
}

int64_t mojolearn_state_class(const void *bytes, int64_t length, char *buf, int64_t cap, int64_t *length_out) {
    char cls[96];
    if (file_class(bytes, length, cls, sizeof cls)) return 1;
    return text_out("mojolearn_state_class", cls, strlen(cls), buf, cap, length_out);
}

/* A live state's index base, 0 or 1 (the stub writes no positions, so it keeps nothing): a 1-based adapter (MATLAB,
 * Julia, R) sets it on every state it makes (lane w20-forms: the first run's matlab set_params test stopped here). */
int64_t mojolearn_estimator_index_base(int64_t state, int64_t base) {
    pthread_mutex_lock(&g_lock);
    int live = state_at(state) != NULL;
    pthread_mutex_unlock(&g_lock);
    if (!live) return dead_state(state);
    if (base != 0 && base != 1) {
        return stub_fail(1, "ValueError: mojolearn_estimator_index_base: base must be 0 or 1, got %lld", (long long)base);
    }
    return 0;
}

int64_t mojolearn_estimator_closed_text(const char *estimator, char *buf, int64_t cap, int64_t *length) {
    char text[160];
    snprintf(text, sizeof text, "RuntimeError: this %s has been closed", estimator != NULL ? estimator : "estimator");
    if (buf == NULL && cap == -1) {
        if (length != NULL) *length = (int64_t)strlen(text);
        return stub_fail(1, "%s", text);
    }
    return text_out("mojolearn_estimator_closed_text", text, strlen(text), buf, cap, length);
}

int64_t mojolearn_estimator_clone(int64_t state, int64_t *family, int64_t *clone) {
    if (family == NULL || clone == NULL) return stub_fail(2, "mojolearn_estimator_clone: family and clone must not be NULL");
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st == NULL) {
        pthread_mutex_unlock(&g_lock);
        return dead_state(state);
    }
    sstate copy = *st;
    pthread_mutex_unlock(&g_lock);
    int64_t h = state_new(copy.cls);
    if (h == 0) return stub_fail(1, "MemoryError: the stub's state table is full");
    pthread_mutex_lock(&g_lock);
    sstate *to = state_at(h);
    for (int i = 0; i < copy.np; ++i) {
        param_set(to, copy.p[i].key, copy.p[i].kind, copy.p[i].number, copy.p[i].integer, copy.p[i].text);
    }
    pthread_mutex_unlock(&g_lock);
    *family = STUB_FAMILY;
    *clone = h;
    return 0;
}

int64_t mojolearn_estimator_set_params(int64_t state, int64_t n, const char *const *keys, const int64_t *kinds,
                                       const double *numbers, const int64_t *integers, const char *const *texts,
                                       const double *const *tuples, const int64_t *const *handles) {
    if (n > 0 && (keys == NULL || kinds == NULL)) {
        return stub_fail(2, "mojolearn_estimator_set_params: keys and kinds must not be NULL");
    }
    sbuf rec = {0};
    sb_add(&rec, "set_params\n");
    for (int64_t i = 0; i < n; ++i) describe_value(&rec, i, keys, kinds, numbers, integers, texts, tuples, handles);
    keep_last(&rec);
    free(rec.p);
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st == NULL) {
        pthread_mutex_unlock(&g_lock);
        return dead_state(state);
    }
    int64_t bad = refusing(n, kinds, texts);
    if (bad >= 0) {
        pthread_mutex_unlock(&g_lock);
        /* refused BEFORE any value is taken: the state is left as it was (the header's set_params rule) */
        return stub_fail(1, "ValueError: Invalid value for parameter %s of %s: the stub refuses 'refuse' (the estimator "
                            "is left as it was)", keys[bad] ? keys[bad] : "", st->cls);
    }
    store_values(st, n, keys, kinds, numbers, integers, texts);
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int64_t mojolearn_estimator_get_param(int64_t state, const char *key, int64_t *kind, double *number,
                                      int64_t *integer, char *text_buf, int64_t text_cap, int64_t *text_length,
                                      int64_t *handle) {
    if (key == NULL) return stub_fail(1, "TypeError: mojolearn_estimator_get_param: key must not be NULL");
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st == NULL) {
        pthread_mutex_unlock(&g_lock);
        return dead_state(state);
    }
    sparam found;
    int ok = 0;
    for (int i = 0; i < st->np; ++i) {
        if (strcmp(st->p[i].key, key) == 0) {
            found = st->p[i];
            found.text = st->p[i].text != NULL ? strdup(st->p[i].text) : NULL;
            ok = 1;
        }
    }
    char cls[96];
    snprintf(cls, sizeof cls, "%s", st->cls);
    pthread_mutex_unlock(&g_lock);
    if (!ok) return stub_fail(1, "KeyError: '%s' is not a parameter of %s (the stub knows the values it was given)", key, cls);
    if (kind != NULL) *kind = found.kind;
    if (number != NULL) *number = found.number;
    if (integer != NULL) *integer = found.integer;
    if (handle != NULL) *handle = 0;
    const char *t = found.text != NULL ? found.text : "";
    int64_t rc = text_out("mojolearn_estimator_get_param", t, found.text != NULL ? strlen(t) : 0, text_buf, text_cap,
                          text_length);
    free(found.text);
    return rc;
}

int64_t mojolearn_estimator_param_names(int64_t state, int64_t deep, char *buf, int64_t cap, int64_t *length,
                                        int64_t *count) {
    (void)deep;
    sbuf b = {0};
    sb_reserve(&b, 0);
    b.p[0] = 0;
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st == NULL) {
        pthread_mutex_unlock(&g_lock);
        free(b.p);
        return dead_state(state);
    }
    for (int i = 0; i < st->np; ++i) {
        if (i) sb_raw(&b, "\x1f", 1);
        sb_raw(&b, st->p[i].key, strlen(st->p[i].key));
    }
    int np = st->np;
    pthread_mutex_unlock(&g_lock);
    if (count != NULL) *count = np;
    int64_t rc = text_out("mojolearn_estimator_param_names", b.p, b.n, buf, cap, length);
    free(b.p);
    return rc;
}

/* get_params as the core writes it: one field per key (an int I64, a float F64, a bool BOOL, a text TEXT, None NONE) */
/* THE VERIFY'S FORMS: mojolearn_verify_run answers a canned two-lane report in the header's row form (the manifest's
 * "verify_report" fields: lane, kind, outcome, digest, expected, text, one element per lane), its second lane DIFFERS
 * under MOJOLEARN_VERIFY_FLAG_TAMPER, and records "verify_run lane=<l> flags=<f>" (stub_last_call and stub.last), so a
 * forms case checks that each adapter's verify entry passes the lane and the tamper flag and reads every row.
 * mojolearn_verify_coverage answers one canned row of the "verify_coverage" fields. Nothing is verified. */
static void verify_texts(fieldlist *L, const char *name, const char *a, const char *b) {
    const char *v[2] = {a, b};
    fl_texts(L, name, v, 2, 0);
}

/* The lane of a verify test by name, as the canned report names them: "StubEstimator" 0, "stub.function" 1; any other
 * name refused in the core's KeyError form. Records "verify_find <name>" (stub_last_call), so a forms case checks that
 * an adapter's verify passes the test's name as given. */
int64_t mojolearn_verify_find(const char *name, int64_t *lane) {
    if (name == NULL || lane == NULL) return stub_fail(2, "mojolearn_verify_find: name and lane must not be NULL");
    sbuf rec = {0};
    sb_add(&rec, "verify_find %s\n", name);
    keep_last(&rec);
    keep_text(&g_member, &g_member_len, &rec); /* (stub.last too, as verify_run's record) */
    free(rec.p);
    if (strcmp(name, "StubEstimator") == 0) *lane = 0;
    else if (strcmp(name, "stub.function") == 0) *lane = 1;
    else return stub_fail(1, "KeyError: no verify test named '%s'", name);
    return 0;
}

int64_t mojolearn_verify_run(int64_t lane, int64_t flags, int64_t *result) {
    if (result == NULL) return stub_fail(2, "mojolearn_verify_run: result must not be NULL");
    *result = 0;
    sbuf rec = {0};
    sb_add(&rec, "verify_run lane=%lld flags=%lld\n", (long long)lane, (long long)flags);
    keep_last(&rec);
    keep_text(&g_member, &g_member_len, &rec);
    free(rec.p);
    if (flags != 0 && flags != MOJOLEARN_VERIFY_FLAG_TAMPER) {
        return stub_fail(1, "ValueError: mojolearn_verify_run: flags %lld is no verify flag", (long long)flags);
    }
    const int tamper = flags == MOJOLEARN_VERIFY_FLAG_TAMPER;
    static const char a64[] = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    static const char b64[] = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    fieldlist L = {0};
    verify_texts(&L, "lane", "StubEstimator", "stub.function");
    const int64_t kinds[2] = {MOJOLEARN_VERIFY_KIND_ESTIMATOR, MOJOLEARN_VERIFY_KIND_FUNCTION};
    const int64_t outcomes[2] = {MOJOLEARN_VERIFY_OUTCOME_MATCHED,
                                 tamper ? MOJOLEARN_VERIFY_OUTCOME_DIFFERS : MOJOLEARN_VERIFY_OUTCOME_MATCHED};
    fl_vector(&L, "kind", MOJOLEARN_DTYPE_I64, 2, kinds);
    fl_vector(&L, "outcome", MOJOLEARN_DTYPE_I64, 2, outcomes);
    verify_texts(&L, "digest", a64, tamper ? b64 : a64);
    verify_texts(&L, "expected", a64, a64);
    verify_texts(&L, "text", "", tamper ? "stub tamper" : "");
    *result = mint(&L);
    return 0;
}

int64_t mojolearn_verify_coverage(int64_t *result) {
    if (result == NULL) return stub_fail(2, "mojolearn_verify_coverage: result must not be NULL");
    *result = 0;
    sbuf rec = {0};
    sb_add(&rec, "verify_coverage\n");
    keep_last(&rec);
    keep_text(&g_member, &g_member_len, &rec);
    free(rec.p);
    fieldlist L = {0};
    const char *name[1] = {"StubEstimator"};
    const char *empty[1] = {""};
    const int64_t zero[1] = {0}, one[1] = {1};
    fl_texts(&L, "name", name, 1, 0);
    fl_vector(&L, "kind", MOJOLEARN_DTYPE_I64, 1, zero);
    fl_vector(&L, "lane", MOJOLEARN_DTYPE_I64, 1, one);
    fl_vector(&L, "fixture", MOJOLEARN_DTYPE_I64, 1, one);
    fl_vector(&L, "digest", MOJOLEARN_DTYPE_I64, 1, one);
    fl_vector(&L, "reference", MOJOLEARN_DTYPE_I64, 1, one);
    fl_texts(&L, "why", empty, 1, 0);
    fl_vector(&L, "covered", MOJOLEARN_DTYPE_I64, 1, one);
    fl_texts(&L, "covered_by", name, 1, 0);
    *result = mint(&L);
    return 0;
}

int64_t mojolearn_estimator_get_params(int64_t state, int64_t deep, int64_t *result) {
    (void)deep;
    if (result == NULL) return stub_fail(2, "mojolearn_estimator_get_params: result must not be NULL");
    *result = 0;
    fieldlist L = {0};
    pthread_mutex_lock(&g_lock);
    sstate *st = state_at(state);
    if (st == NULL) {
        pthread_mutex_unlock(&g_lock);
        return dead_state(state);
    }
    for (int i = 0; i < st->np; ++i) {
        const sparam *p = &st->p[i];
        switch (p->kind) {
        case MOJOLEARN_VALUE_INT: fl_scalar_i64(&L, p->key, p->integer); break;
        case MOJOLEARN_VALUE_BOOL: {
            unsigned char b = p->number != 0.0;
            fl_add(&L, p->key, MOJOLEARN_DTYPE_BOOL, 0, NULL, &b, 1);
            break;
        }
        case MOJOLEARN_VALUE_TEXT: fl_text1(&L, p->key, p->text ? p->text : "", p->text ? strlen(p->text) : 0); break;
        case MOJOLEARN_VALUE_NONE: fl_add(&L, p->key, MOJOLEARN_DTYPE_NONE, 0, NULL, NULL, 0); break;
        default: fl_scalar_f64(&L, p->key, p->number); break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    int64_t form = MOJOLEARN_RESULT_FORM_FIELDS;  /* a mapping, also of one key */
    fl_add(&L, "@form", MOJOLEARN_DTYPE_I64, 0, NULL, &form, 8);
    *result = mint(&L);
    return 0;
}

int64_t mojolearn_estimator_get_params_read(int64_t state, int64_t deep, int64_t *result, int64_t *form,
                                            int64_t *words, int64_t n_fields, char *names, int64_t names_cap) {
    if (form == NULL) return stub_fail(2, "mojolearn_estimator_get_params_read: form must not be NULL");
    int64_t rc = mojolearn_estimator_get_params(state, deep, result);
    if (rc) return rc;
    return mojolearn_result_read(*result, form, words, n_fields, names, names_cap);
}

/* ---- the functions ----------------------------------------------------------------------------------------------- */

typedef struct {
    const char *name;
    int64_t kind, dtype, rank, form;
    int64_t ext[2];
    int64_t answer_rank;  /* a schema function's RESULT output: the rank of its canned field (1 or 2) */
    int64_t sparse;       /* a schema function's output the manifest declares sparse: the dotted CSR fields */
} sout;

typedef struct {
    const char *path;
    int n_arrays;
    int n_outputs;
    const sout *outs;
    const char *const *array_names;  /* NULL: the stub's own "a", "b" */
    const int64_t *array_optional;   /* NULL: every one optional */
    int schema;                      /* a function of the schema's (the generated table): its call is recorded for stub.last */
} sfunc;

static const char *const STUB_ARRAY_NAMES[] = {"a", "b"};

/* THE SCHEMA'S FUNCTIONS (the typed entries the forms test calls): the generated companion file
 * (tools/ops/gen_capi_stub.py --manifest, from capi/mojolearn_api.json by adapter_templates/plan.py
 * `forms_answerable_functions`)
 * answers these, ONE function per distinct signature shape; the stub answers each by its real path, with its real
 * array names, and its declared outputs in canned forms: a scalar 1.0 (MOJOLEARN_CALL_FORM_SCALAR), any other output
 * kept in the RESULT (MOJOLEARN_CALL_FORM_RESULT) as 1, 2, ... of its dtype at rank 1 ([2]) or 2 ([2, 2]). It computes
 * nothing; the call's record is kept for stub.last. */
int64_t stub_schema_count(void);
const char *stub_schema_path(int64_t f);
int64_t stub_schema_n_arrays(int64_t f);
const char *stub_schema_array(int64_t f, int64_t k, int64_t *optional);
int64_t stub_schema_n_outputs(int64_t f);
const char *stub_schema_output(int64_t f, int64_t k, int64_t *kind, int64_t *dtype, int64_t *rank);
int64_t stub_schema_output_sparse(int64_t f, int64_t k);

#define K_SCALAR MOJOLEARN_OUTPUT_KIND_SCALAR
#define K_ARRAY MOJOLEARN_OUTPUT_KIND_ARRAY
#define K_DATA MOJOLEARN_OUTPUT_KIND_DATA
#define F_DST MOJOLEARN_CALL_FORM_DST
#define F_RES MOJOLEARN_CALL_FORM_RESULT
#define F_NONE MOJOLEARN_CALL_FORM_NONE
#define F_SCALAR MOJOLEARN_CALL_FORM_SCALAR

static const sout OUT_ECHO[] = {{"call", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}}};
/* (lane w39-owners) stub.last: the record of the last estimator call (an estimator's fit), not replaced by this one */
static const sout OUT_LAST[] = {{"call", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}}};
static const sout OUT_DTYPES[] = {
    {"f32", K_DATA, MOJOLEARN_DTYPE_F32, -1, F_RES, {0, 0}},   {"f64", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}},
    {"i32", K_DATA, MOJOLEARN_DTYPE_I32, -1, F_RES, {0, 0}},   {"i64", K_DATA, MOJOLEARN_DTYPE_I64, -1, F_RES, {0, 0}},
    {"u8", K_DATA, MOJOLEARN_DTYPE_U8, -1, F_RES, {0, 0}},     {"f16", K_DATA, MOJOLEARN_DTYPE_F16, -1, F_RES, {0, 0}},
    {"bf16", K_DATA, MOJOLEARN_DTYPE_BF16, -1, F_RES, {0, 0}}, {"i8", K_DATA, MOJOLEARN_DTYPE_I8, -1, F_RES, {0, 0}},
    {"i16", K_DATA, MOJOLEARN_DTYPE_I16, -1, F_RES, {0, 0}},   {"u16", K_DATA, MOJOLEARN_DTYPE_U16, -1, F_RES, {0, 0}},
    {"u32", K_DATA, MOJOLEARN_DTYPE_U32, -1, F_RES, {0, 0}},   {"u64", K_DATA, MOJOLEARN_DTYPE_U64, -1, F_RES, {0, 0}},
    {"bool", K_DATA, MOJOLEARN_DTYPE_BOOL, -1, F_RES, {0, 0}}, {"c64", K_DATA, MOJOLEARN_DTYPE_C64, -1, F_RES, {0, 0}},
    {"c128", K_DATA, MOJOLEARN_DTYPE_C128, -1, F_RES, {0, 0}}, {"text", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}},
    {"datetime", K_DATA, MOJOLEARN_DTYPE_DATETIME, -1, F_RES, {0, 0}},
    {"timedelta", K_DATA, MOJOLEARN_DTYPE_TIMEDELTA, -1, F_RES, {0, 0}},
    {"none", K_DATA, MOJOLEARN_DTYPE_NONE, -1, F_RES, {0, 0}},
};
static const sout OUT_RANKS[] = {
    {"r0", K_SCALAR, MOJOLEARN_DTYPE_F64, 0, F_SCALAR, {0, 0}}, {"r1", K_ARRAY, MOJOLEARN_DTYPE_F64, 1, F_DST, {3, 0}},
    {"r2", K_ARRAY, MOJOLEARN_DTYPE_F32, 2, F_DST, {2, 3}},     {"r3", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}},
    {"absent", K_ARRAY, -1, 0, F_NONE, {0, 0}},                 {"zw", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}},
};
static const sout OUT_SPARSE[] = {{"m", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}}};
static const sout OUT_NESTED[] = {{"a", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}},
                                  {"b", K_DATA, MOJOLEARN_DTYPE_F64, -1, F_RES, {0, 0}}};
static const sout OUT_STATE[] = {{"model", K_SCALAR, MOJOLEARN_DTYPE_I64, 0, F_SCALAR, {0, 0}}};
static const sout OUT_WARN[] = {{"value", K_SCALAR, MOJOLEARN_DTYPE_F64, 0, F_SCALAR, {0, 0}}};
static const sout OUT_REFUSE[] = {{"value", K_SCALAR, MOJOLEARN_DTYPE_F64, 0, F_SCALAR, {0, 0}}};
static const sout OUT_BYTES[] = {{"items", K_DATA, MOJOLEARN_DTYPE_U8, -1, F_RES, {0, 0}}};
static const sout OUT_LABELS[] = {{"fixed", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}},
                                  {"objects", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}}};

/* stub.form: the record of the last sizing call (mojolearn_function_call_form), not replaced by its own */
static const sout OUT_FORM[] = {{"call", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}}};
/* stub.big_state: a NEW state of class KMeans whose handle is above 2^54 (no float64 holds it): its exact int64 word in
 * the RESULT field "model", its double (another handle) in `values` */
static const sout OUT_BIG_STATE[] = {{"model", K_SCALAR, MOJOLEARN_DTYPE_I64, 0, F_SCALAR, {0, 0}}};
/* stub.counts: the live states and the frees of a handle that was not live (stub_live_states, stub_double_frees) */
/* stub.made: the record of the last mojolearn_estimator_new_framework (the framework, model, mode and the values) */
static const sout OUT_MADE[] = {{"call", K_DATA, MOJOLEARN_DTYPE_TEXT, -1, F_RES, {0, 0}}};
static const sout OUT_COUNTS[] = {{"live", K_SCALAR, MOJOLEARN_DTYPE_I64, 0, F_SCALAR, {0, 0}},
                                  {"double_frees", K_SCALAR, MOJOLEARN_DTYPE_I64, 0, F_SCALAR, {0, 0}}};

#define N_OF(a) ((int)(sizeof(a) / sizeof((a)[0])))
enum { FN_ECHO, FN_DTYPES, FN_RANKS, FN_SPARSE, FN_NESTED, FN_STATE, FN_WARN, FN_REFUSE, FN_BYTES, FN_LABELS, FN_LAST,
       FN_FORM, FN_BIG_STATE, FN_COUNTS, FN_MADE, FN_COUNT };
static const sfunc FUNCS[FN_COUNT] = {
    {"stub.echo", 2, N_OF(OUT_ECHO), OUT_ECHO, NULL, NULL, 0},
    {"stub.dtypes", 0, N_OF(OUT_DTYPES), OUT_DTYPES, NULL, NULL, 0},
    {"stub.ranks", 0, N_OF(OUT_RANKS), OUT_RANKS, NULL, NULL, 0},
    {"stub.sparse", 0, N_OF(OUT_SPARSE), OUT_SPARSE, NULL, NULL, 0},
    {"stub.nested", 0, N_OF(OUT_NESTED), OUT_NESTED, NULL, NULL, 0},
    {"stub.state", 0, N_OF(OUT_STATE), OUT_STATE, NULL, NULL, 0},
    {"stub.warn", 0, N_OF(OUT_WARN), OUT_WARN, NULL, NULL, 0},
    {"stub.refuse", 0, N_OF(OUT_REFUSE), OUT_REFUSE, NULL, NULL, 0},
    {"stub.bytes", 0, N_OF(OUT_BYTES), OUT_BYTES, NULL, NULL, 0},
    {"stub.labels", 0, N_OF(OUT_LABELS), OUT_LABELS, NULL, NULL, 0},
    {"stub.last", 0, N_OF(OUT_LAST), OUT_LAST, NULL, NULL, 0},
    {"stub.form", 0, N_OF(OUT_FORM), OUT_FORM, NULL, NULL, 0},
    {"stub.big_state", 0, N_OF(OUT_BIG_STATE), OUT_BIG_STATE, NULL, NULL, 0},
    {"stub.counts", 0, N_OF(OUT_COUNTS), OUT_COUNTS, NULL, NULL, 0},
    {"stub.made", 0, N_OF(OUT_MADE), OUT_MADE, NULL, NULL, 0},
};

/* the schema's functions, built once from the generated table (ids FN_COUNT ..) */
static sfunc *g_schema = NULL;
static int64_t g_schema_n = 0;
static pthread_once_t g_schema_once = PTHREAD_ONCE_INIT;

static void schema_build(void) {
    int64_t n = stub_schema_count();
    if (n <= 0) return;
    sfunc *t = (sfunc *)calloc((size_t)n, sizeof(sfunc));
    if (t == NULL) abort();
    for (int64_t f = 0; f < n; ++f) {
        int64_t na = stub_schema_n_arrays(f), no = stub_schema_n_outputs(f);
        const char **names = (const char **)calloc((size_t)(na > 0 ? na : 1), sizeof(char *));
        int64_t *optional = (int64_t *)calloc((size_t)(na > 0 ? na : 1), sizeof(int64_t));
        sout *outs = (sout *)calloc((size_t)(no > 0 ? no : 1), sizeof(sout));
        if (names == NULL || optional == NULL || outs == NULL) abort();
        for (int64_t k = 0; k < na; ++k) names[k] = stub_schema_array(f, k, &optional[k]);
        for (int64_t k = 0; k < no; ++k) {
            int64_t kind = 0, dtype = 0, rank = 0;
            outs[k].name = stub_schema_output(f, k, &kind, &dtype, &rank);
            outs[k].kind = kind;
            outs[k].dtype = dtype;
            if (kind == K_SCALAR) {
                outs[k].rank = 0;
                outs[k].form = F_SCALAR;
            } else {
                outs[k].rank = -1;  /* data-sized: read from the RESULT by name */
                outs[k].form = F_RES;
                outs[k].answer_rank = rank == 2 ? 2 : 1;
                outs[k].sparse = stub_schema_output_sparse(f, k);
            }
        }
        t[f].path = stub_schema_path(f);
        t[f].n_arrays = (int)na;
        t[f].n_outputs = (int)no;
        t[f].outs = outs;
        t[f].array_names = names;
        t[f].array_optional = optional;
        t[f].schema = 1;
    }
    g_schema = t;
    g_schema_n = n;
}

static int64_t func_total(void) {
    pthread_once(&g_schema_once, schema_build);
    return FN_COUNT + g_schema_n;
}

static const sfunc *func_at(int64_t id) {
    int64_t total = func_total();
    if (id >= 0 && id < FN_COUNT) return &FUNCS[id];
    if (id >= FN_COUNT && id < total) return &g_schema[id - FN_COUNT];
    return NULL;
}

static int64_t bad_function(int64_t id) {
    return stub_fail(2, "mojolearn core C API: function %lld is not a function of this library (0 .. %lld)",
                     (long long)id, (long long)(func_total() - 1));
}

int64_t mojolearn_function_count(void) { return func_total(); }

int64_t mojolearn_function_name(int64_t index, char *buf, int64_t cap, int64_t *length) {
    const sfunc *f = func_at(index);
    if (f == NULL) return bad_function(index);
    return text_out("mojolearn_function_name", f->path, strlen(f->path), buf, cap, length);
}

int64_t mojolearn_function_find(const char *name, int64_t *function) {
    if (name == NULL || function == NULL) return stub_fail(2, "mojolearn_function_find: name and function must not be NULL");
    int64_t total = func_total();
    for (int64_t i = 0; i < total; ++i) {
        if (strcmp(func_at(i)->path, name) == 0) {
            *function = i;
            return 0;
        }
    }
    return stub_fail(1, "NotImplementedError: mojolearn stub library: no function '%s' (the stub answers its own "
                        "stub.* functions and the schema functions the forms test calls)", name);
}

int64_t mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays, int64_t *n_outputs,
                                    int64_t *devices, int64_t *modes, int64_t *flags) {
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (n_params != NULL) *n_params = 0;
    if (n_arrays != NULL) *n_arrays = f->n_arrays;
    if (n_outputs != NULL) *n_outputs = f->n_outputs;
    if (devices != NULL) *devices = (int64_t)1 << MOJOLEARN_DEVICE_CPU;
    if (modes != NULL) *modes = ((int64_t)1 << MOJOLEARN_MODE_IDENTICAL) | ((int64_t)1 << MOJOLEARN_MODE_FAST);
    if (flags != NULL) *flags = 0;
    return 0;
}

int64_t mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *dtypes,
                                 int64_t *rank, int64_t *optional) {
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (index < 0 || index >= f->n_arrays) {
        return stub_fail(2, "mojolearn_function_array: index %lld is not an array of %s", (long long)index, f->path);
    }
    const char *name = f->array_names != NULL ? f->array_names[index] : STUB_ARRAY_NAMES[index];
    if (dtypes != NULL) *dtypes = 0x7fffffff;
    if (rank != NULL) *rank = MOJOLEARN_FUNCTION_RANK_ANY;
    if (optional != NULL) *optional = f->array_optional != NULL ? f->array_optional[index] : 1;
    size_t n = strlen(name);
    if (name_buf != NULL && cap > (int64_t)n) {
        memcpy(name_buf, name, n + 1);
    }
    return 0;
}

int64_t mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *length,
                                  int64_t *kind, int64_t *dtype, int64_t *rank) {
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (index < 0 || index >= f->n_outputs) {
        return stub_fail(2, "mojolearn_function_output: index %lld is not an output of %s", (long long)index, f->path);
    }
    const sout *o = &f->outs[index];
    if (kind != NULL) *kind = o->kind;
    if (dtype != NULL) *dtype = o->dtype;
    if (rank != NULL) *rank = o->rank;
    return text_out("mojolearn_function_output", o->name, strlen(o->name), name_buf, cap, length);
}

/* each output's size and form: dst_ranks / dst_dtypes one word each, dst_shapes 8 each, dst_forms one each */
static void size_outputs(const sfunc *f, int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes,
                         int64_t *dst_forms) {
    for (int k = 0; k < f->n_outputs; ++k) {
        const sout *o = &f->outs[k];
        if (dst_ranks != NULL) dst_ranks[k] = o->rank;
        if (dst_dtypes != NULL) dst_dtypes[k] = o->dtype;
        if (dst_forms != NULL) dst_forms[k] = o->form;
        if (dst_shapes != NULL) {
            for (int a = 0; a < 8; ++a) dst_shapes[8 * k + a] = (a < 2 && o->rank > a) ? o->ext[a] : 0;
        }
    }
}

int64_t mojolearn_function_outputs(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                   const double *numbers, const int64_t *integers, const char *const *texts,
                                   const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                   const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                                   int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes) {
    (void)n; (void)keys; (void)kinds; (void)numbers; (void)integers; (void)texts; (void)tuples; (void)handles;
    (void)n_arrays; (void)array_keys; (void)ranks; (void)shapes;
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (dst_ranks == NULL || dst_shapes == NULL || dst_dtypes == NULL) {
        return stub_fail(2, "mojolearn_function_outputs: dst_ranks, dst_shapes and dst_dtypes must not be NULL");
    }
    size_outputs(f, dst_ranks, dst_shapes, dst_dtypes, NULL);
    return 0;
}

int64_t mojolearn_function_output_dtypes(int64_t function, int64_t n_arrays, const char *const *array_keys,
                                         const int64_t *array_dtypes, int64_t n_dst, int64_t *dst_dtypes) {
    (void)n_arrays; (void)array_keys; (void)array_dtypes; (void)n_dst; (void)dst_dtypes;
    return func_at(function) != NULL ? 0 : bad_function(function);
}

int64_t mojolearn_function_call_form(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                     const double *numbers, const int64_t *integers, const char *const *texts,
                                     const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                     const char *const *array_keys, const int64_t *ranks,
                                     const int64_t *const *shapes, const int64_t *array_dtypes, int64_t *dst_ranks,
                                     int64_t *dst_shapes, int64_t *dst_dtypes, int64_t *dst_forms) {
    (void)n; (void)keys; (void)kinds; (void)numbers; (void)integers; (void)texts; (void)tuples; (void)handles;
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (function != FN_FORM) {
        /* THE SIZING CALL'S RECORD (stub.form): the call takes no data, so each array is its key, rank, extents and the
         * dtype word as given; "dtype=" names the word's low byte (a bare MOJOLEARN_LAYOUT_STRIDED word reads F32:
         * the core cannot read a descriptor here), "strided=1" marks the bit */
        sbuf rec = {0};
        sb_add(&rec, "form %s\n", f->path);
        for (int64_t i = 0; i < n_arrays; ++i) {
            int64_t r = ranks != NULL ? ranks[i] : 0;
            int64_t word = array_dtypes != NULL ? array_dtypes[i] : -1;
            static const int64_t no_shape[8] = {0};
            const int64_t *ext = (shapes != NULL && shapes[i] != NULL) ? shapes[i] : no_shape;
            sb_add(&rec, "array %s", array_keys != NULL && array_keys[i] != NULL ? array_keys[i] : "");
            describe_shape(&rec, r < 0 ? 0 : (r > 8 ? 8 : r), ext);
            sb_add(&rec, " dtype=%s%s\n", word >= 0 ? dtype_name(word & 255) : "NONE",
                   (word >= 0 && (word & MOJOLEARN_LAYOUT_STRIDED)) ? " strided=1" : "");
        }
        keep_text(&g_form, &g_form_len, &rec);
        free(rec.p);
    }
    if (f->n_outputs > 0 && (dst_ranks == NULL || dst_shapes == NULL || dst_dtypes == NULL || dst_forms == NULL)) {
        return stub_fail(2, "mojolearn_function_call_form: dst_ranks, dst_shapes, dst_dtypes and dst_forms must not be NULL");
    }
    size_outputs(f, dst_ranks, dst_shapes, dst_dtypes, dst_forms);
    return 0;
}

/* the canned fields of each function's RESULT */
static int64_t answer(int64_t id, fieldlist *L, int64_t n, const char *const *keys, const int64_t *kinds,
                      const double *numbers, const int64_t *integers, const char *const *texts, const sbuf *rec) {
    switch (id) {
    case FN_ECHO:
        fl_text1(L, "call", rec->p ? rec->p : "", rec->n);
        return 0;
    case FN_LAST: {
        /* the record of the last estimator call (mojolearn_member_call_named: a fit's X, y and weights), copied under
         * the lock; this call's own record is not kept (mojolearn_function_call) */
        pthread_mutex_lock(&g_lock);
        size_t n_last = g_member_len;
        char *copy = (char *)malloc(n_last + 1);
        if (copy == NULL) abort();
        memcpy(copy, g_member ? g_member : "", n_last);
        pthread_mutex_unlock(&g_lock);
        fl_text1(L, "call", copy, n_last);
        free(copy);
        return 0;
    }
    case FN_DTYPES: {
        const float f32[] = {1.5f, -2.0f};
        const double f64[] = {1.5, -2.0};
        const int32_t i32[] = {7, -3};
        const int64_t i64[] = {(int64_t)1 << 40, -3};
        const uint8_t u8[] = {0, 255};
        const uint16_t f16[] = {0x3e00, 0xc000};  /* 1.5, -2.0 */
        const uint16_t bf16[] = {0x3fc0, 0xc000}; /* 1.5, -2.0 */
        const int8_t i8[] = {-128, 127};
        const int16_t i16[] = {-32768, 32767};
        const uint16_t u16[] = {0, 65535};
        const uint32_t u32[] = {0, 4294967295u};
        const uint64_t u64[] = {0, 18446744073709551615ull};
        const uint8_t b[] = {1, 0};
        const float c64[] = {1.0f, 2.0f, 3.0f, -4.0f};
        const double c128[] = {1.0, 2.0, 3.0, -4.0};
        const char *text[] = {"a", "bc", ""};
        const int64_t secs[] = {0, 86400};
        const int64_t ms10[] = {10, -5};
        fl_vector(L, "f32", MOJOLEARN_DTYPE_F32, 2, f32);
        fl_vector(L, "f64", MOJOLEARN_DTYPE_F64, 2, f64);
        fl_vector(L, "i32", MOJOLEARN_DTYPE_I32, 2, i32);
        fl_vector(L, "i64", MOJOLEARN_DTYPE_I64, 2, i64);
        fl_vector(L, "u8", MOJOLEARN_DTYPE_U8, 2, u8);
        fl_vector(L, "f16", MOJOLEARN_DTYPE_F16, 2, f16);
        fl_vector(L, "bf16", MOJOLEARN_DTYPE_BF16, 2, bf16);
        fl_vector(L, "i8", MOJOLEARN_DTYPE_I8, 2, i8);
        fl_vector(L, "i16", MOJOLEARN_DTYPE_I16, 2, i16);
        fl_vector(L, "u16", MOJOLEARN_DTYPE_U16, 2, u16);
        fl_vector(L, "u32", MOJOLEARN_DTYPE_U32, 2, u32);
        fl_vector(L, "u64", MOJOLEARN_DTYPE_U64, 2, u64);
        fl_vector(L, "bool", MOJOLEARN_DTYPE_BOOL, 2, b);
        fl_vector(L, "c64", MOJOLEARN_DTYPE_C64, 2, c64);
        fl_vector(L, "c128", MOJOLEARN_DTYPE_C128, 2, c128);
        fl_texts(L, "text", text, 3, 0);
        fl_vector(L, "datetime", MOJOLEARN_DTYPE_DATETIME, 2, secs)->unit = 7 | (1 << 8);
        fl_vector(L, "timedelta", MOJOLEARN_DTYPE_TIMEDELTA, 2, ms10)->unit = 8 | (10 << 8);
        fl_add(L, "none", MOJOLEARN_DTYPE_NONE, 0, NULL, NULL, 0);
        return 0;
    }
    case FN_RANKS: {
        const double r3[] = {0, 1, 2, 3, 4, 5, 6, 7};
        const int64_t e3[] = {2, 2, 2};
        const int64_t ez[] = {2, 0};
        const uint8_t present[] = {1, 1, 1, 1, 0, 1};
        fl_add(L, "r3", MOJOLEARN_DTYPE_F64, 3, e3, r3, sizeof r3);
        fl_add(L, "zw", MOJOLEARN_DTYPE_F64, 2, ez, NULL, 0);
        fl_vector(L, "@present", MOJOLEARN_DTYPE_U8, 6, present);
        return 0;
    }
    case FN_SPARSE: {
        const double data[] = {1, 2, 3};
        const int64_t indices[] = {0, 2, 1};
        const int64_t indptr[] = {0, 2, 3};
        const int64_t shape[] = {2, 3};
        fl_vector(L, "m.data", MOJOLEARN_DTYPE_F64, 3, data);
        fl_vector(L, "m.indices", MOJOLEARN_DTYPE_I64, 3, indices);
        fl_vector(L, "m.indptr", MOJOLEARN_DTYPE_I64, 3, indptr);
        fl_vector(L, "m.shape", MOJOLEARN_DTYPE_I64, 2, shape);
        return 0;
    }
    case FN_NESTED: {
        const double a0[] = {1, 2};
        const char *path[] = {"a"};
        const int64_t forms[] = {MOJOLEARN_NESTING_TUPLE};
        const int64_t counts[] = {2};
        fl_vector(L, "a.0", MOJOLEARN_DTYPE_F64, 2, a0);
        fl_text1(L, "a.1", "x", 1);
        fl_scalar_i64(L, "b.k", 7);
        fl_scalar_f64(L, "b.m", 2.5);
        fl_texts(L, "@nesting", path, 1, 0);
        fl_vector(L, "@nesting_forms", MOJOLEARN_DTYPE_I64, 1, forms);
        fl_vector(L, "@nesting_counts", MOJOLEARN_DTYPE_I64, 1, counts);
        return 0;
    }
    case FN_STATE:
        return 0;  /* (its one output is the scalar handle word, written into `values` by the call) */
    case FN_WARN: {
        const char *notes[] = {"stub warning one", "stub warning two"};
        const int64_t cats[] = {1, 2};
        fl_texts(L, "notices", notes, 2, 0);
        fl_vector(L, "notice_categories", MOJOLEARN_DTYPE_I64, 2, cats);
        return 0;
    }
    case FN_REFUSE: {
        int64_t k = find_key(n, keys, "kind");
        const char *word = (k >= 0 && texts != NULL && texts[k] != NULL) ? texts[k] : "ValueError";
        int64_t fi = find_key(n, keys, "field");
        int field = fi >= 0 && ((numbers != NULL && numbers[fi] != 0.0) || (integers != NULL && integers[fi] != 0));
        const char *tail = field ? "\n@stub_field: forty-two" : "";
        /* (lane w22-tools) a BOOL / INT value `problems` true adds the core's two "@problem" line forms: a parameter's
         * (name, op, why) and a value's (an empty op: MOJOLEARN_DTYPE_NONE in the RESULT's "problems" tuple) */
        int64_t pi = find_key(n, keys, "problems");
        int probs = pi >= 0 && ((numbers != NULL && numbers[pi] != 0.0) || (integers != NULL && integers[pi] != 0));
        const char *ptail = probs ? "\n@problem: alpha\t>\tmust be > 0\n@problem: beta\t\tis not a number" : "";
        (void)kinds;
        if (word[0] == 0) return stub_fail(1, "stub refusal with no class word%s%s", tail, ptail);
        return stub_fail(1, "%s: stub refusal of kind %s%s%s", word, word, tail, ptail);
    }
    case FN_BYTES: {
        const char *path[] = {"items"};
        const int64_t forms[] = {MOJOLEARN_NESTING_LIST};
        const int64_t counts[] = {2};
        const int64_t three = 3, zero = 0;
        fl_add(L, "items.0", MOJOLEARN_DTYPE_U8, 1, &three, "a\0b", 3)->unit = MOJOLEARN_FIELD_BYTES;
        fl_add(L, "items.1", MOJOLEARN_DTYPE_U8, 1, &zero, NULL, 0)->unit = MOJOLEARN_FIELD_BYTES;
        fl_texts(L, "@nesting", path, 1, 0);
        fl_vector(L, "@nesting_forms", MOJOLEARN_DTYPE_I64, 1, forms);
        fl_vector(L, "@nesting_counts", MOJOLEARN_DTYPE_I64, 1, counts);
        return 0;
    }
    case FN_LABELS: {
        const char *labels[] = {"cat", "dog"};
        fl_texts(L, "fixed", labels, 2, 0)->unit = MOJOLEARN_TEXT_FIXED;
        fl_texts(L, "objects", labels, 2, 0);
        return 0;
    }
    case FN_FORM: {
        pthread_mutex_lock(&g_lock);
        size_t n_form = g_form_len;
        char *copy = (char *)malloc(n_form + 1);
        if (copy == NULL) abort();
        memcpy(copy, g_form ? g_form : "", n_form);
        pthread_mutex_unlock(&g_lock);
        fl_text1(L, "call", copy, n_form);
        free(copy);
        return 0;
    }
    case FN_MADE: {
        pthread_mutex_lock(&g_lock);
        size_t n_made = g_made_len;
        char *made = (char *)malloc(n_made + 1);
        if (made == NULL) abort();
        memcpy(made, g_made ? g_made : "", n_made);
        pthread_mutex_unlock(&g_lock);
        fl_text1(L, "call", made, n_made);
        free(made);
        return 0;
    }
    case FN_BIG_STATE:
    case FN_COUNTS:
        return 0;  /* (their scalars are written by the call: the handle's exact word is added there) */
    default: {
        const sfunc *f = func_at(id);
        if (f == NULL || !f->schema) return bad_function(id);
        /* a schema function: each RESULT output its canned 1, 2, ... of its dtype (F64 where the dtype has no
         * element size) at its answer rank; a TEXT output the texts "a", "b" */
        for (int k = 0; k < f->n_outputs; ++k) {
            const sout *o = &f->outs[k];
            if (o->form != F_RES) continue;
            if (o->sparse) {
                /* a sparse output as the core writes one: <name>.data, .indices, .indptr, .shape (stub.sparse's
                 * matrix ((1 0 2) (0 3 0))), so the adapter's sparse reader is the one that reads it */
                const double data[] = {1, 2, 3};
                const int64_t indices[] = {0, 2, 1};
                const int64_t indptr[] = {0, 2, 3};
                const int64_t shape[] = {2, 3};
                const char *parts[] = {".data", ".indices", ".indptr", ".shape"};
                char field[4][160];
                for (int p = 0; p < 4; ++p) snprintf(field[p], sizeof field[p], "%s%s", o->name, parts[p]);
                fl_vector(L, field[0], MOJOLEARN_DTYPE_F64, 3, data);
                fl_vector(L, field[1], MOJOLEARN_DTYPE_I64, 3, indices);
                fl_vector(L, field[2], MOJOLEARN_DTYPE_I64, 3, indptr);
                fl_vector(L, field[3], MOJOLEARN_DTYPE_I64, 2, shape);
                continue;
            }
            const int64_t ext[2] = {2, 2};
            int64_t count = o->answer_rank == 2 ? 4 : 2;
            if (o->dtype == MOJOLEARN_DTYPE_TEXT) {
                const char *texts[] = {"a", "b"};
                fl_texts(L, o->name, texts, 2, 0);
                continue;
            }
            int64_t dt = elem_bytes(o->dtype) > 0 ? o->dtype : MOJOLEARN_DTYPE_F64;
            int64_t item = elem_bytes(dt);
            unsigned char buf[4 * 16];
            memset(buf, 0, sizeof buf);
            for (int64_t i = 0; i < count; ++i) put_elem(buf + i * item, dt, (double)(i + 1), i + 1, 1);
            fl_add(L, o->name, dt, o->answer_rank, ext, buf, count * item);
        }
        return 0;
    }
    }
}

int64_t mojolearn_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                const double *numbers, const int64_t *integers, const char *const *texts,
                                const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                                const int64_t *const *shapes, const int64_t *dtypes, int64_t n_dst,
                                void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
                                const int64_t *dst_dtypes, double *values, int64_t n_values, int64_t *result) {
    const sfunc *f = func_at(function);
    if (f == NULL) return bad_function(function);
    if (result != NULL) *result = 0;
    if (n > 0 && kinds == NULL) return stub_fail(2, "mojolearn_function_call: kinds must not be NULL with n %lld", (long long)n);
    if (n_arrays > 0 && (arrays == NULL || ranks == NULL || dtypes == NULL)) {
        return stub_fail(2, "mojolearn_function_call: arrays, ranks and dtypes must not be NULL with n_arrays %lld",
                         (long long)n_arrays);
    }
    /* the record: what the adapter sent */
    sbuf rec = {0};
    sb_add(&rec, "function %s\n", f->path);
    for (int64_t i = 0; i < n_arrays; ++i) {
        static const int64_t no_shape[8] = {0};
        describe_array(&rec, array_keys != NULL ? array_keys[i] : "", arrays[i], ranks[i],
                       (shapes != NULL && shapes[i] != NULL) ? shapes[i] : no_shape, dtypes[i]);
    }
    for (int64_t i = 0; i < n; ++i) describe_value(&rec, i, keys, kinds, numbers, integers, texts, tuples, handles);
    if (function != FN_LAST) keep_last(&rec);  /* stub.last answers the record before it */
    /* a schema function's call (a typed entry) is kept for stub.last too, as an estimator call is */
    if (f->schema) keep_text(&g_member, &g_member_len, &rec);
    int64_t big_handle = 0;  /* stub.big_state's new handle: its exact word is a RESULT field too */
    /* the DST outputs and the scalars */
    int64_t slot = 0;
    for (int k = 0; k < f->n_outputs; ++k) {
        const sout *o = &f->outs[k];
        if (o->form == F_SCALAR) {
            double v = function == FN_RANKS ? 1.5 : 1.0;
            if (function == FN_COUNTS) v = (double)(k == 0 ? stub_live_states() : stub_double_frees());
            if (function == FN_BIG_STATE) {
                if (values == NULL || slot >= n_values) {
                    slot++;
                    continue;
                }
                big_handle = state_new_gen("KMeans", 1);
                if (big_handle == 0) {
                    free(rec.p);
                    return stub_fail(1, "MemoryError: the stub's state table is full");
                }
                v = (double)big_handle;  /* inexact above 2^53: another handle */
            }
            if (function == FN_STATE) {
                /* THE CORE'S NEW-STATE OUTPUT (lane w22-tools): a SCALAR int64 word, the handle in `values` (the
                 * manifest's handle_family names the output: lm_corpus.prepare's corpus, compute_propensity_score's
                 * p_model), owned by the caller, freed once with mojolearn_member_free; a caller that takes no value
                 * slot gets none made */
                if (values == NULL || slot >= n_values) {
                    slot++;
                    continue;
                }
                int64_t h = state_new("StubEstimator");
                if (h == 0) {
                    free(rec.p);
                    return stub_fail(1, "MemoryError: the stub's state table is full");
                }
                v = (double)h;
            }
            if (values != NULL && slot < n_values) values[slot] = v;
            slot++;
            continue;
        }
        if (o->form != F_DST || k >= n_dst || dsts == NULL || dsts[k] == NULL) continue;
        int64_t want = 1;
        for (int a = 0; a < o->rank; ++a) want *= o->ext[a];
        int64_t have = 1;
        if (dst_ranks != NULL && dst_shapes != NULL && dst_shapes[k] != NULL) {
            for (int64_t a = 0; a < dst_ranks[k]; ++a) have *= dst_shapes[k][a];
        } else {
            have = want;
        }
        if (have != want) {
            free(rec.p);
            return stub_fail(1, "ValueError: %s() out= for '%s' holds %lld elements; this output has %lld", f->path,
                             o->name, (long long)have, (long long)want);
        }
        int64_t dt = dst_dtypes != NULL ? (dst_dtypes[k] & 255) : o->dtype;
        int col = dst_dtypes != NULL && (dst_dtypes[k] & MOJOLEARN_LAYOUT_COLUMN_MAJOR) && o->rank == 2;
        int64_t item = elem_bytes(dt);
        if (item == 0) {
            free(rec.p);
            return stub_fail(1, "TypeError: %s(): output '%s' is not written as dtype %lld", f->path, o->name, (long long)dt);
        }
        for (int64_t i = 0; i < want; ++i) {
            int64_t at = i;
            if (col) at = (i % o->ext[1]) * o->ext[0] + i / o->ext[1];
            if (!put_elem((unsigned char *)dsts[k] + at * item, dt, (double)(i + 1), i + 1, 1)) {
                free(rec.p);
                return stub_fail(1, "TypeError: %s(): output '%s' is not written as dtype %lld", f->path, o->name,
                                 (long long)dt);
            }
        }
    }
    fieldlist L = {0};
    int64_t rc = answer(function, &L, n, keys, kinds, numbers, integers, texts, &rec);
    free(rec.p);
    if (rc) {
        fl_free(&L);
        return rc;
    }
    /* the new handle's EXACT int64 word, as the core keeps a handle output in the RESULT (the double in `values` is
     * another handle above 2^53) */
    if (big_handle != 0) fl_scalar_i64(&L, "model", big_handle);
    /* a DST output given no dst is KEPT IN THE RESULT (the header: "dsts[k] NULL: kept in the RESULT"; n_dst 0 keeps
     * every one), the same values 1, 2, ... row-major a dst gets (lane w20-forms: the first run's mojo unit, which gives
     * no dsts, found no "r2": the stub's gap) */
    for (int k = 0; k < f->n_outputs; ++k) {
        const sout *o = &f->outs[k];
        if (o->form != F_DST || (k < n_dst && dsts != NULL && dsts[k] != NULL)) continue;
        int64_t want = 1;
        for (int a = 0; a < o->rank; ++a) want *= o->ext[a];
        int64_t item = elem_bytes(o->dtype);
        unsigned char *buf = (unsigned char *)calloc((size_t)(want > 0 ? want : 1), (size_t)(item > 0 ? item : 1));
        if (buf == NULL) abort();
        for (int64_t i = 0; i < want; ++i) put_elem(buf + i * item, o->dtype, (double)(i + 1), i + 1, 1);
        fl_add(&L, o->name, o->dtype, o->rank, o->ext, buf, want * item);
        free(buf);
    }
    if (L.nf > 0 && result != NULL) {
        *result = mint(&L);
        if (*result == 0) return stub_fail(1, "MemoryError: the stub's result table is full");
    } else {
        fl_free(&L);
    }
    return 0;
}

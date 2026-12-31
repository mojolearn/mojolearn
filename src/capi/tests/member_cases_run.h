/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/member_cases_run.h: THE MEMBER CASE INTERPRETER of the C runner (lane cases-m, 2026-12-09; the form:
 * docs/plans/CONFORMANCE_MEMBER_CASES.md; the records: tools/ops/conformance_cases.py `member_records`). Included by
 * capi/tests/capi_smoke.c AFTER its helpers (failures, last_error, column_device / column_vendor / column_mode) and
 * conformance_load.h (conformance_reader.h, MOJOLEARN_CASES_DEFAULT); run from main() as member_cases_case() (part
 * "member", and the whole smoke).
 *
 * Each M record of capi/tests/conformance.d is ONE CASE: make the case's estimator by name (its construct values),
 * then each call in order, each a fixed form (op): method, attribute, save, load, make, clone, set_params, digest.
 * A call's inputs are literal (the record's values and arrays) or named earlier results ("$k": a state; "$k.field":
 * an output; "$k.*": every field of that answer, each an array under its own name: the case word every_field). After the call, the refusal that applies on this library's column (exact text, prefix, substring, a
 * text lacking a substring, or any) or else every expectation that applies (values within tolerance + rtol * |want|, 0 the same bits; abs; text;
 * contains / not_contains; dtype; shape; same_as / differs_from another output; finite; range; rows_sum; monotone;
 * in_set). There is NO per-case code: the language runners (C++, Rust, Go, Julia, R, MATLAB, Lean, Mojo, Python) each
 * carry this same interpreter, the functions below being the reference (lane cases-m RESULT "FOR THE LANGUAGE
 * LANES").
 *
 * OWNERSHIP: everything a case allocates (states, RESULT handles, saved bytes, input arrays, read fields, texts) is
 * kept in the case's slots and keep list and freed once at the case's end (mc_case_free), on every path: an input
 * array stays alive to the end of the case, as the header's BORROWED INPUTS rule asks (GCNConv's forward borrows x
 * until its next backward). A failing check prints the case (lane.name), the call index and its op.
 *
 * VERSION 2 (lane cases2, 2026-12-09; the form's section 8): a case may call a public function (mc_function), read a
 * handle attribute's RESULT, take state outputs as states (mc_take_states), read get_param and the training digest,
 * make through a framework or a named constructor; values and construct values name states (refs, lists), dicts,
 * arrays and earlier outputs (from); arrays come as IEEE words (bits) or from a fill rule (mc_fill_bytes) or reshaped;
 * an expectation selects (at / row / col), transforms (apply) and relates to another output's view (mc_view_of,
 * mc_other_side); a refusal may let the call be served (or_served) and name several phrases. A case lists the
 * version-2 words it uses and this runner fails one it does not know (mc_word_known).
 *
 * Serial by nature: one case at a time in one process (the cases share one library load and its process state; a
 * case is a handful of small calls).
 */
#ifndef MOJOLEARN_MEMBER_CASES_RUN_H
#define MOJOLEARN_MEMBER_CASES_RUN_H

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conformance_reader.h"

/* ---- the case's memory: one keep list (freed at its end) and its named slots */

typedef struct {
    void **items;
    int64_t n, cap;
} mc_keep;

static void *mc_kept(mc_keep *k, void *p) {
    if (k->n == k->cap) {
        k->cap = k->cap ? 2 * k->cap : 32;
        k->items = (void **)cr_xrealloc(k->items, (size_t)k->cap, sizeof(void *));
    }
    k->items[k->n++] = p;
    return p;
}

/* a call the RUNNER could not make (a record it cannot read; printed already): never read as the library's refusal */
#define MC_BROKEN INT64_MIN

/* one output read as data: its dtype (MOJOLEARN_DTYPE_*), rank and extents, its elements as float64 (count; a complex
   field 2 x its elements, (re, im)), its raw bytes as stored (an input of a later call), its text (a TEXT field: the
   values back to back, each NUL-ended; text_bytes their bytes) */
typedef struct {
    int64_t dtype, rank, shape[8], count;
    double *values;
    void *raw;
    int64_t raw_bytes;
    char *text;
    int64_t text_bytes;
} mc_field;

enum { MC_STATE = 1, MC_RESULT = 2, MC_FIELDS = 3 };

/* the named fields one slot holds beside a RESULT: a function's scalar outputs (version 2), get_param's five */
#define MC_FIELDS_MAX 16

typedef struct {
    const char *name; /* "$k" */
    int kind;
    int64_t family, state; /* MC_STATE */
    const char *cls;       /* MC_STATE: the class name (mojolearn_estimator_class) */
    int64_t result;        /* MC_RESULT: the RESULT handle (0: none) */
    double value;          /* MC_RESULT: the call's *value (a SCORE / scalar) */
    int64_t function_plus1; /* MC_RESULT of a `function` call: its function id + 1 (0: no function call) */
    const char *method_cls;  /* MC_RESULT of a method call: its class and method (the `absent` check reads the core's */
    const char *method_name; /* mark of each output, as for a function; NULL: no method call) */
    const char *field_names[MC_FIELDS_MAX];
    mc_field fields[MC_FIELDS_MAX]; /* MC_FIELDS: an attribute (its name), a digest ("digest"), a save ("format",
                                       "length"), get_param's; MC_RESULT (version 2): a function's scalar outputs */
    int n_fields;
    void *bytes;           /* a save: the model file's bytes */
    int64_t length;
} mc_slot;

typedef struct {
    const cr_record *r;
    const char *lane, *name;
    mc_keep keep;
    mc_slot *slots;       /* the case's states and kept results, `slot_cap` of them, counted from the case itself before
                             its first call (mc_slot_room; lane w937: were 64, and a case of 100 calls lost its last 36).
                             Never moved: a call holds pointers into it */
    int n_slots, slot_cap;
    int call; /* the call being run (-1: the case's make) */
    const char *op;
    int failed; /* lane w50-core: this case reached mc_fail (counted once in mc_failed_cases) */
} mc_case;

/* lane w50-core (wave50-cross.md T1): the member cases that reached mc_fail, one count per case, for the runner's
   "CONFORMANCE replayed R failed F" line */
static long long mc_failed_cases = 0;

static void mc_fail(mc_case *c, const char *fmt, ...) {
    va_list ap;
    if (!c->failed) {
        c->failed = 1;
        mc_failed_cases++;
    }
    fflush(stdout);
    if (c->call < 0)
        fprintf(stderr, "capi_smoke: FAIL member case %s.%s (the make): ", c->lane, c->name);
    else
        fprintf(stderr, "capi_smoke: FAIL member case %s.%s call %d (%s): ", c->lane, c->name, c->call, c->op);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    failures++;
}

static mc_slot *mc_slot_named(mc_case *c, const char *name) {
    for (int i = 0; name && i < c->n_slots; i++)
        if (c->slots[i].name != NULL && !strcmp(c->slots[i].name, name)) return &c->slots[i];
    return NULL;
}

/* room for every result the case can keep: its own state, one a call (a state made with no name is kept to be freed) and
   one an "as" (a call's own, and each of its "states") */
static void mc_slot_room(mc_case *c) {
    const cr_record *r = c->r;
    int64_t most = 1, calls = cr_get(r, r->root, "calls");
    for (int64_t e = cr_first(r, calls); e >= 0; e = cr_after(r, calls, e)) most++;
    for (int64_t i = 0; i < r->n_nodes; i++)
        if (r->nodes[i].key != NULL && !strcmp(r->nodes[i].key, "as")) most++;
    c->slots = (mc_slot *)cr_alloc((size_t)most, sizeof(mc_slot));
    c->slot_cap = (int)most;
}

static mc_slot *mc_slot_new(mc_case *c, const char *name, int kind) {
    if (c->n_slots >= c->slot_cap) {
        mc_fail(c, "more than the %d results counted in the case (mc_slot_room)", c->slot_cap);
        return NULL;
    }
    mc_slot *s = &c->slots[c->n_slots++];
    memset(s, 0, sizeof *s);
    s->name = name;
    s->kind = kind;
    return s;
}

static void mc_field_free(mc_field *f) {
    free(f->values);
    free(f->raw);
    free(f->text);
    memset(f, 0, sizeof *f);
}

/* every state freed, every RESULT freed, every buffer freed, once (mc_run_case's every path ends here) */
static void mc_case_free(mc_case *c) {
    for (int i = c->n_slots - 1; i >= 0; i--) {
        mc_slot *s = &c->slots[i];
        if (s->kind == MC_STATE && s->state != 0) mojolearn_member_free(s->family, s->state);
        if (s->kind == MC_RESULT && s->result != 0) mojolearn_result_free(s->result);
        for (int k = 0; k < s->n_fields; k++) mc_field_free(&s->fields[k]);
        free(s->bytes);
    }
    for (int64_t i = 0; i < c->keep.n; i++) free(c->keep.items[i]);
    free(c->keep.items);
    memset(&c->keep, 0, sizeof c->keep);
    free(c->slots);
    c->slots = NULL;
    c->n_slots = c->slot_cap = 0;
}

/* ---- the column words (conformance_cases.py COLUMNS) against this library's column */

static int mc_column_matches(const char *word) {
    int gpu = column_device == MOJOLEARN_DEVICE_GPU, fast = column_mode == MOJOLEARN_MODE_FAST;
    if (word == NULL || !strcmp(word, "any")) return 1;
    if (!strcmp(word, "cpu")) return !gpu;
    if (!strcmp(word, "gpu")) return gpu;
    if (!strcmp(word, "identical")) return !fast;
    if (!strcmp(word, "fast")) return fast;
    if (!strcmp(word, "gpu_identical")) return gpu && !fast;
    if (!strcmp(word, "gpu_fast")) return gpu && fast;
    if (!strcmp(word, "gpu_fast_cuda_hip"))
        return gpu && fast && (column_vendor == MOJOLEARN_VENDOR_CUDA || column_vendor == MOJOLEARN_VENDOR_HIP);
    if (!strcmp(word, "gpu_cuda")) return gpu && column_vendor == MOJOLEARN_VENDOR_CUDA;
    if (!strcmp(word, "gpu_hip")) return gpu && column_vendor == MOJOLEARN_VENDOR_HIP;
    return -1; /* a word this runner does not know: the case fails (never skipped silently) */
}

/* ---- {case_dir}: the directory a case's files are written to ($MOJOLEARN_CASE_DIR, else build/capi, where the smoke
   binary lives) */

static const char *mc_case_dir(void) {
    const char *dir = getenv("MOJOLEARN_CASE_DIR");
    return dir && *dir ? dir : "build/capi";
}

/* `text` with every "{case_dir}" replaced (kept by the case); `text` itself when it holds none */
static const char *mc_text(mc_case *c, const char *text) {
    static const char mark[] = "{case_dir}";
    if (text == NULL || strstr(text, mark) == NULL) return text;
    const char *dir = mc_case_dir();
    size_t n = 0;
    for (const char *p = text; *p;) {
        const char *at = strstr(p, mark);
        if (!at) { n += strlen(p); break; }
        n += (size_t)(at - p) + strlen(dir);
        p = at + sizeof mark - 1;
    }
    char *out = (char *)mc_kept(&c->keep, cr_alloc(n + 1, 1));
    char *w = out;
    for (const char *p = text; *p;) {
        const char *at = strstr(p, mark);
        if (!at) { strcpy(w, p); break; }
        memcpy(w, p, (size_t)(at - p));
        w += at - p;
        strcpy(w, dir);
        w += strlen(dir);
        p = at + sizeof mark - 1;
    }
    return out;
}

/* ---- dtypes: a word's code and an element's bytes (conformance_cases.py DTYPES; MOJOLEARN_DTYPE_*) */

static int64_t mc_dtype_code(const char *word) {
    static const struct { const char *word; int64_t code; } table[] = {
        {"F32", MOJOLEARN_DTYPE_F32}, {"F64", MOJOLEARN_DTYPE_F64}, {"I32", MOJOLEARN_DTYPE_I32},
        {"I64", MOJOLEARN_DTYPE_I64}, {"U8", MOJOLEARN_DTYPE_U8}, {"BF16", MOJOLEARN_DTYPE_BF16},
        {"U32", MOJOLEARN_DTYPE_U32}, {"I8", MOJOLEARN_DTYPE_I8}, {"C64", MOJOLEARN_DTYPE_C64},
        {"C128", MOJOLEARN_DTYPE_C128}, {"TEXT", MOJOLEARN_DTYPE_TEXT}, {"BOOL", MOJOLEARN_DTYPE_BOOL},
        /* 2026-12-15: every word of DTYPES (models.safetensors.widen_f16's F16 input was "a dtype this runner does not
           know"): F16 written from its values as half bits (cr_f16_bits), DATETIME_NS as int64 words */
        {"F16", MOJOLEARN_DTYPE_F16}, {"DATETIME_NS", MOJOLEARN_DTYPE_DATETIME_NS},
        /* lane w560-array-params: the 2-byte integers (a shaped value's element type; mc_store writes them) */
        {"I16", MOJOLEARN_DTYPE_I16}, {"U16", MOJOLEARN_DTYPE_U16},
        /* lane w698c: an expectation's dtype only (a read that is None: no element) */
        {"NONE", MOJOLEARN_DTYPE_NONE}};
    for (size_t k = 0; word && k < sizeof table / sizeof table[0]; k++)
        if (!strcmp(word, table[k].word)) return table[k].code;
    return -1;
}

/* the bytes of one element as the library stores it (a complex element: both parts); 0 for a dtype with none */
static int64_t mc_element_bytes(int64_t dtype) {
    switch (dtype) {
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_I8: case MOJOLEARN_DTYPE_BOOL: case MOJOLEARN_DTYPE_TEXT: return 1;
    case MOJOLEARN_DTYPE_F16: case MOJOLEARN_DTYPE_BF16: case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16: return 2;
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_U32: case MOJOLEARN_DTYPE_BOOL32: return 4;
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_U64: case MOJOLEARN_DTYPE_C64:
    case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME: case MOJOLEARN_DTYPE_DATETIME_F64:
    case MOJOLEARN_DTYPE_ESTIMATOR: return 8; /* (version 2: a state handle, int64) */
    case MOJOLEARN_DTYPE_C128: return 16;
    default: return 0;
    }
}

static double mc_half(uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? ldexp((double)m, -24) : (e == 31 ? (m ? NAN : INFINITY) : ldexp((double)(m | 1024), e - 25));
    return (h & 0x8000) ? -v : v;
}

/* element i of `raw` (stored as `dtype`) as float64 (a complex element's part i: raw holds 2 x count parts) */
static double mc_element(const void *raw, int64_t dtype, int64_t i) {
    const unsigned char *b = (const unsigned char *)raw;
    switch (dtype) {
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { float v; memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: case MOJOLEARN_DTYPE_DATETIME_F64: {
        double v; memcpy(&v, b + 8 * i, 8); return v; }
    case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { int32_t v; memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_U32: { uint32_t v; memcpy(&v, b + 4 * i, 4); return v; }
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME:
    case MOJOLEARN_DTYPE_ESTIMATOR: {
        int64_t v; memcpy(&v, b + 8 * i, 8); return (double)v; }
    case MOJOLEARN_DTYPE_U64: { uint64_t v; memcpy(&v, b + 8 * i, 8); return (double)v; }
    case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: return b[i];
    case MOJOLEARN_DTYPE_I8: return (int8_t)b[i];
    case MOJOLEARN_DTYPE_I16: { int16_t v; memcpy(&v, b + 2 * i, 2); return v; }
    case MOJOLEARN_DTYPE_U16: { uint16_t v; memcpy(&v, b + 2 * i, 2); return v; }
    case MOJOLEARN_DTYPE_F16: { uint16_t v; memcpy(&v, b + 2 * i, 2); return mc_half(v); }
    case MOJOLEARN_DTYPE_BF16: {
        uint16_t v; memcpy(&v, b + 2 * i, 2);
        uint32_t w = (uint32_t)v << 16; float f; memcpy(&f, &w, 4); return f; }
    default: return NAN;
    }
}

/* element i of a field as an exact int64 (a handle, a family, a tensor id: never through a double when stored as
   int64) */
static int64_t mc_word(const mc_field *f, int64_t i) {
    if (f->raw != NULL && i >= 0 && (i + 1) * 8 <= f->raw_bytes &&
        (f->dtype == MOJOLEARN_DTYPE_I64 || f->dtype == MOJOLEARN_DTYPE_ESTIMATOR)) {
        int64_t w;
        memcpy(&w, (const unsigned char *)f->raw + 8 * i, 8);
        return w;
    }
    return (f->values != NULL && i >= 0 && i < f->count) ? (int64_t)f->values[i] : 0;
}

/* the float64 elements of a raw field (count of them; a complex dtype's parts) */
static void mc_field_values(mc_field *f) {
    int parts = (f->dtype == MOJOLEARN_DTYPE_C64 || f->dtype == MOJOLEARN_DTYPE_C128) ? 2 : 1;
    int64_t n = f->count * parts;
    f->values = (double *)cr_alloc((size_t)(n > 0 ? n : 1), sizeof(double));
    for (int64_t i = 0; i < n; i++) f->values[i] = mc_element(f->raw, f->dtype, i);
    f->count = n;
}

/* ---- reading an output: a RESULT field, a call's *value, an attribute, a field a slot holds */

/* RESULT field `name` into f (raw bytes as stored, values, text); 0, or the call's return word */
static int64_t mc_result_field(int64_t result, const char *name, mc_field *f) {
    memset(f, 0, sizeof *f);
    int64_t rows = 0, cols = 0, dtype = -1, rank = 0, shape[8] = {0};
    int64_t rc = mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc != 0) return rc;
    rc = mojolearn_result_shape(result, name, &rank, shape);
    if (rc != 0) return rc;
    f->dtype = dtype;
    f->rank = rank;
    memcpy(f->shape, shape, sizeof shape);
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        f->text = (char *)cr_alloc((size_t)(cols > 0 ? cols + 1 : 1), 1);
        f->text_bytes = cols > 0 ? cols : 0;
        if (cols > 0) rc = mojolearn_result_get(result, name, f->text, cols, -1, &rows, &cols, &dtype);
        return rc;
    }
    if (dtype == MOJOLEARN_DTYPE_NONE || cols < 0) return 0; /* None, or rows x 0 (zero width): no element */
    int64_t n = rows * (cols > 0 ? cols : 1), size = mc_element_bytes(dtype);
    f->count = n;
    f->raw_bytes = n * size;
    f->raw = cr_alloc((size_t)(f->raw_bytes > 0 ? f->raw_bytes : 1), 1);
    if (f->raw_bytes > 0) rc = mojolearn_result_get(result, name, f->raw, f->raw_bytes, -1, &rows, &cols, &dtype);
    if (rc == 0) mc_field_values(f);
    return rc;
}

/* attribute `name` of a state into f */
static int64_t mc_attribute_field(const char *cls, int64_t state, const char *name, mc_field *f) {
    memset(f, 0, sizeof *f);
    int64_t rows = 0, cols = 0, dtype = -1;
    int64_t rc = mojolearn_estimator_attribute(cls, state, name, NULL, 0, -1, &rows, &cols, &dtype);
    if (rc != 0) return rc;
    f->dtype = dtype;
    if (dtype == MOJOLEARN_DTYPE_NONE) return 0;
    if (dtype == MOJOLEARN_DTYPE_TEXT) {
        f->text = (char *)cr_alloc((size_t)(cols > 0 ? cols + 1 : 1), 1);
        f->text_bytes = cols > 0 ? cols : 0;
        f->rank = 0;
        return cols > 0 ? mojolearn_estimator_attribute(cls, state, name, f->text, cols, -1, &rows, &cols, &dtype) : 0;
    }
    rc = mojolearn_estimator_attribute_shape_n(cls, state, name, &f->rank, f->shape, 8);
    if (rc != 0) return rc;
    int64_t n = rows * cols, size = mc_element_bytes(dtype);
    f->count = n;
    f->raw_bytes = n * size;
    f->raw = cr_alloc((size_t)(f->raw_bytes > 0 ? f->raw_bytes : 1), 1);
    if (f->raw_bytes > 0)
        rc = mojolearn_estimator_attribute(cls, state, name, f->raw, f->raw_bytes, -1, &rows, &cols, &dtype);
    if (rc == 0) mc_field_values(f);
    return rc;
}

static void mc_scalar_field(double v, mc_field *f) {
    memset(f, 0, sizeof *f);
    f->dtype = MOJOLEARN_DTYPE_F64;
    f->count = 1;
    f->raw_bytes = 8;
    f->raw = cr_alloc(1, sizeof(double));
    memcpy(f->raw, &v, sizeof v);
    mc_field_values(f);
}

static void mc_text_field(const char *text, int64_t bytes, mc_field *f) {
    memset(f, 0, sizeof *f);
    f->dtype = MOJOLEARN_DTYPE_TEXT;
    f->text = (char *)cr_alloc((size_t)bytes + 1, 1);
    if (bytes > 0) memcpy(f->text, text, (size_t)bytes);
    f->text_bytes = bytes;
}

/* output `name` of slot s ("" its one output) into f, a copy the caller frees (mc_field_free). 0, or -1 with the
   reason printed. A RESULT's "": its one public field, or the call's *value when it kept none; "value": the field so
   named, else the call's *value. */
static void mc_field_copy(const mc_field *g, mc_field *f) {
    *f = *g;
    f->values = g->values ? (double *)cr_alloc((size_t)(g->count > 0 ? g->count : 1), sizeof(double)) : NULL;
    if (g->values && g->count) memcpy(f->values, g->values, (size_t)g->count * sizeof(double));
    f->raw = g->raw ? cr_alloc((size_t)(g->raw_bytes > 0 ? g->raw_bytes : 1), 1) : NULL;
    if (g->raw && g->raw_bytes) memcpy(f->raw, g->raw, (size_t)g->raw_bytes);
    f->text = g->text ? (char *)cr_alloc((size_t)g->text_bytes + 1, 1) : NULL;
    if (g->text && g->text_bytes) memcpy(f->text, g->text, (size_t)g->text_bytes);
}

/* the slot's named field `name` (version 2: a function's scalar output beside its RESULT); -1 when it holds none */
static int mc_slot_field(const mc_slot *s, const char *name) {
    for (int k = 0; name && *name && k < s->n_fields; k++)
        if (s->field_names[k] && !strcmp(name, s->field_names[k])) return k;
    return -1;
}

static int mc_read_quiet(mc_case *c, const mc_slot *s, const char *name, mc_field *f, int quiet);

static int mc_read(mc_case *c, const mc_slot *s, const char *name, mc_field *f) {
    return mc_read_quiet(c, s, name, f, 0);
}

/* (version 2: `quiet` reads an output that may be absent, printing nothing: the `absent` check) */
static int mc_read_quiet(mc_case *c, const mc_slot *s, const char *name, mc_field *f, int quiet) {
    memset(f, 0, sizeof *f);
    if (s->kind == MC_RESULT) {
        char field[256] = {0};
        int k = mc_slot_field(s, name);
        if (k >= 0) {
            mc_field_copy(&s->fields[k], f);
            return 0;
        }
        if ((name == NULL || !*name) && s->n_fields == 1) {
            int64_t count = 0;
            if (s->result == 0 || (mojolearn_result_count(s->result, &count) == 0 && count == 0)) {
                mc_field_copy(&s->fields[0], f); /* a function's one scalar output */
                return 0;
            }
        }
        if (name == NULL || !*name) {
            int64_t count = 0, length = 0;
            if (s->result == 0) {
                mc_scalar_field(s->value, f);
                return 0;
            }
            if (mojolearn_result_count(s->result, &count) != 0 || count != 1 ||
                mojolearn_result_name(s->result, 0, field, (int64_t)sizeof field, &length) != 0) {
                if (!quiet)
                    mc_fail(c, "%s answers %lld outputs: the expectation names one (of)", s->name ? s->name : "the call",
                            (long long)count);
                return -1;
            }
            name = field;
        }
        if (s->result != 0 && mc_result_field(s->result, name, f) == 0) return 0;
        mc_field_free(f);
        if (!strcmp(name, "value")) {
            mc_scalar_field(s->value, f);
            return 0;
        }
        if (!quiet) mc_fail(c, "no output %s: %s", name, last_error());
        return -1;
    }
    if (s->kind == MC_FIELDS) {
        for (int k = 0; k < s->n_fields; k++) {
            if ((name == NULL || !*name) ? k == 0 : !strcmp(name, s->field_names[k])) {
                mc_field_copy(&s->fields[k], f);
                return 0;
            }
        }
    }
    if (!quiet) mc_fail(c, "%s holds no output %s", s->name ? s->name : "the call", name && *name ? name : "(its one)");
    return -1;
}

/* "$k" or "$k.field" of an earlier call into f */
static int mc_read_ref(mc_case *c, const char *ref, mc_field *f) {
    char head[128];
    if (ref == NULL) {
        mc_fail(c, "a reference to an earlier output is missing");
        return -1;
    }
    const char *dot = strchr(ref, '.');
    size_t n = dot ? (size_t)(dot - ref) : strlen(ref);
    if (n >= sizeof head) n = sizeof head - 1;
    memcpy(head, ref, n);
    head[n] = 0;
    const mc_slot *s = mc_slot_named(c, head);
    if (s == NULL) {
        mc_fail(c, "%s: no earlier result %s (refused, or never made)", ref, head);
        return -1;
    }
    return mc_read(c, s, dot ? dot + 1 : "", f);
}

/* ---- inputs: values, arrays */

/* the record's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref) as the C API's six
   arrays; a ref is MOJOLEARN_VALUE_ESTIMATOR with the state's handle as its integer. Kept by the case. -1: a kind or a
   ref this runner cannot pass. */
/* version 2: a list of texts joined by `sep` (kept by the case); NULL for an empty list */
static const char *mc_joined(mc_case *c, int64_t list, char sep) {
    const cr_record *r = c->r;
    if (cr_len(r, list) == 0) return NULL;
    size_t bytes = 0;
    for (int64_t x = cr_first(r, list); x >= 0; x = cr_after(r, list, x)) bytes += strlen(cr_str(r, x) ? cr_str(r, x) : "") + 1;
    char *out = (char *)mc_kept(&c->keep, cr_alloc(bytes + 1, 1)), *w = out;
    for (int64_t x = cr_first(r, list); x >= 0; x = cr_after(r, list, x)) {
        const char *s = cr_str(r, x) ? cr_str(r, x) : "";
        if (x != cr_first(r, list)) *w++ = sep;
        memcpy(w, s, strlen(s));
        w += strlen(s);
    }
    *w = 0;
    return out;
}

/* version 2: the handles of an estimator list's refs ("drop" / "passthrough": MOJOLEARN_HANDLE_DROP / _PASSTHROUGH),
   kept by the case; NULL (printed) when a ref names no state */
static const int64_t *mc_ref_handles(mc_case *c, int64_t refs) {
    const cr_record *r = c->r;
    int64_t n = cr_len(r, refs), i = 0;
    int64_t *h = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t)));
    for (int64_t x = cr_first(r, refs); x >= 0; x = cr_after(r, refs, x), i++) {
        const char *ref = cr_str(r, x);
        if (ref && !strcmp(ref, "drop")) { h[i] = MOJOLEARN_HANDLE_DROP; continue; }
        if (ref && !strcmp(ref, "passthrough")) { h[i] = MOJOLEARN_HANDLE_PASSTHROUGH; continue; }
        const mc_slot *s = mc_slot_named(c, ref);
        if (s == NULL || s->kind != MC_STATE) {
            mc_fail(c, "refs: %s is no state of this case", ref ? ref : "?");
            return NULL;
        }
        h[i] = s->state;
    }
    return h;
}

/* version 2: value or construct value `e` of kind dict into slot j (MOJOLEARN_VALUE_DICT, capi/mojolearn_core.h's
   layout): text keys joined by "\x1f" (then "\x1e" and the value texts joined by "\x1f" when any value is a text),
   tuples the values; numeric keys: texts NULL, tuples the keys then the values */
static void mc_value_dict(mc_case *c, int64_t e, cr_values *v, int64_t j) {
    const cr_record *r = c->r;
    int64_t keys = cr_get(r, e, "dict_keys"), numbers = cr_get(r, e, "dict_numbers"), texts = cr_get(r, e, "dict_texts");
    int64_t n = cr_len(r, keys), i = 0;
    int numeric = cr_kind(r, cr_get(r, e, "numeric_keys")) == 't', any_text = 0;
    double *t = (double *)mc_kept(&c->keep, cr_alloc((size_t)(2 * n > 0 ? 2 * n : 1), sizeof(double)));
    if (numeric) {
        for (int64_t x = cr_first(r, keys); x >= 0; x = cr_after(r, keys, x)) t[i++] = strtod(cr_str(r, x), NULL);
    }
    for (int64_t x = cr_first(r, numbers); x >= 0; x = cr_after(r, numbers, x)) t[i++] = cr_number(r, x);
    for (int64_t x = cr_first(r, texts); x >= 0; x = cr_after(r, texts, x))
        if (cr_str(r, x) && *cr_str(r, x)) any_text = 1;
    v->kinds[j] = MOJOLEARN_VALUE_DICT;
    v->integers[j] = n;
    v->numbers[j] = 0.0;
    v->tuples[j] = t;
    v->texts[j] = NULL;
    if (!numeric) {
        const char *k = mc_joined(c, keys, '\x1f'), *vt = any_text ? mc_joined(c, texts, '\x1f') : NULL;
        size_t bytes = strlen(k ? k : "") + (vt ? strlen(vt) + 1 : 0) + 1;
        char *joined = (char *)mc_kept(&c->keep, cr_alloc(bytes, 1));
        snprintf(joined, bytes, "%s%s%s", k ? k : "", vt ? "\x1e" : "", vt ? vt : "");
        v->texts[j] = joined;
    }
}

/* a nested value (kind "tree": tools/ops/conformance_cases.py `_tree`, its nodes pre-order) laid into
   MOJOLEARN_VALUE_TREE's buffers exactly as the case gives them (capi/mojolearn_core.h: n nodes, two int64 words each,
   the node's kind | its child count << 8 and an INT leaf's integer; one double each; one NUL-ended text each), the
   node words through the handles column h[j]. Layout only: what the nodes mean is the library's to accept or refuse,
   and the case states its answer. Kept by the case. */
static void mc_value_tree(mc_case *c, int64_t e, cr_values *v, int64_t j, const int64_t **h) {
    static const char *const kinds[] = {"int", "float", "bool", "str", "None", "list", "tuple", "dict", "record",
                                        "other"};
    static const int64_t codes[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL,
                                    MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NONE, MOJOLEARN_TREE_LIST,
                                    MOJOLEARN_TREE_TUPLE, MOJOLEARN_TREE_DICT, MOJOLEARN_TREE_RECORD,
                                    MOJOLEARN_TREE_OTHER};
    const cr_record *r = c->r;
    int64_t nodes = cr_get(r, e, "nodes"), n = cr_len(r, nodes), i = 0, bytes = 0;
    for (int64_t x = cr_first(r, nodes); x >= 0; x = cr_after(r, nodes, x)) {
        const char *s = mc_text(c, cr_str(r, cr_get(r, x, "text")));
        bytes += (int64_t)strlen(s ? s : "") + 1;
    }
    int64_t *w = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(2 * n > 0 ? 2 * n : 1), sizeof(int64_t)));
    double *d = (double *)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), sizeof(double)));
    char *t = (char *)mc_kept(&c->keep, cr_alloc((size_t)(bytes > 0 ? bytes : 1), 1)), *at = t;
    for (int64_t x = cr_first(r, nodes); x >= 0; x = cr_after(r, nodes, x), i++) {
        const char *kind = cr_str(r, cr_get(r, x, "kind"));
        int64_t code = MOJOLEARN_VALUE_NONE;
        for (size_t k = 0; kind && k < sizeof kinds / sizeof kinds[0]; k++)
            if (!strcmp(kind, kinds[k])) code = codes[k];
        int64_t integer = cr_integer(r, cr_get(r, x, "integer"));
        w[2 * i] = code | (cr_integer(r, cr_get(r, x, "count")) << 8);
        w[2 * i + 1] = code == MOJOLEARN_VALUE_INT ? integer : 0; /* (a TEXT leaf NUL-ended: word 2 = 0) */
        d[i] = code == MOJOLEARN_VALUE_INT ? (double)integer : cr_number(r, cr_get(r, x, "number"));
        const char *s = mc_text(c, cr_str(r, cr_get(r, x, "text")));
        size_t k = s ? strlen(s) : 0;
        if (k) memcpy(at, s, k);
        at[k] = '\0';
        at += k + 1;
    }
    v->kinds[j] = MOJOLEARN_VALUE_TREE;
    v->integers[j] = n;
    v->numbers[j] = 0.0;
    v->tuples[j] = d;
    v->texts[j] = t;
    h[j] = w;
}

static void mc_store(unsigned char *b, int64_t dtype, int64_t i, double d, int64_t w);

/* lane w560-array-params: an array / integers value's "shape" (its extents, rank 1 .. 8, axis 0 first) and "dtype"
   (a dtype word; default F64 for an array, I64 for integers): its elements (the record's list `elements`, in C order)
   in a buffer of that element type, kept by the case, and ONE mojolearn_strided descriptor over them in tuples[j]
   with MOJOLEARN_VALUE_STRIDED or-ed into its kind, as an adapter passes a caller's array of any rank and element
   type. 1 when the value has a shape, 0 when it has none (passed as before), -1 printed on a problem. Layout only. */
static int mc_shaped_value(mc_case *c, int64_t e, cr_values *v, int64_t j, int64_t code, int64_t elements) {
    const cr_record *r = c->r;
    int64_t sh = cr_get(r, e, "shape");
    if (sh < 0) return 0;
    const char *word = cr_str(r, cr_get(r, e, "dtype"));
    int64_t dtype = word ? mc_dtype_code(word)
                         : (code == MOJOLEARN_VALUE_INTEGERS ? MOJOLEARN_DTYPE_I64 : MOJOLEARN_DTYPE_F64);
    int64_t rank = cr_len(r, sh), size = mc_element_bytes(dtype), count = 1;
    if (rank < 1 || rank > 8 || size == 0 || dtype == MOJOLEARN_DTYPE_TEXT || dtype == MOJOLEARN_DTYPE_BF16 ||
        dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) {
        mc_fail(c, "value %s: shape is 1 .. 8 extents and dtype a real, integer or bool word", v->keys[j]);
        return -1;
    }
    int64_t extent[8] = {0};
    for (int64_t k = 0; k < rank; k++) {  /* the axes (at most 8) */
        extent[k] = cr_integer(r, cr_at(r, sh, k));
        if (extent[k] < 0) {
            mc_fail(c, "value %s: a negative extent", v->keys[j]);
            return -1;
        }
        count *= extent[k];
    }
    if (count != cr_len(r, elements)) {
        mc_fail(c, "value %s: shape holds %lld elements, the value gives %lld", v->keys[j], (long long)count,
                (long long)cr_len(r, elements));
        return -1;
    }
    unsigned char *buf = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)(count > 0 ? count : 1), (size_t)size));
    int64_t i = 0;
    for (int64_t x = cr_first(r, elements); x >= 0; x = cr_after(r, elements, x), i++)
        mc_store(buf, dtype, i, cr_number(r, x), cr_integer(r, x));
    mojolearn_strided *d = (mojolearn_strided *)mc_kept(&c->keep, cr_alloc(1, sizeof(mojolearn_strided)));
    memset(d, 0, sizeof *d);
    d->data = buf;
    d->dtype = dtype;
    d->rank = rank;
    int64_t *words = (int64_t *)(void *)d;  /* words 6 .. 13 the extents, 14 .. 21 the byte strides (the header) */
    for (int64_t k = rank - 1, step = size; k >= 0; k--) {  /* C order */
        words[6 + k] = extent[k];
        words[14 + k] = step;
        step *= extent[k];
    }
    v->tuples[j] = (const double *)(const void *)d;
    v->kinds[j] |= MOJOLEARN_VALUE_STRIDED;
    v->integers[j] = count;
    return 1;
}

/* the record's values as the C API's six arrays plus (version 2) the handles column (*handles: NULL when no value
   needs one: an estimator list, tensor ids). Kept by the case. -1: a kind or a ref this runner cannot pass. */
static int mc_values_h(mc_case *c, int64_t list, cr_values *v, const int64_t *const **handles) {
    static const char *const words[] = {"int", "float", "bool", "str", "None", "numbers", "integers", "texts",
                                        "estimator", "estimators", "dict", "array", "object"};
    /* ("object": MOJOLEARN_VALUE_OBJECT with its text, a value no parameter's kind takes: R's NA, "NA") */
    static const int64_t codes[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL,
                                    MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_NUMBERS,
                                    MOJOLEARN_VALUE_INTEGERS, MOJOLEARN_VALUE_TEXTS, MOJOLEARN_VALUE_ESTIMATOR,
                                    MOJOLEARN_VALUE_ESTIMATOR_LIST, MOJOLEARN_VALUE_DICT, MOJOLEARN_VALUE_ARRAY,
                                    MOJOLEARN_VALUE_OBJECT};
    const cr_record *r = c->r;
    int64_t n = cr_len(r, list);
    cr_values_alloc(v, n);
    mc_kept(&c->keep, (void *)v->keys);
    mc_kept(&c->keep, v->kinds);
    mc_kept(&c->keep, v->numbers);
    mc_kept(&c->keep, v->integers);
    mc_kept(&c->keep, (void *)v->texts);
    mc_kept(&c->keep, (void *)v->tuples);
    const int64_t **h = (const int64_t **)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t *)));
    *handles = NULL;
    int64_t j = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e), j++) {
        const char *kind = cr_str(r, cr_get(r, e, "kind"));
        const char *from = cr_str(r, cr_get(r, e, "from"));
        int64_t code = -1;
        for (int k = 0; kind && k < (int)(sizeof codes / sizeof codes[0]); k++)
            if (!strcmp(kind, words[k])) code = codes[k];
        if (from != NULL && kind != NULL && !strcmp(kind, "tensors")) code = MOJOLEARN_VALUE_TENSORS;
        if (kind != NULL && !strcmp(kind, "tree")) {
            v->keys[j] = cr_str(r, cr_get(r, e, "key"));
            mc_value_tree(c, e, v, j, h);
            *handles = h;
            continue;
        }
        if (code < 0) {
            mc_fail(c, "a value of kind %s this runner does not know", kind ? kind : "?");
            return -1;
        }
        v->keys[j] = cr_str(r, cr_get(r, e, "key"));
        v->kinds[j] = code | cr_integer(r, cr_get(r, e, "flags"));  /* (a case's MOJOLEARN_VALUE_* flags, as given) */
        v->numbers[j] = cr_number(r, cr_get(r, e, "number"));
        v->integers[j] = cr_integer(r, cr_get(r, e, "integer"));
        v->texts[j] = mc_text(c, cr_str(r, cr_get(r, e, "text")));
        if (from != NULL) {
            /* version 2 `from`: the value read from an earlier output (int / float: its first element; integers: its
               elements as int64; tensors: MOJOLEARN_VALUE_TENSORS, the ids through handles) */
            mc_field f;
            if (mc_read_ref(c, from, &f) != 0) return -1;
            if (f.count < 1 && (code == MOJOLEARN_VALUE_INT || code == MOJOLEARN_VALUE_FLOAT)) {
                mc_fail(c, "value %s: %s holds no element", v->keys[j], from);
                mc_field_free(&f);
                return -1;
            }
            if (code == MOJOLEARN_VALUE_INT) {
                v->integers[j] = (int64_t)f.values[0];
                v->numbers[j] = (double)v->integers[j];
            } else if (code == MOJOLEARN_VALUE_FLOAT) {
                v->numbers[j] = f.values[0];
            } else {
                int64_t *ids = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(f.count > 0 ? f.count : 1), sizeof(int64_t)));
                for (int64_t i = 0; i < f.count; i++) ids[i] = (int64_t)f.values[i];
                v->integers[j] = f.count;
                v->numbers[j] = 0.0;
                if (code == MOJOLEARN_VALUE_TENSORS) {
                    /* lane w933 (round r47): a key given again as tensors of an earlier answer JOINS the list the key
                       already holds, in the order written: the call is sent ONE TENSORS value, as every adapter sends
                       a list of tensors and as the verify joins its own repeated key (core/verify_run.mojo
                       `_append_product`). Sent as two values the core refused "got multiple values for keyword
                       argument 'inputs'" (Python's words for a keyword given twice). */
                    int64_t first = -1;
                    for (int64_t k = 0; k < j && first < 0; k++)
                        if ((v->kinds[k] & 63) == MOJOLEARN_VALUE_TENSORS && h[k] != NULL && v->keys[k] != NULL
                                && v->keys[j] != NULL && !strcmp(v->keys[k], v->keys[j]))
                            first = k;
                    if (first >= 0) {
                        int64_t held = v->integers[first];
                        int64_t *both = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(held + f.count > 0 ? held + f.count : 1),
                                                                             sizeof(int64_t)));
                        for (int64_t i = 0; i < held; i++) both[i] = h[first][i];
                        for (int64_t i = 0; i < f.count; i++) both[held + i] = ids[i];
                        h[first] = both;
                        v->integers[first] = held + f.count;
                        v->keys[j] = NULL;
                        v->kinds[j] = 0;
                        v->integers[j] = 0;
                        v->texts[j] = NULL;
                        mc_field_free(&f);
                        j--;      /* (this entry is no value of its own: the loop's j++ puts the next one here) */
                        v->n--;
                        continue;
                    }
                    h[j] = ids;
                    *handles = h;
                } else {
                    v->tuples[j] = (const double *)(const void *)ids;
                }
            }
            mc_field_free(&f);
            continue;
        }
        if (code == MOJOLEARN_VALUE_ESTIMATOR_LIST) {
            const int64_t *list_h = mc_ref_handles(c, cr_get(r, e, "refs"));
            if (list_h == NULL) return -1;
            h[j] = list_h;
            *handles = h;
            v->integers[j] = cr_len(r, cr_get(r, e, "refs"));
            v->texts[j] = mc_joined(c, cr_get(r, e, "names"), '\x1f');
            continue;
        }
        if (code == MOJOLEARN_VALUE_DICT) {
            mc_value_dict(c, e, v, j);
            continue;
        }
        if (code == MOJOLEARN_VALUE_ARRAY) {
            int64_t t = cr_get(r, e, "tuple"), i = 0;
            double *d = (double *)mc_kept(&c->keep, cr_alloc((size_t)cr_len(r, t), sizeof(double)));
            for (int64_t x = cr_first(r, t); x >= 0; x = cr_after(r, t, x)) d[i++] = cr_number(r, x);
            v->tuples[j] = d;
            v->integers[j] = i;
            v->numbers[j] = (double)cr_integer(r, cr_get(r, e, "cols"));
            if (mc_shaped_value(c, e, v, j, code, t) < 0) return -1;  /* (lane w560-array-params: a stated shape) */
            continue;
        }
        if (code == MOJOLEARN_VALUE_ESTIMATOR) {
            const char *ref = cr_str(r, cr_get(r, e, "ref"));
            const mc_slot *s = mc_slot_named(c, ref);
            if (s == NULL || s->kind != MC_STATE) {
                mc_fail(c, "value %s: %s is no state of this case", v->keys[j], ref ? ref : "?");
                return -1;
            }
            v->integers[j] = s->state;
            v->numbers[j] = 0.0;
        } else if (code == MOJOLEARN_VALUE_NUMBERS) {
            int64_t t = cr_get(r, e, "tuple"), i = 0;
            double *d = (double *)mc_kept(&c->keep, cr_alloc((size_t)cr_len(r, t), sizeof(double)));
            for (int64_t x = cr_first(r, t); x >= 0; x = cr_after(r, t, x)) d[i++] = cr_number(r, x);
            v->tuples[j] = d;
            v->integers[j] = i;
        } else if (code == MOJOLEARN_VALUE_INTEGERS) {
            int64_t t = cr_get(r, e, "integers"), i = 0;
            int64_t *d = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)cr_len(r, t), sizeof(int64_t)));
            for (int64_t x = cr_first(r, t); x >= 0; x = cr_after(r, t, x)) d[i++] = cr_integer(r, x);
            v->tuples[j] = (const double *)(const void *)d; /* MOJOLEARN_VALUE_INTEGERS: the int64 elements */
            v->integers[j] = i;
            if (mc_shaped_value(c, e, v, j, code, t) < 0) return -1;  /* (lane w560-array-params: a stated shape) */
        } else if (code == MOJOLEARN_VALUE_TEXTS) {
            int64_t t = cr_get(r, e, "texts"), bytes = 0, i = 0;
            for (int64_t x = cr_first(r, t); x >= 0; x = cr_after(r, t, x)) bytes += (int64_t)strlen(mc_text(c, cr_str(r, x))) + 1;
            char *joined = (char *)mc_kept(&c->keep, cr_alloc((size_t)(bytes > 0 ? bytes : 1), 1));
            for (int64_t x = cr_first(r, t); x >= 0; x = cr_after(r, t, x), i++) {
                const char *s = mc_text(c, cr_str(r, x));
                size_t k = strlen(s);
                memcpy(joined, s, k); /* the NUL is the zeroed byte after it */
                joined += k + 1;
            }
            v->texts[j] = joined - bytes;
            v->integers[j] = i;
        }
    }
    return 0;
}

/* element i of a buffer of `dtype` written from d (a float dtype; F16 its value as half bits) or w (an integer dtype;
   BF16 its bits); a complex dtype's part i */
static void mc_store(unsigned char *b, int64_t dtype, int64_t i, double d, int64_t w) {
    switch (dtype) {
    case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { float v = (float)d; memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: memcpy(b + 8 * i, &d, 8); break;
    case MOJOLEARN_DTYPE_F16: { uint16_t v = cr_f16_bits(d); memcpy(b + 2 * i, &v, 2); break; }
    case MOJOLEARN_DTYPE_I32: { int32_t v = (int32_t)w; memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_U32: { uint32_t v = (uint32_t)w; memcpy(b + 4 * i, &v, 4); break; }
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: memcpy(b + 8 * i, &w, 8); break;
    case MOJOLEARN_DTYPE_BF16: { uint16_t v = (uint16_t)w; memcpy(b + 2 * i, &v, 2); break; }
    case MOJOLEARN_DTYPE_I8: b[i] = (unsigned char)(int8_t)w; break;
    /* lane w560-array-params: the 2-byte integers (they fell to the 1-byte default) */
    case MOJOLEARN_DTYPE_I16: { int16_t v = (int16_t)w; memcpy(b + 2 * i, &v, 2); break; }
    case MOJOLEARN_DTYPE_U16: { uint16_t v = (uint16_t)w; memcpy(b + 2 * i, &v, 2); break; }
    default: b[i] = (unsigned char)w; break; /* U8, BOOL */
    }
}

static int mc_hex_digit(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/* version 2 `bits`: n words of 2 x size hexadecimal digits (most significant first) into b, each element in the
   host's byte order (what the library reads); 0, or -1 on a malformed word */
static int mc_bits_bytes(mc_case *c, int64_t list, int64_t size, int64_t n, unsigned char *b) {
    const cr_record *r = c->r;
    if (cr_len(r, list) != n || size < 1 || size > 8) return -1;
    int64_t i = 0;
    for (int64_t x = cr_first(r, list); x >= 0; x = cr_after(r, list, x), i++) {
        const char *w = cr_str(r, x);
        if (w == NULL || (int64_t)strlen(w) != 2 * size) return -1;
        uint64_t u = 0;
        for (int64_t k = 0; k < 2 * size; k++) {
            int d = mc_hex_digit(w[k]);
            if (d < 0) return -1;
            u = (u << 4) | (uint64_t)d;
        }
        if (size == 8) memcpy(b + 8 * i, &u, 8);
        else if (size == 4) { uint32_t v = (uint32_t)u; memcpy(b + 4 * i, &v, 4); }
        else if (size == 2) { uint16_t v = (uint16_t)u; memcpy(b + 2 * i, &v, 2); }
        else b[i] = (unsigned char)u;
    }
    return 0;
}

/* version 2 `fill` (docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): n elements of `dtype` generated into b. Every
   operation is its own statement (rounded on its own: no fused multiply-add), so every language makes the same words. */
static int mc_fill_bytes(mc_case *c, int64_t fill, int64_t dtype, int64_t n, unsigned char *b) {
    const cr_record *r = c->r;
    const char *rule = cr_str(r, cr_get(r, fill, "rule"));
    int real = dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_F16;
    double start = cr_number(r, cr_get(r, fill, "start")), step = cr_number(r, cr_get(r, fill, "step"));
    double stop = cr_number(r, cr_get(r, fill, "stop")), lo = cr_number(r, cr_get(r, fill, "lo"));
    double hi = cr_number(r, cr_get(r, fill, "hi"));
    int64_t values = cr_get(r, fill, "values"), len = cr_len(r, values), times = cr_integer(r, cr_get(r, fill, "times"));
    int64_t x = cr_integer(r, cr_get(r, fill, "seed"));
    if (rule == NULL) return -1;
    double d = 0.0;
    if (!strcmp(rule, "linspace") && n > 1) {
        double span = stop - start;
        d = span / (double)(n - 1);
    }
    for (int64_t i = 0; i < n; i++) {
        double v = 0.0;
        int64_t w = 0;
        if (!strcmp(rule, "arange")) {
            double p = (double)i * step;
            v = start + p;
        } else if (!strcmp(rule, "linspace")) {
            double p = (double)i * d;
            v = (i == n - 1 && n > 1) ? stop : start + p;
        } else if (!strcmp(rule, "lcg")) {
            x = (48271 * x) % 2147483647; /* exact in int64 (and in a float64: below 2^47) */
            if (real) {
                double u = (double)x / 2147483647.0;
                double span = hi - lo;
                double p = span * u;
                v = lo + p;
            } else {
                int64_t ilo = (int64_t)lo, ihi = (int64_t)hi;
                w = ilo + x % (ihi - ilo + 1);
                v = (double)w;
            }
        } else if (!strcmp(rule, "tile") && len > 0) {
            v = cr_number(r, cr_at(r, values, i % len));
        } else if (!strcmp(rule, "repeat") && len > 0 && times > 0) {
            v = cr_number(r, cr_at(r, values, (i / times) % len));
        } else {
            return -1;
        }
        if (strcmp(rule, "lcg") != 0 || real) w = (int64_t)v;
        mc_store(b, dtype, i, v, w);
    }
    return 0;
}

/* one input array: its bytes in its dtype (kept by the case), rank and extents */
typedef struct {
    const char *key, *to;
    const void *data;
    int64_t dtype, rank, shape[8], count;
} mc_array;

/* a sparse array (conformance_cases.py `_sparse`) as the C library's descriptor: mojolearn_sparse's twelve words,
   then (MOJOLEARN_SPARSE_COUNTED) the three counts the case states, deliberately short ones included so a case tests
   the library's refusal (the generator keeps every count within its part). Laid exactly as the case gives it: the
   parts in their dtypes, the shape, nnz, layout and counts as stated; nothing about them is checked here. */
typedef struct {
    mojolearn_sparse d;
    int64_t counts[3];
} mc_sparse;

/* the descriptor of sparse record `s` (its parts kept by the case), its shape in *rows / *cols; NULL (printed) on a
   part of a dtype this runner cannot write */
static const void *mc_sparse_of(mc_case *c, int64_t s, const char *key, int64_t *rows, int64_t *cols) {
    static const char *const names[3] = {"indptr", "indices", "data"};
    const cr_record *r = c->r;
    const void *parts[3] = {NULL, NULL, NULL};
    int64_t dtypes[3] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_F64};
    for (int k = 0; k < 3; k++) {
        int64_t p = cr_get(r, s, names[k]), data = cr_get(r, p, "data");
        const char *word = cr_str(r, cr_get(r, p, "dtype"));
        if (word == NULL || !*word) continue; /* (no values given: the pattern form, a NULL data array) */
        int64_t dtype = mc_dtype_code(word), size = mc_element_bytes(dtype), n = cr_len(r, data), i = 0;
        if (dtype < 0 || size == 0) {
            mc_fail(c, "sparse array %s: its %s's dtype %s is one this runner cannot write", key, names[k], word);
            return NULL;
        }
        unsigned char *b = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), (size_t)size));
        for (int64_t x = cr_first(r, data); x >= 0; x = cr_after(r, data, x), i++)
            mc_store(b, dtype, i, cr_number(r, x), cr_integer(r, x));
        parts[k] = b;
        dtypes[k] = dtype;
    }
    mc_sparse *m = (mc_sparse *)mc_kept(&c->keep, cr_alloc(1, sizeof(mc_sparse)));
    m->d.layout = cr_integer(r, cr_get(r, s, "layout"));
    m->d.rows = *rows = cr_integer(r, cr_get(r, s, "rows"));
    m->d.cols = *cols = cr_integer(r, cr_get(r, s, "cols"));
    m->d.nnz = cr_integer(r, cr_get(r, s, "nnz"));
    m->d.data = parts[2];
    m->d.data_dtype = dtypes[2];
    m->d.indices = parts[1];
    m->d.index_dtype = dtypes[1];
    m->d.pointers = parts[0];
    m->d.pointer_dtype = dtypes[0];
    m->d.flags = MOJOLEARN_SPARSE_COUNTED |
                 (cr_kind(r, cr_get(r, s, "canonical")) == 't' ? MOJOLEARN_SPARSE_CANONICAL : 0);
    m->d.reserved = 0;
    int64_t counts = cr_get(r, s, "counts");
    for (int k = 0; k < 3; k++) m->counts[k] = cr_integer(r, cr_at(r, counts, k));
    return m;
}

/* a table X (conformance_cases.py `_table`) as the C library's descriptor: one mojolearn_table of one
   MOJOLEARN_COLUMN_CELLS piece per column, each cell's exact kind as the case gives it (an integer or a boolean
   MOJOLEARN_CELL_INTEGER with its value, a float MOJOLEARN_CELL_REAL with its bits, a text MOJOLEARN_CELL_TEXT with its
   UTF-8 bytes, null MOJOLEARN_CELL_NONE); its rows and columns in *rows / *cols. Laid as given (kept by the case):
   nothing is converted or checked here; what each cell is as a number or a category is the library's. NULL (printed)
   on columns of different lengths */
static const void *mc_table_of(mc_case *c, int64_t t, const char *key, int64_t *rows, int64_t *cols) {
    const cr_record *r = c->r;
    int64_t n_cols = cr_len(r, t), n_rows = cr_len(r, cr_first(r, t)), j = 0;
    mojolearn_column *pieces =
        (mojolearn_column *)mc_kept(&c->keep, cr_alloc((size_t)(n_cols > 0 ? n_cols : 1), sizeof(mojolearn_column)));
    for (int64_t col = cr_first(r, t); col >= 0; col = cr_after(r, t, col), j++) {
        if (cr_len(r, col) != n_rows) {
            mc_fail(c, "table array %s: column %lld holds %lld rows, column 0 %lld", key, (long long)j,
                    (long long)cr_len(r, col), (long long)n_rows);
            return NULL;
        }
        size_t bytes = 0;
        for (int64_t x = cr_first(r, col); x >= 0; x = cr_after(r, col, x))
            if (cr_kind(r, x) == 's') bytes += strlen(cr_str(r, x));
        unsigned char *tags = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)(n_rows > 0 ? n_rows : 1), 1));
        int64_t *aux = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(n_rows > 0 ? n_rows : 1), sizeof(int64_t)));
        int64_t *offsets = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)n_rows + 1, sizeof(int64_t)));
        char *text = (char *)mc_kept(&c->keep, cr_alloc(bytes > 0 ? bytes : 1, 1));
        int64_t i = 0, at = 0;
        offsets[0] = 0;
        for (int64_t x = cr_first(r, col); x >= 0; x = cr_after(r, col, x), i++) {
            char kind = cr_kind(r, x);
            aux[i] = 0;
            if (kind == 's') {
                size_t k = strlen(cr_str(r, x));
                memcpy(text + at, cr_str(r, x), k);
                at += (int64_t)k;
                tags[i] = MOJOLEARN_CELL_TEXT;
            } else if (kind == 'n') {
                tags[i] = MOJOLEARN_CELL_NONE;
            } else if (kind == 'd') {
                double d = cr_number(r, x);
                memcpy(&aux[i], &d, sizeof d);
                tags[i] = MOJOLEARN_CELL_REAL;
            } else {
                aux[i] = cr_integer(r, x); /* an integer, or a boolean as 0 / 1 */
                tags[i] = MOJOLEARN_CELL_INTEGER;
            }
            offsets[i + 1] = at;
        }
        mojolearn_column *p = &pieces[j];
        memset(p, 0, sizeof *p);
        p->kind = MOJOLEARN_COLUMN_CELLS;
        p->feature = j;
        p->rows = n_rows;
        p->data = tags;
        p->aux = aux;
        p->text = text;
        p->offsets = offsets;
    }
    mojolearn_table *table = (mojolearn_table *)mc_kept(&c->keep, cr_alloc(1, sizeof(mojolearn_table)));
    memset(table, 0, sizeof *table);
    table->rows = *rows = n_rows;
    table->cols = *cols = n_cols;
    table->n_pieces = n_cols;
    table->pieces = pieces;
    return table;
}

/* room for `more` arrays after the n in *out (capacity *cap): a larger array kept by the case, the n copied over (the
   old one stays kept until the case's end; no array is read through it after) */
static void mc_arrays_room(mc_case *c, mc_array **out, int64_t n, int64_t *cap, int64_t more) {
    if (n + more <= *cap) return;
    int64_t grown = n + more;
    mc_array *bigger = (mc_array *)mc_kept(&c->keep, cr_alloc((size_t)grown, sizeof(mc_array)));
    if (n > 0) memcpy(bigger, *out, (size_t)n * sizeof(mc_array));
    *out = bigger;
    *cap = grown;
}

/* the case word every_field: is `ref` "$k.*" (every field of $k's answer)? */
static int mc_every_field_ref(const char *ref) {
    size_t n = ref ? strlen(ref) : 0;
    return n > 3 && ref[0] == '$' && ref[n - 2] == '.' && ref[n - 1] == '*';
}

/* the earlier answer "$k" of an every_field ref "$k.*" (printed and NULL when it is no RESULT a call kept) */
static const mc_slot *mc_every_field_slot(mc_case *c, const char *ref) {
    char head[128];
    size_t n = strlen(ref) - 2;
    if (n >= sizeof head) n = sizeof head - 1;
    memcpy(head, ref, n);
    head[n] = 0;
    const mc_slot *s = mc_slot_named(c, head);
    if (s == NULL || s->kind != MC_RESULT || s->result == 0) {
        mc_fail(c, "%s: %s kept no answer of named fields (refused, never made, or no RESULT)", ref, head);
        return NULL;
    }
    return s;
}

/* field `i` of the RESULT `result` by its public name (mojolearn_result_name: '@' form words are not among them) into
   f, its name kept by the case in *name; 0, or -1 printed */
static int mc_result_field_at(mc_case *c, int64_t result, int64_t i, const char **name, mc_field *f) {
    int64_t length = 0;
    memset(f, 0, sizeof *f);
    if (mojolearn_result_name(result, i, NULL, 0, &length) != 0 || length < 0) {
        mc_fail(c, "field %lld of an answer: no name (%s)", (long long)i, last_error());
        return -1;
    }
    char *kept = (char *)mc_kept(&c->keep, cr_alloc((size_t)length + 1, 1));
    if (mojolearn_result_name(result, i, kept, length + 1, &length) != 0) {
        mc_fail(c, "field %lld of an answer: no name (%s)", (long long)i, last_error());
        return -1;
    }
    *name = kept;
    if (mc_result_field(result, kept, f) != 0) {
        mc_fail(c, "field %s of an answer could not be read: %s", kept, last_error());
        mc_field_free(f);
        return -1;
    }
    return 0;
}

/* the case word every_field in an array list ({"key": K, "ref": "$k.*"}, as the verify's field "*",
   core/verify_run.mojo `_resolved_arrays`): every numeric field of $k's answer, in order, one block array each under
   its own name ("<K><name>" when K ends with "."), in its own dtype and shape, its bytes kept by the case. A TEXT field
   (a state_dict's list of names) and a None field are no array a load reads: left out. Appended to *out (n, cap); -1
   printed */
static int mc_every_field_arrays(mc_case *c, int64_t e, const char *ref, mc_array **out, int64_t *n, int64_t *cap) {
    const cr_record *r = c->r;
    const mc_slot *s = mc_every_field_slot(c, ref);
    if (s == NULL) return -1;
    int64_t count = 0;
    if (mojolearn_result_count(s->result, &count) != 0 || count < 0) {
        mc_fail(c, "%s: its fields could not be counted: %s", ref, last_error());
        return -1;
    }
    mc_arrays_room(c, out, *n, cap, count);
    const char *key = cr_str(r, cr_get(r, e, "key"));
    size_t prefix = key && *key && key[strlen(key) - 1] == '.' ? strlen(key) : 0;
    for (int64_t i = 0; i < count; i++) {  /* the earlier answer's fields: a state_dict's tensors */
        const char *name = NULL;
        mc_field f;
        if (mc_result_field_at(c, s->result, i, &name, &f) != 0) return -1;
        if (f.dtype == MOJOLEARN_DTYPE_TEXT || f.dtype == MOJOLEARN_DTYPE_NONE || f.raw == NULL) {
            mc_field_free(&f);
            continue;
        }
        if (mc_element_bytes(f.dtype) == 0) {
            /* (never a zero-element array passed in its place: a field dtype this runner does not know fails) */
            mc_fail(c, "%s: field %s is a dtype (%lld) this runner does not know", ref, name, (long long)f.dtype);
            mc_field_free(&f);
            return -1;
        }
        mc_array *a = &(*out)[(*n)++];
        memset(a, 0, sizeof *a);
        if (prefix) {
            char *joined = (char *)mc_kept(&c->keep, cr_alloc(prefix + strlen(name) + 1, 1));
            memcpy(joined, key, prefix);
            strcpy(joined + prefix, name);
            a->key = joined;
        } else {
            a->key = name;
        }
        a->to = "block";
        a->dtype = f.dtype;
        a->rank = f.rank;
        memcpy(a->shape, f.shape, sizeof a->shape);
        a->count = f.raw_bytes / (mc_element_bytes(f.dtype) ? mc_element_bytes(f.dtype) : 1);
        a->data = mc_kept(&c->keep, f.raw);
        f.raw = NULL;
        mc_field_free(&f);
    }
    return 0;
}

/* the generic input form "text_hex" (conformance_cases.py): a TEXT array's values given as bytes, each value the
   bytes its hex text spells (two digits a byte, none of them 00), laid NUL-ended back to back as a caller's texts are
   (kept by the case): the only way a case holds bytes that are not UTF-8. Layout only: whether the bytes are text is
   the library's to say. NULL (printed) on a text that is no hex */
static const char *mc_text_hex(mc_case *c, int64_t list, const char *key) {
    const cr_record *r = c->r;
    int64_t bytes = 0, at = 0;
    for (int64_t x = cr_first(r, list); x >= 0; x = cr_after(r, list, x))
        bytes += (int64_t)strlen(cr_str(r, x) ? cr_str(r, x) : "") / 2 + 1;
    char *joined = (char *)mc_kept(&c->keep, cr_alloc((size_t)(bytes > 0 ? bytes : 1), 1));
    for (int64_t x = cr_first(r, list); x >= 0; x = cr_after(r, list, x)) {
        const char *w = cr_str(r, x) ? cr_str(r, x) : "";
        size_t n = strlen(w);
        for (size_t k = 0; k + 1 < n; k += 2) {  /* one value's bytes */
            int hi = mc_hex_digit(w[k]), lo = mc_hex_digit(w[k + 1]);
            if (hi < 0 || lo < 0) {
                mc_fail(c, "array %s: its text_hex holds a character that is no hex digit", key);
                return NULL;
            }
            joined[at++] = (char)(hi * 16 + lo);
        }
        if (n % 2) {
            mc_fail(c, "array %s: a text_hex value holds an odd number of hex digits", key);
            return NULL;
        }
        at++; /* the NUL is the zeroed byte after it */
    }
    return joined;
}

/* the generic input form "strides" (conformance_cases.py `_strides`): array `a`'s elements, given in C order, laid
   at the record's ELEMENT strides (one per axis; 0 a broadcast axis, whose later indices write the elements its first
   gives again) in a buffer of their own, kept by the case, and passed as a mojolearn_strided descriptor (its dtype the
   element dtype, its byte strides the element strides times the element size) with MOJOLEARN_LAYOUT_STRIDED or-ed
   into its dtype word, as an adapter passes a caller's strided view. Layout only. 0, or -1 printed.
   The generic input form "int_na" (conformance_cases.py `_int_na`): the same descriptor carrying
   MOJOLEARN_STRIDED_INT_NA, as R lends an integer or integer64 array whose lowest value is the missing one; without
   "strides" the elements stay contiguous in C order (each axis's element stride the product of the later extents).
   What a missing value is to the call is the library's: nothing is read or changed here. */
static int mc_strided_word(mc_case *c, int64_t e, mc_array *a) {
    const cr_record *r = c->r;
    int64_t list = cr_get(r, e, "strides");
    int na = cr_kind(r, cr_get(r, e, "int_na")) == 't';
    if (list < 0 && !na) return 0;
    int64_t size = mc_element_bytes(a->dtype);
    if (a->dtype < 0 || a->dtype == MOJOLEARN_DTYPE_TEXT || size == 0 || a->rank < 1 || a->rank > 8 ||
        (list >= 0 && cr_len(r, list) != a->rank)) {
        mc_fail(c, "array %s: strides (and int_na) are of a numeric array of rank 1 .. 8, one element stride per axis",
                a->key);
        return -1;
    }
    int64_t step[8] = {0}, index[8] = {0}, span = 1;
    for (int64_t k = a->rank - 1, run = 1; list < 0 && k >= 0; k--) {  /* contiguous: C order (int_na alone) */
        step[k] = run;
        run *= a->shape[k];
    }
    for (int64_t k = 0; k < a->rank; k++) {  /* the axes (at most 8) */
        if (list >= 0) step[k] = cr_integer(r, cr_at(r, list, k));
        if (step[k] < 0) {
            mc_fail(c, "array %s: a negative stride", a->key);
            return -1;
        }
        if (a->shape[k] > 0) span += step[k] * (a->shape[k] - 1);
    }
    unsigned char *buf = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)span, (size_t)size));
    memset(buf, 0, (size_t)span * (size_t)size);
    for (int64_t i = 0; i < a->count; i++) {  /* the elements in C order */
        int64_t at = 0;
        for (int64_t k = 0; k < a->rank; k++) at += index[k] * step[k];
        memcpy(buf + at * size, (const unsigned char *)a->data + i * size, (size_t)size);
        for (int64_t k = a->rank - 1; k >= 0; k--) {  /* the next C-order index */
            if (++index[k] < a->shape[k]) break;
            index[k] = 0;
        }
    }
    mojolearn_strided *d = (mojolearn_strided *)mc_kept(&c->keep, cr_alloc(1, sizeof(mojolearn_strided)));
    memset(d, 0, sizeof *d);
    d->data = buf;
    d->dtype = a->dtype;
    d->rank = a->rank;
    if (na) d->flags = MOJOLEARN_STRIDED_INT_NA;  /* (the header: the dtype's lowest value is the missing value) */
    int64_t *words = (int64_t *)(void *)d;  /* words 6 .. 13 the extents, 14 .. 21 the byte strides (the header) */
    for (int64_t k = 0; k < a->rank; k++) {
        words[6 + k] = a->shape[k];
        words[14 + k] = step[k] * size;
    }
    a->data = d;
    a->dtype = MOJOLEARN_LAYOUT_STRIDED | d->dtype;  /* (the header: or-ed into the dtype word) */
    return 0;
}

/* a ref "$k" to a whole answer that is a CSR matrix (a RESULT of exactly data, indices, indptr, shape: a vectorizer's or
   an encoder's transform) as the sparse input it is (an inverse_transform's X): the C library's descriptor over copies
   of its parts, each in its own dtype (kept by the case). 1 when it was one, 0 when the ref names one output or an
   answer of another form (read as before) */
static int mc_csr_ref(mc_case *c, const char *ref, mc_array *a) {
    static const char *const names[4] = {"indptr", "indices", "data", "shape"};
    const mc_slot *s = strchr(ref, '.') ? NULL : mc_slot_named(c, ref);
    int64_t count = 0;
    mc_field f[4];
    if (s == NULL || s->kind != MC_RESULT || s->result == 0 || mojolearn_result_count(s->result, &count) != 0 ||
        count != 4)
        return 0;
    for (int k = 0; k < 4; k++) {
        if (mc_read_quiet(c, s, names[k], &f[k], 1) != 0) {
            while (k-- > 0) mc_field_free(&f[k]);
            return 0;
        }
    }
    int csr = f[3].count == 2 && f[0].count == mc_word(&f[3], 0) + 1 && f[1].count == f[2].count;
    if (csr) {
        mc_sparse *m = (mc_sparse *)mc_kept(&c->keep, cr_alloc(1, sizeof(mc_sparse)));
        m->d.layout = MOJOLEARN_SPARSE_CSR;
        m->d.rows = mc_word(&f[3], 0);
        m->d.cols = mc_word(&f[3], 1);
        m->d.nnz = f[2].count;
        m->d.data = mc_kept(&c->keep, f[2].raw);
        m->d.data_dtype = f[2].dtype;
        m->d.indices = mc_kept(&c->keep, f[1].raw);
        m->d.index_dtype = f[1].dtype;
        m->d.pointers = mc_kept(&c->keep, f[0].raw);
        m->d.pointer_dtype = f[0].dtype;
        m->d.flags = MOJOLEARN_SPARSE_COUNTED;
        m->d.reserved = 0;
        for (int k = 0; k < 3; k++) {
            m->counts[k] = f[k].count;
            f[k].raw = NULL; /* (the case's now) */
        }
        a->data = m;
        a->dtype = MOJOLEARN_LAYOUT_SPARSE;
        a->rank = 2;
        a->shape[0] = m->d.rows;
        a->shape[1] = m->d.cols;
        a->count = 0;
    }
    for (int k = 0; k < 4; k++) mc_field_free(&f[k]);
    return csr;
}

/* the record's arrays (normalized: key, to, dtype, shape, data, ref) into *out_p, an array kept by the case and sized
   from the record (2026-12-15: no fixed count: fn__neuralops__mpnn passes 17; an every_field ref adds one array per
   field of the answer it names); -1 on a problem (printed) */
static int mc_arrays(mc_case *c, int64_t list, mc_array **out_p, int64_t *n_out) {
    const cr_record *r = c->r;
    int64_t n = 0, cap = cr_len(r, list);
    mc_array *out = (mc_array *)mc_kept(&c->keep, cr_alloc((size_t)(cap > 0 ? cap : 1), sizeof(mc_array)));
    if (cap < 1) cap = 1;
    *out_p = out;
    *n_out = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e)) {
        const char *every = cr_str(r, cr_get(r, e, "ref"));
        if (mc_every_field_ref(every)) {
            if (mc_every_field_arrays(c, e, every, &out, &n, &cap) != 0) return -1;
            /* (the entries after it: room for each of the record's own arrays still to come) */
            mc_arrays_room(c, &out, n, &cap, cr_len(r, list));
            *out_p = out;
            continue;
        }
        mc_arrays_room(c, &out, n, &cap, 1);
        *out_p = out;
        mc_array *a = &out[n++];
        memset(a, 0, sizeof *a);
        a->key = cr_str(r, cr_get(r, e, "key"));
        a->to = cr_str(r, cr_get(r, e, "to"));
        if (cr_kind(r, cr_get(r, e, "none")) == 't') {
            /* the generic input form "none" (conformance_cases.py): an entry with NULL data, rank 0, as an adapter
               passes a None item of an ARRAY LIST; the core refuses it in the list's words */
            a->data = NULL;
            a->dtype = MOJOLEARN_DTYPE_F64;
            a->rank = 0;
            a->count = 0;
            continue;
        }
        int64_t sparse = cr_get(r, e, "sparse");
        if (sparse >= 0 && cr_kind(r, sparse) == 'o') {
            /* a sparse array: its descriptor where the dense array would go (x, or the block), dtype
               MOJOLEARN_LAYOUT_SPARSE, rank 2 of its stated shape */
            int64_t rows = 0, cols = 0;
            a->data = mc_sparse_of(c, sparse, a->key, &rows, &cols);
            if (a->data == NULL) return -1;
            a->dtype = MOJOLEARN_LAYOUT_SPARSE;
            a->rank = 2;
            a->shape[0] = rows;
            a->shape[1] = cols;
            a->count = 0;
            continue;
        }
        int64_t table = cr_get(r, e, "table");
        if (table >= 0 && cr_kind(r, table) == 'a') {
            /* a table X: its descriptor where the dense array would go, dtype MOJOLEARN_X_TABLE, rank 2 of its rows and
               columns (the core reads the table's own counts) */
            int64_t rows = 0, cols = 0;
            a->data = mc_table_of(c, table, a->key, &rows, &cols);
            if (a->data == NULL) return -1;
            a->dtype = MOJOLEARN_X_TABLE;
            a->rank = 2;
            a->shape[0] = rows;
            a->shape[1] = cols;
            a->count = 0;
            continue;
        }
        const char *ref = cr_str(r, cr_get(r, e, "ref"));
        if (ref && *ref) {
            mc_field f;
            if (mc_csr_ref(c, ref, a)) continue;
            if (mc_read_ref(c, ref, &f) != 0) return -1;
            a->dtype = f.dtype;
            a->rank = f.rank;
            memcpy(a->shape, f.shape, sizeof a->shape);
            a->count = f.dtype == MOJOLEARN_DTYPE_TEXT ? f.shape[0] : f.raw_bytes / (mc_element_bytes(f.dtype) ? mc_element_bytes(f.dtype) : 1);
            if (f.dtype == MOJOLEARN_DTYPE_TEXT) {
                a->data = mc_kept(&c->keep, f.text);
                f.text = NULL;
            } else {
                a->data = mc_kept(&c->keep, f.raw);
                f.raw = NULL;
            }
            mc_field_free(&f);
            /* version 2 `reshape`: the same elements under another shape */
            int64_t reshape = cr_get(r, e, "shape");
            if (cr_len(r, reshape) > 0) {
                int64_t count = 1, rank = cr_len(r, reshape);
                for (int64_t k = 0; k < rank && k < 8; k++) count *= cr_integer(r, cr_at(r, reshape, k));
                if (count != a->count) {
                    mc_fail(c, "array %s: %s holds %lld elements, the reshape asks %lld", a->key, ref,
                            (long long)a->count, (long long)count);
                    return -1;
                }
                a->rank = rank;
                for (int64_t k = 0; k < rank && k < 8; k++) a->shape[k] = cr_integer(r, cr_at(r, reshape, k));
            }
            continue;
        }
        a->dtype = mc_dtype_code(cr_str(r, cr_get(r, e, "dtype")));
        int64_t shape = cr_get(r, e, "shape"), data = cr_get(r, e, "data");
        a->rank = cr_len(r, shape);
        a->count = 1;
        for (int64_t k = 0; k < a->rank && k < 8; k++) {
            a->shape[k] = cr_integer(r, cr_at(r, shape, k));
            a->count *= a->shape[k];
        }
        if (cr_get(r, e, "bits") >= 0 || cr_get(r, e, "fill") >= 0) {
            /* version 2: the elements as IEEE / integer words, or generated by a fill rule */
            int64_t size = mc_element_bytes(a->dtype), parts = (a->dtype == MOJOLEARN_DTYPE_C64 ||
                                                                a->dtype == MOJOLEARN_DTYPE_C128) ? 2 : 1;
            if (a->dtype == MOJOLEARN_DTYPE_C64 || a->dtype == MOJOLEARN_DTYPE_C128) size /= 2;
            if (a->dtype < 0 || size == 0) {
                mc_fail(c, "array %s: a dtype this runner does not know", a->key);
                return -1;
            }
            int64_t n = a->count * parts;
            unsigned char *b = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), (size_t)size));
            if (cr_get(r, e, "bits") >= 0 ? mc_bits_bytes(c, cr_get(r, e, "bits"), size, n, b)
                                          : mc_fill_bytes(c, cr_get(r, e, "fill"), a->dtype, n, b)) {
                mc_fail(c, "array %s: its bits or fill could not be read", a->key);
                return -1;
            }
            a->data = b;
            if (mc_strided_word(c, e, a) != 0) return -1;
            continue;
        }
        if (a->dtype == MOJOLEARN_DTYPE_TEXT && cr_kind(r, cr_get(r, e, "text_hex")) == 'a') {
            /* the texts given as bytes (mc_text_hex): the values' count is the shape's */
            a->data = mc_text_hex(c, cr_get(r, e, "text_hex"), a->key);
            if (a->data == NULL) return -1;
            continue;
        }
        if (a->dtype == MOJOLEARN_DTYPE_TEXT) {
            int64_t bytes = 0;
            for (int64_t x = cr_first(r, data); x >= 0; x = cr_after(r, data, x)) bytes += (int64_t)strlen(cr_str(r, x)) + 1;
            char *joined = (char *)mc_kept(&c->keep, cr_alloc((size_t)(bytes > 0 ? bytes : 1), 1));
            int64_t at = 0;
            for (int64_t x = cr_first(r, data); x >= 0; x = cr_after(r, data, x)) {
                size_t k = strlen(cr_str(r, x));
                memcpy(joined + at, cr_str(r, x), k);
                at += (int64_t)k + 1;
            }
            a->data = joined;
            continue;
        }
        int64_t size = mc_element_bytes(a->dtype), parts = cr_len(r, data);
        if (a->dtype < 0 || size == 0) {
            mc_fail(c, "array %s: a dtype this runner does not know", a->key);
            return -1;
        }
        unsigned char *b = (unsigned char *)mc_kept(&c->keep, cr_alloc((size_t)(parts > 0 ? parts : 1), (size_t)size));
        int64_t i = 0;
        /* a complex array's data are its (re, im) parts (2 x its elements), each written in the part's size */
        for (int64_t x = cr_first(r, data); x >= 0; x = cr_after(r, data, x), i++)
            mc_store(b, a->dtype, i, cr_number(r, x), cr_integer(r, x)); /* BF16: its bits */
        a->data = b;
        if (mc_strided_word(c, e, a) != 0) return -1;
    }
    *n_out = n;
    return 0;
}

/* ---- the calls */

/* the class of a state (the text buffer protocol), kept by the case; `fallback` when the library answers none */
static const char *mc_class(mc_case *c, int64_t state, const char *fallback) {
    int64_t length = 0;
    if (mojolearn_estimator_class(state, NULL, 0, &length) != 0 || length <= 0) return fallback;
    char *buf = (char *)mc_kept(&c->keep, cr_alloc((size_t)length + 1, 1));
    if (mojolearn_estimator_class(state, buf, length + 1, &length) != 0) return fallback;
    return buf;
}

/* the construct values (the E records' form: cr_construct_values' kinds; version 2 adds estimator / estimators (refs),
   dict, integers, texts) as the C API's arrays, kept by the case; *handles NULL unless an estimator list needs it.
   -1 (printed) on a kind or a ref this runner cannot pass. */
static int mc_construct(mc_case *c, int64_t list, cr_values *v, const int64_t *const **handles) {
    /* ("object": MOJOLEARN_VALUE_OBJECT with its text, as mc_values_h passes a call value's) */
    static const char *const kinds[] = {"int", "float", "bool", "str", "None", "numbers", "array", "dict", "estimator",
                                        "estimators", "integers", "texts", "object"};
    static const int64_t codes[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL,
                                    MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_NUMBERS,
                                    MOJOLEARN_VALUE_ARRAY, MOJOLEARN_VALUE_DICT, MOJOLEARN_VALUE_ESTIMATOR,
                                    MOJOLEARN_VALUE_ESTIMATOR_LIST, MOJOLEARN_VALUE_INTEGERS, MOJOLEARN_VALUE_TEXTS,
                                    MOJOLEARN_VALUE_OBJECT};
    const cr_record *r = c->r;
    int64_t n = cr_len(r, list);
    cr_values_alloc(v, n);
    mc_kept(&c->keep, (void *)v->keys);
    mc_kept(&c->keep, v->kinds);
    mc_kept(&c->keep, v->numbers);
    mc_kept(&c->keep, v->integers);
    mc_kept(&c->keep, (void *)v->texts);
    mc_kept(&c->keep, (void *)v->tuples);
    const int64_t **h = (const int64_t **)mc_kept(&c->keep, cr_alloc((size_t)(n > 0 ? n : 1), sizeof(int64_t *)));
    *handles = NULL;
    int64_t j = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e), j++) {
        const char *kind = cr_str(r, cr_get(r, e, "kind"));
        int64_t code = -1, value = cr_get(r, e, "value");
        for (int k = 0; kind && k < (int)(sizeof codes / sizeof codes[0]); k++)
            if (!strcmp(kind, kinds[k])) code = codes[k];
        if (kind != NULL && !strcmp(kind, "tree")) {
            /* a nested value (`mc_value_tree`): the make goes through _new_with_handles, which takes its node words */
            v->keys[j] = cr_str(r, cr_get(r, e, "param"));
            mc_value_tree(c, e, v, j, h);
            *handles = h;
            continue;
        }
        if (kind != NULL && !strcmp(kind, "saved")) {
            /* the bytes an earlier save (or damage) answered, as an ARRAY of byte values (a checkpoint's bytes) */
            const char *ref = cr_str(r, cr_get(r, e, "saved"));
            const mc_slot *s = mc_slot_named(c, ref);
            if (s == NULL || s->bytes == NULL) {
                mc_fail(c, "construct: %s holds no saved bytes", ref ? ref : "?");
                return -1;
            }
            double *flat = (double *)mc_kept(&c->keep, cr_alloc((size_t)(s->length > 0 ? s->length : 1), sizeof(double)));
            for (int64_t i = 0; i < s->length; i++) flat[i] = (double)((const unsigned char *)s->bytes)[i];
            v->keys[j] = cr_str(r, cr_get(r, e, "param"));
            v->kinds[j] = MOJOLEARN_VALUE_ARRAY;
            v->tuples[j] = flat;
            v->integers[j] = s->length;
            continue;
        }
        if (code < 0) {
            mc_fail(c, "a construct value of kind %s this runner does not know", kind ? kind : "?");
            return -1;
        }
        v->keys[j] = cr_str(r, cr_get(r, e, "param"));
        v->kinds[j] = code;
        if (code == MOJOLEARN_VALUE_INT || code == MOJOLEARN_VALUE_BOOL) {
            v->integers[j] = cr_integer(r, value);
            v->numbers[j] = (double)v->integers[j];
        } else if (code == MOJOLEARN_VALUE_FLOAT) {
            v->numbers[j] = cr_number(r, value);
        } else if (code == MOJOLEARN_VALUE_TEXT || code == MOJOLEARN_VALUE_OBJECT) {
            v->texts[j] = mc_text(c, cr_str(r, value));
        } else if (code == MOJOLEARN_VALUE_NUMBERS || code == MOJOLEARN_VALUE_ARRAY) {
            /* (cr_construct_values' form: an array's rows of `cols`, or a flat vector with cols 0) */
            int64_t cols = code == MOJOLEARN_VALUE_ARRAY ? cr_integer(r, cr_get(r, e, "cols")) : 0, count = 0, at = 0;
            for (int64_t item = cr_first(r, value); item >= 0; item = cr_after(r, value, item))
                count += cols ? cr_len(r, item) : 1;
            double *flat = (double *)mc_kept(&c->keep, cr_alloc((size_t)(count > 0 ? count : 1), sizeof(double)));
            for (int64_t item = cr_first(r, value); item >= 0; item = cr_after(r, value, item)) {
                if (cols)
                    for (int64_t x = cr_first(r, item); x >= 0; x = cr_after(r, item, x)) flat[at++] = cr_number(r, x);
                else
                    flat[at++] = cr_number(r, item);
            }
            v->tuples[j] = flat;
            v->integers[j] = count;
            if (code == MOJOLEARN_VALUE_ARRAY) v->numbers[j] = (double)cols;
        } else if (code == MOJOLEARN_VALUE_DICT) {
            mc_value_dict(c, e, v, j);
        } else if (code == MOJOLEARN_VALUE_ESTIMATOR) {
            const char *ref = cr_str(r, cr_get(r, e, "ref"));
            const mc_slot *s = mc_slot_named(c, ref);
            if (s == NULL || s->kind != MC_STATE) {
                mc_fail(c, "construct %s: %s is no state of this case", v->keys[j], ref ? ref : "?");
                return -1;
            }
            v->integers[j] = s->state;
        } else if (code == MOJOLEARN_VALUE_ESTIMATOR_LIST) {
            const int64_t *list_h = mc_ref_handles(c, cr_get(r, e, "refs"));
            if (list_h == NULL) return -1;
            h[j] = list_h;
            *handles = h;
            v->integers[j] = cr_len(r, cr_get(r, e, "refs"));
            v->texts[j] = mc_joined(c, cr_get(r, e, "names"), '\x1f');
        } else if (code == MOJOLEARN_VALUE_INTEGERS) {
            int64_t count = cr_len(r, value), i = 0;
            int64_t *d = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(count > 0 ? count : 1), sizeof(int64_t)));
            for (int64_t x = cr_first(r, value); x >= 0; x = cr_after(r, value, x)) d[i++] = cr_integer(r, x);
            v->tuples[j] = (const double *)(const void *)d;
            v->integers[j] = count;
        } else if (code == MOJOLEARN_VALUE_TEXTS) {
            int64_t bytes = 0, i = 0;
            for (int64_t x = cr_first(r, value); x >= 0; x = cr_after(r, value, x))
                bytes += (int64_t)strlen(mc_text(c, cr_str(r, x))) + 1;
            char *joined = (char *)mc_kept(&c->keep, cr_alloc((size_t)(bytes > 0 ? bytes : 1), 1)), *w = joined;
            for (int64_t x = cr_first(r, value); x >= 0; x = cr_after(r, value, x), i++) {
                const char *s = mc_text(c, cr_str(r, x));
                memcpy(w, s, strlen(s));
                w += strlen(s) + 1; /* the NUL is the zeroed byte after it */
            }
            v->texts[j] = joined;
            v->integers[j] = i;
        }
    }
    return 0;
}

/* whether any construct value is a state (estimator / estimators: the make goes through _new_with_handles) */
static int mc_construct_has_states(const cr_values *v) {
    for (int64_t j = 0; j < v->n; j++)
        if (v->kinds[j] == MOJOLEARN_VALUE_ESTIMATOR || v->kinds[j] == MOJOLEARN_VALUE_ESTIMATOR_LIST) return 1;
    return 0;
}

/* make `cls` from construct values (the E records' form; version 2: states as values, dicts, lists); the state into
   slot `as` (when given). A named constructor ("SCVI.load": a name with a dot) or a framework make (`framework`, the
   record's {framework, model, mode}; cls NULL) takes the class the core answers (version 2 `ctor` / `framework`). */
static int64_t mc_make(mc_case *c, const char *cls, int64_t construct, int64_t framework, const char *as,
                       mc_slot **made) {
    cr_values v;
    const int64_t *const *handles = NULL;
    memset(&v, 0, sizeof v);
    *made = NULL;
    if (mc_construct(c, construct, &v, &handles) != 0) return MC_BROKEN;
    int64_t family = -1, state = 0, rc;
    const cr_record *r = c->r;
    if (framework >= 0) {
        rc = mojolearn_estimator_new_framework(cr_str(r, cr_get(r, framework, "framework")),
                                               cr_str(r, cr_get(r, framework, "model")),
                                               cr_str(r, cr_get(r, framework, "mode")), v.n, v.keys, v.kinds,
                                               v.numbers, v.integers, v.texts, v.tuples, handles, &family, &state);
    } else if (handles != NULL || mc_construct_has_states(&v)) {
        rc = mojolearn_estimator_new_with_handles(cls, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                                  handles, &family, &state);
    } else {
        rc = mojolearn_estimator_new_named(cls, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                           &family, &state);
    }
    if (rc == 0 && state != 0) {
        mc_slot *s = mc_slot_new(c, as, MC_STATE);
        if (s == NULL) {
            mojolearn_member_free(family, state);
            return MC_BROKEN;
        }
        s->family = family;
        s->state = state;
        /* lane fix-convc: the state's own class, always (the case's name as the fallback): a NAMED CONSTRUCTOR's state
           is the class it constructs (LanguageModel(config) is a Sequential, core/member_host_door.mojo C56), whose
           methods a later call names; the case's name found none ("'LanguageModel' object has no attribute
           'evaluate'") */
        s->cls = mc_class(c, state, cls ? cls : "");
        *made = s;
    }
    return rc;
}

/* a method call: its op, fit output and query word from the core (mojolearn_estimator_method); a FIT ("fit") or a
   PARTIAL_FIT without block arrays is mojolearn_member_fit; every other call is mojolearn_member_call_named with no
   dst and a RESULT asked (every output kept by the core under its name), the scalar in *value */
static int64_t mc_method(mc_case *c, const mc_slot *on, const char *method, int64_t call, mc_slot *out) {
    const cr_record *r = c->r;
    cr_values v;
    const int64_t *const *handles = NULL;
    mc_array *arrays = NULL;
    int64_t n_arrays = 0;
    if (mc_values_h(c, cr_get(r, call, "values"), &v, &handles) != 0 ||
        mc_arrays(c, cr_get(r, call, "arrays"), &arrays, &n_arrays) != 0)
        return MC_BROKEN;
    int64_t op = -1, fit_output = 0, query = -1;
    int64_t rc = mojolearn_estimator_method(on->cls ? on->cls : "", method, 0, NULL, 0, NULL, &op, &fit_output, NULL, NULL, NULL, NULL,
                                            &query);
    if (rc != 0) return rc; /* an unknown method: the call's refusal (Python's AttributeError words) */
    const void *x = NULL, *y = NULL, *w = NULL;
    int64_t xr = 0, xc = 0, xt = MOJOLEARN_DTYPE_F32, yr = 0, yc = 0, yt = MOJOLEARN_DTYPE_F32, wl = 0,
            wt = MOJOLEARN_DTYPE_F32, steps = 0;
    /* the block's columns, as many as the call's arrays (kept by the case) */
    size_t room = (size_t)(n_arrays > 0 ? n_arrays : 1);
    const char **bkeys = (const char **)mc_kept(&c->keep, cr_alloc(room, sizeof(char *)));
    const void **bdata = (const void **)mc_kept(&c->keep, cr_alloc(room, sizeof(void *)));
    int64_t *branks = (int64_t *)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t)));
    int64_t *bdtypes = (int64_t *)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t)));
    const int64_t **bshapes = (const int64_t **)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t *)));
    int64_t nb = 0;
    for (int64_t k = 0; k < n_arrays; k++) {
        mc_array *a = &arrays[k];
        int text = a->dtype == MOJOLEARN_DTYPE_TEXT;
        /* the X / y descriptor is rows x cols (an X of rank 3 also its steps): cols is the product of every extent
           after the first, so an X of rank 4 or a y of rank 3 or more is passed whole, in its own word order (2026-12-15
           audit: the extents after the second were dropped, a (2, 6, 8) y went as 2 x 6, a (2, 1, 2, 2) X as 2 x 1) */
        int64_t rest = 1;
        for (int64_t q = 1; q < a->rank && q < 8; q++) rest *= a->shape[q];
        if (a->to && !strcmp(a->to, "x")) {
            x = a->data;
            xt = a->dtype;
            xr = a->rank > 0 ? a->shape[0] : 1;
            xc = text || a->rank < 2 ? 1 : rest;
            if (a->rank == 3) steps = MOJOLEARN_X_STEPS(a->shape[1]);
        } else if (a->to && !strcmp(a->to, "y")) {
            y = a->data;
            yt = a->dtype;
            yr = a->rank > 0 ? a->shape[0] : 1;
            yc = a->rank < 2 ? 1 : rest; /* (texts too: rows x cols labels, row by row) */
            /* (lane w978a) a fit's y of rank 2 is a matrix, one of one column too, marked as every adapter and
               core/verify_run.mojo mark it: an (n, 1) y went as a vector, which scikit-learn's fit takes otherwise (it
               ravels the matrix and warns, a multi-output fit takes it and refuses the vector). A described array states
               its rank itself; another operation's y has no such mark */
            if (a->rank >= 2 && (op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) &&
                !(a->dtype & (MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_LAYOUT_SPARSE | MOJOLEARN_X_TABLE)))
                yt |= MOJOLEARN_LAYOUT_Y_MATRIX;
        } else if (a->to && !strcmp(a->to, "weights")) {
            w = a->data;
            wt = a->dtype;
            wl = a->count;
        } else {
            bkeys[nb] = a->key;
            bdata[nb] = a->data;
            branks[nb] = a->rank;
            bshapes[nb] = a->shape;
            bdtypes[nb] = a->dtype;
            nb++;
        }
    }
    int64_t classes = cr_integer(r, cr_get(r, call, "classes"));
    out->kind = MC_RESULT;
    out->method_cls = on->cls; /* (the `absent` check reads the core's mark of the method's outputs) */
    out->method_name = method;
    /* (version 2: a keyword that needs handles, an estimator list or tensor ids, goes through member_call_named, which
       takes them; member_fit has no handles column) */
    /* (lane core-forms, B2: `named_fit` sends a plain fit through mojolearn_member_call_named with a RESULT, as every
       adapter fits now (E1): a fit's result object, STL.fit's DecomposeResult, is answered there) */
    int named_fit = cr_kind(r, cr_get(r, call, "named_fit")) == 't';
    /* (2026-12-16: a PARTIAL_FIT with block arrays goes to member_call_named too, as this note above said and the code
       did not: its arrays (the recurrent estimators' lengths, h_0, c_0) were DROPPED here, so no case could see the
       core refuse partial_fit(X, y, lengths=)) */
    if (((op == MOJOLEARN_OP_FIT && fit_output == 0) || op == MOJOLEARN_OP_PARTIAL_FIT) && nb == 0 && handles == NULL &&
        !named_fit)
        return mojolearn_member_fit(on->family, on->state, x, xr, xc, xt, y, yr, yc, yt, w, wl, wt, classes,
                                    (op == MOJOLEARN_OP_PARTIAL_FIT ? MOJOLEARN_OP_PARTIAL_FIT : 0) | steps, 0, NULL, 0,
                                    0, 0, v.n, v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts, v.tuples);
    int64_t flags = (op == MOJOLEARN_OP_FIT ? fit_output : (query >= 0 ? query + 1 : 0)) | steps;
    int64_t dst_rec = cr_get(r, call, "dsts");
    if (dst_rec >= 0 && cr_kind(r, dst_rec) == 'o') {
        /* a block of output arrays ("dsts": conformance_cases.py `_dsts`): zeroed host arrays of the case's dtype and
           shapes, one per dst, handed to the call (no RESULT asked, as an adapter's in-place call); their elements,
           dst after dst, answered as the field "dsts" (rank 1) for the case's expectations. Nothing is computed here */
        int64_t shapes = cr_get(r, dst_rec, "shapes"), t = cr_len(r, shapes), k = 0, total = 0;
        int64_t ddtype = mc_dtype_code(cr_str(r, cr_get(r, dst_rec, "dtype"))), size = mc_element_bytes(ddtype);
        if (ddtype < 0 || size == 0 || t < 1) {
            mc_fail(c, "dsts: a dtype this runner cannot write, or no dst");
            return MC_BROKEN;
        }
        void **dptr = (void **)mc_kept(&c->keep, cr_alloc((size_t)t, sizeof(void *)));
        int64_t *dranks = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)t, sizeof(int64_t)));
        int64_t *ddtypes = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)t, sizeof(int64_t)));
        int64_t *dcount = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)t, sizeof(int64_t)));
        int64_t *dext = (int64_t *)mc_kept(&c->keep, cr_alloc((size_t)(8 * t), sizeof(int64_t)));
        const int64_t **dshapes = (const int64_t **)mc_kept(&c->keep, cr_alloc((size_t)t, sizeof(int64_t *)));
        for (int64_t s = cr_first(r, shapes); s >= 0; s = cr_after(r, shapes, s), k++) {
            int64_t rank = cr_len(r, s), count = 1;
            for (int64_t q = 0; q < rank && q < 8; q++) {
                dext[8 * k + q] = cr_integer(r, cr_at(r, s, q));
                count *= dext[8 * k + q];
            }
            dranks[k] = rank;
            ddtypes[k] = ddtype;
            dshapes[k] = dext + 8 * k;
            dcount[k] = count;
            dptr[k] = mc_kept(&c->keep, cr_alloc((size_t)(count > 0 ? count : 1), (size_t)size));
            total += count;
        }
        int64_t rc = mojolearn_member_call_named(on->family, on->state, op, x, xr, xc, xt, y, yr, yc, yt, w, wl, wt,
                                                 v.n, v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts,
                                                 v.tuples, handles, nb, nb ? bkeys : NULL, nb ? bdata : NULL, branks,
                                                 bshapes, bdtypes, t, dptr, dranks, dshapes, ddtypes, flags,
                                                 &out->value, NULL);
        if (rc != 0) return rc;
        mc_field *f = &out->fields[out->n_fields];
        memset(f, 0, sizeof *f);
        f->dtype = ddtype;
        f->rank = 1;
        f->shape[0] = total;
        f->count = total;
        f->raw_bytes = total * size;
        f->raw = cr_alloc((size_t)(total > 0 ? total : 1), (size_t)size);
        for (int64_t j = 0, at = 0; j < t; at += dcount[j] * size, j++)
            if (dcount[j] > 0) memcpy((unsigned char *)f->raw + at, dptr[j], (size_t)(dcount[j] * size));
        mc_field_values(f);
        out->field_names[out->n_fields++] = "dsts";
        return 0;
    }
    return mojolearn_member_call_named(on->family, on->state, op, x, xr, xc, xt, y, yr, yc, yt, w, wl, wt, v.n,
                                       v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts, v.tuples, handles,
                                       nb, nb ? bkeys : NULL, nb ? bdata : NULL, branks, bshapes, bdtypes, 0, NULL,
                                       NULL, NULL, NULL, flags, &out->value, &out->result);
}

/* version 2 `function`: a public function by path (mojolearn_function_find, then mojolearn_function_call with every
   array in the block as ranked, no dst, a RESULT asked). Answers each visible SCALAR output as a field of its name (from
   the values buffer, in the order of the scalar outputs) beside the RESULT's fields. */
static int64_t mc_function(mc_case *c, const char *path, int64_t call, mc_slot *out) {
    const cr_record *r = c->r;
    cr_values v;
    const int64_t *const *handles = NULL;
    mc_array *arrays = NULL;
    int64_t n_arrays = 0, function = -1;
    out->kind = MC_RESULT;
    if (mc_values_h(c, cr_get(r, call, "values"), &v, &handles) != 0 ||
        mc_arrays(c, cr_get(r, call, "arrays"), &arrays, &n_arrays) != 0)
        return MC_BROKEN;
    int64_t rc = mojolearn_function_find(path ? path : "", &function);
    if (rc != 0) return rc; /* an unknown function: the call's refusal */
    /* the block's columns, as many as the call's arrays (kept by the case; 2026-12-15: no fixed count, the message
       passing functions take 17) */
    size_t room = (size_t)(n_arrays > 0 ? n_arrays : 1);
    const char **keys = (const char **)mc_kept(&c->keep, cr_alloc(room, sizeof(char *)));
    const void **data = (const void **)mc_kept(&c->keep, cr_alloc(room, sizeof(void *)));
    int64_t *ranks = (int64_t *)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t)));
    int64_t *dtypes = (int64_t *)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t)));
    const int64_t **shapes = (const int64_t **)mc_kept(&c->keep, cr_alloc(room, sizeof(int64_t *)));
    for (int64_t k = 0; k < n_arrays; k++) {
        keys[k] = arrays[k].key;
        data[k] = arrays[k].data;
        ranks[k] = arrays[k].rank;
        shapes[k] = arrays[k].shape;
        dtypes[k] = arrays[k].dtype;
    }
    /* the scalar outputs' values buffer: one double per output the function declares (at least 64, the size every
       other caller passes), so no scalar output is cut off */
    int64_t n_outputs = 0, scalars = 0;
    if (mojolearn_function_describe(function, NULL, NULL, &n_outputs, NULL, NULL, NULL) != 0) n_outputs = 0;
    int64_t n_values = n_outputs > 64 ? n_outputs : 64;
    double *values = (double *)mc_kept(&c->keep, cr_alloc((size_t)n_values, sizeof(double)));
    rc = mojolearn_function_call(function, v.n, v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                 handles, n_arrays, n_arrays ? keys : NULL, n_arrays ? data : NULL, ranks, shapes, dtypes,
                                 0, NULL, NULL, NULL, NULL, values, n_values, &out->result);
    if (rc != 0) return rc;
    out->function_plus1 = function + 1; /* (the `absent` check reads the core's mark of each visible output) */
    for (int64_t i = 0; i < n_outputs; i++) {
        char name[256];
        int64_t length = 0, kind = -1, dtype = -1, rank = -1;
        if (mojolearn_function_output(function, i, name, (int64_t)sizeof name, &length, &kind, &dtype, &rank) != 0)
            continue;
        if (kind != MOJOLEARN_OUTPUT_KIND_SCALAR) continue;
        if (out->n_fields == MC_FIELDS_MAX || scalars >= n_values) {
            /* (never a silent cut: a function with more scalar outputs than a slot holds fails the case in words) */
            mc_fail(c, "%s answers more than %d scalar outputs, more than a case slot holds", path ? path : "?",
                    MC_FIELDS_MAX);
            break;
        }
        char *kept = (char *)mc_kept(&c->keep, cr_alloc(strlen(name) + 1, 1));
        strcpy(kept, name);
        out->field_names[out->n_fields] = kept;
        mc_scalar_field(values[scalars++], &out->fields[out->n_fields++]);
    }
    return 0;
}

/* version 2 `states`: each {of, at, as} of the call's answer taken as a state of the case. A RESULT with a "family"
   field (mojolearn_estimator_result's form): handle = of[at], family = family[at]; else of's int64 pairs: family =
   of[2 at], handle = of[2 at + 1]; an ESTIMATOR field, or one scalar handle (a function's handle_of output, read
   exact from its RESULT field): the handle alone, its family that of its class (mojolearn_estimator_describe). The
   class by mojolearn_estimator_class; freed at the case's end. */
static void mc_take_states(mc_case *c, const mc_slot *answer, int64_t list) {
    const cr_record *r = c->r;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e)) {
        const char *of = cr_str(r, cr_get(r, e, "of")), *as = cr_str(r, cr_get(r, e, "as"));
        int64_t at = cr_integer(r, cr_get(r, e, "at"));
        mc_field f, fam;
        memset(&fam, 0, sizeof fam);
        if (mc_read(c, answer, of, &f) != 0) continue;
        /* (lane w790: the families are int64; a get_params field "family" is a class's own parameter, GEE's, no family of
           a state) */
        int has_family = mc_read_quiet(c, answer, "family", &fam, 1) == 0 && fam.dtype == MOJOLEARN_DTYPE_I64;
        int64_t family = -1, state = 0;
        int scalar_handle = 0;
        if (has_family && at < f.count && at < fam.count) {
            state = mc_word(&f, at);
            family = mc_word(&fam, at);
        } else if (!has_family && f.dtype == MOJOLEARN_DTYPE_ESTIMATOR && at < f.count) {
            state = mc_word(&f, at); /* a function's ESTIMATOR output: the handle alone (its family is not answered) */
        } else if (!has_family && 2 * at + 1 < f.count) {
            family = mc_word(&f, 2 * at);
            state = mc_word(&f, 2 * at + 1);
        } else if (!has_family && at == 0 && f.count == 1) {
            /* lane fix-conv-ab: a function's SCALAR state output (lm_corpus.prepare's corpus, check_cv's cv: a scalar
               I64 handle, the schema's handle_of; its family not answered). mc_function's field of it is the values
               buffer's double; the handle's exact int64 word is the RESULT's field of that name. audit fix-conv-ab: only
               that exact int64 word is a handle (every handle_of output is a RESULT I64 scalar); a scalar of any other
               dtype, or one not in the RESULT, is no state (a number read through a double is never taken as one) */
            mc_field g;
            memset(&g, 0, sizeof g);
            if (answer->result != 0 && of != NULL && mc_result_field(answer->result, of, &g) == 0 &&
                g.dtype == MOJOLEARN_DTYPE_I64)
                state = mc_word(&g, 0);
            mc_field_free(&g);
            scalar_handle = 1;
        }
        mc_field_free(&fam);
        mc_field_free(&f);
        if (state == 0) {
            mc_fail(c, "states: %s holds no state at %lld", of ? of : "?", (long long)at);
            continue;
        }
        const char *cls = mc_class(c, state, "");
        if (scalar_handle && cls[0] == 0) {
            /* audit fix-conv-ab: a scalar taken as a handle must be a live state (it answers its class); anything else
               is a wrong handle and fails here, never a state of family -1 every later call misreads */
            mc_fail(c, "states: %s = %lld is not a live state handle (no class)", of ? of : "?", (long long)state);
            continue;
        }
        if (family < 0 && cls[0] != 0) {
            /* lane fix-conv-ab: a handle answered without its family (an ESTIMATOR output, a scalar handle): the family
               of its class (mojolearn_estimator_describe), which every later call of the state names */
            int64_t described = -1, kind = 0, n_params = 0;
            if (mojolearn_estimator_describe(cls, &described, &kind, &n_params) == 0) family = described;
        }
        mc_slot *s = mc_slot_new(c, as, MC_STATE);
        if (s == NULL) {
            mojolearn_member_free(family, state);
            continue;
        }
        s->family = family;
        s->state = state;
        s->cls = cls;
    }
}

/* the refusal of this call that applies on this library's column (-1 none), from the record's list */
static int64_t mc_refusal_here(mc_case *c, int64_t list) {
    for (int64_t e = cr_first(c->r, list); e >= 0; e = cr_after(c->r, list, e))
        if (mc_column_matches(cr_str(c->r, cr_get(c->r, e, "column"))) == 1) return e;
    return -1;
}

/* rc and the library's words against refusal `e` (match text / prefix / contains / any) */
static void mc_check_refusal(mc_case *c, int64_t rc, int64_t e) {
    const char *match = cr_str(c->r, cr_get(c->r, e, "match")), *want = cr_str(c->r, cr_get(c->r, e, "text"));
    if (rc == 0) {
        mc_fail(c, "was not refused (expected %s \"%s\")", match ? match : "?", want ? want : "");
        return;
    }
    const char *got = last_error();
    int good = 0;
    if (match && !strcmp(match, "text")) good = want && !strcmp(got, want);
    else if (match && !strcmp(match, "prefix")) good = want && !strncmp(got, want, strlen(want));
    else if (match && !strcmp(match, "contains")) good = want && strstr(got, want) != NULL;
    else if (match && !strcmp(match, "not_contains")) good = got[0] != 0 && want && strstr(got, want) == NULL;
    else if (match && !strcmp(match, "any")) good = got[0] != 0;
    /* version 2 `contains_all`: the list's other phrases ("also") are in the words too */
    int64_t also = cr_get(c->r, e, "also");
    for (int64_t p = cr_first(c->r, also); good && p >= 0; p = cr_after(c->r, also, p))
        good = strstr(got, cr_str(c->r, p) ? cr_str(c->r, p) : "") != NULL;
    if (!good) mc_fail(c, "refused with\n  got:  %s\n  want (%s): %s", got, match ? match : "?", want ? want : "");
}

/* version 2 `or_served`: the refusal lets the call be served (then its expectations are checked) */
static int mc_or_served(mc_case *c, int64_t e) { return e >= 0 && cr_kind(c->r, cr_get(c->r, e, "or_served")) == 't'; }

/* ---- the expectations */

static int mc_close(double got, double want, double tol, double rtol, int absolute) {
    if (absolute) {
        got = fabs(got);
        want = fabs(want);
    }
    if (isnan(want)) return isnan(got);
    if (tol == 0.0 && rtol == 0.0) return memcmp(&got, &want, sizeof got) == 0; /* the same bits */
    if (isinf(want)) return got == want;
    return fabs(got - want) <= tol + rtol * fabs(want);
}

/* the text of a TEXT field with its values' NULs read as newlines (contains / not_contains search them all) */
static char *mc_joined_text(const mc_field *f) {
    char *t = (char *)cr_alloc((size_t)f->text_bytes + 1, 1);
    for (int64_t i = 0; i < f->text_bytes; i++) t[i] = f->text[i] ? f->text[i] : '\n';
    return t;
}

/* ---- version 2: a side of an expectation as a view (selection, then apply; docs/plans/CONFORMANCE_MEMBER_CASES.md
   8.4). rows x cols: a rank-2 output's extents, else rows = the first axis and cols the rest (rank 0 / 1: cols 1). */
typedef struct {
    double *v;
    int64_t n, rows, cols;
    int64_t *idx; /* each selected element's flat index in the stored output (bits read its stored bytes) */
} mc_view;

static void mc_view_free(mc_view *w) {
    free(w->v);
    free(w->idx);
    memset(w, 0, sizeof *w);
}

static int mc_cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

/* the view of field f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"); 0, or -1
   (printed) when an index is outside the output */
static int mc_view_of(mc_case *c, const mc_field *f, int64_t x, const char *prefix, const char *what, mc_view *w) {
    const cr_record *r = c->r;
    char key[16];
    memset(w, 0, sizeof *w);
    w->n = f->count;
    w->rows = f->rank >= 1 && f->shape[0] > 0 ? f->shape[0] : f->count;
    w->cols = w->rows > 0 ? f->count / w->rows : 1;
    if (w->cols < 1) w->cols = 1;
    w->v = (double *)cr_alloc((size_t)(w->n > 0 ? w->n : 1), sizeof(double));
    w->idx = (int64_t *)cr_alloc((size_t)(w->n > 0 ? w->n : 1), sizeof(int64_t));
    for (int64_t i = 0; i < w->n; i++) {
        w->v[i] = f->values ? f->values[i] : NAN;
        w->idx[i] = i;
    }
    int64_t at, row, col;
    snprintf(key, sizeof key, "%sat", prefix);
    at = cr_get(r, x, key);
    snprintf(key, sizeof key, "%srow", prefix);
    row = cr_get(r, x, key);
    snprintf(key, sizeof key, "%scol", prefix);
    col = cr_get(r, x, key);
    if (at >= 0 || row >= 0 || col >= 0) {
        int64_t k = 0, m = at >= 0 ? cr_len(r, at) : (row >= 0 && col >= 0 ? 1 : (row >= 0 ? w->cols : w->rows));
        int64_t rr = row >= 0 ? cr_integer(r, row) : 0, cc = col >= 0 ? cr_integer(r, col) : 0;
        if (rr < 0) rr += w->rows;
        if (cc < 0) cc += w->cols;
        if ((row >= 0 && (rr < 0 || rr >= w->rows)) || (col >= 0 && (cc < 0 || cc >= w->cols))) {
            mc_fail(c, "%s: %srow / %scol outside its %lld x %lld", what, prefix, prefix, (long long)w->rows,
                    (long long)w->cols);
            return -1;
        }
        double *v = (double *)cr_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
        int64_t *idx = (int64_t *)cr_alloc((size_t)(m > 0 ? m : 1), sizeof(int64_t));
        for (int64_t i = 0; i < m; i++) {
            int64_t flat;
            if (at >= 0) {
                flat = cr_integer(r, cr_at(r, at, i));
                if (flat < 0) flat += w->n;
            } else if (row >= 0 && col >= 0) {
                flat = rr * w->cols + cc;
            } else if (row >= 0) {
                flat = rr * w->cols + i;
            } else {
                flat = i * w->cols + cc;
            }
            if (flat < 0 || flat >= w->n) {
                mc_fail(c, "%s: element %lld is outside its %lld", what, (long long)flat, (long long)w->n);
                free(v);
                free(idx);
                return -1;
            }
            v[k] = w->v[flat];
            idx[k++] = flat;
        }
        free(w->v);
        free(w->idx);
        w->v = v;
        w->idx = idx;
        w->n = m;
        w->rows = m;
        w->cols = 1;
    }
    snprintf(key, sizeof key, "%sapply", prefix);
    const char *apply = cr_str(r, cr_get(r, x, key));
    if (apply == NULL || !*apply) return 0;
    if (!strcmp(apply, "exp") || !strcmp(apply, "log") || !strcmp(apply, "sqrt") || !strcmp(apply, "neg") ||
        !strcmp(apply, "abs")) {
        for (int64_t i = 0; i < w->n; i++)
            w->v[i] = apply[0] == 'e' ? exp(w->v[i]) : apply[0] == 'l' ? log(w->v[i]) : apply[0] == 's' ? sqrt(w->v[i])
                    : apply[0] == 'n' ? -w->v[i] : fabs(w->v[i]);
        return 0;
    }
    if (!strcmp(apply, "sort_rows")) {
        for (int64_t i = 0; i < w->rows; i++) qsort(w->v + i * w->cols, (size_t)w->cols, sizeof(double), mc_cmp_double);
        return 0;
    }
    if (!strcmp(apply, "transpose")) {
        double *t = (double *)cr_alloc((size_t)(w->n > 0 ? w->n : 1), sizeof(double));
        for (int64_t i = 0; i < w->rows; i++)
            for (int64_t j = 0; j < w->cols; j++) t[j * w->rows + i] = w->v[i * w->cols + j];
        free(w->v);
        w->v = t;
        int64_t rows = w->rows;
        w->rows = w->cols;
        w->cols = rows;
        return 0;
    }
    /* the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows) */
    int per_row = !strcmp(apply, "sum_rows") || !strcmp(apply, "argmax_rows");
    int64_t m = per_row ? w->rows : 1, span = per_row ? w->cols : w->n;
    double *v = (double *)cr_alloc((size_t)(m > 0 ? m : 1), sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        const double *p = w->v + i * span;
        double acc = 0.0;
        int64_t best = 0;
        for (int64_t j = 0; j < span; j++) {
            if (!strcmp(apply, "argmax_rows")) {
                if (p[j] > p[best]) best = j;
            } else if (!strcmp(apply, "count_nonzero")) {
                acc += p[j] != 0.0 ? 1.0 : 0.0;
            } else {
                acc += p[j];
            }
        }
        v[i] = !strcmp(apply, "argmax_rows") ? (double)best : !strcmp(apply, "count") ? (double)span
             : !strcmp(apply, "mean") ? (span > 0 ? acc / (double)span : NAN) : acc;
    }
    free(w->v);
    w->v = v;
    w->n = m;
    w->rows = m;
    w->cols = 1;
    return 0;
}

/* the other side of a relation: the reference read, its ref_* view, then ref_scale / ref_shift and ref_plus /
   ref_minus element by element (a one-element side broadcast); 0 or -1 (printed) */
static int mc_other_side(mc_case *c, int64_t x, const char *ref, const char *what, mc_view *w) {
    const cr_record *r = c->r;
    mc_field g;
    memset(w, 0, sizeof *w);
    if (mc_read_ref(c, ref, &g) != 0) return -1;
    int rc = mc_view_of(c, &g, x, "ref_", what, w);
    mc_field_free(&g);
    if (rc != 0) return -1;
    int64_t e;
    if ((e = cr_get(r, x, "ref_scale")) >= 0)
        for (int64_t i = 0; i < w->n; i++) w->v[i] = cr_number(r, e) * w->v[i];
    if ((e = cr_get(r, x, "ref_shift")) >= 0)
        for (int64_t i = 0; i < w->n; i++) w->v[i] = w->v[i] + cr_number(r, e);
    for (int minus = 0; minus < 2; minus++) {
        if ((e = cr_get(r, x, minus ? "ref_minus" : "ref_plus")) < 0) continue;
        mc_field h;
        if (mc_read_ref(c, cr_str(r, e), &h) != 0) return -1;
        if (h.count != w->n && h.count != 1) {
            mc_fail(c, "%s: %s holds %lld elements, the other side %lld", what, cr_str(r, e), (long long)h.count,
                    (long long)w->n);
            mc_field_free(&h);
            return -1;
        }
        for (int64_t i = 0; i < w->n; i++) {
            double d = h.values[h.count == 1 ? 0 : i];
            w->v[i] = minus ? w->v[i] - d : w->v[i] + d;
        }
        mc_field_free(&h);
    }
    /* task T17 (2026-12-22): ref_times / ref_over, element by element after ref_plus / ref_minus (a one-element side
       broadcast): a quotient of two outputs (GARCH's std_resid_ = resid_ / conditional_volatility_) is compared, never
       computed by the library's side */
    for (int over = 0; over < 2; over++) {
        if ((e = cr_get(r, x, over ? "ref_over" : "ref_times")) < 0) continue;
        mc_field h;
        if (mc_read_ref(c, cr_str(r, e), &h) != 0) return -1;
        if (h.count != w->n && h.count != 1) {
            mc_fail(c, "%s: %s holds %lld elements, the other side %lld", what, cr_str(r, e), (long long)h.count,
                    (long long)w->n);
            mc_field_free(&h);
            return -1;
        }
        for (int64_t i = 0; i < w->n; i++) {
            double d = h.values[h.count == 1 ? 0 : i];
            w->v[i] = over ? w->v[i] / d : w->v[i] * d;
        }
        mc_field_free(&h);
    }
    return 0;
}

/* `absent` of a function's visible output, or of a method's output: the core must SAY it is absent, not only leave its
   field out. Byte k of the RESULT's "@present" form field is 0 for visible output k (mojolearn_function_output's order;
   a method's: mojolearn_estimator_method_output's). An adapter reads an
   output's absence from that mark alone, and a field missing without it is a core omission (the Python adapter
   refuses it: cross_validate's train_score before its schema said "when"), which a read of the field alone, as above,
   never sees. An `of` that names no visible output (a field no output names, a dotted item) is not checked here. */
static void mc_marked_absent(mc_case *c, const mc_slot *s, const char *of, const char *what) {
    if (s->kind != MC_RESULT || (s->function_plus1 == 0 && s->method_name == NULL) || of == NULL || !*of) return;
    int64_t n_outputs = 0, visible = -1;
    if (s->function_plus1 != 0) {
        int64_t function = s->function_plus1 - 1;
        if (mojolearn_function_describe(function, NULL, NULL, &n_outputs, NULL, NULL, NULL) != 0) return;
        for (int64_t i = 0; i < n_outputs && visible < 0; i++) {  /* the function's few visible outputs */
            char name[256];
            int64_t length = 0, kind = -1, dtype = -1, rank = -1;
            if (mojolearn_function_output(function, i, name, (int64_t)sizeof name, &length, &kind, &dtype, &rank) == 0
                && !strcmp(name, of))
                visible = i;
        }
    } else {
        /* a method's outputs, in mojolearn_estimator_method_output's order: "@present" byte k is output k's, as a
           function's visible output's (the core marks an output its "when" leaves out, or an empty one it omits) */
        const char *cls = s->method_cls ? s->method_cls : "";
        if (mojolearn_estimator_method_output(cls, s->method_name, -1, NULL, 0, &n_outputs, NULL, NULL) != 0) return;
        for (int64_t i = 0; i < n_outputs && visible < 0; i++) {  /* the method's few outputs */
            char name[256];
            int64_t dtype = -1, rank = -1;
            if (mojolearn_estimator_method_output(cls, s->method_name, i, name, (int64_t)sizeof name, NULL, &dtype,
                                                  &rank) == 0 && !strcmp(name, of))
                visible = i;
        }
    }
    if (visible < 0) return;
    /* (a method call that kept no RESULT at all, *result 0, has answered that none of its outputs exists: session_info
       of a block with no prefill session. A function's call always keeps one, "@present" minted for it) */
    if (s->function_plus1 == 0 && s->result == 0) return;
    unsigned char marks[256];
    int64_t rows = 0, cols = 0, dtype = -1;
    if (s->result == 0 || n_outputs > (int64_t)sizeof marks ||
        mojolearn_result_get(s->result, "@present", marks, n_outputs, -1, &rows, &cols, &dtype) != 0 ||
        rows * (cols > 0 ? cols : 1) <= visible || marks[visible] != 0)
        mc_fail(c, "%s: absent from the RESULT, but the core does not mark it absent (\"@present\" byte %lld is not 0)",
                what, (long long)visible);
}

/* the case word every_field in an expectation ({"of": "*", "same_as": "$k.*"}: a round trip): the call's answer and
   $k's hold the same public field names, and each field of the call's answer the same dtype, rank, extents and
   stored bytes as $k's field of that name. `same` 0 ({"of": "*", "differs_from": "$k.*"}: a round trip's guard,
   the state changed before the set): the two answers are NOT so, some name or some field's bits differ; every field
   alike fails the case (the set would be of what the state already holds, which proves nothing). A comparison of
   what the library returned, field by field; nothing computed */
static void mc_expect_every_field(mc_case *c, const mc_slot *s, const char *ref, int same) {
    const mc_slot *o = mc_every_field_slot(c, ref);
    if (o == NULL) return;
    if (s->kind != MC_RESULT || s->result == 0) {
        mc_fail(c, "every field: the call kept no answer of named fields to compare with %s", ref);
        return;
    }
    int64_t mine = 0, theirs = 0;
    if (mojolearn_result_count(s->result, &mine) != 0 || mojolearn_result_count(o->result, &theirs) != 0) {
        mc_fail(c, "every field: the fields could not be counted: %s", last_error());
        return;
    }
    int64_t differing = mine != theirs ? 1 : 0; /* names or fields that differ (differs_from: at least one) */
    if (same && mine != theirs)
        mc_fail(c, "every field: the answer holds %lld fields, %s holds %lld", (long long)mine, ref, (long long)theirs);
    for (int64_t i = 0; i < mine; i++) {  /* the answer's fields: a state_dict's tensors */
        const char *name = NULL;
        mc_field f, g;
        if (mc_result_field_at(c, s->result, i, &name, &f) != 0) return;
        memset(&g, 0, sizeof g);
        if (mc_result_field(o->result, name, &g) != 0) {
            differing++;
            if (same) mc_fail(c, "every field: %s holds no field %s", ref, name);
        } else if (f.dtype != g.dtype || f.rank != g.rank || memcmp(f.shape, g.shape, sizeof f.shape) != 0) {
            differing++;
            if (same)
                mc_fail(c, "every field: %s is dtype %lld rank %lld, %s's dtype %lld rank %lld (or other extents)",
                        name, (long long)f.dtype, (long long)f.rank, ref, (long long)g.dtype, (long long)g.rank);
        } else if (f.raw_bytes != g.raw_bytes || f.text_bytes != g.text_bytes ||
                   (f.raw_bytes > 0 && memcmp(f.raw, g.raw, (size_t)f.raw_bytes) != 0) ||
                   (f.text_bytes > 0 && memcmp(f.text, g.text, (size_t)f.text_bytes) != 0)) {
            differing++;
            if (same) mc_fail(c, "every field: %s differs from %s's (not the same bits)", name, ref);
        }
        mc_field_free(&f);
        mc_field_free(&g);
    }
    if (!same && differing == 0)
        mc_fail(c, "every field: the answer is %s's, field for field (the state already holds what the round trip "
                   "sets: its set would prove nothing)", ref);
}

/* one expectation `x` of the call's output (slot s) */
static void mc_expect(mc_case *c, const mc_slot *s, int64_t x) {
    const cr_record *r = c->r;
    if (mc_column_matches(cr_str(r, cr_get(r, x, "column"))) != 1) return;
    const char *of = cr_str(r, cr_get(r, x, "of"));
    if (of != NULL && !strcmp(of, "*")) {
        const char *as_same = cr_str(r, cr_get(r, x, "same_as"));
        int same = as_same != NULL && *as_same != 0;
        const char *ref = same ? as_same : cr_str(r, cr_get(r, x, "differs_from"));
        if (!mc_every_field_ref(ref))
            mc_fail(c, "an expectation of \"*\" names its other side as \"$k.*\" (same_as or differs_from)");
        else
            mc_expect_every_field(c, s, ref, same);
        return;
    }
    double tol = cr_number(r, cr_get(r, x, "tolerance")), rtol = cr_number(r, cr_get(r, x, "rtol"));
    int absolute = cr_kind(r, cr_get(r, x, "abs")) == 't';
    const char *what = of && *of ? of : "its output";
    mc_field f;
    if (cr_get(r, x, "absent") >= 0) {
        /* version 2 `absent`: the call answers no output of that name */
        if (mc_read_quiet(c, s, of, &f, 1) == 0)
            mc_fail(c, "%s: answered, expected absent", what);
        else
            mc_marked_absent(c, s, of, what);
        mc_field_free(&f);
        return;
    }
    if (mc_read(c, s, of, &f) != 0) return;
    int64_t e;
    if ((e = cr_get(r, x, "dtype")) >= 0 && f.dtype != mc_dtype_code(cr_str(r, e)))
        mc_fail(c, "%s: dtype %lld, expected %s", what, (long long)f.dtype, cr_str(r, e));
    if ((e = cr_get(r, x, "shape")) >= 0) {
        int same = f.rank == cr_len(r, e);
        for (int64_t k = 0; same && k < f.rank && k < 8; k++) {
            int64_t want = cr_integer(r, cr_at(r, e, k));
            same = want < 0 || f.shape[k] == want; /* (version 2 `shape_any`: -1 any extent) */
        }
        if (!same) mc_fail(c, "%s: rank %lld shape [%lld, %lld, ...] differs from the expected shape", what,
                           (long long)f.rank, (long long)f.shape[0], (long long)f.shape[1]);
    }
    if (f.text != NULL && cr_get(r, x, "at") >= 0) {
        /* lane fix-convc: `at` on a TEXT output selects its values (each NUL-ended), never a numeric view, which a
           TEXT field does not have (get_level's paths read "element 0 is outside its 0"); its `text` / `count` checks
           are the only ones a TEXT value takes */
        int64_t at = cr_get(r, x, "at"), want_text = cr_get(r, x, "text");
        for (int64_t p = cr_first(r, at); p >= 0; p = cr_after(r, at, p)) {
            int64_t k = cr_integer(r, p), start = 0, index = 0;
            while (index < k && start < f.text_bytes) {
                if (f.text[start] == 0) index++;
                start++;
            }
            if (index < k || start >= f.text_bytes) {
                mc_fail(c, "%s: value %lld is outside its text", what, (long long)k);
                continue;
            }
            if (want_text >= 0 && strcmp(f.text + start, mc_text(c, cr_str(r, want_text))) != 0)
                mc_fail(c, "%s[%lld]: text\n  got:  %s\n  want: %s", what, (long long)k, f.text + start,
                        mc_text(c, cr_str(r, want_text)));
        }
        mc_field_free(&f);
        return;
    }
    if ((e = cr_get(r, x, "text")) >= 0 && (f.text == NULL || strcmp(f.text, mc_text(c, cr_str(r, e))) != 0))
        mc_fail(c, "%s: text\n  got:  %s\n  want: %s", what, f.text ? f.text : "(no text)", mc_text(c, cr_str(r, e)));
    for (int neg = 0; neg < 2; neg++) {
        if ((e = cr_get(r, x, neg ? "not_contains" : "contains")) < 0) continue;
        char *t = f.text ? mc_joined_text(&f) : NULL;
        for (int64_t p = cr_first(r, e); p >= 0; p = cr_after(r, e, p)) {
            const char *phrase = mc_text(c, cr_str(r, p)); /* (version 2: {case_dir} replaced) */
            int has = t != NULL && strstr(t, phrase) != NULL;
            if (has == neg) mc_fail(c, "%s: the text %s \"%s\": %.600s", what, neg ? "holds" : "lacks", phrase,
                                    t ? t : "(no text)");
        }
        free(t);
    }
    mc_view w;
    if (mc_view_of(c, &f, x, "", what, &w) != 0) {
        mc_field_free(&f);
        return;
    }
    const double *v = w.v;
    int64_t n = w.n;
    if ((e = cr_get(r, x, "values")) >= 0) {
        if (n != cr_len(r, e)) mc_fail(c, "%s: %lld elements, expected %lld", what, (long long)n,
                                      (long long)cr_len(r, e));
        int64_t i = 0;
        for (int64_t p = cr_first(r, e); p >= 0 && i < n; p = cr_after(r, e, p), i++)
            if (!mc_close(v[i], cr_number(r, p), tol, rtol, absolute))
                mc_fail(c, "%s[%lld] = %.17g, expected %.17g (tolerance %g, rtol %g%s)", what, (long long)i, v[i],
                        cr_number(r, p), tol, rtol, absolute ? ", sign-free" : "");
    }
    if ((e = cr_get(r, x, "bits")) >= 0) {
        /* version 2 `bits`: the selected elements' stored bytes (a complex output: its parts) */
        int64_t size = mc_element_bytes(f.dtype);
        if (f.dtype == MOJOLEARN_DTYPE_C64 || f.dtype == MOJOLEARN_DTYPE_C128) size /= 2;
        int64_t i = 0;
        if (n != cr_len(r, e)) mc_fail(c, "%s: %lld elements, expected %lld words", what, (long long)n,
                                      (long long)cr_len(r, e));
        for (int64_t p = cr_first(r, e); p >= 0 && i < n; p = cr_after(r, e, p), i++) {
            unsigned char want[8] = {0};
            const char *word = cr_str(r, p);
            uint64_t u = 0;
            int ok = word != NULL && (int64_t)strlen(word) == 2 * size && size >= 1 && size <= 8;
            for (int64_t k = 0; ok && k < 2 * size; k++) {
                int d = mc_hex_digit(word[k]);
                ok = d >= 0;
                u = (u << 4) | (uint64_t)(d < 0 ? 0 : d);
            }
            if (size == 8) memcpy(want, &u, 8);
            else if (size == 4) { uint32_t q = (uint32_t)u; memcpy(want, &q, 4); }
            else if (size == 2) { uint16_t q = (uint16_t)u; memcpy(want, &q, 2); }
            else want[0] = (unsigned char)u;
            if (!ok || f.raw == NULL || (w.idx[i] + 1) * size > f.raw_bytes ||
                memcmp((const unsigned char *)f.raw + w.idx[i] * size, want, (size_t)size) != 0)
                mc_fail(c, "%s[%lld]: stored word differs from %s", what, (long long)i, word ? word : "?");
        }
    }
    for (int differ = 0; differ < 2; differ++) {
        if ((e = cr_get(r, x, differ ? "differs_from" : "same_as")) < 0) continue;
        const char *ref = cr_str(r, e);
        mc_field g;
        if (f.text != NULL && cr_get(r, x, "ref_apply") < 0 && cr_get(r, x, "at") < 0) {
            /* a TEXT output against another: byte for byte */
            if (mc_read_ref(c, ref, &g) != 0) continue;
            int same = g.text != NULL && f.text_bytes == g.text_bytes && !memcmp(f.text, g.text, (size_t)f.text_bytes);
            if (same == differ) mc_fail(c, "%s %s %s", what, differ ? "is the same as" : "differs from", ref);
            mc_field_free(&g);
            continue;
        }
        mc_view o;
        if (mc_other_side(c, x, ref, what, &o) != 0) continue;
        /* (audit fix-py-conf: one element broadcasts; an EMPTY side against a non-empty one is no match: it read v[0]
           or o.v[0] past the end. The Python runner's rule, python_capi/tests/test_conformance.py `_MemberCase.expect`) */
        int same = o.n == n || ((o.n == 1 || n == 1) && n > 0 && o.n > 0);
        int64_t m = n > o.n ? n : o.n;
        for (int64_t i = 0; same && i < m; i++)
            same = mc_close(v[n == 1 ? 0 : i], o.v[o.n == 1 ? 0 : i], differ ? 0.0 : tol, differ ? 0.0 : rtol, absolute);
        if (same == differ) mc_fail(c, "%s %s %s", what, differ ? "is the same as" : "differs from", ref);
        mc_view_free(&o);
    }
    for (int which = 0; which < 3; which++) {
        /* version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio) */
        static const char *const names[] = {"less_than", "at_most", "ratio_to"};
        if ((e = cr_get(r, x, names[which])) < 0) continue;
        const char *ref = cr_str(r, e);
        mc_view o;
        if (mc_other_side(c, x, ref, what, &o) != 0) continue;
        if ((o.n != n && o.n != 1 && n != 1) || ((n == 0) != (o.n == 0))) { /* (an empty side: no element to compare) */
            mc_fail(c, "%s: %lld elements against %s's %lld", what, (long long)n, ref, (long long)o.n);
        } else {
            int64_t m = n > o.n ? n : o.n;
            double ratio = cr_number(r, cr_get(r, x, "ratio"));
            for (int64_t i = 0; i < m; i++) {
                double a = v[n == 1 ? 0 : i], b = o.v[o.n == 1 ? 0 : i];
                int good = which == 0 ? a < b : which == 1 ? a <= b + tol : fabs(a / b - ratio) <= tol + rtol * fabs(ratio);
                if (!good) {
                    mc_fail(c, "%s[%lld] = %.17g is not %s %s (%.17g%s)", what, (long long)i, a, names[which], ref, b,
                            which == 2 ? ", ratio" : "");
                    break;
                }
            }
        }
        mc_view_free(&o);
    }
    if (cr_get(r, x, "finite") >= 0)
        for (int64_t i = 0; i < n; i++)
            if (!isfinite(v[i])) {
                mc_fail(c, "%s[%lld] = %g is not finite", what, (long long)i, v[i]);
                break;
            }
    if (cr_get(r, x, "nan") >= 0)
        for (int64_t i = 0; i < n; i++)
            if (!isnan(v[i])) {
                mc_fail(c, "%s[%lld] = %.17g is not NaN", what, (long long)i, v[i]);
                break;
            }
    if ((e = cr_get(r, x, "count")) >= 0) {
        /* lane fix-convc: a TEXT output's count is its values (each NUL-ended; a tail without its NUL is one more),
           never its numeric view, which a TEXT field does not have (woe_binning's dtype read 0 of its 3 values) */
        int64_t got_n = n;
        if (f.text != NULL) {
            got_n = 0;
            for (int64_t i = 0; i < f.text_bytes; i++) got_n += f.text[i] == 0;
            if (f.text_bytes > 0 && f.text[f.text_bytes - 1] != 0) got_n++;
        }
        if (got_n != cr_integer(r, e))
            mc_fail(c, "%s: %lld elements, expected %lld", what, (long long)got_n, (long long)cr_integer(r, e));
    }
    if (cr_get(r, x, "distinct") >= 0)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++)
                if (v[i] == v[j]) {
                    mc_fail(c, "%s[%lld] = %s[%lld] = %.17g: not distinct", what, (long long)i, what, (long long)j, v[i]);
                    i = j = n;
                }
    if ((e = cr_get(r, x, "partition")) >= 0) {
        /* the same grouping as the labels: equal here iff equal there (labels up to renaming) */
        if (n != cr_len(r, e)) {
            mc_fail(c, "%s: %lld elements, the partition %lld", what, (long long)n, (long long)cr_len(r, e));
        } else {
            double *labels = (double *)cr_alloc((size_t)(n > 0 ? n : 1), sizeof(double));
            int64_t i = 0;
            for (int64_t p = cr_first(r, e); p >= 0; p = cr_after(r, e, p)) labels[i++] = cr_number(r, p);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = a + 1; b < n; b++)
                    if ((v[a] == v[b]) != (labels[a] == labels[b])) {
                        mc_fail(c, "%s: elements %lld and %lld are %s, the partition has them %s", what, (long long)a,
                                (long long)b, v[a] == v[b] ? "together" : "apart",
                                labels[a] == labels[b] ? "together" : "apart");
                        a = b = n;
                    }
            free(labels);
        }
    }
    if ((e = cr_get(r, x, "range")) >= 0) {
        double lo = cr_number(r, cr_at(r, e, 0)), hi = cr_number(r, cr_at(r, e, 1));
        for (int64_t i = 0; i < n; i++)
            if (!(v[i] >= lo && v[i] <= hi)) {
                mc_fail(c, "%s[%lld] = %.17g is outside [%g, %g]", what, (long long)i, v[i], lo, hi);
                break;
            }
    }
    if ((e = cr_get(r, x, "rows_sum")) >= 0) {
        double want = cr_number(r, e);
        int64_t rows = (f.rank == 2 && n == f.count) ? f.shape[0] : 1, cols = rows > 0 && n ? n / rows : 0;
        for (int64_t i = 0; i < rows; i++) {
            double sum = 0.0;
            for (int64_t j = 0; j < cols; j++) sum += v[i * cols + j];
            if (!(fabs(sum - want) <= tol + rtol * fabs(want)))
                mc_fail(c, "%s row %lld sums to %.17g, expected %g (tolerance %g, rtol %g)", what, (long long)i, sum,
                        want, tol, rtol);
        }
    }
    if ((e = cr_get(r, x, "monotone")) >= 0) {
        int up = !strcmp(cr_str(r, e), "up");
        for (int64_t i = 1; i < n; i++)
            if (up ? v[i] < v[i - 1] : v[i] > v[i - 1]) {
                mc_fail(c, "%s is not monotone %s at %lld", what, up ? "up" : "down", (long long)i);
                break;
            }
    }
    for (int negate = 0; negate < 2; negate++) {
        /* in_set: every element is one of these; not_in (version 2): none is */
        if ((e = cr_get(r, x, negate ? "not_in" : "in_set")) < 0) continue;
        for (int64_t i = 0; i < n; i++) {
            int found = 0;
            for (int64_t p = cr_first(r, e); p >= 0 && !found; p = cr_after(r, e, p))
                found = mc_close(v[i], cr_number(r, p), tol, rtol, absolute);
            if (found == negate) {
                mc_fail(c, "%s[%lld] = %.17g is %s the expected values", what, (long long)i, v[i],
                        negate ? "one of" : "in none of");
                break;
            }
        }
    }
    mc_view_free(&w);
    mc_field_free(&f);
}

/* `damage` (conformance_cases.py `_damage`): a copy of the saved bytes `blob` into `out`, cut before the offset ("kind"
   truncate: a block of exactly that many bytes, so a read past them leaves it) or with the bytes from it on
   exclusive-ored with "mask", one mask a byte (flip). The offset "at" counts from the first byte, a negative one from the
   end, or from the end of the first ("last": the last) occurrence of the text "after". MC_BROKEN (printed) when a byte
   lies outside the bytes: a case that damages nothing never passes */
static int64_t mc_damage(mc_case *c, const mc_slot *blob, int64_t d, mc_slot *out) {
    const char *kind = cr_str(c->r, cr_get(c->r, d, "kind")), *after = cr_str(c->r, cr_get(c->r, d, "after"));
    const unsigned char *bytes = (const unsigned char *)blob->bytes;
    int64_t at = cr_integer(c->r, cr_get(c->r, d, "at")), masks = cr_get(c->r, d, "mask");
    int64_t n = after ? (int64_t)strlen(after) : 0;
    int cut = kind && !strcmp(kind, "truncate");
    if (n > 0) {
        int64_t step = cr_kind(c->r, cr_get(c->r, d, "last")) == 't' ? -1 : 1;
        int64_t found = step > 0 ? 0 : blob->length - n;
        while (found >= 0 && found + n <= blob->length && memcmp(bytes + found, after, (size_t)n) != 0) found += step;
        if (found < 0 || found + n > blob->length) {
            mc_fail(c, "the saved bytes hold no \"%s\"", after);
            return MC_BROKEN;
        }
        at += found + n;
    } else if (at < 0) {
        at += blob->length;
    }
    if (at < 0 || at + (cut ? 1 : cr_len(c->r, masks)) > blob->length) {
        mc_fail(c, "offset %lld is outside the %lld saved bytes", (long long)at, (long long)blob->length);
        return MC_BROKEN;
    }
    out->kind = MC_FIELDS;
    out->length = cut ? at : blob->length;
    out->bytes = cr_alloc((size_t)(out->length > 0 ? out->length : 1), 1);
    memcpy(out->bytes, bytes, (size_t)out->length);
    for (int64_t m = cut ? -1 : cr_first(c->r, masks); m >= 0; m = cr_after(c->r, masks, m))
        ((unsigned char *)out->bytes)[at++] ^= (unsigned char)cr_integer(c->r, m);
    out->field_names[0] = "length";
    out->n_fields = 1;
    mc_scalar_field((double)out->length, &out->fields[0]);
    return 0;
}

/* the block name of a state's first saved part (core/saved_parts.mojo MEMBER_BLOCK_SAVED); the others follow it */
#define MC_BLOCK_SAVED (MOJOLEARN_BLOCK_FAMILY + 16384)

/* `import_parts` (lane w784): the arrays, each one row, handed to the state as its saved parts in order, the last with
   MOJOLEARN_IMPORT_DONE; stops at the first refusal */
static int64_t mc_import_parts(mc_case *c, const mc_slot *on, int64_t arrays) {
    mc_array *parts = NULL;
    int64_t n = 0, rc = 0;
    if (mc_arrays(c, arrays, &parts, &n) != 0) return MC_BROKEN;
    for (int64_t i = 0; i < n && rc == 0; i++) {
        int64_t given = parts[i].count > 0;
        rc = mojolearn_member_import(on->family, on->state, MC_BLOCK_SAVED + i, i == n - 1 ? MOJOLEARN_IMPORT_DONE : 0,
                                     given ? parts[i].data : NULL, given, parts[i].count, parts[i].dtype, 0);
    }
    return rc;
}

/* ---- one call of the case */

static void mc_call(mc_case *c, int64_t call) {
    const cr_record *r = c->r;
    const char *op = cr_str(r, cr_get(r, call, "op")), *name = cr_str(r, cr_get(r, call, "name"));
    const char *on_name = cr_str(r, cr_get(r, call, "on")), *as = cr_str(r, cr_get(r, call, "as"));
    if (as && !*as) as = NULL;
    c->op = op ? op : "?";
    mc_slot *on = NULL;
    if (op && strcmp(op, "make") != 0 && strcmp(op, "load") != 0 && strcmp(op, "function") != 0 &&
        strcmp(op, "state_load") != 0 && strcmp(op, "damage") != 0) {
        on = mc_slot_named(c, on_name);
        if (on == NULL || on->kind != MC_STATE) {
            mc_fail(c, "on %s: no such state (refused, or never made)", on_name ? on_name : "?");
            return;
        }
    }
    mc_slot tmp;
    memset(&tmp, 0, sizeof tmp);
    tmp.name = as;
    int64_t rc = -1;
    mc_slot *made = NULL;
    if (op && !strcmp(op, "method")) {
        rc = mc_method(c, on, name, call, &tmp);
    } else if (op && !strcmp(op, "attribute")) {
        tmp.kind = MC_FIELDS;
        tmp.field_names[0] = name;
        tmp.n_fields = 1;
        rc = mc_attribute_field(on->cls, on->state, name, &tmp.fields[0]);
    } else if (op && !strcmp(op, "digest")) {
        char hex[128] = {0};
        int64_t length = 0;
        tmp.kind = MC_FIELDS;
        tmp.field_names[0] = "digest";
        tmp.n_fields = 1;
        rc = mojolearn_member_digest(on->family, on->state, hex, (int64_t)sizeof hex, &length);
        if (rc == 0) mc_text_field(hex, (int64_t)strlen(hex), &tmp.fields[0]);
    } else if (op && !strcmp(op, "save")) {
        int64_t length = 0;
        tmp.kind = MC_FIELDS;
        rc = mojolearn_model_save(on->family, on->state, NULL, 0, &length);
        if (rc == 0 && length > 0) {
            tmp.bytes = cr_alloc((size_t)length, 1);
            tmp.length = length;
            rc = mojolearn_model_save(on->family, on->state, tmp.bytes, length, &length);
        }
        if (rc == 0) {
            char tag[256] = {0};
            int64_t tag_length = 0;
            rc = mojolearn_model_format(tmp.bytes, tmp.length, tag, (int64_t)sizeof tag, &tag_length);
            tmp.field_names[0] = "format";
            tmp.field_names[1] = "length";
            tmp.n_fields = 2;
            mc_text_field(tag, (int64_t)strlen(tag), &tmp.fields[0]);
            mc_scalar_field((double)tmp.length, &tmp.fields[1]);
        }
    } else if (op && !strcmp(op, "load")) {
        const mc_slot *blob = mc_slot_named(c, on_name);
        if (blob == NULL || blob->bytes == NULL) {
            mc_fail(c, "load %s: no saved bytes (the save refused, or never made)", on_name ? on_name : "?");
            return;
        }
        int64_t family = -1, state = 0;
        rc = mojolearn_model_load(blob->bytes, blob->length, MOJOLEARN_DEVICE_DEFAULT, &family, &state);
        if (rc == 0 && state != 0) {
            made = mc_slot_new(c, as, MC_STATE);
            if (made == NULL) {
                mojolearn_member_free(family, state);
                return;
            }
            made->family = family;
            made->state = state;
            made->cls = mc_class(c, state, "");
        }
    } else if (op && !strcmp(op, "make")) {
        rc = mc_make(c, name && *name ? name : NULL, cr_get(r, call, "construct"), cr_get(r, call, "framework"), as,
                     &made);
    } else if (op && !strcmp(op, "function")) {
        /* version 2: a public function */
        rc = mc_function(c, name, call, &tmp);
    } else if (op && !strcmp(op, "result")) {
        /* version 2: the RESULT of a handle-valued attribute (mojolearn_estimator_result) */
        tmp.kind = MC_RESULT;
        rc = mojolearn_estimator_result(on->state, name, &tmp.result);
    } else if (op && !strcmp(op, "training_digest")) {
        char hex[256] = {0};
        int64_t length = 0;
        tmp.kind = MC_FIELDS;
        tmp.field_names[0] = "digest";
        tmp.n_fields = 1;
        rc = mojolearn_member_training_digest(on->family, on->state, hex, (int64_t)sizeof hex, &length);
        if (rc == 0) mc_text_field(hex, (int64_t)strlen(hex), &tmp.fields[0]);
    } else if (op && !strcmp(op, "get_param")) {
        /* version 2: get_params()[key]: kind, number, integer, handle (numbers) and text (the text buffer protocol) */
        int64_t kind = -1, integer = 0, length = 0, handle = 0;
        double number = 0.0;
        tmp.kind = MC_FIELDS;
        rc = mojolearn_estimator_get_param(on->state, name, &kind, &number, &integer, NULL, 0, &length, &handle);
        char *text = (char *)cr_alloc((size_t)(length > 0 ? length + 1 : 1), 1);
        if (rc == 0 && length > 0)
            rc = mojolearn_estimator_get_param(on->state, name, &kind, &number, &integer, text, length + 1, &length,
                                               &handle);
        if (rc == 0) {
            static const char *const names[] = {"kind", "number", "integer", "handle", "text"};
            double numbers[4] = {(double)kind, number, (double)integer, (double)handle};
            for (int k = 0; k < 5; k++) tmp.field_names[k] = names[k];
            for (int k = 0; k < 4; k++) mc_scalar_field(numbers[k], &tmp.fields[k]);
            mc_text_field(text, length > 0 ? length : 0, &tmp.fields[4]);
            tmp.n_fields = 5;
        }
        free(text);
    } else if (op && !strcmp(op, "clone")) {
        int64_t family = -1, state = 0;
        rc = mojolearn_estimator_clone(on->state, &family, &state);
        if (rc == 0 && state != 0) {
            made = mc_slot_new(c, as, MC_STATE);
            if (made == NULL) {
                mojolearn_member_free(family, state);
                return;
            }
            made->family = family;
            made->state = state;
            made->cls = on->cls;
        }
    } else if (op && !strcmp(op, "set_params")) {
        cr_values v;
        const int64_t *const *handles = NULL;
        if (mc_values_h(c, cr_get(r, call, "values"), &v, &handles) != 0) return;
        rc = mojolearn_estimator_set_params(on->state, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                            handles);
    } else if (op && !strcmp(op, "present")) {
        /* lane core-forms (B1): an attribute's answer, whole, in one RESULT (mojolearn_estimator_present) */
        tmp.kind = MC_RESULT;
        rc = mojolearn_estimator_present(on->state, name, &tmp.result);
    } else if (op && !strcmp(op, "get_params")) {
        /* lane core-forms (B4): get_params(deep) whole in one RESULT; name "deep" asks deep=True */
        tmp.kind = MC_RESULT;
        rc = mojolearn_estimator_get_params(on->state, name && !strcmp(name, "deep") ? 1 : 0, &tmp.result);
    } else if (op && !strcmp(op, "closed")) {
        /* lane core-forms (B8b): the closed words left as the thread's refusal (buf NULL, cap -1), then read as the
           refusal's RESULT (mojolearn_core_last_error_result: kind, message, text) */
        int64_t length = 0;
        tmp.kind = MC_RESULT;
        if (mojolearn_estimator_closed_text(on->cls, NULL, -1, &length) == 0) {
            mc_fail(c, "mojolearn_estimator_closed_text(buf NULL, cap -1) answered, not refused");
            return;
        }
        rc = mojolearn_core_last_error_result(&tmp.result);
        if (rc == 0 && tmp.result == 0) {
            mc_fail(c, "the closed words left no refusal on the thread");
            return;
        }
    } else if (op && !strcmp(op, "attribute_cm")) {
        /* lane core-forms (B6): the attribute read COLUMN-MAJOR (float64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR) at its full
           rank (mojolearn_estimator_attribute_shape_n), turned back to row-major HERE, so an expectation compares it
           with the row-major read (`same_as`): equal only if the core wrote the exact column-major order */
        int64_t rank = 0, ext[8] = {0}, rows = 0, cols = 0, dtype = 0;
        tmp.kind = MC_FIELDS;
        tmp.field_names[0] = name;
        tmp.n_fields = 1;
        rc = mojolearn_estimator_attribute_shape_n(on->cls, on->state, name, &rank, ext, 8);
        if (rc == 0) {
            int64_t n = 1;
            for (int64_t a = 0; a < rank; a++) n *= ext[a];
            double *cm = (double *)cr_alloc((size_t)(n > 0 ? n : 1), sizeof(double));
            mc_field *f = &tmp.fields[0];
            memset(f, 0, sizeof *f);
            f->dtype = MOJOLEARN_DTYPE_F64;
            f->rank = rank;
            for (int64_t a = 0; a < rank && a < 8; a++) f->shape[a] = ext[a];
            f->count = n;
            f->raw_bytes = n * 8;
            f->raw = cr_alloc((size_t)(n > 0 ? n : 1), sizeof(double));
            rc = mojolearn_estimator_attribute(on->cls, on->state, name, cm, n * 8,
                                               MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dtype);
            for (int64_t q = 0; rc == 0 && q < n; q++) {
                /* row-major element q: its coordinates (last axis fastest), then its column-major index */
                int64_t rest = q, at = 0, step = 1, coord[8] = {0};
                for (int64_t a = rank - 1; a >= 0; a--) {
                    coord[a] = rest % ext[a];
                    rest /= ext[a];
                }
                for (int64_t a = 0; a < rank; a++) {
                    at += coord[a] * step;
                    step *= ext[a];
                }
                ((double *)f->raw)[q] = cm[at];
            }
            free(cm);
            if (rc == 0) mc_field_values(f);
        }
    } else if (op && !strcmp(op, "items_refuse")) {
        /* lane core-forms (R13): *items given as MOJOLEARN_ITEMS_REFUSE: a list's count, else the core's refusal */
        int64_t items = MOJOLEARN_ITEMS_REFUSE;
        tmp.kind = MC_FIELDS;
        tmp.field_names[0] = "items";
        tmp.n_fields = 1;
        rc = mojolearn_estimator_attribute_items(on->cls, on->state, name, &items);
        if (rc == 0) mc_scalar_field((double)items, &tmp.fields[0]);
    } else if (op && !strcmp(op, "state_save")) {
        /* lane core-forms (R15): the state blob (mojolearn_state_save's two calls) and the class it holds, read from the
           blob alone (mojolearn_state_class) */
        int64_t length = 0;
        tmp.kind = MC_FIELDS;
        rc = mojolearn_state_save(on->family, on->state, NULL, 0, &length);
        if (rc == 0 && length > 0) {
            tmp.bytes = cr_alloc((size_t)length, 1);
            tmp.length = length;
            rc = mojolearn_state_save(on->family, on->state, tmp.bytes, length, &length);
        }
        if (rc == 0) {
            char cls[256] = {0};
            int64_t cls_length = 0;
            rc = mojolearn_state_class(tmp.bytes, tmp.length, cls, (int64_t)sizeof cls, &cls_length);
            tmp.field_names[0] = "class";
            tmp.field_names[1] = "length";
            tmp.n_fields = 2;
            mc_text_field(cls, (int64_t)strlen(cls), &tmp.fields[0]);
            mc_scalar_field((double)tmp.length, &tmp.fields[1]);
        }
    } else if (op && !strcmp(op, "state_load")) {
        /* lane core-forms (R15): a state from a blob with NO expected class (the blob carries its own) */
        const mc_slot *blob = mc_slot_named(c, on_name);
        if (blob == NULL || blob->bytes == NULL) {
            mc_fail(c, "state_load %s: no saved blob (the state_save refused, or never made)", on_name ? on_name : "?");
            return;
        }
        int64_t family = -1, state = 0;
        rc = mojolearn_state_load(blob->bytes, blob->length, MOJOLEARN_DEVICE_DEFAULT, NULL, &family, &state);
        if (rc == 0 && state != 0) {
            made = mc_slot_new(c, as, MC_STATE);
            if (made == NULL) {
                mojolearn_member_free(family, state);
                return;
            }
            made->family = family;
            made->state = state;
            made->cls = mc_class(c, state, "");
        }
    } else if (op && !strcmp(op, "damage")) {
        const mc_slot *blob = mc_slot_named(c, on_name);
        if (blob == NULL || blob->bytes == NULL) {
            mc_fail(c, "damage %s: no saved bytes (the save refused, or never made)", on_name ? on_name : "?");
            return;
        }
        rc = mc_damage(c, blob, cr_get(r, call, "damage"), &tmp);
    } else if (op && !strcmp(op, "import_parts")) {
        rc = mc_import_parts(c, on, cr_get(r, call, "arrays"));
    } else {
        mc_fail(c, "an op this runner does not know");
        return;
    }
    if (rc == MC_BROKEN) {
        /* the runner could not make the call (printed): nothing of it is checked; its answer is freed */
        if (tmp.result != 0) mojolearn_result_free(tmp.result);
        for (int k = 0; k < tmp.n_fields; k++) mc_field_free(&tmp.fields[k]);
        free(tmp.bytes);
        return;
    }
    int64_t refusal = mc_refusal_here(c, cr_get(r, call, "refusal"));
    if (refusal >= 0 && rc == 0 && mc_or_served(c, refusal)) refusal = -1; /* version 2: served, so checked */
    if (refusal >= 0) {
        mc_check_refusal(c, rc, refusal);
    } else if (rc != 0) {
        mc_fail(c, "%s refused: %s", name && *name ? name : c->op, last_error());
    } else {
        int64_t expect = cr_get(r, call, "expect");
        for (int64_t x = cr_first(r, expect); x >= 0; x = cr_after(r, expect, x)) mc_expect(c, &tmp, x);
        if (cr_get(r, call, "states") >= 0) mc_take_states(c, &tmp, cr_get(r, call, "states")); /* version 2 */
    }
    /* a state made by this call is the case's already (made); any other answer is kept under `as`, else freed now */
    if (tmp.kind != 0 && as != NULL && rc == 0 && refusal < 0) {
        mc_slot *s = mc_slot_new(c, as, tmp.kind);
        if (s != NULL) {
            *s = tmp;
            return;
        }
    }
    /* (a state this call made is in the case's slots already: freed at the case's end, refused or not) */
    if (tmp.result != 0) mojolearn_result_free(tmp.result);
    for (int k = 0; k < tmp.n_fields; k++) mc_field_free(&tmp.fields[k]);
    free(tmp.bytes);
}

/* ---- one case, and every case of the file */

/* write the case's files under {case_dir}; 0, or -1 (printed) */
static int mc_files(mc_case *c, int64_t files) {
    for (int64_t e = cr_first(c->r, files); e >= 0; e = cr_after(c->r, files, e)) {
        const char *name = cr_str(c->r, cr_get(c->r, e, "name")), *text = cr_str(c->r, cr_get(c->r, e, "text"));
        size_t n = strlen(mc_case_dir()) + strlen(name ? name : "") + 2;
        char *path = (char *)mc_kept(&c->keep, cr_alloc(n, 1));
        snprintf(path, n, "%s/%s", mc_case_dir(), name ? name : "");
        FILE *fp = fopen(path, "wb");
        size_t length = text ? strlen(text) : 0;
        const char *hex = cr_str(c->r, cr_get(c->r, e, "hex"));
        if (hex != NULL) {
            /* version 2 `hex`: the file's bytes */
            size_t bytes = strlen(hex) / 2;
            unsigned char *b = (unsigned char *)mc_kept(&c->keep, cr_alloc(bytes > 0 ? bytes : 1, 1));
            for (size_t k = 0; k < bytes; k++)
                b[k] = (unsigned char)(16 * mc_hex_digit(hex[2 * k]) + mc_hex_digit(hex[2 * k + 1]));
            text = (const char *)b;
            length = bytes;
        }
        int ok = fp != NULL && fwrite(text ? text : "", 1, length, fp) == length;
        if (fp != NULL && fclose(fp) != 0) ok = 0;
        if (!ok) {
            mc_fail(c, "the case's file %s could not be written", path);
            return -1;
        }
    }
    return 0;
}

/* the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS: every one) */
static int mc_word_known(const char *word) {
    static const char *const known[] = {
        "ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape",
        "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row",
        "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
        "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus",
        "ref_minus", "case_dir_expect", "or_served", "contains_all", "hex",
        /* task T17: a quotient or product of two outputs on the other side of a relation (mc_other_side) */
        "ref_times", "ref_over",
        /* lane core-forms: the core's whole answers (B1, B4, B8b, R13, R15) */
        "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm", "named_fit",
        /* generic input and output forms (mc_sparse_of, mc_value_tree, the dsts block of mc_method) */
        "sparse", "tree", "dsts",
        /* an output answered at all: mc_expect's read of the field by name is the whole check */
        "answered",
        /* the generic input forms of a strided, column-major or zero-stride array (mc_strided_word) and of a None
           array item (NULL data, mc_arrays) */
        "strides", "none",
        /* every field of an earlier answer: as a call's named arrays (mc_every_field_arrays), and a round trip's
           comparison (mc_expect_every_field) */
        "every_field",
        /* a table X of one CELLS piece per column (mc_table_of) */
        "table",
        /* a TEXT array's values given as bytes (mc_text_hex), and an integer array lent with
           MOJOLEARN_STRIDED_INT_NA (mc_strided_word) */
        "text_hex", "int_na",
        /* lane w560-array-params: an array / integers call value of a stated shape and element type, one strided
           descriptor (mc_shaped_value) */
        "shaped_value",
        /* saved bytes cut or with one byte changed, for a later load (mc_damage) */
        "damage",
        /* a state's saved parts handed over as its load does (mc_import_parts) */
        "import_parts",
        /* lane w777: saved bytes given to a named constructor (mc_construct) */
        "saved_bytes"};
    for (size_t k = 0; word && k < sizeof known / sizeof known[0]; k++)
        if (!strcmp(word, known[k])) return 1;
    return 0;
}

/* one M record: 1 replayed, 0 skipped (another column) */
/* lane w672: CAPI_SMOKE_TRACE, read once by member_cases_case before the first case */
static int mc_trace = 0;

static int mc_run_case(const cr_record *r) {
    mc_case c;
    memset(&c, 0, sizeof c);
    c.r = r;
    c.lane = cr_str(r, cr_get(r, r->root, "lane"));
    c.name = cr_str(r, cr_get(r, r->root, "name"));
    c.call = -1;
    c.op = "make";
    if (!c.lane) c.lane = "?";
    if (!c.name) c.name = "?";
    const char *estimator = cr_str(r, cr_get(r, r->root, "estimator"));
    if (smoke_only && (estimator == NULL || strcmp(smoke_only, estimator) != 0)) return 0;
    int here = mc_column_matches(cr_str(r, cr_get(r, r->root, "column")));
    if (here < 0) {
        mc_fail(&c, "a column word this runner does not know");
        return 1;
    }
    if (!here) return 0;
    /* lane w672 (run r6 4d2f5ce6fa: the estimator smoke died of SIGSEGV with no line naming where; this replay prints
       only its failures): CAPI_SMOKE_TRACE=1 (tools/ops/capi_smoke.sh) prints each case before it runs, on the
       line-buffered stdout, so a crash names its case, as FUNCTION_SMOKE_TRACE does for the function smoke */
    if (mc_trace) printf("capi_smoke: member case %s.%s\n", c.lane, c.name);
    /* version 2: every word the case uses must be one this runner implements (a partly updated runner never passes a
       case by ignoring a key) */
    int64_t words = cr_get(r, r->root, "words");
    for (int64_t w = cr_first(r, words); w >= 0; w = cr_after(r, words, w)) {
        if (!mc_word_known(cr_str(r, w))) {
            mc_fail(&c, "a word this runner does not implement: %s", cr_str(r, w) ? cr_str(r, w) : "?");
            return 1;
        }
    }
    mc_slot_room(&c);
    if (mc_files(&c, cr_get(r, r->root, "files")) != 0) {
        mc_case_free(&c);
        return 1;
    }
    if (estimator != NULL) {
        mc_slot *made = NULL;
        int64_t rc = mc_make(&c, estimator, cr_get(r, r->root, "construct"), -1, "$self", &made);
        if (rc == MC_BROKEN) {
            mc_case_free(&c);
            return 1;
        }
        int64_t refusal = mc_refusal_here(&c, cr_get(r, r->root, "refusal"));
        if (refusal >= 0 && rc == 0 && made != NULL && mc_or_served(&c, refusal)) refusal = -1; /* version 2 */
        if (refusal >= 0) {
            mc_check_refusal(&c, rc, refusal);
            mc_case_free(&c);
            return 1;
        }
        if (rc != 0 || made == NULL) {
            mc_fail(&c, "%s refused: %s", estimator, last_error());
            mc_case_free(&c);
            return 1;
        }
    }
    int64_t calls = cr_get(r, r->root, "calls");
    c.call = 0;
    for (int64_t e = cr_first(r, calls); e >= 0; e = cr_after(r, calls, e), c.call++) mc_call(&c, e);
    mc_case_free(&c);
    return 1;
}

/* every M record of the case file, each its own case; the header's `# count M` read in full */
static void member_cases_case(void) {
    cr_file f;
    if (!cr_open(&f, MOJOLEARN_CASES_DEFAULT)) {
        CHECK(0, "member cases: cannot open %s", getenv("MOJOLEARN_CASES") ? getenv("MOJOLEARN_CASES")
                                                                          : MOJOLEARN_CASES_DEFAULT);
        return;
    }
    int64_t seen = 0, replayed = 0;
    mc_trace = getenv("CAPI_SMOKE_TRACE") != NULL;
    cr_record r;
    while (cr_next(&f, &r)) {
        if (r.kind == 'M') {
            seen++;
            if (cr_kind(&r, r.root) != 'o') CHECK(0, "member cases: case file %s line %lld: an M record is not an object",
                                                  cr_where(&f), f.line_no);
            else replayed += mc_run_case(&r);
        }
        cr_free(&r);
    }
    CHECK(!f.bad && seen == cr_count(&f, 'M'), "member cases: %lld M records read, the header counts %lld%s",
          (long long)seen, (long long)cr_count(&f, 'M'), f.bad ? " (a malformed record ended the reading)" : "");
    printf("capi_smoke: member cases: %lld replayed, %lld of another column%s skipped\n", (long long)replayed,
           (long long)(seen - replayed), smoke_only ? " or estimator" : "");
    /* lane w50-core (wave50-cross.md T1): the adapters' one comparable unit (tools/ops/adapter_tests_job.sh sums it) */
    printf("CONFORMANCE replayed %lld failed %lld\n", (long long)replayed, mc_failed_cases);
    cr_close(&f);
}

#endif /* MOJOLEARN_MEMBER_CASES_RUN_H */

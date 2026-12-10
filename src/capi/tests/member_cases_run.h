/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/member_cases_run.h: THE MEMBER CASE INTERPRETER of the C runner (lane cases-m, 2026-12-09; the form:
 * docs/plans/CONFORMANCE_MEMBER_CASES.md; the records: tools/ops/conformance_cases.py `member_records`). Included by
 * capi/tests/capi_smoke.c AFTER its helpers (failures, last_error, column_device / column_vendor / column_mode) and
 * conformance_load.h (conformance_reader.h, MOJOLEARN_CASES_DEFAULT); run from main() as member_cases_case() (part
 * "member", and the whole smoke).
 *
 * Each M record of capi/tests/conformance.cases is ONE CASE: make the case's estimator by name (its construct values),
 * then each call in order, each a fixed form (op): method, attribute, save, load, make, clone, set_params, digest.
 * A call's inputs are literal (the record's values and arrays) or named earlier results ("$k": a state; "$k.field":
 * an output). After the call, the refusal that applies on this library's column (exact text, prefix, substring, a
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

typedef struct {
    const char *name; /* "$k" */
    int kind;
    int64_t family, state; /* MC_STATE */
    const char *cls;       /* MC_STATE: the class name (mojolearn_estimator_class) */
    int64_t result;        /* MC_RESULT: the RESULT handle (0: none) */
    double value;          /* MC_RESULT: the call's *value (a SCORE / scalar) */
    const char *field_names[2];
    mc_field fields[2];    /* MC_FIELDS: an attribute (its name), a digest ("digest"), a save ("format", "length") */
    int n_fields;
    void *bytes;           /* a save: the model file's bytes */
    int64_t length;
} mc_slot;

#define MC_SLOTS 64

typedef struct {
    const cr_record *r;
    const char *lane, *name;
    mc_keep keep;
    mc_slot slots[MC_SLOTS];
    int n_slots;
    int call; /* the call being run (-1: the case's make) */
    const char *op;
} mc_case;

static void mc_fail(mc_case *c, const char *fmt, ...) {
    va_list ap;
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

static mc_slot *mc_slot_new(mc_case *c, const char *name, int kind) {
    if (c->n_slots == MC_SLOTS) {
        mc_fail(c, "more than %d named results in one case", MC_SLOTS);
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
    c->n_slots = 0;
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
        {"C128", MOJOLEARN_DTYPE_C128}, {"TEXT", MOJOLEARN_DTYPE_TEXT}, {"BOOL", MOJOLEARN_DTYPE_BOOL}};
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
    case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME: case MOJOLEARN_DTYPE_DATETIME_F64: return 8;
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
    case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME: {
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
static int mc_read(mc_case *c, const mc_slot *s, const char *name, mc_field *f) {
    memset(f, 0, sizeof *f);
    if (s->kind == MC_RESULT) {
        char field[256] = {0};
        if (name == NULL || !*name) {
            int64_t count = 0, length = 0;
            if (s->result == 0) {
                mc_scalar_field(s->value, f);
                return 0;
            }
            if (mojolearn_result_count(s->result, &count) != 0 || count != 1 ||
                mojolearn_result_name(s->result, 0, field, (int64_t)sizeof field, &length) != 0) {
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
        mc_fail(c, "no output %s: %s", name, last_error());
        return -1;
    }
    if (s->kind == MC_FIELDS) {
        for (int k = 0; k < s->n_fields; k++) {
            if ((name == NULL || !*name) ? k == 0 : !strcmp(name, s->field_names[k])) {
                const mc_field *g = &s->fields[k];
                *f = *g;
                f->values = g->values ? (double *)cr_alloc((size_t)(g->count > 0 ? g->count : 1), sizeof(double)) : NULL;
                if (g->values && g->count) memcpy(f->values, g->values, (size_t)g->count * sizeof(double));
                f->raw = g->raw ? cr_alloc((size_t)(g->raw_bytes > 0 ? g->raw_bytes : 1), 1) : NULL;
                if (g->raw && g->raw_bytes) memcpy(f->raw, g->raw, (size_t)g->raw_bytes);
                f->text = g->text ? (char *)cr_alloc((size_t)g->text_bytes + 1, 1) : NULL;
                if (g->text && g->text_bytes) memcpy(f->text, g->text, (size_t)g->text_bytes);
                return 0;
            }
        }
    }
    mc_fail(c, "%s holds no output %s", s->name ? s->name : "the call", name && *name ? name : "(its one)");
    return -1;
}

/* "$k" or "$k.field" of an earlier call into f */
static int mc_read_ref(mc_case *c, const char *ref, mc_field *f) {
    char head[128];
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
static int mc_values(mc_case *c, int64_t list, cr_values *v) {
    static const char *const words[] = {"int", "float", "bool", "str", "None", "numbers", "integers", "texts",
                                        "estimator"};
    static const int64_t codes[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT, MOJOLEARN_VALUE_BOOL,
                                    MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_NUMBERS,
                                    MOJOLEARN_VALUE_INTEGERS, MOJOLEARN_VALUE_TEXTS, MOJOLEARN_VALUE_ESTIMATOR};
    const cr_record *r = c->r;
    int64_t n = cr_len(r, list);
    cr_values_alloc(v, n);
    mc_kept(&c->keep, (void *)v->keys);
    mc_kept(&c->keep, v->kinds);
    mc_kept(&c->keep, v->numbers);
    mc_kept(&c->keep, v->integers);
    mc_kept(&c->keep, (void *)v->texts);
    mc_kept(&c->keep, (void *)v->tuples);
    int64_t j = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e), j++) {
        const char *kind = cr_str(r, cr_get(r, e, "kind"));
        int64_t code = -1;
        for (int k = 0; kind && k < 9; k++)
            if (!strcmp(kind, words[k])) code = codes[k];
        if (code < 0) {
            mc_fail(c, "a value of kind %s this runner does not know", kind ? kind : "?");
            return -1;
        }
        v->keys[j] = cr_str(r, cr_get(r, e, "key"));
        v->kinds[j] = code;
        v->numbers[j] = cr_number(r, cr_get(r, e, "number"));
        v->integers[j] = cr_integer(r, cr_get(r, e, "integer"));
        v->texts[j] = mc_text(c, cr_str(r, cr_get(r, e, "text")));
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

/* one input array: its bytes in its dtype (kept by the case), rank and extents */
typedef struct {
    const char *key, *to;
    const void *data;
    int64_t dtype, rank, shape[8], count;
} mc_array;

#define MC_ARRAYS 16

/* the record's arrays (normalized: key, to, dtype, shape, data, ref); -1 on a problem (printed) */
static int mc_arrays(mc_case *c, int64_t list, mc_array *out, int64_t *n_out) {
    const cr_record *r = c->r;
    int64_t n = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e)) {
        if (n == MC_ARRAYS) {
            mc_fail(c, "more than %d arrays in one call", MC_ARRAYS);
            return -1;
        }
        mc_array *a = &out[n++];
        memset(a, 0, sizeof *a);
        a->key = cr_str(r, cr_get(r, e, "key"));
        a->to = cr_str(r, cr_get(r, e, "to"));
        const char *ref = cr_str(r, cr_get(r, e, "ref"));
        if (ref && *ref) {
            mc_field f;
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
        for (int64_t x = cr_first(r, data); x >= 0; x = cr_after(r, data, x), i++) {
            double d = cr_number(r, x);
            int64_t w = cr_integer(r, x);
            switch (a->dtype) {
            case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_C64: { float v = (float)d; memcpy(b + 4 * i, &v, 4); break; }
            case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_C128: memcpy(b + 8 * i, &d, 8); break;
            case MOJOLEARN_DTYPE_I32: { int32_t v = (int32_t)w; memcpy(b + 4 * i, &v, 4); break; }
            case MOJOLEARN_DTYPE_U32: { uint32_t v = (uint32_t)w; memcpy(b + 4 * i, &v, 4); break; }
            case MOJOLEARN_DTYPE_I64: memcpy(b + 8 * i, &w, 8); break;
            case MOJOLEARN_DTYPE_BF16: { uint16_t v = (uint16_t)w; memcpy(b + 2 * i, &v, 2); break; } /* its bits */
            case MOJOLEARN_DTYPE_I8: b[i] = (unsigned char)(int8_t)w; break;
            default: b[i] = (unsigned char)w; break; /* U8, BOOL */
            }
        }
        a->data = b;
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

/* make `cls` from construct values (the E records' form); the state into slot `as` (when given) */
static int64_t mc_make(mc_case *c, const char *cls, int64_t construct, const char *as, mc_slot **made) {
    cr_values v;
    memset(&v, 0, sizeof v);
    *made = NULL;
    if (cr_construct_values(c->r, construct, &v) != 0) {
        mc_fail(c, "a construct value of a kind this runner does not know");
        for (int64_t j = 0; j < v.n; j++) free((void *)v.tuples[j]);
        cr_values_free_empty(&v);
        return MC_BROKEN;
    }
    for (int64_t j = 0; j < v.n; j++) {
        if (v.tuples[j]) mc_kept(&c->keep, (void *)v.tuples[j]);
        if (v.kinds[j] == MOJOLEARN_VALUE_TEXT) v.texts[j] = mc_text(c, v.texts[j]);
    }
    int64_t family = -1, state = 0;
    int64_t rc = mojolearn_estimator_new_named(cls, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                               &family, &state);
    cr_values_free_empty(&v); /* the six arrays (the tuples are kept by the case) */
    if (rc == 0 && state != 0) {
        mc_slot *s = mc_slot_new(c, as, MC_STATE);
        if (s == NULL) {
            mojolearn_member_free(family, state);
            return MC_BROKEN;
        }
        s->family = family;
        s->state = state;
        s->cls = cls;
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
    mc_array arrays[MC_ARRAYS];
    int64_t n_arrays = 0;
    if (mc_values(c, cr_get(r, call, "values"), &v) != 0 || mc_arrays(c, cr_get(r, call, "arrays"), arrays, &n_arrays) != 0)
        return MC_BROKEN;
    int64_t op = -1, fit_output = 0, query = -1;
    int64_t rc = mojolearn_estimator_method(on->cls ? on->cls : "", method, 0, NULL, 0, NULL, &op, &fit_output, NULL, NULL, NULL, NULL,
                                            &query);
    if (rc != 0) return rc; /* an unknown method: the call's refusal (Python's AttributeError words) */
    const void *x = NULL, *y = NULL, *w = NULL;
    int64_t xr = 0, xc = 0, xt = MOJOLEARN_DTYPE_F32, yr = 0, yc = 0, yt = MOJOLEARN_DTYPE_F32, wl = 0,
            wt = MOJOLEARN_DTYPE_F32, steps = 0;
    const char *bkeys[MC_ARRAYS];
    const void *bdata[MC_ARRAYS];
    int64_t branks[MC_ARRAYS], bdtypes[MC_ARRAYS];
    const int64_t *bshapes[MC_ARRAYS];
    int64_t nb = 0;
    for (int64_t k = 0; k < n_arrays; k++) {
        mc_array *a = &arrays[k];
        int text = a->dtype == MOJOLEARN_DTYPE_TEXT;
        if (a->to && !strcmp(a->to, "x")) {
            x = a->data;
            xt = a->dtype;
            xr = a->rank > 0 ? a->shape[0] : 1;
            xc = text || a->rank < 2 ? 1 : a->shape[1];
            if (a->rank == 3) {
                xc = a->shape[1] * a->shape[2];
                steps = MOJOLEARN_X_STEPS(a->shape[1]);
            }
        } else if (a->to && !strcmp(a->to, "y")) {
            y = a->data;
            yt = a->dtype;
            yr = a->rank > 0 ? a->shape[0] : 1;
            yc = text || a->rank < 2 ? 1 : a->shape[1];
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
    if ((op == MOJOLEARN_OP_FIT && fit_output == 0 && nb == 0) || op == MOJOLEARN_OP_PARTIAL_FIT)
        return mojolearn_member_fit(on->family, on->state, x, xr, xc, xt, y, yr, yc, yt, w, wl, wt, classes,
                                    (op == MOJOLEARN_OP_PARTIAL_FIT ? MOJOLEARN_OP_PARTIAL_FIT : 0) | steps, 0, NULL, 0,
                                    0, 0, v.n, v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts, v.tuples);
    int64_t flags = (op == MOJOLEARN_OP_FIT ? fit_output : (query >= 0 ? query + 1 : 0)) | steps;
    return mojolearn_member_call_named(on->family, on->state, op, x, xr, xc, xt, y, yr, yc, yt, w, wl, wt, v.n,
                                       v.n ? v.keys : NULL, v.kinds, v.numbers, v.integers, v.texts, v.tuples, NULL,
                                       nb, nb ? bkeys : NULL, nb ? bdata : NULL, branks, bshapes, bdtypes, 0, NULL,
                                       NULL, NULL, NULL, flags, &out->value, &out->result);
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
    if (!good) mc_fail(c, "refused with\n  got:  %s\n  want (%s): %s", got, match ? match : "?", want ? want : "");
}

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

/* one expectation `x` of the call's output (slot s) */
static void mc_expect(mc_case *c, const mc_slot *s, int64_t x) {
    const cr_record *r = c->r;
    if (mc_column_matches(cr_str(r, cr_get(r, x, "column"))) != 1) return;
    const char *of = cr_str(r, cr_get(r, x, "of"));
    double tol = cr_number(r, cr_get(r, x, "tolerance")), rtol = cr_number(r, cr_get(r, x, "rtol"));
    int absolute = cr_kind(r, cr_get(r, x, "abs")) == 't';
    const char *what = of && *of ? of : "its output";
    mc_field f;
    if (mc_read(c, s, of, &f) != 0) return;
    int64_t e;
    if ((e = cr_get(r, x, "dtype")) >= 0 && f.dtype != mc_dtype_code(cr_str(r, e)))
        mc_fail(c, "%s: dtype %lld, expected %s", what, (long long)f.dtype, cr_str(r, e));
    if ((e = cr_get(r, x, "shape")) >= 0) {
        int same = f.rank == cr_len(r, e);
        for (int64_t k = 0; same && k < f.rank && k < 8; k++) same = f.shape[k] == cr_integer(r, cr_at(r, e, k));
        if (!same) mc_fail(c, "%s: rank %lld shape [%lld, %lld, ...] differs from the expected shape", what,
                           (long long)f.rank, (long long)f.shape[0], (long long)f.shape[1]);
    }
    if ((e = cr_get(r, x, "text")) >= 0 && (f.text == NULL || strcmp(f.text, cr_str(r, e)) != 0))
        mc_fail(c, "%s: text\n  got:  %s\n  want: %s", what, f.text ? f.text : "(no text)", cr_str(r, e));
    for (int neg = 0; neg < 2; neg++) {
        if ((e = cr_get(r, x, neg ? "not_contains" : "contains")) < 0) continue;
        char *t = f.text ? mc_joined_text(&f) : NULL;
        for (int64_t p = cr_first(r, e); p >= 0; p = cr_after(r, e, p)) {
            int has = t != NULL && strstr(t, cr_str(r, p)) != NULL;
            if (has == neg) mc_fail(c, "%s: the text %s \"%s\": %.600s", what, neg ? "holds" : "lacks", cr_str(r, p),
                                    t ? t : "(no text)");
        }
        free(t);
    }
    if ((e = cr_get(r, x, "values")) >= 0) {
        if (f.count != cr_len(r, e)) mc_fail(c, "%s: %lld elements, expected %lld", what, (long long)f.count,
                                            (long long)cr_len(r, e));
        int64_t i = 0;
        for (int64_t p = cr_first(r, e); p >= 0 && i < f.count; p = cr_after(r, e, p), i++)
            if (!mc_close(f.values[i], cr_number(r, p), tol, rtol, absolute))
                mc_fail(c, "%s[%lld] = %.17g, expected %.17g (tolerance %g, rtol %g%s)", what, (long long)i,
                        f.values[i], cr_number(r, p), tol, rtol, absolute ? ", sign-free" : "");
    }
    for (int differ = 0; differ < 2; differ++) {
        if ((e = cr_get(r, x, differ ? "differs_from" : "same_as")) < 0) continue;
        mc_field g;
        if (mc_read_ref(c, cr_str(r, e), &g) != 0) continue;
        int same = g.count == f.count && (f.text == NULL) == (g.text == NULL);
        if (same && f.text) same = f.text_bytes == g.text_bytes && !memcmp(f.text, g.text, (size_t)f.text_bytes);
        for (int64_t i = 0; same && !f.text && i < f.count; i++)
            same = mc_close(f.values[i], g.values[i], differ ? 0.0 : tol, differ ? 0.0 : rtol, absolute);
        if (same == differ) mc_fail(c, "%s %s %s", what, differ ? "is the same as" : "differs from", cr_str(r, e));
        mc_field_free(&g);
    }
    if (cr_get(r, x, "finite") >= 0)
        for (int64_t i = 0; i < f.count; i++)
            if (!isfinite(f.values[i])) {
                mc_fail(c, "%s[%lld] = %g is not finite", what, (long long)i, f.values[i]);
                break;
            }
    if ((e = cr_get(r, x, "range")) >= 0) {
        double lo = cr_number(r, cr_at(r, e, 0)), hi = cr_number(r, cr_at(r, e, 1));
        for (int64_t i = 0; i < f.count; i++)
            if (!(f.values[i] >= lo && f.values[i] <= hi)) {
                mc_fail(c, "%s[%lld] = %.17g is outside [%g, %g]", what, (long long)i, f.values[i], lo, hi);
                break;
            }
    }
    if ((e = cr_get(r, x, "rows_sum")) >= 0) {
        double want = cr_number(r, e);
        int64_t rows = f.rank == 2 ? f.shape[0] : 1, cols = rows > 0 && f.count ? f.count / rows : 0;
        for (int64_t i = 0; i < rows; i++) {
            double sum = 0.0;
            for (int64_t j = 0; j < cols; j++) sum += f.values[i * cols + j];
            if (!(fabs(sum - want) <= tol + rtol * fabs(want)))
                mc_fail(c, "%s row %lld sums to %.17g, expected %g (tolerance %g, rtol %g)", what, (long long)i, sum,
                        want, tol, rtol);
        }
    }
    if ((e = cr_get(r, x, "monotone")) >= 0) {
        int up = !strcmp(cr_str(r, e), "up");
        for (int64_t i = 1; i < f.count; i++)
            if (up ? f.values[i] < f.values[i - 1] : f.values[i] > f.values[i - 1]) {
                mc_fail(c, "%s is not monotone %s at %lld", what, up ? "up" : "down", (long long)i);
                break;
            }
    }
    if ((e = cr_get(r, x, "in_set")) >= 0)
        for (int64_t i = 0; i < f.count; i++) {
            int found = 0;
            for (int64_t p = cr_first(r, e); p >= 0 && !found; p = cr_after(r, e, p))
                found = mc_close(f.values[i], cr_number(r, p), tol, rtol, absolute);
            if (!found) {
                mc_fail(c, "%s[%lld] = %.17g is in none of the expected values", what, (long long)i, f.values[i]);
                break;
            }
        }
    mc_field_free(&f);
}

/* ---- one call of the case */

static void mc_call(mc_case *c, int64_t call) {
    const cr_record *r = c->r;
    const char *op = cr_str(r, cr_get(r, call, "op")), *name = cr_str(r, cr_get(r, call, "name"));
    const char *on_name = cr_str(r, cr_get(r, call, "on")), *as = cr_str(r, cr_get(r, call, "as"));
    if (as && !*as) as = NULL;
    c->op = op ? op : "?";
    mc_slot *on = NULL;
    if (op && strcmp(op, "make") != 0 && strcmp(op, "load") != 0) {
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
        rc = mc_make(c, name, cr_get(r, call, "construct"), as, &made);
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
        if (mc_values(c, cr_get(r, call, "values"), &v) != 0) return;
        rc = mojolearn_estimator_set_params(on->state, v.n, v.keys, v.kinds, v.numbers, v.integers, v.texts, v.tuples,
                                            NULL);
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
    if (refusal >= 0) {
        mc_check_refusal(c, rc, refusal);
    } else if (rc != 0) {
        mc_fail(c, "%s refused: %s", name && *name ? name : c->op, last_error());
    } else {
        int64_t expect = cr_get(r, call, "expect");
        for (int64_t x = cr_first(r, expect); x >= 0; x = cr_after(r, expect, x)) mc_expect(c, &tmp, x);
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
        int ok = fp != NULL && fwrite(text ? text : "", 1, length, fp) == length;
        if (fp != NULL && fclose(fp) != 0) ok = 0;
        if (!ok) {
            mc_fail(c, "the case's file %s could not be written", path);
            return -1;
        }
    }
    return 0;
}

/* one M record: 1 replayed, 0 skipped (another column) */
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
    if (mc_files(&c, cr_get(r, r->root, "files")) != 0) {
        mc_case_free(&c);
        return 1;
    }
    if (estimator != NULL) {
        mc_slot *made = NULL;
        int64_t rc = mc_make(&c, estimator, cr_get(r, r->root, "construct"), "$self", &made);
        if (rc == MC_BROKEN) {
            mc_case_free(&c);
            return 1;
        }
        int64_t refusal = mc_refusal_here(&c, cr_get(r, r->root, "refusal"));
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
    cr_record r;
    while (cr_next(&f, &r)) {
        if (r.kind == 'M') {
            seen++;
            if (cr_kind(&r, r.root) != 'o') CHECK(0, "member cases: case file line %lld: an M record is not an object",
                                                  f.line_no);
            else replayed += mc_run_case(&r);
        }
        cr_free(&r);
    }
    CHECK(!f.bad && seen == cr_count(&f, 'M'), "member cases: %lld M records read, the header counts %lld%s",
          (long long)seen, (long long)cr_count(&f, 'M'), f.bad ? " (a malformed record ended the reading)" : "");
    printf("capi_smoke: member cases: %lld replayed, %lld of another column%s skipped\n", (long long)replayed,
           (long long)(seen - replayed), smoke_only ? " or estimator" : "");
    cr_close(&f);
}

#endif /* MOJOLEARN_MEMBER_CASES_RUN_H */

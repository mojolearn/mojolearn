/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/function_cases_load.h: THE FUNCTION CASES OF THE ONE CASE FILE, for capi/tests/function_smoke.c (lane
 * thin2-core, 2026-12-09; adapters-dedup-PLAN.md Layer 3). Hand-written, not generated: it replaces
 * capi/tests/function_conformance.h (the generated C copy of the same cases, deleted with its emitter
 * `cases_c_text` in tools/ops/gen_function_schema.py). Included by function_smoke.c AFTER its two case structs
 * (mojolearn_function_case, mojolearn_function_estimator_case); `function_cases_load()` reads the X records of
 * capi/tests/conformance.d (or $MOJOLEARN_CASES: the sabotage copy) and fills
 *   MOJOLEARN_FUNCTION_CASES[0 .. MOJOLEARN_FUNCTION_CASE_COUNT)                     every X record's "cases", in order
 *   MOJOLEARN_FUNCTION_ESTIMATOR_CASES[0 .. MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT) every X record's "estimator_cases"
 * field by field as the generator's `_c_values`, `_c_arrays`, `_c_case_tail` and `estimator_cases_c_lines` wrote
 * them. The order is the case file's (by function); the generated header's was by lane file: a `generated <from>
 * <to>` range now counts in the case file's order.
 *
 * Serial by nature: one pass over one text file when the "generated" part starts, before any case runs.
 */
#ifndef MOJOLEARN_FUNCTION_CASES_LOAD_H
#define MOJOLEARN_FUNCTION_CASES_LOAD_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conformance_reader.h"

#ifndef MOJOLEARN_CASES_DEFAULT
#define MOJOLEARN_CASES_DEFAULT "src/capi/tests/conformance.d/case_index.cases"
#endif

static mojolearn_function_case *MOJOLEARN_FUNCTION_CASES = NULL;
static int64_t MOJOLEARN_FUNCTION_CASE_COUNT = 0;
static mojolearn_function_estimator_case *MOJOLEARN_FUNCTION_ESTIMATOR_CASES = NULL;
static int64_t MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT = 0;
/* 1 when the case file read was a scoped copy (`# filter` in its header: conformance_reader.h cr_file.filtered), whose
   X records may be none (function_smoke.c's empty-file check reads it) */
static int MOJOLEARN_FUNCTION_CASES_FILTERED = 0;

/* gen_function_schema.py CASE_KINDS (a case value's MOJOLEARN_VALUE_*) and CASE_COLUMNS */
static int64_t fcl_value_kind(const char *kind) {
    static const char *const names[] = {"int", "float", "bool", "str", "None", "numbers", "integers", "texts", "dict"};
    static const int64_t codes[] = {0, 1, 2, 3, 4, 5, 11, 12, 7};
    for (int k = 0; kind && k < 9; k++)
        if (!strcmp(kind, names[k])) return codes[k];
    return -1;
}

static int64_t fcl_column(const char *column) {
    static const char *const names[] = {"any", "gpu", "gpu_identical", "gpu_fast", "gpu_fast_cuda_hip"};
    if (column == NULL) return 0;
    for (int k = 0; k < 5; k++)
        if (!strcmp(column, names[k])) return k;
    return -1;
}

/* a case dtype word -> (MOJOLEARN_DTYPE_*, element bytes): gen_function_schema.py CASE_C_TYPES */
/* (lane w17-core, cpc1-0092 c.log: "models.safetensors.widen_f16 case 1: a value kind, dtype or column this runner
   does not know": an F16 case value is written as its IEEE half bits by conformance_reader.h `cr_f16_bits`, the one
   encoder both C programs use) */
static int64_t fcl_dtype(const char *word, size_t *bytes) {
    static const struct { const char *word; int64_t code; size_t bytes; } table[] = {
        {"F32", MOJOLEARN_DTYPE_F32, 4}, {"F64", MOJOLEARN_DTYPE_F64, 8}, {"I32", MOJOLEARN_DTYPE_I32, 4},
        {"I64", MOJOLEARN_DTYPE_I64, 8}, {"U8", MOJOLEARN_DTYPE_U8, 1}, {"BF16", MOJOLEARN_DTYPE_BF16, 2},
        {"U32", MOJOLEARN_DTYPE_U32, 4}, {"I8", MOJOLEARN_DTYPE_I8, 1}, {"C64", MOJOLEARN_DTYPE_C64, 4},
        {"C128", MOJOLEARN_DTYPE_C128, 8}, {"TEXT", MOJOLEARN_DTYPE_TEXT, 1}, {"BOOL", MOJOLEARN_DTYPE_BOOL, 1},
        {"DATETIME_NS", MOJOLEARN_DTYPE_DATETIME_NS, 8},  /* lane caps2-core: resample of a datetime column */
        {"F16", MOJOLEARN_DTYPE_F16, 2}};  /* lane w17-core: its values encoded to half bits (conformance_reader.h `cr_f16_bits`) */
    for (size_t k = 0; word && k < sizeof table / sizeof table[0]; k++)
        if (!strcmp(word, table[k].word)) {
            *bytes = table[k].bytes;
            return table[k].code;
        }
    return -1;
}

/* TEXT values back to back, each followed by its NUL (`_text_bytes`); *count the bytes */
static char *fcl_text_bytes(const cr_record *r, int64_t list, int64_t *count) {
    size_t n = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e)) {
        const char *s = cr_str(r, e);
        n += (s ? strlen(s) : 0) + 1;
    }
    char *out = (char *)cr_alloc(n, 1);
    size_t at = 0;
    for (int64_t e = cr_first(r, list); e >= 0; e = cr_after(r, list, e)) {
        const char *s = cr_str(r, e);
        size_t k = s ? strlen(s) : 0;
        if (k) memcpy(out + at, s, k);
        at += k + 1; /* calloc'd: the NUL is there */
    }
    *count = (int64_t)n;
    return out;
}

/* lane w560-array-params: a numbers / integers value's "shape" (1 .. 8 extents, axis 0 first) and "dtype" (F32 F64
   I8 U8 I16 U16 I32 U32 I64 BOOL; default F64, integers I64): its elements (the record's list `elements`, C order) in a
   buffer of that element type and ONE mojolearn_strided descriptor over them in tuples[j], the kind ARRAY (numbers) or
   INTEGERS with MOJOLEARN_VALUE_STRIDED, as an adapter passes a caller's array of any rank and element type. 0 with no
   shape (the value as before) or when laid out, -1 on a malformed one. Layout only. */
static int fcl_shaped(const cr_record *r, int64_t c, cr_values *v, int64_t j, int64_t elements) {
    int64_t sh = cr_get(r, c, "shape");
    if (sh < 0) return 0;
    const char *word = cr_str(r, cr_get(r, c, "dtype"));
    int ints = v->kinds[j] == MOJOLEARN_VALUE_INTEGERS;
    static const struct { const char *word; int64_t code, size; } table[] = {
        {"F32", MOJOLEARN_DTYPE_F32, 4}, {"F64", MOJOLEARN_DTYPE_F64, 8}, {"I8", MOJOLEARN_DTYPE_I8, 1},
        {"U8", MOJOLEARN_DTYPE_U8, 1}, {"I16", MOJOLEARN_DTYPE_I16, 2}, {"U16", MOJOLEARN_DTYPE_U16, 2},
        {"I32", MOJOLEARN_DTYPE_I32, 4}, {"U32", MOJOLEARN_DTYPE_U32, 4}, {"I64", MOJOLEARN_DTYPE_I64, 8},
        {"BOOL", MOJOLEARN_DTYPE_BOOL, 1}};
    const char *want = word ? word : (ints ? "I64" : "F64");
    int64_t dtype = -1, size = 0, rank = cr_len(r, sh), count = 1;
    for (size_t k = 0; k < sizeof table / sizeof table[0]; k++)
        if (!strcmp(want, table[k].word)) { dtype = table[k].code; size = table[k].size; }
    if (dtype < 0 || rank < 1 || rank > 8) return -1;
    int64_t extent[8] = {0};
    for (int64_t k = 0; k < rank; k++) {  /* the axes (at most 8) */
        extent[k] = cr_integer(r, cr_at(r, sh, k));
        if (extent[k] < 0) return -1;
        count *= extent[k];
    }
    if (count != cr_len(r, elements)) return -1;
    unsigned char *buf = (unsigned char *)cr_alloc((size_t)(count > 0 ? count : 1), (size_t)size);
    int64_t i = 0;
    for (int64_t e = cr_first(r, elements); e >= 0; e = cr_after(r, elements, e), i++) {
        double d = cr_number(r, e);
        int64_t w = ints ? cr_integer(r, e) : (int64_t)d;
        if (dtype == MOJOLEARN_DTYPE_F32) { float f = (float)d; memcpy(buf + 4 * i, &f, 4); }
        else if (dtype == MOJOLEARN_DTYPE_F64) memcpy(buf + 8 * i, &d, 8);
        else if (size == 8) memcpy(buf + 8 * i, &w, 8);
        else if (size == 4) { int32_t x = (int32_t)w; memcpy(buf + 4 * i, &x, 4); }
        else if (size == 2) { int16_t x = (int16_t)w; memcpy(buf + 2 * i, &x, 2); }
        else buf[i] = (unsigned char)w;
    }
    mojolearn_strided *desc = (mojolearn_strided *)cr_alloc(1, sizeof(mojolearn_strided));
    memset(desc, 0, sizeof *desc);
    desc->data = buf;
    desc->dtype = dtype;
    desc->rank = rank;
    int64_t *words = (int64_t *)(void *)desc;  /* words 6 .. 13 the extents, 14 .. 21 the byte strides (the header) */
    for (int64_t k = rank - 1, step = size; k >= 0; k--) {  /* C order */
        words[6 + k] = extent[k];
        words[14 + k] = step;
        step *= extent[k];
    }
    v->tuples[j] = (const double *)(const void *)desc;
    v->kinds[j] = (ints ? MOJOLEARN_VALUE_INTEGERS : MOJOLEARN_VALUE_ARRAY) | MOJOLEARN_VALUE_STRIDED;
    v->integers[j] = count;
    return 0;
}

/* A case's named VALUES (`_c_values`; a dict value laid out as MOJOLEARN_VALUE_DICT, below): a number from "number"
   when given (else a bool's integer, else 0), integers[j]
   the "integer" or the element count of a numbers / integers / texts value, tuples[j] a numbers value's doubles or an
   integers value's int64 elements, texts[j] a str's text or a texts value's NUL-ended bytes. -1 on an unknown kind. */
static int fcl_values(const cr_record *r, int64_t list, cr_values *v) {
    int64_t n = cr_len(r, list);
    cr_values_alloc(v, n);
    for (int64_t j = 0; j < n; j++) {
        int64_t c = cr_at(r, list, j);
        int64_t kind = fcl_value_kind(cr_str(r, cr_get(r, c, "kind")));
        if (kind < 0) return -1;
        v->keys[j] = cr_str(r, cr_get(r, c, "key"));
        v->kinds[j] = kind;
        v->texts[j] = cr_str(r, cr_get(r, c, "text"));
        v->integers[j] = cr_integer(r, cr_get(r, c, "integer"));
        if (kind == 5) {
            int64_t t = cr_get(r, c, "tuple"), i = 0;
            if (cr_kind(r, t) != 'a') return -1;
            double *d = (double *)cr_alloc((size_t)cr_len(r, t), sizeof(double));
            for (int64_t e = cr_first(r, t); e >= 0; e = cr_after(r, t, e)) d[i++] = cr_number(r, e);
            v->tuples[j] = d;
            v->integers[j] = cr_len(r, t);
            if (fcl_shaped(r, c, v, j, t) < 0) return -1;  /* (lane w560-array-params: a stated shape) */
        } else if (kind == 11) {
            int64_t t = cr_get(r, c, "integers"), i = 0;
            if (cr_kind(r, t) != 'a') return -1;
            int64_t *d = (int64_t *)cr_alloc((size_t)cr_len(r, t), sizeof(int64_t));
            for (int64_t e = cr_first(r, t); e >= 0; e = cr_after(r, t, e)) d[i++] = cr_integer(r, e);
            v->tuples[j] = (const double *)(const void *)d; /* MOJOLEARN_VALUE_INTEGERS: the int64 elements */
            v->integers[j] = cr_len(r, t);
            if (fcl_shaped(r, c, v, j, t) < 0) return -1;  /* (lane w560-array-params: a stated shape) */
        } else if (kind == 12) {
            int64_t t = cr_get(r, c, "texts"), bytes = 0;
            v->texts[j] = fcl_text_bytes(r, t, &bytes);
            v->integers[j] = cr_len(r, t);
        } else if (kind == 7) {
            /* MOJOLEARN_VALUE_DICT (capi/mojolearn_core.h), the member cases' layout (member_cases_run.h
               `mc_value_dict`, text keys): the keys joined by "\x1f", then "\x1e" and the value texts joined by "\x1f"
               when any value is a text; tuples the values in key order (a text value's number NaN, true / false 1 / 0) */
            int64_t t = cr_get(r, c, "dict"), i = 0;
            if (cr_kind(r, t) != 'o' || cr_len(r, t) == 0) return -1;
            size_t kb = 1, tb = 1;
            int any_text = 0;
            for (int64_t e = cr_first(r, t); e >= 0; e = cr_after(r, t, e)) {
                kb += strlen(r->nodes[e].key ? r->nodes[e].key : "") + 1;
                if (cr_kind(r, e) == 's') {
                    any_text = 1;
                    tb += strlen(cr_str(r, e)) + 1;
                } else {
                    tb += 1;
                }
            }
            double *d = (double *)cr_alloc((size_t)cr_len(r, t), sizeof(double));
            char *joined = (char *)cr_alloc(kb + (any_text ? tb : 0), 1);
            size_t at = 0;
            int lead = 1;
            for (int64_t e = cr_first(r, t); e >= 0; e = cr_after(r, t, e)) {
                const char *k = r->nodes[e].key ? r->nodes[e].key : "";
                if (!lead) joined[at++] = '\x1f';
                lead = 0;
                memcpy(joined + at, k, strlen(k));
                at += strlen(k);
                d[i++] = cr_kind(r, e) == 's' ? (double)NAN : cr_number(r, e);
            }
            if (any_text) {
                joined[at++] = '\x1e';
                int first = 1;
                for (int64_t e = cr_first(r, t); e >= 0; e = cr_after(r, t, e)) {
                    const char *s = cr_kind(r, e) == 's' ? cr_str(r, e) : "";
                    if (!first) joined[at++] = '\x1f';
                    first = 0;
                    memcpy(joined + at, s, strlen(s));
                    at += strlen(s);
                }
            }
            joined[at] = 0;
            v->tuples[j] = d;
            v->integers[j] = cr_len(r, t);
            v->texts[j] = joined;
        }
        int64_t number = cr_get(r, c, "number");
        v->numbers[j] = number >= 0 ? cr_number(r, number) : (kind == 2 ? (double)v->integers[j] : 0.0);
    }
    return 0;
}

/* A case's ARRAYS (`_c_arrays` and the rank / shape part of `_c_case_tail`) */
typedef struct {
    int64_t n;
    const char **keys;
    const void **data;
    int64_t *rows;
    int64_t *cols;
    int64_t *dtypes;
    int64_t *ranks;          /* NULL when no array states a shape */
    const int64_t **shapes;
} fcl_arrays;

static int fcl_array_list(const cr_record *r, int64_t list, fcl_arrays *a) {
    int64_t n = cr_len(r, list), shaped = 0;
    a->n = n;
    a->keys = (const char **)cr_alloc((size_t)n, sizeof(char *));
    a->data = (const void **)cr_alloc((size_t)n, sizeof(void *));
    a->rows = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
    a->cols = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
    a->dtypes = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
    a->ranks = NULL;
    a->shapes = NULL;
    for (int64_t j = 0; j < n; j++) shaped |= cr_get(r, cr_at(r, list, j), "shape") >= 0;
    if (shaped) {
        a->ranks = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
        a->shapes = (const int64_t **)cr_alloc((size_t)n, sizeof(int64_t *));
    }
    for (int64_t j = 0; j < n; j++) {
        int64_t c = cr_at(r, list, j), data = cr_get(r, c, "data");
        const char *word = cr_str(r, cr_get(r, c, "dtype"));
        size_t bytes = 0;
        int64_t dtype = fcl_dtype(word, &bytes);
        if (dtype < 0) return -1;
        a->keys[j] = cr_str(r, cr_get(r, c, "key"));
        a->rows[j] = cr_integer(r, cr_get(r, c, "rows"));
        a->cols[j] = cr_integer(r, cr_get(r, c, "cols"));
        a->dtypes[j] = dtype;
        int64_t shape_node = cr_get(r, c, "shape");
        /* lane thin3-core: the elements the descriptor states (rows x max(cols, 1), or the shape's product; x 2 for a
           complex dtype, whose element is two components), bounded before any product (no overflow): the buffer is
           at least that long, zero-filled past the record's data, so a refusal case whose data is short never makes
           the library read past the runner's buffer; a negative or huge extent is a malformed case (-1) */
        int64_t stated = 1, limit = (int64_t)1 << 31;
        if (shape_node >= 0) {
            if (cr_kind(r, shape_node) != 'a') return -1;
            for (int64_t e = cr_first(r, shape_node); e >= 0; e = cr_after(r, shape_node, e)) {
                int64_t d = cr_integer(r, e);
                if (d < 0 || d > limit || (d && stated > limit / d)) return -1;
                stated *= d;
            }
        } else {
            int64_t rows = a->rows[j], cols = a->cols[j] ? a->cols[j] : 1;
            if (rows < 0 || rows > limit || cols < 0 || cols > limit || (rows && cols > limit / rows)) return -1;
            stated = rows * cols;
        }
        if (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) stated *= 2;
        if (dtype == MOJOLEARN_DTYPE_TEXT) {
            int64_t count = 0;
            a->data[j] = fcl_text_bytes(r, data, &count);
        } else {
            int64_t count = cr_len(r, data);
            /* never const: an INPLACE array (clip_grad_norm_'s grads) is written by the core */
            unsigned char *out = (unsigned char *)cr_alloc((size_t)(count > stated ? count : stated), bytes);
            int64_t i = 0;
            for (int64_t e = cr_first(r, data); e >= 0; e = cr_after(r, data, e), i++) {
                if (dtype == MOJOLEARN_DTYPE_F32 || dtype == MOJOLEARN_DTYPE_C64)
                    ((float *)out)[i] = (float)cr_number(r, e);
                else if (dtype == MOJOLEARN_DTYPE_F64 || dtype == MOJOLEARN_DTYPE_C128)
                    ((double *)out)[i] = cr_number(r, e);
                else if (dtype == MOJOLEARN_DTYPE_I32)
                    ((int32_t *)out)[i] = (int32_t)cr_integer(r, e);
                else if (dtype == MOJOLEARN_DTYPE_I64 || dtype == MOJOLEARN_DTYPE_DATETIME_NS)
                    /* lane fix-round2: a DATETIME_NS element is an int64 word (nanoseconds); it fell to the byte branch
                       below, which wrote one byte per 8-byte element (resample's datetime column read back 0) */
                    ((int64_t *)out)[i] = cr_integer(r, e);
                else if (dtype == MOJOLEARN_DTYPE_BF16)
                    ((uint16_t *)out)[i] = (uint16_t)cr_integer(r, e); /* the raw 16 bits */
                else if (dtype == MOJOLEARN_DTYPE_F16)
                    ((uint16_t *)out)[i] = cr_f16_bits(cr_number(r, e)); /* the value, as its half bits */
                else if (dtype == MOJOLEARN_DTYPE_U32)
                    ((uint32_t *)out)[i] = (uint32_t)cr_integer(r, e);
                else if (dtype == MOJOLEARN_DTYPE_I8)
                    ((int8_t *)out)[i] = (int8_t)cr_integer(r, e);
                else /* U8, BOOL */
                    out[i] = (unsigned char)cr_integer(r, e);
            }
            a->data[j] = out;
        }
        if (shaped) {
            int64_t shape = shape_node;
            if (shape >= 0) {
                int64_t *s = (int64_t *)cr_alloc((size_t)cr_len(r, shape), sizeof(int64_t));
                int64_t i = 0;
                for (int64_t e = cr_first(r, shape); e >= 0; e = cr_after(r, shape, e)) s[i++] = cr_integer(r, e);
                a->shapes[j] = s;
                a->ranks[j] = cr_len(r, shape);
            } else {
                /* a TEXT array is `rows` strings, its cols their bytes: rank 1, never 2 */
                a->ranks[j] = (a->cols[j] && dtype != MOJOLEARN_DTYPE_TEXT) ? 2 : 1;
            }
        }
    }
    return 0;
}

/* one inline case of an X record -> one mojolearn_function_case */
static int fcl_case(const cr_record *r, const char *function, int64_t ic, mojolearn_function_case *k) {
    memset(k, 0, sizeof *k);
    k->function = function;
    k->fixture = cr_str(r, cr_get(r, ic, "source"));
    cr_values v;
    fcl_arrays a;
    if (fcl_values(r, cr_get(r, ic, "values"), &v) != 0 || fcl_array_list(r, cr_get(r, ic, "arrays"), &a) != 0)
        return -1;
    k->n_values = v.n;
    if (v.n) {
        k->keys = v.keys;
        k->kinds = v.kinds;
        k->numbers = v.numbers;
        k->integers = v.integers;
        k->texts = v.texts;
        k->tuples = v.tuples;
    }
    k->n_arrays = a.n;
    if (a.n) {
        k->array_keys = a.keys;
        k->arrays = a.data;
        k->rows = a.rows;
        k->cols = a.cols;
        k->dtypes = a.dtypes;
        k->ranks = a.ranks;
        k->shapes = a.shapes;
    }
    int64_t expect = cr_get(r, ic, "expect"), n = cr_len(r, expect), texts = 0;
    k->n_expect = n;
    if (n) {
        const char **names = (const char **)cr_alloc((size_t)n, sizeof(char *));
        const double **values = (const double **)cr_alloc((size_t)n, sizeof(double *));
        int64_t *counts = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
        double *tols = (double *)cr_alloc((size_t)n, sizeof(double));
        double *rtols = (double *)cr_alloc((size_t)n, sizeof(double)); /* lane w831: 0 where the case states none */
        const char **etexts = (const char **)cr_alloc((size_t)n, sizeof(char *));
        int64_t *edtypes = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
        /* lane cases2: an expectation's `contains` (a substring of a TEXT field; gen_function_schema.py
           CASE_EXPECT_KEYS, thin7-core) */
        const char **econtains = (const char **)cr_alloc((size_t)n, sizeof(char *));
        int64_t contains = 0;
        for (int64_t j = 0; j < n; j++) {
            int64_t x = cr_at(r, expect, j), vals = cr_get(r, x, "values"), i = 0;
            double *d = (double *)cr_alloc((size_t)cr_len(r, vals), sizeof(double));
            for (int64_t e = cr_first(r, vals); e >= 0; e = cr_after(r, vals, e)) d[i++] = cr_number(r, e);
            names[j] = cr_str(r, cr_get(r, x, "name"));
            values[j] = d;
            counts[j] = cr_len(r, vals);
            tols[j] = cr_number(r, cr_get(r, x, "tolerance"));
            rtols[j] = cr_number(r, cr_get(r, x, "rtol"));
            etexts[j] = cr_str(r, cr_get(r, x, "text"));
            edtypes[j] = -1;
            int64_t dt = cr_get(r, x, "dtype");
            if (dt >= 0) {
                size_t bytes = 0;
                edtypes[j] = fcl_dtype(cr_str(r, dt), &bytes);
                if (edtypes[j] < 0) return -1;
            }
            texts += cr_get(r, x, "text") >= 0 || dt >= 0;
            econtains[j] = cr_str(r, cr_get(r, x, "contains"));
            contains += econtains[j] != NULL;
        }
        k->expect_names = names;
        k->expect_values = values;
        k->expect_counts = counts;
        k->expect_tolerances = tols;
        k->expect_rtols = rtols;
        if (texts) {
            k->etexts = etexts;
            k->edtypes = edtypes;
        } else {
            free(etexts);
            free(edtypes);
        }
        if (contains) k->econtains = econtains;
        else free(econtains);
    }
    k->refusal = cr_str(r, cr_get(r, ic, "refusal"));
    k->column = fcl_column(cr_str(r, cr_get(r, ic, "column")));
    return k->column < 0 ? -1 : 0;
}

/* one estimator case of an X record -> one mojolearn_function_estimator_case (`estimator_cases_c_lines`) */
static int fcl_estimator_case(const cr_record *r, int64_t ec, mojolearn_function_estimator_case *k) {
    memset(k, 0, sizeof *k);
    k->function = cr_str(r, cr_get(r, ec, "function"));
    k->source = cr_str(r, cr_get(r, ec, "source"));
    k->column = fcl_column(cr_str(r, cr_get(r, ec, "column")));
    int64_t make = cr_get(r, ec, "make"), same = cr_get(r, ec, "same_as"), prefit = cr_get(r, ec, "prefit");
    k->estimator = cr_str(r, cr_get(r, make, "estimator"));
    k->estimator_key = cr_str(r, cr_get(r, ec, "estimator_key"));
    const char *compare = cr_str(r, cr_get(r, ec, "compare"));
    k->compare = (compare && !strcmp(compare, "digest")) ? 0 : 1;
    cr_values construct, values, keywords;
    fcl_arrays pre, arrays, twin;
    if (k->column < 0 || cr_construct_values(r, cr_get(r, make, "construct"), &construct) != 0 ||
        fcl_values(r, cr_get(r, ec, "values"), &values) != 0 ||
        fcl_values(r, cr_get(r, same, "keywords"), &keywords) != 0 ||
        fcl_array_list(r, cr_kind(r, prefit) == 'a' ? prefit : -1, &pre) != 0 ||
        fcl_array_list(r, cr_get(r, ec, "arrays"), &arrays) != 0 ||
        fcl_array_list(r, cr_get(r, same, "arrays"), &twin) != 0)
        return -1;
    k->n_construct = construct.n;
    if (construct.n) {
        k->construct_keys = construct.keys;
        k->construct_kinds = construct.kinds;
        k->construct_numbers = construct.numbers;
        k->construct_integers = construct.integers;
        k->construct_texts = construct.texts;
        k->construct_tuples = construct.tuples;
    }
    k->n_prefit = cr_kind(r, prefit) == 'a' ? pre.n : -1;
    if (pre.n) {
        k->prefit_keys = pre.keys;
        k->prefit_arrays = pre.data;
        k->prefit_rows = pre.rows;
        k->prefit_cols = pre.cols;
        k->prefit_dtypes = pre.dtypes;
    }
    k->n_values = values.n;
    if (values.n) {
        k->keys = values.keys;
        k->kinds = values.kinds;
        k->numbers = values.numbers;
        k->integers = values.integers;
        k->texts = values.texts;
        k->tuples = values.tuples;
    }
    k->n_arrays = arrays.n;
    if (arrays.n) {
        k->array_keys = arrays.keys;
        k->arrays = arrays.data;
        k->rows = arrays.rows;
        k->cols = arrays.cols;
        k->dtypes = arrays.dtypes;
    }
    k->same_method = cr_str(r, cr_get(r, same, "method"));
    k->n_same_arrays = twin.n;
    if (twin.n) {
        k->same_array_keys = twin.keys;
        k->same_arrays = twin.data;
        k->same_rows = twin.rows;
        k->same_cols = twin.cols;
        k->same_dtypes = twin.dtypes;
    }
    k->n_same_keywords = keywords.n;
    if (keywords.n) {
        k->same_keyword_keys = keywords.keys;
        k->same_keyword_kinds = keywords.kinds;
        k->same_keyword_numbers = keywords.numbers;
        k->same_keyword_integers = keywords.integers;
        k->same_keyword_texts = keywords.texts;
        k->same_keyword_tuples = keywords.tuples;
    }
    /* the output pairs, sorted by this function's output name (the generator's `sorted(outputs.items())`) */
    int64_t outs = cr_get(r, same, "outputs"), n = cr_len(r, outs);
    if (outs >= 0 && cr_kind(r, outs) != 'o') return -1; /* names are the object's keys */
    k->n_outputs = n;
    if (n) {
        const char **names = (const char **)cr_alloc((size_t)n, sizeof(char *));
        const char **methods = (const char **)cr_alloc((size_t)n, sizeof(char *));
        for (int64_t j = 0; j < n; j++) {
            int64_t e = cr_at(r, outs, j);
            names[j] = r->nodes[e].key;
            methods[j] = cr_str(r, e);
        }
        for (int64_t i = 1; i < n; i++) /* insertion sort: a handful of pairs */
            for (int64_t j = i; j > 0 && strcmp(names[j - 1], names[j]) > 0; j--) {
                const char *t = names[j]; names[j] = names[j - 1]; names[j - 1] = t;
                t = methods[j]; methods[j] = methods[j - 1]; methods[j - 1] = t;
            }
        k->outputs = names;
        k->output_methods = methods;
    }
    k->same_function = cr_str(r, cr_get(r, ec, "same_function"));
    return 0;
}

/* Reads the X records (kept in memory: the cases' texts point into them). Returns 0, or -1 with the reason on stderr:
   no file, a case of a kind / dtype / column this runner does not know, or fewer X records than `# count X`. */
static int function_cases_load(void) {
    cr_file f;
    if (!cr_open(&f, MOJOLEARN_CASES_DEFAULT)) {
        fprintf(stderr, "function_cases_load: cannot open %s (MOJOLEARN_CASES unset: run from the repository root)\n",
                getenv("MOJOLEARN_CASES") ? getenv("MOJOLEARN_CASES") : MOJOLEARN_CASES_DEFAULT);
        return -1;
    }
    int64_t records = 0, cap = 0, ecap = 0;
    int rc = 0;
    cr_record *r = (cr_record *)cr_alloc(1, sizeof(cr_record));
    while (rc == 0 && cr_next(&f, r)) {
        if (r->kind != 'X') {
            cr_free(r);
            continue;
        }
        records++;
        if (cr_kind(r, r->root) != 'o') {
            fprintf(stderr, "function_cases_load: case file %s line %lld: an X record is not an object\n", cr_where(&f),
                    f.line_no);
            cr_free(r);
            rc = -1;
            break;
        }
        const char *function = cr_str(r, cr_get(r, r->root, "function"));
        int64_t cases = cr_get(r, r->root, "cases"), ecases = cr_get(r, r->root, "estimator_cases");
        for (int64_t i = 0; rc == 0 && i < cr_len(r, cases); i++) {
            if (MOJOLEARN_FUNCTION_CASE_COUNT == cap) {
                cap = cap ? 2 * cap : 1024;
                MOJOLEARN_FUNCTION_CASES = (mojolearn_function_case *)cr_xrealloc(
                    MOJOLEARN_FUNCTION_CASES, (size_t)cap, sizeof(mojolearn_function_case));
            }
            rc = fcl_case(r, function, cr_at(r, cases, i), &MOJOLEARN_FUNCTION_CASES[MOJOLEARN_FUNCTION_CASE_COUNT]);
            if (rc != 0)
                fprintf(stderr, "function_cases_load: case file %s line %lld, %s case %lld: a value kind, dtype or column "
                        "this runner does not know, or an array of a negative / too large extent\n", cr_where(&f),
                        f.line_no, function ? function : "?", (long long)i);
            MOJOLEARN_FUNCTION_CASE_COUNT++;
        }
        for (int64_t i = 0; rc == 0 && i < cr_len(r, ecases); i++) {
            if (MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT == ecap) {
                ecap = ecap ? 2 * ecap : 64;
                MOJOLEARN_FUNCTION_ESTIMATOR_CASES = (mojolearn_function_estimator_case *)cr_xrealloc(
                    MOJOLEARN_FUNCTION_ESTIMATOR_CASES, (size_t)ecap, sizeof(mojolearn_function_estimator_case));
            }
            rc = fcl_estimator_case(r, cr_at(r, ecases, i),
                                    &MOJOLEARN_FUNCTION_ESTIMATOR_CASES[MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT]);
            if (rc != 0)
                fprintf(stderr, "function_cases_load: case file %s line %lld, %s estimator case %lld: a value kind, dtype "
                        "or column this runner does not know, or an array of a negative / too large extent\n",
                        cr_where(&f), f.line_no, function ? function : "?", (long long)i);
            MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT++;
        }
        r = (cr_record *)cr_alloc(1, sizeof(cr_record)); /* the kept record's texts are the cases' */
    }
    free(r);
    /* lane thin3-core: a malformed record (f.bad, its line on stderr) or a header without `# count X` fails the run
       (lane w11-release-gate: a scoped copy may hold no X; its count line still has to match) */
    MOJOLEARN_FUNCTION_CASES_FILTERED = f.filtered;
    if (rc == 0 && (f.bad || (cr_count(&f, 'X') <= 0 && !f.filtered) || records != cr_count(&f, 'X'))) {
        fprintf(stderr, "function_cases_load: %lld X records read, the header counts %lld%s\n", (long long)records,
                (long long)cr_count(&f, 'X'), f.bad ? " (a malformed record ended the reading)" : "");
        rc = -1;
    }
    cr_close(&f);
    return rc;
}

#endif /* MOJOLEARN_FUNCTION_CASES_LOAD_H */

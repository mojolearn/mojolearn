/* SPDX-License-Identifier: Apache-2.0 */
/* THE C RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane xlang-identity; contract:
 * verification/records/cross_language_identity/README.md). The only runner on the raw C calls: every case is made by
 * name (mojolearn_estimator_new_named), fitted (mojolearn_member_fit, class CODES with their count for a classifier:
 * the other runners pass the same integers as labels, so both admissions are covered), and each output is sized by
 * the core (mojolearn_member_outputs, mojolearn_estimator_attribute with dst NULL) and written in the case's dtype,
 * row-major, to <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the core's refusal text.
 *
 *     xlang_c <cases_dir> <out_dir>
 *
 * The case table is tests/xlang_identity/c/cases_generated.h (tools/ops/gen_xlang_identity.py). The library is the
 * one it was linked against (tools/ops/xlang_identity.py picks lib<MOJOLEARN_LIB_NAME>). Serial by nature: eight
 * small fits sharing one library load. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mojolearn_core.h"

typedef struct {
    const char *name;
    const char *file;
    const char *dtype;
    int64_t rows;
    int64_t cols;
    int64_t classes;
} xl_array;

typedef struct {
    const char *name;
    int64_t kind;
    double number;
    int64_t integer;
    const char *text;
} xl_param;

typedef struct {
    const char *name;
    const char *method;    /* a method, or NULL for an attribute */
    const char *attribute; /* an attribute, or NULL */
    const char *x;         /* the method's X */
    const char *dtype;
    const char *role;
    int fit;               /* the fit method's own output (fit_transform) */
} xl_output;

typedef struct {
    const char *id;
    const char *estimator;
    int n_params;
    const xl_param *params;
    const char *fit_method;
    const char *fit_x;
    const char *fit_y; /* NULL: no y */
    int n_outputs;
    const xl_output *outputs;
} xl_case;

#include "cases_generated.h"

typedef struct {
    void *data;
    const xl_array *spec;
} xl_loaded;

static xl_loaded LOADED[XL_N_ARRAYS];
static char ERR[8192];

static const char *core_error(const char *what) {
    char text[8000];
    text[0] = '\0';
    mojolearn_core_last_error(text, (int64_t)sizeof text);
    snprintf(ERR, sizeof ERR, "%s: %s", what, text);
    return ERR;
}

static int64_t dtype_word(const char *d) {
    if (strcmp(d, "F32") == 0) return MOJOLEARN_DTYPE_F32;
    if (strcmp(d, "F64") == 0) return MOJOLEARN_DTYPE_F64;
    if (strcmp(d, "I32") == 0) return MOJOLEARN_DTYPE_I32;
    return MOJOLEARN_DTYPE_I64;
}

static size_t item_size(const char *d) { return (strcmp(d, "F64") == 0 || strcmp(d, "I64") == 0) ? 8 : 4; }

/* The core's own dtype of an output (`said`: the stored dtype of an attribute, the dtype mojolearn_member_outputs
 * answers for a method; -1 when the member does not say) must BE the case's: the runner writes the core's words, never
 * a conversion of them. NULL when they agree, else the refusal text. */
static const char *same_dtype(const char *what, int64_t said, const char *dtype) {
    if (said < 0 || said == dtype_word(dtype)) return NULL;
    snprintf(ERR, sizeof ERR, "%s: the core's dtype is word %lld, cases.json says %s", what, (long long)said, dtype);
    return ERR;
}

static const xl_loaded *array_of(const char *name) {
    for (int i = 0; i < XL_N_ARRAYS; ++i)
        if (strcmp(LOADED[i].spec->name, name) == 0) return &LOADED[i];
    return NULL;
}

static int load_inputs(const char *dir) {
    for (int i = 0; i < XL_N_ARRAYS; ++i) {
        const xl_array *a = &XL_ARRAYS[i];
        size_t bytes = (size_t)(a->rows * a->cols) * item_size(a->dtype);
        char path[4096];
        snprintf(path, sizeof path, "%s/%s", dir, a->file);
        FILE *f = fopen(path, "rb");
        if (f == NULL) {
            fprintf(stderr, "xlang_c: cannot open %s\n", path);
            return 1;
        }
        void *data = malloc(bytes);
        size_t got = fread(data, 1, bytes, f);
        fclose(f);
        if (got != bytes) {
            fprintf(stderr, "xlang_c: %s holds %zu bytes, expected %zu\n", path, got, bytes);
            return 1;
        }
        LOADED[i].data = data; /* the host is little-endian (every column's host is): the bytes are the values */
        LOADED[i].spec = a;
    }
    return 0;
}

static int write_file(const char *out, const char *id, const char *name, const void *data, size_t bytes) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.%s.bin", out, id, name);
    FILE *f = fopen(path, "wb");
    if (f == NULL) return 1;
    size_t put = bytes ? fwrite(data, 1, bytes, f) : 0;
    fclose(f);
    return put != bytes;
}

static void write_status(const char *out, const char *id, const char *text) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s.status", out, id);
    FILE *f = fopen(path, "wb");
    if (f == NULL) return;
    fputs(text, f);
    fclose(f);
}

/* One case; NULL on success, else the refusal text. */
static const char *run_case(const xl_case *c, const char *out) {
    const char *keys[64];
    int64_t kinds[64], integers[64];
    double numbers[64];
    const char *texts[64];
    for (int i = 0; i < c->n_params; ++i) {
        keys[i] = c->params[i].name;
        kinds[i] = c->params[i].kind;
        numbers[i] = c->params[i].number;
        integers[i] = c->params[i].integer;
        texts[i] = c->params[i].text;
    }
    int64_t family = 0, state = 0;
    if (mojolearn_estimator_new_named(c->estimator, c->n_params, keys, kinds, numbers, integers, texts, NULL, &family,
                                      &state) != 0)
        return core_error("new");
    const char *failed = NULL;
    const xl_loaded *x = array_of(c->fit_x);
    const xl_loaded *y = c->fit_y ? array_of(c->fit_y) : NULL;
    if (x == NULL || (c->fit_y && y == NULL)) {
        failed = "an input of the case is not in the table";
        goto done;
    }
    int64_t y_dtype = 0, y_rows = 0, classes = 0, targets = 0;
    if (y != NULL) {
        y_dtype = dtype_word(y->spec->dtype);
        y_rows = y->spec->rows;
        classes = y->spec->classes; /* class codes 0 .. classes-1, or 0 for a regressor's targets */
        targets = 1;
    }
    int64_t op = 0, fit_output = 0, query = -1;
    if (mojolearn_estimator_method(c->estimator, c->fit_method, 0, NULL, 0, NULL, &op, &fit_output, NULL, NULL, NULL,
                                   NULL, &query) != 0) {
        failed = core_error("fit method");
        goto done;
    }
    const xl_output *fit_out = (c->n_outputs > 0 && c->outputs[0].fit) ? &c->outputs[0] : NULL;
    void *dst = NULL;
    int64_t orows = 0, ocols = 0, odtype = -1;
    if (fit_out != NULL) {
        if (mojolearn_member_outputs(family, state, fit_output, MOJOLEARN_SIZE_FIT_OUTPUT, x->spec->rows,
                                     x->spec->cols, targets, &orows, &ocols, &odtype) != 0) {
            failed = core_error("fit output size");
            goto done;
        }
        if ((failed = same_dtype(fit_out->name, odtype, fit_out->dtype)) != NULL) goto done;
        dst = calloc((size_t)(orows * ocols > 0 ? orows * ocols : 1), item_size(fit_out->dtype));
    }
    int64_t rc = mojolearn_member_fit(family, state, x->data, x->spec->rows, x->spec->cols, MOJOLEARN_DTYPE_F32,
                                      y ? y->data : NULL, y_rows, y ? 1 : 0, y_dtype, NULL, 0, 0, classes, 0,
                                      fit_out ? fit_output : 0, dst, fit_out ? orows : 0, fit_out ? ocols : 0,
                                      fit_out ? dtype_word(fit_out->dtype) : 0, 0, NULL, NULL, NULL, NULL, NULL,
                                      NULL);
    if (rc != 0) {
        free(dst);
        failed = core_error("fit");
        goto done;
    }
    if (fit_out != NULL) {
        int bad = write_file(out, c->id, fit_out->name, dst, (size_t)(orows * ocols) * item_size(fit_out->dtype));
        free(dst);
        if (bad) {
            failed = "cannot write an output file";
            goto done;
        }
    }
    for (int k = 0; k < c->n_outputs; ++k) {
        const xl_output *o = &c->outputs[k];
        if (o->fit) continue;
        size_t item = item_size(o->dtype);
        void *buf = NULL;
        int64_t r = 0, cc = 0, t = -1;
        if (o->method != NULL) {
            const xl_loaded *ox = array_of(o->x);
            if (ox == NULL) {
                failed = "an output's X is not in the table";
                goto done;
            }
            if (mojolearn_estimator_method(c->estimator, o->method, 0, NULL, 0, NULL, &op, NULL, NULL, NULL, NULL,
                                           NULL, &query) != 0) {
                failed = core_error(o->method);
                goto done;
            }
            int64_t flags = query + 1; /* the method's query word plus 1; 0 for a method without one */
            if (mojolearn_member_outputs(family, state, op, flags, ox->spec->rows, ox->spec->cols, targets, &r, &cc,
                                         &t) != 0) {
                failed = core_error(o->method);
                goto done;
            }
            if ((failed = same_dtype(o->name, t, o->dtype)) != NULL) goto done;
            buf = calloc((size_t)(r * cc > 0 ? r * cc : 1), item);
            if (mojolearn_member_call(family, state, op, ox->data, ox->spec->rows, ox->spec->cols,
                                      MOJOLEARN_DTYPE_F32, NULL, 0, 0, 0, NULL, 0, 0, buf, r, cc,
                                      dtype_word(o->dtype), flags, NULL) != 0) {
                free(buf);
                failed = core_error(o->method);
                goto done;
            }
        } else {
            if (mojolearn_estimator_attribute(c->estimator, state, o->attribute, NULL, 0, -1, &r, &cc, &t) != 0) {
                failed = core_error(o->attribute);
                goto done;
            }
            /* the attribute AS STORED (dst_dtype -1), after checking that what is stored is the case's dtype */
            if ((failed = same_dtype(o->attribute, t, o->dtype)) != NULL) goto done;
            buf = calloc((size_t)(r * cc > 0 ? r * cc : 1), item);
            if (mojolearn_estimator_attribute(c->estimator, state, o->attribute, buf, (int64_t)((size_t)(r * cc) * item),
                                              -1, &r, &cc, &t) != 0) {
                free(buf);
                failed = core_error(o->attribute);
                goto done;
            }
        }
        int bad = write_file(out, c->id, o->name, buf, (size_t)(r * cc) * item);
        free(buf);
        if (bad) {
            failed = "cannot write an output file";
            goto done;
        }
    }
done:
    mojolearn_member_free(family, state);
    return failed;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: xlang_c <cases_dir> <out_dir>\n");
        return 2;
    }
    if (load_inputs(argv[1]) != 0) return 2;
    int failures = 0;
    for (int i = 0; i < XL_N_CASES; ++i) {
        const char *failed = run_case(&XL_CASES[i], argv[2]);
        write_status(argv[2], XL_CASES[i].id, failed ? failed : "ok");
        printf("xlang_c: %s %s\n", XL_CASES[i].id, failed ? "FAILED" : "ok");
        failures += failed != NULL;
    }
    return failures ? 1 : 0;
}

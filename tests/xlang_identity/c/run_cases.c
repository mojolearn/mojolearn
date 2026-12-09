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

/* ---- lane thin3-g1: the digest(value) cases (cases.json "digests") ----
 * Each case's tagged value ("digests_about") laid out as ONE TREE value (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE:
 * pre-order nodes, two int64 words each, one double each, one NUL-ended text each; a TEXT node's word 2 its byte
 * length + 1, so a NUL inside travels whole; a dict's entries a TEXT key node then the value node), passed as digest's
 * "structure" (mojolearn_function_call of "digest", its output kept in the RESULT); the answer's 64 hex digits written
 * as their ASCII bytes to <out_dir>/<id>.digest.bin. Layout only. */
#include "xl_json.h"

typedef struct {
    int64_t *words;
    double *nums;
    char *texts;
    int64_t n, cap;
    size_t tlen, tcap;
} xl_tree;

static int tree_node(xl_tree *t, int64_t kind, int64_t exact, double number, const char *text, size_t length) {
    if (t->n == t->cap) {
        int64_t cap = t->cap ? 2 * t->cap : 64;
        int64_t *w = (int64_t *)realloc(t->words, (size_t)(2 * cap) * sizeof(int64_t));
        if (w == NULL) return 0;
        t->words = w;
        double *u = (double *)realloc(t->nums, (size_t)cap * sizeof(double));
        if (u == NULL) return 0;
        t->nums = u;
        t->cap = cap;
    }
    if (t->tlen + length + 1 > t->tcap) {
        size_t cap = 2 * (t->tlen + length + 1) + 64;
        char *s = (char *)realloc(t->texts, cap);
        if (s == NULL) return 0;
        t->texts = s;
        t->tcap = cap;
    }
    t->words[2 * t->n] = kind;
    t->words[2 * t->n + 1] = exact;
    t->nums[t->n] = number;
    if (length > 0) memcpy(t->texts + t->tlen, text, length);
    t->tlen += length;
    t->texts[t->tlen++] = '\0';
    t->n++;
    return 1;
}

/* Node `node` of the document (a tagged value) appended to the tree; NULL on success, else why. */
static const char *tree_of(xl_tree *t, const xj_doc *d, int64_t node) {
    if (node < 0 || d->nodes[node].kind != 'o' || d->nodes[node].count != 1) return "a digest node is not one tagged value";
    const int64_t x = xj_at(d, node, 0);
    const xj_node *v = &d->nodes[x];
    const char *tag = v->key;
    if (strcmp(tag, "int") == 0 && v->kind == 'd') {
        char *end = NULL;
        long long n = strtoll(v->text, &end, 10);
        if (end == NULL || *end != '\0') return "an int that is no integer";
        return tree_node(t, MOJOLEARN_VALUE_INT, (int64_t)n, (double)n, "", 0) ? NULL : "no memory";
    }
    if (strcmp(tag, "float") == 0 && v->kind == 'd') {
        char *end = NULL;
        double f = strtod(v->text, &end);
        if (end == NULL || *end != '\0') return "a float that is no number";
        return tree_node(t, MOJOLEARN_VALUE_FLOAT, 0, f, "", 0) ? NULL : "no memory";
    }
    if (strcmp(tag, "bool") == 0 && (v->kind == 't' || v->kind == 'f'))
        return tree_node(t, MOJOLEARN_VALUE_BOOL, 0, v->kind == 't' ? 1.0 : 0.0, "", 0) ? NULL : "no memory";
    if (strcmp(tag, "text") == 0 && v->kind == 's')
        return tree_node(t, MOJOLEARN_VALUE_TEXT, (int64_t)v->length + 1, 0.0, v->text, v->length) ? NULL : "no memory";
    if (strcmp(tag, "none") == 0 && v->kind == 'n')
        return tree_node(t, MOJOLEARN_VALUE_NONE, 0, 0.0, "", 0) ? NULL : "no memory";
    if ((strcmp(tag, "list") == 0 || strcmp(tag, "tuple") == 0) && v->kind == 'a') {
        int64_t kind = strcmp(tag, "list") == 0 ? MOJOLEARN_TREE_LIST : MOJOLEARN_TREE_TUPLE;
        if (!tree_node(t, kind | (v->count << 8), 0, 0.0, "", 0)) return "no memory";
        for (int64_t k = 0; k < v->count; k++) {
            const char *why = tree_of(t, d, xj_at(d, x, k));
            if (why != NULL) return why;
        }
        return NULL;
    }
    if (strcmp(tag, "dict") == 0 && v->kind == 'a') {
        if (!tree_node(t, MOJOLEARN_TREE_DICT | (v->count << 8), 0, 0.0, "", 0)) return "no memory";
        for (int64_t k = 0; k < v->count; k++) {
            const int64_t entry = xj_at(d, x, k);
            const int64_t key = xj_at(d, entry, 0), value = xj_at(d, entry, 1);
            if (d->nodes[entry].kind != 'a' || d->nodes[entry].count != 2 || d->nodes[key].kind != 's')
                return "a dict entry is not [key, value]";
            if (!tree_node(t, MOJOLEARN_VALUE_TEXT, (int64_t)d->nodes[key].length + 1, 0.0, d->nodes[key].text,
                           d->nodes[key].length))
                return "no memory";
            const char *why = tree_of(t, d, value);
            if (why != NULL) return why;
        }
        return NULL;
    }
    snprintf(ERR, sizeof ERR, "the unknown digest tag %s (or a value of another kind)", tag);
    return ERR;
}

/* One digest case (`c` a node of the document); NULL on success, else the refusal text. */
static const char *run_digest(const xj_doc *d, int64_t c, const char *id, const char *out) {
    xl_tree t;
    memset(&t, 0, sizeof t);
    const char *failed = tree_of(&t, d, xj_get(d, c, "value"));
    int64_t function = 0, result = 0;
    if (failed == NULL && mojolearn_function_find("digest", &function) != 0) failed = core_error("digest");
    if (failed == NULL) {
        const char *keys[1] = {"structure"};
        const int64_t kinds[1] = {MOJOLEARN_VALUE_TREE};
        const double numbers[1] = {0.0};
        const int64_t integers[1] = {t.n};
        const char *texts[1] = {t.texts};
        const double *tuples[1] = {t.nums};
        const int64_t *handles[1] = {t.words};
        double values[8];
        if (mojolearn_function_call(function, 1, keys, kinds, numbers, integers, texts, tuples, handles, 0, NULL, NULL,
                                    NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, values, 8, &result) != 0)
            failed = core_error("digest");
    }
    if (failed == NULL) {
        /* the output "value": ONE TEXT value (its bytes, NUL-ended) or, as before row 32, its U8 bytes */
        int64_t rows = 0, cols = 0, dtype = -1;
        char text[256];
        memset(text, 0, sizeof text);
        if (mojolearn_result_get(result, "value", NULL, 0, -1, &rows, &cols, &dtype) != 0) {
            failed = core_error("digest value");
        } else {
            int64_t bytes = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1);
            if (bytes < 0 || bytes >= (int64_t)sizeof text) {
                failed = "digest answered no 64 hex digits";
            } else if (mojolearn_result_get(result, "value", text, (int64_t)sizeof text - 1, -1, &rows, &cols, &dtype) !=
                       0) {
                failed = core_error("digest value");
            } else if (strlen(text) != 64) {
                snprintf(ERR, sizeof ERR, "digest answered <%s>, not 64 hex digits", text);
                failed = ERR;
            } else if (write_file(out, id, "digest", text, 64) != 0) {
                failed = "cannot write an output file";
            }
        }
    }
    if (result != 0) mojolearn_result_free(result);
    free(t.words);
    free(t.nums);
    free(t.texts);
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
    /* lane thin3-g1: the digest(value) cases */
    char path[4096];
    snprintf(path, sizeof path, "%s/cases.json", argv[1]);
    xj_doc doc;
    if (!xj_read(&doc, path)) {
        fprintf(stderr, "xlang_c: %s\n", doc.error);
        return 2;
    }
    const int64_t digests = xj_get(&doc, 0, "digests");
    for (int64_t k = 0; digests >= 0 && k < doc.nodes[digests].count; k++) {
        const int64_t c = xj_at(&doc, digests, k);
        const int64_t id = xj_get(&doc, c, "id");
        if (id < 0 || doc.nodes[id].kind != 's') {
            fprintf(stderr, "xlang_c: a digest case has no id\n");
            xj_free(&doc);
            return 2;
        }
        const char *failed = run_digest(&doc, c, doc.nodes[id].text, argv[2]);
        write_status(argv[2], doc.nodes[id].text, failed ? failed : "ok");
        printf("xlang_c: %s %s\n", doc.nodes[id].text, failed ? "FAILED" : "ok");
        failures += failed != NULL;
    }
    xj_free(&doc);
    return failures ? 1 : 0;
}
